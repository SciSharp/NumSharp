using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading;
using NumSharp;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     The C# half of the <c>evaluate.jsonl</c> and <c>evaluate_statements.jsonl</c> tiers (generators:
    ///     <c>gen_oracle.gen_evaluate</c> and <c>gen_oracle.gen_evaluate_statements</c>).
    ///     Parses the corpus prefix grammar into an <see cref="NDExpr"/> over the reconstructed
    ///     operands and runs <c>np.evaluate</c>; NumPy's unfused node-by-node chain is the oracle.
    ///
    ///     Grammar (must stay 1:1 with the Python evaluator):
    ///     <code>
    ///       in&lt;k&gt;               operand k
    ///       li:&lt;int&gt; lu:&lt;uint64&gt;  weak Python int          lf:&lt;float&gt;  weak Python float
    ///       lb:0|1                 weak Python bool         lc:&lt;re&gt;;&lt;im&gt; weak Python complex
    ///       lh:&lt;float&gt;            STRONG float16 scalar
    ///       no:0                   an argument left out (None)
    ///       ls:&lt;hex&gt;              Python str (its UTF-32LE bytes; the string oracle's evaltext section)
    ///       fn(arg,...)            node — see BuildNode
    ///       name=expr|...|expr     named parts, then the tree: each is ONE node, read wherever its name stands
    ///     </code>
    ///     params["reduce"] = {kind, axis, keepdims, ...} wraps the tree in a root reduction (<see cref="BuildReduction"/>);
    ///     params["out"] = true names the LAST operand as the out= target (tuple result:
    ///     [returned, whole out base buffer], the out_where convention);
    ///     params["where"] = true (plan P4.5) additionally appends a boolean mask AFTER out, so the
    ///     operand list is [inputs…, out, mask] and the masked write leaves masked-off out slots at
    ///     their prior contents (the whole-out-base slot of the tuple proves it).
    ///     params["exprs"] = [expr, ...] in the place of "expr" is one call of several expressions, and
    ///     params["outs"] = [k or null, ...] names the operand that each is written into (<see cref="EvaluateSeveral"/>).
    /// </summary>
    public static partial class OpRegistry
    {
        /// <summary>
        ///     Whether the replay writes its trees over positional operands (<c>NDExpr.Input(i)</c> and an operand list) instead
        ///     of embedding the arrays. A tier runs twice for it: one tree has one answer, however its leaves name the operands.
        /// </summary>
        /// <remarks>Flows with the test that sets it, so a tier replaying at the same time keeps the embedded form.</remarks>
        internal static readonly AsyncLocal<bool> EvaluatesPositionally = new();

        /// <summary>
        ///     How the replay's expressions are compiled (<see cref="NDExpr.Kernels"/>). A tier runs again with every one divided by the
        ///     ways of its nodes, and with every one computed element by element: neither shows in an answer.
        /// </summary>
        /// <remarks>Flows with the test that sets it, like <see cref="EvaluatesPositionally"/>.</remarks>
        internal static readonly AsyncLocal<NDExprKernels> EvaluatesWith = new();

        /// <summary>Runs one case under <see cref="EvaluatesWith"/>.</summary>
        /// <typeparam name="T">The kind of answer.</typeparam>
        /// <param name="p">The case's parameters.</param>
        /// <param name="ops">Its operands.</param>
        /// <param name="evaluate">What runs it.</param>
        /// <returns>The answer.</returns>
        private static T WithItsKernels<T>(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops, Func<IReadOnlyDictionary<string, JsonElement>, NDArray[], T> evaluate)
        {
            // The engine's hook is the thread's, and a test's cases do not stay on one.
            NDExpr.Kernels = EvaluatesWith.Value;
            try
            {
                return evaluate(p, ops);
            }
            finally
            {
                NDExpr.Kernels = NDExprKernels.Planned;
            }
        }

        /// <summary>What stands first in every positional operand list and is read by no tree: shapes that go with hardly any
        ///     other, a dtype that would win every promotion, and text, which has rules of its own.</summary>
        private static readonly NDArray[] UnreadOperands = CreateUnreadOperands();

        private static NDArray[] CreateUnreadOperands()
        {
            NDArray[] operands =
            {
                np.ones(new Shape(7, 5, 3), np.complex128),
                np.array(new[] { "a", "bc", "d", "e", "f", "g", "h", "i", "j", "k", "l" }),
                NDArray.Scalar(7m),
            };
            // The registry can first initialize inside another replay's scope.
            NDScope.Detach(operands);
            return operands;
        }

        /// <summary>The operand list of a case's call: null when the tree embeds its arrays.</summary>
        /// <param name="ops">The case's operands.</param>
        /// <param name="nInputs">How many of them the tree may read.</param>
        /// <returns>An operand that no leaf names, then the case's from the last to the first
        ///     (<see cref="EvaluateLeaf"/>).</returns>
        private static NDArray[] EvaluateOperandList(NDArray[] ops, int nInputs)
        {
            if (!EvaluatesPositionally.Value)
                return null;
            var list = new NDArray[nInputs + 1];
            list[0] = UnreadOperands[(nInputs == 0 ? 0 : ops[0].size) % UnreadOperands.Length];
            for (int k = 0; k < nInputs; k++)
                list[nInputs - k] = ops[k];
            return list;
        }

        /// <summary>The leaf of operand <paramref name="k"/> of a case.</summary>
        /// <param name="ops">The case's operands.</param>
        /// <param name="k">Its number in the corpus.</param>
        /// <param name="nInputs">How many of them the tree may read.</param>
        /// <returns>The array itself, or its position in <see cref="EvaluateOperandList"/>.</returns>
        private static NDExpr EvaluateLeaf(NDArray[] ops, int k, int nInputs)
            => EvaluatesPositionally.Value ? NDExpr.Input(nInputs - k) : NDExpr.Arr(ops[k]);

        /// <summary>Evaluates one case whose answer is an array.</summary>
        /// <param name="p">The case's parameters: the expression, and <c>out</c>, <c>dtype</c> or <c>order</c>.</param>
        /// <param name="ops">Its operands, the output last when there is one.</param>
        /// <returns>The answer.</returns>
        /// <exception cref="Exception">Whatever np.evaluate raises, which an error case is compared by.</exception>
        internal static NDArray EvaluateFromCorpus(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops) => WithItsKernels(p, ops, EvaluateArray);

        /// <summary>The body of <see cref="EvaluateFromCorpus"/>, under the replay's kernels.</summary>
        /// <param name="p">The case's parameters.</param>
        /// <param name="ops">Its operands.</param>
        /// <returns>The answer.</returns>
        private static NDArray EvaluateArray(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (p.ContainsKey("exprs"))
                return EvaluateSeveral(p, ops)[0];   // a refusal

            bool hasOut = p.TryGetValue("out", out var o) && o.ValueKind == JsonValueKind.True;
            int nInputs = hasOut ? ops.Length - 1 : ops.Length;
            var expr = BuildEvaluateTree(p, ops, nInputs);
            var operands = EvaluateOperandList(ops, nInputs);
            if (hasOut)
                return np.evaluate(expr, operands, @out: ops[ops.Length - 1]);

            // Phase 4.5 keywords: dtype= (implicit root cast) and order= (fresh-result layout), mutually
            // exclusive with out= so they only ride the non-out path. casting= governs out= only, so it
            // rides the tuple out-path (EvaluateOutFromCorpus) when a case carries it.
            DType dtype = null;
            if (p.TryGetValue("dtype", out var dt) && dt.ValueKind == JsonValueKind.String)
                dtype = EvaluateDtype(dt.GetString());   // a number's NPTypeCode, or a text descriptor (phase E3)
            return np.evaluate(expr, operands, dtype: dtype, order: EvaluateOrder(p));
        }

        /// <summary>The <c>order=</c> of a case.</summary>
        /// <param name="p">The case's parameters.</param>
        /// <returns>The keyword's letter, np.evaluate's default when the case has none.</returns>
        private static char EvaluateOrder(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("order", out var order) && order.ValueKind == JsonValueKind.String ? order.GetString()[0] : 'K';

        /// <summary>Evaluates one case whose answer is several arrays: the output and its whole buffer, or a result and its
        ///     strides.</summary>
        /// <param name="p">The case's parameters.</param>
        /// <param name="ops">Its operands, then the output and the mask where there are any.</param>
        /// <returns>The answers.</returns>
        /// <exception cref="Exception">Whatever np.evaluate raises, which an error case is compared by.</exception>
        internal static NDArray[] EvaluateOutFromCorpus(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops) => WithItsKernels(p, ops, EvaluateArrays);

        /// <summary>The body of <see cref="EvaluateOutFromCorpus"/>, under the replay's kernels.</summary>
        /// <param name="p">The case's parameters.</param>
        /// <param name="ops">Its operands.</param>
        /// <returns>The answers.</returns>
        /// <exception cref="InvalidOperationException">The answer is not the array it was to be written into.</exception>
        private static NDArray[] EvaluateArrays(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (p.ContainsKey("exprs"))
                return EvaluateSeveral(p, ops);

            // params["strides"] = true (blocks C18 and C21): the result and its strides in elements, 0 along an axis of one element.
            if (p.TryGetValue("strides", out var strides) && strides.ValueKind == JsonValueKind.True)
            {
                var laid = np.evaluate(BuildEvaluateTree(p, ops, ops.Length), EvaluateOperandList(ops, ops.Length), order: EvaluateOrder(p));
                return new[] { laid, StepsOf(laid) };
            }

            // params["where"]=true (plan P4.5) appends the boolean mask as the LAST operand, AFTER out:
            // the operand list is [inputs…, out, mask]. Without it, out is the last operand.
            bool hasWhere = p.TryGetValue("where", out var w) && w.ValueKind == JsonValueKind.True;
            int outIdx = hasWhere ? ops.Length - 2 : ops.Length - 1;
            var target = ops[outIdx];
            var expr = BuildEvaluateTree(p, ops, outIdx);   // inputs are [0, outIdx)
            var operands = EvaluateOperandList(ops, outIdx);
            var returned = hasWhere
                ? np.evaluate(expr, operands, @out: target, where: ops[ops.Length - 1])
                : np.evaluate(expr, operands, @out: target);
            if (!ReferenceEquals(returned, target))
                throw new InvalidOperationException("np.evaluate did not return its out=");
            return new[] { returned, BaseBuffer(target) };
        }

        /// <summary>Evaluates one case of several expressions in one call (block S4).</summary>
        /// <param name="p">The case's parameters: <c>exprs</c>, of which a later one may read what an earlier one has named, and
        ///     <c>outs</c>, per expression the operand it is written into or null; absent for fresh arrays only.</param>
        /// <param name="ops">Its operands.</param>
        /// <returns>The results, a fresh one followed by its strides, then the whole memory of every array that was written
        ///     into.</returns>
        /// <exception cref="Exception">Whatever np.evaluate raises.</exception>
        /// <exception cref="InvalidOperationException">A result is not the array it was to be written into.</exception>
        private static NDArray[] EvaluateSeveral(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var named = new Dictionary<string, NDExpr>();
            var exprs = p["exprs"].EnumerateArray().Select(text => new EvaluateExprParser(text.GetString(), ops, ops.Length, named).Parse()).ToArray();
            var at = p.TryGetValue("outs", out var outs) ? outs.EnumerateArray().Select(k => k.ValueKind == JsonValueKind.Null ? -1 : k.GetInt32()).ToArray() : null;
            var results = np.evaluate(exprs, EvaluateOperandList(ops, ops.Length), at?.Select(k => k < 0 ? null : ops[k]).ToArray());

            var slots = new List<NDArray>();
            for (int i = 0; i < results.Length; i++)
            {
                slots.Add(results[i]);
                if (at is null || at[i] < 0)
                    slots.Add(results[i].size == 0 ? np.zeros(new Shape(results[i].ndim), np.int64) : StepsOf(results[i]));
                else if (!ReferenceEquals(results[i], ops[at[i]]))
                    throw new InvalidOperationException($"expression {i} did not return its out=");
            }

            slots.AddRange((at ?? Array.Empty<int>()).Where(k => k >= 0).Distinct().Select(k => BaseBuffer(ops[k])));
            return slots.ToArray();
        }

        /// <summary>Where the elements of a result lie.</summary>
        /// <param name="laid">The result.</param>
        /// <returns>Its strides in elements, 0 along an axis of one element, which is never stepped along.</returns>
        private static NDArray StepsOf(NDArray laid)
        {
            var steps = new long[laid.ndim];
            for (int i = 0; i < steps.Length; i++)
                steps[i] = laid.shape[i] == 1 ? 0 : laid.Shape.strides[i];
            return np.array(steps);
        }

        /// <summary>
        ///     A dtype name of the evaluate corpora (a <c>dtype=</c> param or a <c>cast_&lt;name&gt;</c> token) as the descriptor
        ///     np.evaluate receives: a number's lane name (<c>float32</c>, <c>int8</c>, ...) through
        ///     <see cref="FuzzCorpus.DtypeToTC"/>; a TEXT one (the string oracle's phase E3) as NumPy's descriptor — <c>U</c> /
        ///     <c>S</c> of a width or unsized (<c>U5</c>, <c>S</c>) through <see cref="np.dtype(string)"/>, <c>T</c> as
        ///     StringDType, <c>Tnan</c> as StringDType with a NaN NA object.
        /// </summary>
        /// <param name="name">The name.</param>
        /// <returns>The descriptor.</returns>
        /// <exception cref="NotSupportedException">A number's name the corpus helper does not know.</exception>
        private static DType EvaluateDtype(string name) => name switch
        {
            "T" => np.dtypes.StringDType(),
            "Tnan" => np.dtypes.StringDType(na_object: double.NaN),
            _ when name.Length > 0 && (name[0] == 'U' || name[0] == 'S') => np.dtype(name),
            _ => FuzzCorpus.DtypeToTC(name),
        };

        private static NDExpr BuildEvaluateTree(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops, int nInputs)
        {
            var named = new Dictionary<string, NDExpr>();
            var parser = new EvaluateExprParser(p["expr"].GetString(), ops, nInputs, named);
            NDExpr tree = parser.Parse();

            if (p.TryGetValue("reduce", out var red) && red.ValueKind == JsonValueKind.Object)
            {
                return BuildReduction(red, tree, ops, nInputs, named);
            }

            return tree;
        }

        /// <summary>
        ///     The reduction node of a case's <c>params["reduce"]</c>: the factory of the np.* function named by <c>kind</c>,
        ///     with NumPy's arguments (an <c>axis</c> list is its tuple; <c>where</c>, <c>initial</c> and <c>weights</c> are
        ///     expressions of the corpus grammar over the same operands; <c>mean: true</c> is the mean over the same axes,
        ///     kept, as a reduction of its own).
        /// </summary>
        /// <param name="red">The case's reduction.</param>
        /// <param name="tree">The reduced tree.</param>
        /// <param name="ops">The case's operands.</param>
        /// <param name="nInputs">How many of them the expressions may read.</param>
        /// <param name="named">The parts the tree named, which the arguments may read as well.</param>
        /// <returns>The node.</returns>
        /// <exception cref="NotSupportedException">A kind without a factory here.</exception>
        private static NDExpr BuildReduction(JsonElement red, NDExpr tree, NDArray[] ops, int nInputs, Dictionary<string, NDExpr> named)
        {
            int? Integer(string name) => red.TryGetProperty(name, out var j) && j.ValueKind == JsonValueKind.Number ? j.GetInt32() : null;
            NDExpr Expression(string name) => red.TryGetProperty(name, out var j) && j.ValueKind == JsonValueKind.String
                ? new EvaluateExprParser(j.GetString(), ops, nInputs, named).Parse()
                : null;

            NDAxis? axis = Integer("axis") is int one ? new NDAxis(one)
                : red.TryGetProperty("axis", out var ax) && ax.ValueKind == JsonValueKind.Array ? new NDAxis(ax.EnumerateArray().Select(e => e.GetInt32()).ToArray())
                : default(NDAxis?);
            bool keepdims = red.TryGetProperty("keepdims", out var kd) && kd.ValueKind == JsonValueKind.True;
            DType dtype = red.TryGetProperty("dtype", out var dt) && dt.ValueKind == JsonValueKind.String ? EvaluateDtype(dt.GetString()) : null;
            int ddof = Integer("ddof") ?? 0;
            int? correction = Integer("correction");
            NDExpr where = Expression("where"), initial = Expression("initial");
            NDExpr mean = red.TryGetProperty("mean", out var m) && m.ValueKind == JsonValueKind.True ? NDExpr.Mean(tree, axis, keepdims: true) : null;

            return Reduction(red.GetProperty("kind").GetString(), tree, axis, dtype, ddof, correction, keepdims, where, initial, mean, Expression("weights"));
        }

        /// <summary>The reduction node of one np.* function.</summary>
        /// <param name="kind">The function's name.</param>
        /// <param name="tree">What it reduces.</param>
        /// <param name="axis">Its <c>axis</c>, null for None.</param>
        /// <param name="dtype">Its <c>dtype</c>, or null.</param>
        /// <param name="ddof">np.var's and np.std's <c>ddof</c>.</param>
        /// <param name="correction">Their <c>correction</c>, or null.</param>
        /// <param name="keepdims">Its <c>keepdims</c>.</param>
        /// <param name="where">Its <c>where</c>, or null.</param>
        /// <param name="initial">Its <c>initial</c>, or null.</param>
        /// <param name="mean">np.var's and np.std's <c>mean</c>, or null.</param>
        /// <param name="weights">np.average's <c>weights</c>, or null.</param>
        /// <returns>The node.</returns>
        /// <exception cref="NotSupportedException">A function without a factory here.</exception>
        private static NDExpr Reduction(string kind, NDExpr tree, NDAxis? axis, DType dtype, int ddof, int? correction, bool keepdims, NDExpr where, NDExpr initial, NDExpr mean, NDExpr weights)
            => kind switch
            {
                "sum" => NDExpr.Sum(tree, axis, dtype, keepdims, initial, where),
                "prod" => NDExpr.Prod(tree, axis, dtype, keepdims, initial, where),
                "mean" => NDExpr.Mean(tree, axis, dtype, keepdims, where),
                "var" => NDExpr.Var(tree, axis, dtype, ddof, keepdims, where, mean, correction),
                "std" => NDExpr.Std(tree, axis, dtype, ddof, keepdims, where, mean, correction),
                "min" => NDExpr.Min(tree, axis, keepdims, initial, where),
                "max" => NDExpr.Max(tree, axis, keepdims, initial, where),
                "ptp" => NDExpr.Ptp(tree, axis, keepdims),
                "any" => NDExpr.Any(tree, axis, keepdims, where),
                "all" => NDExpr.All(tree, axis, keepdims, where),
                "count_nonzero" => NDExpr.CountNonzero(tree, axis, keepdims),
                "nansum" => NDExpr.NanSum(tree, axis, dtype, keepdims, initial, where),
                "nanprod" => NDExpr.NanProd(tree, axis, dtype, keepdims, initial, where),
                "nanmean" => NDExpr.NanMean(tree, axis, dtype, keepdims, where),
                "nanmin" => NDExpr.NanMin(tree, axis, keepdims, initial, where),
                "nanmax" => NDExpr.NanMax(tree, axis, keepdims, initial, where),
                "argmax" => NDExpr.ArgMax(tree, axis, keepdims),
                "argmin" => NDExpr.ArgMin(tree, axis, keepdims),
                "nanvar" => NDExpr.NanVar(tree, axis, dtype, ddof, keepdims, where, mean, correction),
                "nanstd" => NDExpr.NanStd(tree, axis, dtype, ddof, keepdims, where, mean, correction),
                "nanargmax" => NDExpr.NanArgMax(tree, axis, keepdims),
                "nanargmin" => NDExpr.NanArgMin(tree, axis, keepdims),
                "median" => NDExpr.Median(tree, axis, keepdims),
                "nanmedian" => NDExpr.NanMedian(tree, axis, keepdims),
                // The weighted average reduces over TWO trees; both bind against the SAME operand list (in0/in1/...).
                "average" => NDExpr.Average(tree, axis, weights, keepdims),
                _ => throw new NotSupportedException($"evaluate reduce kind '{kind}'"),
            };

        /// <summary>
        ///     A reduction inside a tree: <c>red_&lt;function&gt;</c> and its keywords, <c>_a&lt;axes&gt;</c> (<c>0x2</c> for a tuple,
        ///     <c>0x</c> for one of one axis, <c>m1</c> for -1), <c>_k</c>, <c>_d&lt;ddof&gt;</c>, <c>_t&lt;dtype&gt;</c>; those that are
        ///     arguments of the token stand behind what is reduced: <c>_w</c> (where), <c>_i</c> (initial), <c>_m</c> (mean), then
        ///     np.average's weights.
        /// </summary>
        /// <param name="token">The token.</param>
        /// <param name="args">Its arguments.</param>
        /// <returns>The node.</returns>
        /// <exception cref="NotSupportedException">A function without a factory here.</exception>
        /// <exception cref="FormatException">An option that is not of the grammar.</exception>
        private static NDExpr BuildInnerReduction(string token, List<NDExpr> args)
        {
            string text = token.Substring("red_".Length), kind = text.StartsWith("count_nonzero", StringComparison.Ordinal) ? "count_nonzero" : text.Split('_')[0];
            var options = text.Substring(kind.Length).Split('_', StringSplitOptions.RemoveEmptyEntries);
            NDAxis? axis = null;
            DType dtype = null;
            int ddof = 0;
            foreach (string option in options)
                switch (option[0])
                {
                    case 'a': axis = AxisOption(option); break;
                    case 'd': ddof = int.Parse(option.AsSpan(1), NumberStyles.Integer, CultureInfo.InvariantCulture); break;
                    case 't': dtype = EvaluateDtype(option.Substring(1)); break;
                    case 'k' or 'w' or 'i' or 'm' when option.Length == 1: break;
                    default: throw new FormatException($"'{option}' in {token}");
                }

            int at = 1;
            NDExpr Argument(string option) => options.Contains(option) ? args[at++] : null;
            NDExpr where = Argument("w"), initial = Argument("i"), mean = Argument("m");
            return Reduction(kind, args[0], axis, dtype, ddof, null, options.Contains("k"), where, initial, mean, kind == "average" && at < args.Count ? args[at] : null);
        }

        /// <summary>The <c>axis</c> of a token's option.</summary>
        /// <param name="option"><c>a</c> and the axes: <c>a1</c>, <c>am1</c> for -1, <c>a0x2</c> for a tuple, <c>a0x</c> for a tuple of
        ///     one.</param>
        /// <returns>The argument.</returns>
        /// <exception cref="FormatException">An axis is no number.</exception>
        private static NDAxis AxisOption(string option)
        {
            var axes = option.Substring(1).Split('x', StringSplitOptions.RemoveEmptyEntries).Select(a => int.Parse(a.Replace('m', '-'), CultureInfo.InvariantCulture)).ToArray();
            return axes.Length == 1 && !option.EndsWith('x') ? new NDAxis(axes[0]) : new NDAxis(axes);
        }

        /// <summary>
        ///     A function over whole arrays inside a tree: <c>arr_&lt;function&gt;</c> and its keywords, <c>_a&lt;axes&gt;</c>, <c>_k</c> and
        ///     <c>_t&lt;dtype&gt;</c> as in <see cref="BuildInnerReduction"/>, <c>_n&lt;n&gt;</c> of np.diff, <c>_m&lt;mode&gt;</c> of np.take,
        ///     <c>_q&lt;method&gt;</c> of a quantile (its name without the underscores), <c>_s&lt;dx&gt;</c> of np.trapezoid in quarters,
        ///     <c>_j&lt;discont&gt;</c> of np.unwrap, <c>_i</c> (include_initial); those that are arguments of the token stand behind the
        ///     function's own, in the order they are named: <c>_p</c> (prepend), <c>_e</c> (append, np.ediff1d's to_end), <c>_b</c> (its
        ///     to_begin), <c>_w</c> (weights), <c>_x</c> (np.trapezoid's x), <c>_r</c> (np.unwrap's period).
        /// </summary>
        /// <param name="token">The token.</param>
        /// <param name="args">Its arguments.</param>
        /// <returns>The node.</returns>
        /// <exception cref="NotSupportedException">A function without a factory here.</exception>
        /// <exception cref="FormatException">An option that is not of the grammar.</exception>
        private static NDExpr BuildArrayFunction(string token, List<NDExpr> args)
        {
            var parts = token.Split('_');   // arr, the function, its options
            string function = parts[1], method = "linear", mode = "raise";
            int at = function == "take" || function.EndsWith("ile", StringComparison.Ordinal) ? 2 : 1, n = 1;
            NDAxis? axis = null;
            int? along = null;
            DType dtype = null;
            bool keepdims = false, initial = false;
            double dx = 1;
            double? discont = null;
            NDExpr prepend = null, append = null, weights = null, begin = null, positions = null, period = null;
            foreach (string option in parts.Skip(2))
                switch (option[0])
                {
                    case 'a':
                        axis = AxisOption(option);
                        if (!option.Contains('x'))
                            along = int.Parse(option.Substring(1).Replace('m', '-'), CultureInfo.InvariantCulture);
                        break;
                    case 'k': keepdims = true; break;
                    case 't': dtype = EvaluateDtype(option.Substring(1)); break;
                    case 'n': n = int.Parse(option.Substring(1).Replace('m', '-'), CultureInfo.InvariantCulture); break;
                    case 'm': mode = option.Substring(1); break;
                    case 'q': method = option.Substring(1) switch { "invertedcdf" => "inverted_cdf", "nosuch" => "no_such", var name => name }; break;
                    case 's': dx = int.Parse(option.AsSpan(1), NumberStyles.Integer, CultureInfo.InvariantCulture) / 4.0; break;
                    case 'j': discont = double.Parse(option.AsSpan(1), NumberStyles.Float, CultureInfo.InvariantCulture); break;
                    case 'i': initial = true; break;
                    case 'p': prepend = args[at++]; break;
                    case 'e': append = args[at++]; break;
                    case 'b': begin = args[at++]; break;
                    case 'w': weights = args[at++]; break;
                    case 'x': positions = args[at++]; break;
                    case 'r': period = args[at++]; break;
                    default: throw new FormatException($"'{option}' in {token}");
                }

            return function switch
            {
                "cumsum" => NDExpr.CumSum(args[0], along, dtype),
                "cumprod" => NDExpr.CumProd(args[0], along, dtype),
                "nancumsum" => NDExpr.NanCumSum(args[0], along, dtype),
                "nancumprod" => NDExpr.NanCumProd(args[0], along, dtype),
                "cumulativesum" => NDExpr.CumulativeSum(args[0], along, dtype, initial),
                "cumulativeprod" => NDExpr.CumulativeProd(args[0], along, dtype, initial),
                "diff" => NDExpr.Diff(args[0], n, along ?? -1, prepend, append),
                "ediff1d" => NDExpr.Ediff1d(args[0], append, begin),
                "trapezoid" => NDExpr.Trapezoid(args[0], positions, dx, along ?? -1),
                "unwrap" => NDExpr.Unwrap(args[0], discont, along ?? -1, period),
                "take" => NDExpr.Take(args[0], args[1], along, mode),
                "percentile" => NDExpr.Percentile(args[0], args[1], axis, method, keepdims, weights),
                "quantile" => NDExpr.Quantile(args[0], args[1], axis, method, keepdims, weights),
                "nanpercentile" => NDExpr.NanPercentile(args[0], args[1], axis, method, keepdims, weights),
                "nanquantile" => NDExpr.NanQuantile(args[0], args[1], axis, method, keepdims, weights),
                _ => throw new NotSupportedException($"evaluate array function '{function}'"),
            };
        }

        /// <summary>Recursive-descent parser over the prefix grammar; one instance per expression.</summary>
        private sealed class EvaluateExprParser
        {
            private readonly string _expr;
            private readonly NDArray[] _ops;
            private readonly int _nInputs;
            private readonly Dictionary<string, NDExpr> _named;
            private List<string> _tokens;
            private int _pos;

            /// <summary>Prepares to parse one expression.</summary>
            /// <param name="expr">Its text: named parts, then the tree.</param>
            /// <param name="ops">The case's operands.</param>
            /// <param name="nInputs">How many of them it may read.</param>
            /// <param name="named">The nodes named so far, by name; the expression's own named parts are added to it.</param>
            public EvaluateExprParser(string expr, NDArray[] ops, int nInputs, Dictionary<string, NDExpr> named)
            {
                _expr = expr;
                _ops = ops;
                _nInputs = nInputs;
                _named = named;
            }

            private static List<string> Tokenize(string expr)
            {
                var toks = new List<string>();
                int i = 0;
                while (i < expr.Length)
                {
                    char c = expr[i];
                    if (char.IsWhiteSpace(c)) { i++; continue; }
                    if (c == '(' || c == ')' || c == ',') { toks.Add(c.ToString()); i++; continue; }
                    int start = i;
                    while (i < expr.Length && expr[i] != '(' && expr[i] != ')' && expr[i] != ',') i++;
                    toks.Add(expr.Substring(start, i - start));
                }
                return toks;
            }

            /// <summary>Parses the named parts in order, then the tree.</summary>
            /// <returns>The tree. Everywhere it names a part it holds that part's one node, literals included.</returns>
            /// <exception cref="FormatException">The text is not of the grammar.</exception>
            public NDExpr Parse()
            {
                NDExpr e = null;
                foreach (string part in _expr.Split('|'))
                {
                    int equals = part.IndexOf('=');
                    _tokens = Tokenize(part.Substring(equals + 1));
                    _pos = 0;
                    e = ParseNode();
                    if (_pos != _tokens.Count)
                        throw new FormatException($"trailing tokens in evaluate expr at {_pos}");
                    if (equals > 0)
                        _named[part.Substring(0, equals)] = e;
                }

                return e;
            }

            private string Next() => _tokens[_pos++];

            private NDExpr ParseNode()
            {
                string tok = Next();
                if (tok.StartsWith("in", StringComparison.Ordinal) && int.TryParse(tok.AsSpan(2), out int k))
                {
                    if (k >= _nInputs) throw new FormatException($"in{k} out of range ({_nInputs} inputs)");
                    return EvaluateLeaf(_ops, k, _nInputs);
                }

                if (_named.TryGetValue(tok, out var part) && (_pos == _tokens.Count || _tokens[_pos] != "("))
                    return part;
                if (tok == "prev")
                    return NDExpr.Prev;

                int colon = tok.IndexOf(':');
                if (colon > 0)
                    return Literal(tok.Substring(0, colon), tok.Substring(colon + 1));

                if (Next() != "(") throw new FormatException($"expected '(' after {tok}");
                var args = new List<NDExpr>();
                while (true)
                {
                    args.Add(ParseNode());
                    string sep = Next();
                    if (sep == ")") break;
                    if (sep != ",") throw new FormatException($"expected ',' or ')' in evaluate expr, got '{sep}'");
                }
                return BuildNode(tok, args);
            }

            private static NDExpr Literal(string kind, string val)
            {
                switch (kind)
                {
                    case "li":
                    {
                        long v = long.Parse(val, CultureInfo.InvariantCulture);
                        // A C# int literal and a long literal are BOTH weak Python ints; keep the
                        // narrower spelling where it fits so the corpus exercises both ctor paths.
                        return v >= int.MinValue && v <= int.MaxValue ? NDExpr.Const((int)v) : NDExpr.Const(v);
                    }
                    case "lu": return NDExpr.Const(ulong.Parse(val, CultureInfo.InvariantCulture));
                    case "lf": return NDExpr.Const(ParseDouble(val));
                    case "lb": return NDExpr.Const(val.Trim() == "1");
                    case "lc":
                    {
                        var parts = val.Split(';');
                        return NDExpr.Const(new Complex(ParseDouble(parts[0]), ParseDouble(parts[1])));
                    }
                    case "lh": return NDExpr.Const((Half)ParseDouble(val));
                    case "no": return null;   // an argument left out: None
                    // A Python str (the string oracle's evaltext section): its UTF-32LE bytes in hex, so a NUL or a code
                    // point above U+FFFF travels exactly; in the tree it is a C# string, NumPy's str.
                    case "ls": return (NDExpr)System.Text.Encoding.UTF32.GetString(Convert.FromHexString(val));
                    default: throw new FormatException($"unknown evaluate literal '{kind}:{val}'");
                }
            }

            private static double ParseDouble(string s)
            {
                s = s.Trim();
                return s switch
                {
                    "nan" => double.NaN,
                    "inf" => double.PositiveInfinity,
                    "-inf" => double.NegativeInfinity,
                    _ => double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture),
                };
            }

            /// <summary>The optional argument at position <paramref name="i"/> of a call (a search's start / end), or null
            ///     when the tree omits it — the factory's spelling of NumPy's default.</summary>
            /// <param name="a">The call's arguments.</param>
            /// <param name="i">The position.</param>
            /// <returns>The argument, or null.</returns>
            private static NDExpr Opt(List<NDExpr> a, int i) => i < a.Count ? a[i] : null;

            private static NDExpr BuildNode(string name, List<NDExpr> a)
            {
                // Phase 4.1b Cast: cast_<dtype>(child) → NDExpr.Cast(child, dtype). Handled before the
                // switch because the target dtype is baked into the token name (cast_float32, cast_int8…).
                if (name.StartsWith("cast_", StringComparison.Ordinal))
                    return NDExpr.Cast(a[0], EvaluateDtype(name.Substring("cast_".Length)));
                // Phase 4.1b Round(decimals): round_<d>(child) → NDExpr.Round(child, d); d spelled m<n> = -n.
                if (name.StartsWith("round_", StringComparison.Ordinal))
                {
                    string s = name.Substring("round_".Length);
                    int d = s.StartsWith("m", StringComparison.Ordinal)
                        ? -int.Parse(s.Substring(1), CultureInfo.InvariantCulture)
                        : int.Parse(s, CultureInfo.InvariantCulture);
                    return NDExpr.Round(a[0], d);
                }
                if (name.StartsWith("red_", StringComparison.Ordinal))
                    return BuildInnerReduction(name, a);
                if (name.StartsWith("arr_", StringComparison.Ordinal))
                    return BuildArrayFunction(name, a);
                // Block S6: shift_<by>[_a<axis>](x[, fill]) and scan[_a<axis>](body, init), m for a minus.
                if (name.StartsWith("shift_", StringComparison.Ordinal) || name.StartsWith("scan", StringComparison.Ordinal))
                {
                    int[] options = Array.ConvertAll(name.Split('_')[1..], option => int.Parse(option.TrimStart('a').Replace('m', '-'), CultureInfo.InvariantCulture));
                    return name.StartsWith("scan", StringComparison.Ordinal) ? NDExpr.Scan(a[0], a[1], options.Length > 0 ? options[0] : null)
                        : NDExpr.Shift(a[0], options[0], options.Length > 1 ? options[1] : -1, Opt(a, 1));
                }
                switch (name)
                {
                    // binary
                    case "add": return NDExpr.Add(a[0], a[1]);
                    case "sub": return NDExpr.Subtract(a[0], a[1]);
                    case "mul": return NDExpr.Multiply(a[0], a[1]);
                    case "div": return NDExpr.Divide(a[0], a[1]);
                    case "mod": return NDExpr.Mod(a[0], a[1]);
                    case "pow": return NDExpr.Power(a[0], a[1]);
                    case "floordiv": return NDExpr.FloorDivide(a[0], a[1]);
                    case "atan2": return NDExpr.ATan2(a[0], a[1]);
                    case "and": return NDExpr.BitwiseAnd(a[0], a[1]);
                    case "or": return NDExpr.BitwiseOr(a[0], a[1]);
                    case "xor": return NDExpr.BitwiseXor(a[0], a[1]);
                    case "min": return NDExpr.Min(a[0], a[1]);
                    case "max": return NDExpr.Max(a[0], a[1]);
                    // Phase 4 binary family (min/max already cover NaN-propagating maximum/minimum).
                    case "fmax": return NDExpr.FMax(a[0], a[1]);
                    case "fmin": return NDExpr.FMin(a[0], a[1]);
                    case "fmod": return NDExpr.Fmod(a[0], a[1]);
                    case "copysign": return NDExpr.CopySign(a[0], a[1]);
                    case "nextafter": return NDExpr.NextAfter(a[0], a[1]);
                    case "logaddexp": return NDExpr.LogAddExp(a[0], a[1]);
                    case "logaddexp2": return NDExpr.LogAddExp2(a[0], a[1]);
                    case "hypot": return NDExpr.Hypot(a[0], a[1]);
                    case "heaviside": return NDExpr.Heaviside(a[0], a[1]);
                    case "gcd": return NDExpr.Gcd(a[0], a[1]);
                    case "lcm": return NDExpr.Lcm(a[0], a[1]);
                    case "lshift": return NDExpr.LeftShift(a[0], a[1]);
                    case "rshift": return NDExpr.RightShift(a[0], a[1]);
                    // Phase 4.3 logical nodes — bool result via a per-operand nonzero test (NOT bitwise).
                    case "land": return NDExpr.LogicalAnd(a[0], a[1]);
                    case "lor": return NDExpr.LogicalOr(a[0], a[1]);
                    case "lxor": return NDExpr.LogicalXor(a[0], a[1]);
                    case "eq": return NDExpr.Equal(a[0], a[1]);
                    case "ne": return NDExpr.NotEqual(a[0], a[1]);
                    case "lt": return NDExpr.Less(a[0], a[1]);
                    case "le": return NDExpr.LessEqual(a[0], a[1]);
                    case "gt": return NDExpr.Greater(a[0], a[1]);
                    case "ge": return NDExpr.GreaterEqual(a[0], a[1]);
                    case "where": return NDExpr.Where(a[0], a[1], a[2]);
                    // np.clip(x, lo, hi), a bound left out as no:0 (over text: the string oracle's evaltext refusals)
                    case "clip": return NDExpr.Clip(a[0], a[1], a[2]);
                    // np.select: the conditions, as many choices, and the default (no:0 leaves it out)
                    case "select":
                    {
                        int n = a.Count / 2;
                        return NDExpr.Select(a.GetRange(0, n).ToArray(), a.GetRange(n, n).ToArray(), a[2 * n]);
                    }
                    // Functions that other nodes compute, and np.isin (evaluate_statements, block S1). A pair's parts are nodes of
                    // their own; a fill left out is no:0.
                    case "sinc": return NDExpr.Sinc(a[0]);
                    case "i0": return NDExpr.I0(a[0]);
                    case "fix": return NDExpr.Fix(a[0]);
                    case "isreal": return NDExpr.IsReal(a[0]);
                    case "iscomplex": return NDExpr.IsComplex(a[0]);
                    case "modf0": return NDExpr.Modf(a[0]).Fractional;
                    case "modf1": return NDExpr.Modf(a[0]).Integral;
                    case "frexp0": return NDExpr.Frexp(a[0]).Mantissa;
                    case "frexp1": return NDExpr.Frexp(a[0]).Exponent;
                    case "divmod0": return NDExpr.Divmod(a[0], a[1]).Quotient;
                    case "divmod1": return NDExpr.Divmod(a[0], a[1]).Remainder;
                    case "nantonum": return NDExpr.NanToNum(a[0], a[1], a[2], a[3]);
                    case "floatpower": return NDExpr.FloatPower(a[0], a[1]);
                    case "ldexp": return NDExpr.Ldexp(a[0], a[1]);
                    case "isin": return NDExpr.IsIn(a[0], a[1]);
                    case "isin_not": return NDExpr.IsIn(a[0], a[1], invert: true);
                    case "complex": return NDExpr.Complex(a[0], a[1]);
                    // unary
                    case "neg": return NDExpr.Negate(a[0]);
                    case "abs": return NDExpr.Abs(a[0]);
                    case "sqrt": return NDExpr.Sqrt(a[0]);
                    case "square": return NDExpr.Square(a[0]);
                    case "recip": return NDExpr.Reciprocal(a[0]);
                    case "sign": return NDExpr.Sign(a[0]);
                    case "cbrt": return NDExpr.Cbrt(a[0]);
                    case "exp": return NDExpr.Exp(a[0]);
                    case "exp2": return NDExpr.Exp2(a[0]);
                    case "expm1": return NDExpr.Expm1(a[0]);
                    case "log": return NDExpr.Log(a[0]);
                    case "log2": return NDExpr.Log2(a[0]);
                    case "log10": return NDExpr.Log10(a[0]);
                    case "log1p": return NDExpr.Log1p(a[0]);
                    case "sin": return NDExpr.Sin(a[0]);
                    case "cos": return NDExpr.Cos(a[0]);
                    case "tan": return NDExpr.Tan(a[0]);
                    case "sinh": return NDExpr.Sinh(a[0]);
                    case "cosh": return NDExpr.Cosh(a[0]);
                    case "tanh": return NDExpr.Tanh(a[0]);
                    case "asin": return NDExpr.ASin(a[0]);
                    case "acos": return NDExpr.ACos(a[0]);
                    case "atan": return NDExpr.ATan(a[0]);
                    case "asinh": return NDExpr.Asinh(a[0]);
                    case "acosh": return NDExpr.Acosh(a[0]);
                    case "atanh": return NDExpr.Atanh(a[0]);
                    case "deg2rad": return NDExpr.Deg2Rad(a[0]);
                    case "rad2deg": return NDExpr.Rad2Deg(a[0]);
                    case "floor": return NDExpr.Floor(a[0]);
                    case "ceil": return NDExpr.Ceil(a[0]);
                    case "round": return NDExpr.Round(a[0]);
                    case "rint": return NDExpr.Rint(a[0]);
                    case "trunc": return NDExpr.Truncate(a[0]);
                    case "not": return NDExpr.BitwiseNot(a[0]);
                    case "lnot": return NDExpr.LogicalNot(a[0]);
                    case "isnan": return NDExpr.IsNaN(a[0]);
                    case "isfinite": return NDExpr.IsFinite(a[0]);
                    case "isinf": return NDExpr.IsInf(a[0]);
                    // Phase 4 unary node coverage (the engine unary ufuncs that gained an NDExpr node).
                    case "positive": return NDExpr.Positive(a[0]);
                    case "conj": return NDExpr.Conjugate(a[0]);
                    case "fabs": return NDExpr.Fabs(a[0]);
                    case "spacing": return NDExpr.Spacing(a[0]);
                    case "signbit": return NDExpr.SignBit(a[0]);
                    case "isposinf": return NDExpr.IsPosInf(a[0]);
                    case "isneginf": return NDExpr.IsNegInf(a[0]);
                    case "bitwise_count": return NDExpr.BitwiseCount(a[0]);
                    // Phase 4.1b — the complex→real component extractors (np.real/imag/angle).
                    case "real": return NDExpr.Real(a[0]);
                    case "imag": return NDExpr.Imag(a[0]);
                    case "angle": return NDExpr.Angle(a[0]);
                    // C6 combinators (NDExpr.Combinators.cs) — pure compositions; the generator's
                    // _EV_COMBINATOR references reproduce each one's exact NumPy chain. Heaviside is NOT
                    // here: it is the Phase-4.2 binary node ("heaviside", above), not a combinator.
                    case "if": return NDExpr.If(a[0], a[1], a[2]);
                    case "ifnot": return NDExpr.IfNot(a[0], a[1], a[2]);
                    case "when": return NDExpr.When(a[0], a[1]);
                    case "unless": return NDExpr.Unless(a[0], a[1]);
                    case "clampmin": return NDExpr.ClampMin(a[0], a[1]);
                    case "clampmax": return NDExpr.ClampMax(a[0], a[1]);
                    case "saturate": return NDExpr.Saturate(a[0]);
                    case "nanto": return NDExpr.NanTo(a[0], a[1]);
                    case "coalesce": return NDExpr.Coalesce(a[0], a[1]);
                    case "relu": return NDExpr.Relu(a[0]);
                    case "leakyrelu": return NDExpr.LeakyRelu(a[0], a[1]);
                    case "elu": return NDExpr.Elu(a[0], a[1]);
                    case "sigmoid": return NDExpr.Sigmoid(a[0]);
                    case "swish": return NDExpr.Swish(a[0]);
                    case "softplus": return NDExpr.Softplus(a[0]);
                    case "gelu": return NDExpr.Gelu(a[0]);
                    case "hardsigmoid": return NDExpr.HardSigmoid(a[0]);
                    case "step": return NDExpr.Step(a[0]);
                    case "nand": return NDExpr.Nand(a[0], a[1]);
                    case "nor": return NDExpr.Nor(a[0], a[1]);
                    case "xnor": return NDExpr.Xnor(a[0], a[1]);
                    case "implies": return NDExpr.Implies(a[0], a[1]);
                    case "majority3": return NDExpr.Majority3(a[0], a[1], a[2]);
                    case "ispositive": return NDExpr.IsPositive(a[0]);
                    case "isnegative": return NDExpr.IsNegative(a[0]);
                    case "isinteger": return NDExpr.IsInteger(a[0]);
                    case "isclose": return NDExpr.IsClose(a[0], a[1], a[2], a[3]);
                    case "isclose_nan": return NDExpr.IsClose(a[0], a[1], a[2], a[3], equal_nan: true);
                    case "samesign": return NDExpr.SameSign(a[0], a[1]);
                    case "between": return NDExpr.Between(a[0], a[1], a[2]);
                    case "cmp": return NDExpr.Cmp(a[0], a[1]);
                    case "steptoward": return NDExpr.StepToward(a[0], a[1], a[2]);
                    case "maxmagnitude": return NDExpr.MaxMagnitude(a[0], a[1]);
                    case "median3": return NDExpr.Median3(a[0], a[1], a[2]);
                    case "threshold": return NDExpr.Threshold(a[0], a[1], a[2]);
                    case "lerp": return NDExpr.Lerp(a[0], a[1], a[2]);
                    // Variadic combinators: reconstruct the trailing operands. switch(default, c0, v0,
                    // c1, v1, …) folds into (cond, value) pairs; mux(index, v0, v1, …) and
                    // bucketize(x, e0, e1, …) take the tail as a params array.
                    case "switch":
                    {
                        var cases = new List<(NDExpr, NDExpr)>();
                        for (int i = 1; i + 1 < a.Count; i += 2) cases.Add((a[i], a[i + 1]));
                        return NDExpr.Switch(a[0], cases.ToArray());
                    }
                    case "mux": return NDExpr.Mux(a[0], a.GetRange(1, a.Count - 1).ToArray());
                    case "bucketize": return NDExpr.Bucketize(a[0], a.GetRange(1, a.Count - 1).ToArray());
                    // numpy.strings' functions (np.evaluate over text, phase E2), under NumPy's names: the length and the
                    // nine predicates take one operand, a search two to four (a, sub[, start[, end]]); an omitted start /
                    // end is NumPy's default (0 / None), as the factory's null.
                    case "str_len": return NDExpr.StrLen(a[0]);
                    case "isalpha": return NDExpr.IsAlpha(a[0]);
                    case "isdigit": return NDExpr.IsDigit(a[0]);
                    case "isspace": return NDExpr.IsSpace(a[0]);
                    case "isalnum": return NDExpr.IsAlnum(a[0]);
                    case "islower": return NDExpr.IsLower(a[0]);
                    case "isupper": return NDExpr.IsUpper(a[0]);
                    case "istitle": return NDExpr.IsTitle(a[0]);
                    case "isdecimal": return NDExpr.IsDecimal(a[0]);
                    case "isnumeric": return NDExpr.IsNumeric(a[0]);
                    case "find": return NDExpr.Find(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "rfind": return NDExpr.RFind(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "count": return NDExpr.Count(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "index": return NDExpr.Index(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "rindex": return NDExpr.RIndex(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "startswith": return NDExpr.StartsWith(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    case "endswith": return NDExpr.EndsWith(a[0], a[1], Opt(a, 2), Opt(a, 3));
                    default: throw new NotSupportedException($"evaluate node '{name}' has no NDExpr mapping");
                }
            }
        }
    }
}
