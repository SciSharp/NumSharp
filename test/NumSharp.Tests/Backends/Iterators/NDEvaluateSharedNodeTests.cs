using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A node that several others read is one value, as the array it stands for is in NumPy: <c>v = f(x); v - v</c> calls
    ///     <c>f</c> once per element. These tests hold it wherever a value can be read from: one kernel, vector or scalar, with
    ///     the branches of <c>Where</c>; several statements (fmax, a reduction and its mask, text); every factory of the library;
    ///     and the caches, for which <c>v - v</c> and <c>f(x) - f(x)</c> are two programs.
    /// </summary>
    /// <remarks>The costs (kernel size, walks, stages) are held by <c>OpenBugs.NDExpr.SharedNodes.cs</c>, NumPy's values for
    ///     shared nodes by block C14 of the <c>evaluate.jsonl</c> corpus.</remarks>
    [TestClass]
    public class NDEvaluateSharedNodeTests
    {
        /// <summary>
        ///     A function that answers differently every time it is called, and remembers what it answered for each element: the
        ///     value every reader of its node must see.
        /// </summary>
        private sealed class Once
        {
            private readonly Dictionary<double, double> _answers = new();

            /// <summary>The calls made so far.</summary>
            internal int Calls;

            /// <summary>The delegate: another value at every call.</summary>
            /// <param name="x">The element; the arrays of these tests hold no value twice.</param>
            /// <returns>The value of this call.</returns>
            internal double Of(double x)
            {
                double answer = 1 + ++Calls * 0.75;
                _answers[x] = answer;
                return answer;
            }

            /// <summary>What the last call for an element answered; NaN when it was never asked for.</summary>
            /// <param name="x">The element.</param>
            internal double this[double x] => _answers.TryGetValue(x, out double answer) ? answer : double.NaN;

            /// <summary>The answers for a whole array.</summary>
            /// <param name="x">The array the delegate was called over.</param>
            /// <returns>A new array of its shape.</returns>
            internal NDArray Over(NDArray x) => np.array(x.ToArray<double>().Select(e => this[e]).ToArray()).reshape(x.shape);
        }

        /// <summary>A result as one line: dtype, shape and bytes, every NaN written alike when <paramref name="anyNaN"/>.</summary>
        /// <param name="r">The array.</param>
        /// <param name="anyNaN">Whether NaNs with other bits count as equal: two routes that compute the same values may keep
        ///     another operand's NaN, which NumPy itself leaves open for some calls.</param>
        /// <returns>The line. That of an array which the engine has released and handed out equals no other: its bytes would still be there
        ///     until somebody else's take their place.</returns>
        internal static unsafe string Text(NDArray r, bool anyNaN = false)
        {
            if (r.IsDisposed)
                return "an array that was released";
            using var c = r.copy('C');
            var b = new byte[c.size * c.dtypesize];
            if (b.Length > 0)
                Marshal.Copy((IntPtr)((byte*)c.Address + c.Shape.offset * c.dtypesize), b, 0, b.Length);
            if (anyNaN)
            {
                int width = r.typecode switch { NPTypeCode.Half => 2, NPTypeCode.Single => 4, NPTypeCode.Double or NPTypeCode.Complex => 8, _ => 0 };
                for (int i = 0; width > 0 && i < b.Length; i += width)
                {
                    bool nan = width == 2 ? Half.IsNaN(BitConverter.ToHalf(b, i)) : width == 4 ? float.IsNaN(BitConverter.ToSingle(b, i)) : double.IsNaN(BitConverter.ToDouble(b, i));
                    if (nan)
                        Array.Fill(b, (byte)0xEE, i, width);
                }
            }

            return $"{r.typecode} ({string.Join(",", r.shape)}) {Convert.ToHexString(b)}";
        }

        // ---------------------------------------------------------------------
        // One kernel
        // ---------------------------------------------------------------------

        /// <summary>One operation of a random graph; its operands are earlier nodes.</summary>
        /// <param name="Op">The operation's name.</param>
        /// <param name="A">The first operand's index.</param>
        /// <param name="B">The second operand's index; unused by a one-operand operation.</param>
        /// <param name="C">The third operand's index; used by <c>where</c>.</param>
        private sealed record Step(string Op, int A, int B, int C);

        /// <summary>An operation over arrays: the statement.</summary>
        /// <param name="op">Its name.</param>
        /// <param name="a">The first operand.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="c">The third operand.</param>
        /// <returns>The np.* result.</returns>
        /// <exception cref="ArgumentOutOfRangeException">An operation the generator does not draw.</exception>
        internal static NDArray Statement(string op, NDArray a, NDArray b, NDArray c) => op switch
        {
            "add" => np.add(a, b), "sub" => np.subtract(a, b), "mul" => np.multiply(a, b), "div" => np.divide(a, b),
            "max" => np.maximum(a, b), "min" => np.minimum(a, b), "less" => np.less(a, b), "ge" => np.greater_equal(a, b),
            "and" => np.logical_and(a, b), "or" => np.logical_or(a, b), "where" => np.where(a, b, c),
            "neg" => np.negative(a), "abs" => np.abs(a), "square" => np.square(a), "not" => np.logical_not(a), "isnan" => np.isnan(a),
            "twice" => a * 2, "next" => a + 1, "half" => a * 0.5,
            _ => throw new ArgumentOutOfRangeException(nameof(op), op, null),
        };

        /// <summary>The same operation as a node.</summary>
        /// <param name="op">Its name.</param>
        /// <param name="a">The first operand.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="c">The third operand.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentOutOfRangeException">An operation the generator does not draw.</exception>
        internal static NDExpr Node(string op, NDExpr a, NDExpr b, NDExpr c) => op switch
        {
            "add" => a + b, "sub" => a - b, "mul" => a * b, "div" => a / b,
            "max" => NDExpr.Maximum(a, b), "min" => NDExpr.Minimum(a, b), "less" => a < b, "ge" => a >= b,
            "and" => NDExpr.LogicalAnd(a, b), "or" => NDExpr.LogicalOr(a, b), "where" => NDExpr.Where(a, b, c),
            "neg" => -a, "abs" => NDExpr.Abs(a), "square" => NDExpr.Square(a), "not" => NDExpr.LogicalNot(a), "isnan" => NDExpr.IsNaN(a),
            "twice" => a * 2, "next" => a + 1, "half" => a * 0.5,
            _ => throw new ArgumentOutOfRangeException(nameof(op), op, null),
        };

        /// <summary>Strict comparisons of a shared mask and of two different masks, including a scalar tail.</summary>
        [TestMethod]
        public void StrictComparisonsOfSharedMasksFollowNumPy()
        {
            using var a = np.array(new double[] { 0, 1, 0, 1, 0, 0, 1, 1, 0 });
            using var b = np.array(new double[] { 0, 0, 1, 1, 0, 1, 0, 1, 1 });
            var x = NDExpr.LogicalNot(a);
            var y = NDExpr.LogicalNot(b);
            // NumPy 2.5.4: x = np.logical_not(a), y = np.logical_not(b).
            using var lessSelf = np.evaluate(NDExpr.Less(x, x));
            using var greaterSelf = np.evaluate(NDExpr.Greater(x, x));
            using var less = np.evaluate(x < y);
            using var greater = np.evaluate(x > y);
            CollectionAssert.AreEqual(new bool[9], lessSelf.ToArray<bool>());
            CollectionAssert.AreEqual(new bool[9], greaterSelf.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, true, false, false, false, false, true, false, false }, less.ToArray<bool>());
            CollectionAssert.AreEqual(new[] { false, false, true, false, false, true, false, false, true }, greater.ToArray<bool>());
        }

        /// <summary>
        ///     Random graphs whose nodes read each other again and again, over uniform and mixed dtypes and every layout: the
        ///     vector kernel, the scalar kernel and the same formula written out without sharing give the same bytes, and the
        ///     np.* statements the same values.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a graph that computes anything
        ///     else.</exception>
        /// <remarks>The graphs hold up to a dozen nodes, each reading among the few before it, so that most are read more than
        ///     once, inside the branches of a <c>where</c> and outside them.</remarks>
        [NDScoped]
        [TestMethod]
        public void RandomGraphs_GiveTheirStatementsValues()
        {
            var rng = new System.Random(20261222);
            var operands = new[]
            {
                new[] { NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Double }, new[] { NPTypeCode.Single, NPTypeCode.Single, NPTypeCode.Single },
                new[] { NPTypeCode.Int32, NPTypeCode.Int32, NPTypeCode.Int32 }, new[] { NPTypeCode.Int64, NPTypeCode.Double, NPTypeCode.Int64 },
                new[] { NPTypeCode.Byte, NPTypeCode.Byte, NPTypeCode.Int16 }, new[] { NPTypeCode.Boolean, NPTypeCode.Double, NPTypeCode.Boolean },
                new[] { NPTypeCode.Half, NPTypeCode.Half, NPTypeCode.Half }, new[] { NPTypeCode.Complex, NPTypeCode.Double, NPTypeCode.Complex },
                new[] { NPTypeCode.Int32, NPTypeCode.Double, NPTypeCode.Single }, new[] { NPTypeCode.UInt64, NPTypeCode.Int64, NPTypeCode.Single },
            };
            string[] ops = { "add", "sub", "mul", "div", "max", "min", "less", "ge", "and", "or", "where", "where", "neg", "abs", "square", "not", "isnan", "twice", "next", "half" };
            double[] special = { 0, -0.0, 1, -1, double.NaN, double.PositiveInfinity, double.NegativeInfinity, 3.5, -2.25, 100 };
            int shared = 0, graphs = 0;

            using (new AssertionScope())
                for (int round = 0; round < 12; round++)
                    foreach (var dtypes in operands)
                    {
                        var leaves = dtypes.Select((dtype, k) =>
                        {
                            bool real = dtype is NPTypeCode.Double or NPTypeCode.Single or NPTypeCode.Half or NPTypeCode.Complex;
                            var flat = np.array(Enumerable.Range(0, 78).Select(_ => dtype == NPTypeCode.Boolean ? rng.Next(2)
                                : real && rng.Next(4) == 0 ? special[rng.Next(special.Length)] : rng.Next(dtype is NPTypeCode.Byte or NPTypeCode.UInt64 ? 0 : -9, 10)).ToArray()).astype(dtype);
                            return (round % 4) switch
                            {
                                0 => flat,
                                1 => flat.reshape(6, 13).copy('F'),
                                2 => flat.reshape(6, 13)[":, ::2"],
                                _ => k == 1 ? flat[":13"] : flat.reshape(6, 13),   // a row beside two blocks
                            };
                        }).ToArray();

                        var steps = new List<Step>();
                        var values = new List<NDArray>(leaves);
                        while (steps.Count < 5 + round % 7)
                        {
                            // Among the newest values, so that a node is read more than once and the graph gets deep.
                            int Pick() => System.Math.Max(0, values.Count - 1 - rng.Next(4));
                            var step = new Step(ops[rng.Next(ops.Length)], Pick(), Pick(), Pick());
                            bool a = values[step.A].typecode == NPTypeCode.Boolean, b = values[step.B].typecode == NPTypeCode.Boolean;
                            if ((step.Op == "neg" && a) || (step.Op == "sub" && a && b))
                                continue;   // NumPy refuses both
                            values.Add(Statement(step.Op, values[step.A], values[step.B], values[step.C]));
                            steps.Add(step);
                        }

                        int[] Reads(Step s) => s.Op == "where" ? new[] { s.A, s.B, s.C }
                            : s.Op is "neg" or "abs" or "square" or "not" or "isnan" or "twice" or "next" or "half" ? new[] { s.A } : new[] { s.A, s.B };

                        // Written out: a node of its own for every place that reads it.
                        int written = 0;
                        NDExpr WrittenOut(int k)
                        {
                            if (k < leaves.Length || ++written > 600)
                                return NDExpr.Arr(leaves[System.Math.Min(k, leaves.Length - 1)]);
                            var s = steps[k - leaves.Length];
                            var r = Reads(s).Select(WrittenOut).ToArray();
                            return Node(s.Op, r[0], r.Length > 1 ? r[1] : null, r.Length > 2 ? r[2] : null);
                        }

                        var unshared = WrittenOut(values.Count - 1);
                        if (written > 600)
                            continue;

                        var nodes = new List<NDExpr>(leaves.Select(NDExpr.Arr));
                        foreach (var s in steps)
                            nodes.Add(Node(s.Op, nodes[s.A], nodes[s.B], nodes[s.C]));
                        var graph = nodes[^1];
                        graphs++;
                        NDExprSharedNodes.OperandsFirst(graph, out bool anyShared);
                        shared += anyShared ? 1 : 0;

                        string formula = $"{string.Join(",", dtypes)}, layout {round % 4}: {string.Join("; ", steps.Select((s, i) => $"{i + leaves.Length} = {s.Op}({string.Join(",", Reads(s))})"))}";
                        using var fused = np.evaluate(graph);
                        Text(fused).Should().Be(Text(np.evaluate(unshared)), "written out, {0}", formula);
                        Text(fused, anyNaN: true).Should().Be(Text(values[^1], anyNaN: true), "as statements, {0}", formula);
                        NDExpr.ForceScalar = true;
                        try { Text(np.evaluate(graph)).Should().Be(Text(fused), "the scalar kernel, {0}", formula); }
                        finally { NDExpr.ForceScalar = false; }
                    }

            graphs.Should().BeGreaterThan(100, "nearly every graph is small enough to write out");
            shared.Should().BeGreaterThan(graphs / 2, "most graphs read a node twice");
        }

        /// <summary>
        ///     A delegate's value read from every place of a scalar kernel: before a <c>Where</c>, in its condition, in one branch,
        ///     in both, after it, in nested ones, through another shared node, and from the statements that run beside the
        ///     kernel. Each reader sees the one value of its element, and the delegate is called once per element, whichever branch
        ///     the element takes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value computed twice, not at all, or
        ///     for another element.</exception>
        [NDScoped]
        [TestMethod]
        public void DelegateValue_IsOnePerElement_WhereverItIsRead()
        {
            static double W(bool c, double a, double b) => c ? a : b;
            var places = new (string Formula, Func<NDExpr, NDExpr, NDExpr, NDExpr, NDExpr> Tree, Func<double, double, bool, bool, double> Value)[]
            {
                ("v - v", (v, x, c, d) => v - v, (v, x, c, d) => 0),
                ("v * v + v", (v, x, c, d) => v * v + v, (v, x, c, d) => v * v + v),
                ("where(c, v, v + 1)", (v, x, c, d) => NDExpr.Where(c, v, v + 1), (v, x, c, d) => W(c, v, v + 1)),
                ("where(c, v, x) + v", (v, x, c, d) => NDExpr.Where(c, v, x) + v, (v, x, c, d) => W(c, v, x) + v),
                ("v + where(c, v, x)", (v, x, c, d) => v + NDExpr.Where(c, v, x), (v, x, c, d) => v + W(c, v, x)),
                ("where(c, v * v, x)", (v, x, c, d) => NDExpr.Where(c, v * v, x), (v, x, c, d) => W(c, v * v, x)),
                ("where(c, x, v - v * 2)", (v, x, c, d) => NDExpr.Where(c, x, v - v * 2), (v, x, c, d) => W(c, x, v - v * 2)),
                ("where(v > 9, v, -v)", (v, x, c, d) => NDExpr.Where(v > 9, v, -v), (v, x, c, d) => W(v > 9, v, -v)),
                ("where(c, where(d, v, v + 1), x)", (v, x, c, d) => NDExpr.Where(c, NDExpr.Where(d, v, v + 1), x), (v, x, c, d) => W(c, W(d, v, v + 1), x)),
                ("where(c, where(d, v, x), v)", (v, x, c, d) => NDExpr.Where(c, NDExpr.Where(d, v, x), v), (v, x, c, d) => W(c, W(d, v, x), v)),
                ("where(c, v, x) + where(d, v, x)", (v, x, c, d) => NDExpr.Where(c, v, x) + NDExpr.Where(d, v, x), (v, x, c, d) => W(c, v, x) + W(d, v, x)),
                ("s = where(c, v, x); s * s", (v, x, c, d) => { var s = NDExpr.Where(c, v, x); return s * s; }, (v, x, c, d) => W(c, v, x) * W(c, v, x)),
                ("s = where(c, v, x); s * s + v", (v, x, c, d) => { var s = NDExpr.Where(c, v, x); return s * s + v; }, (v, x, c, d) => W(c, v, x) * W(c, v, x) + v),
                ("s = v + 1; where(c, s, x) * where(d, s, v)", (v, x, c, d) => { var s = v + 1; return NDExpr.Where(c, s, x) * NDExpr.Where(d, s, v); }, (v, x, c, d) => W(c, v + 1, x) * W(d, v + 1, v)),
                ("s = v * v; t = s + v; where(c, t * t, s)", (v, x, c, d) => { var s = v * v; var t = s + v; return NDExpr.Where(c, t * t, s); }, (v, x, c, d) => W(c, (v * v + v) * (v * v + v), v * v)),
                ("where(where(c, v, 0) > 9, x, v)", (v, x, c, d) => NDExpr.Where(NDExpr.Where(c, v, 0) > 9, x, v), (v, x, c, d) => W(W(c, v, 0) > 9, x, v)),
                ("select([c, d], [v, v * 2], x)", (v, x, c, d) => NDExpr.Select(new[] { c, d }, new[] { v, v * 2 }, x), (v, x, c, d) => c ? v : d ? v * 2 : x),
                // Statements beside the kernel: every one of them reads the same array.
                ("fmax(v, x) - fmin(v, x)", (v, x, c, d) => NDExpr.FMax(v, x) - NDExpr.FMin(v, x), (v, x, c, d) => System.Math.Max(v, x) - System.Math.Min(v, x)),
                ("fmax(v, v * 2)", (v, x, c, d) => NDExpr.FMax(v, v * 2), (v, x, c, d) => v * 2),
                ("fmax(v, x) + where(c, v, 0)", (v, x, c, d) => NDExpr.FMax(v, x) + NDExpr.Where(c, v, 0), (v, x, c, d) => System.Math.Max(v, x) + W(c, v, 0)),
                ("m = fmax(v, x); m * m + v", (v, x, c, d) => { var m = NDExpr.FMax(v, x); return m * m + v; }, (v, x, c, d) => System.Math.Max(v, x) * System.Math.Max(v, x) + v),
                ("s = v + 1; fmax(s, x) + s", (v, x, c, d) => { var s = v + 1; return NDExpr.FMax(s, x) + s; }, (v, x, c, d) => System.Math.Max(v + 1, x) + v + 1),
                ("cast(v, float32) + v", (v, x, c, d) => NDExpr.Cast(v, np.float32) + v, (v, x, c, d) => (float)v + v),
            };

            var rng = new System.Random(3);
            var flat = np.array(Enumerable.Range(0, 48).Select(i => i * 0.5 - 7).OrderBy(_ => rng.Next()).ToArray());
            var first = np.array(Enumerable.Range(0, 48).Select(_ => rng.Next(2) == 0).ToArray());
            var second = np.array(Enumerable.Range(0, 48).Select(_ => rng.Next(3) == 0).ToArray());
            var layouts = new (string Name, Func<NDArray, NDArray> Of)[]
            {
                ("a run", a => a), ("C", a => a.reshape(6, 8)), ("F", a => a.reshape(6, 8).copy('F')), ("every other column", a => a.reshape(6, 8)[":, ::2"]),
            };

            using (new AssertionScope())
                foreach (var (layout, of) in layouts)
                {
                    NDArray x = of(flat), c = of(first), d = of(second);
                    double[] xs = x.ToArray<double>();
                    bool[] cs = c.ToArray<bool>(), ds = d.ToArray<bool>();
                    foreach (var (formula, tree, value) in places)
                    {
                        var f = new Once();
                        var built = tree(NDExpr.Call<double, double>(f.Of, NDExpr.Arr(x)), x, c, d);
                        // Twice: the tree is kept, and its second evaluation asks for new values.
                        for (int evaluation = 1; evaluation <= 2; evaluation++)
                        {
                            var got = np.evaluate(built).ToArray<double>();
                            f.Calls.Should().Be(evaluation * xs.Length, "{0} over {1}, evaluation {2}", formula, layout, evaluation);
                            got.Should().Equal(xs.Select((e, i) => value(f[e], e, cs[i], ds[i])).ToArray(),
                                "{0} over {1}, evaluation {2}", formula, layout, evaluation);
                        }

                        // The handle runs the same program.
                        int before = f.Calls;
                        built.Compile().Evaluate();
                        (f.Calls - before).Should().Be(xs.Length, "{0} over {1}, compiled", formula, layout);
                    }
                }
        }

        // ---------------------------------------------------------------------
        // Several statements
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A reduction reads its operand, its mask, its start value, its mean and its weights as statements of their own; a
        ///     delegate's value that two of them read is one array: called once per element, and the reduction is its np.*
        ///     function's over what the delegate answered.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a delegate called again for another
        ///     argument.</exception>
        [NDScoped]
        [TestMethod]
        public void ReductionsArguments_ReadOneValue()
        {
            var x = np.array(Enumerable.Range(0, 24).Select(i => i * 0.5 - 3).ToArray()).reshape(4, 6);
            var row = np.array(new[] { 1.0, 2.0, 4.0, 0.5, 3.0, 1.5 });
            var reductions = new (string Formula, Func<NDExpr, NDExpr> Tree, Func<NDArray, NDArray> Function)[]
            {
                ("sum(v, where=v > 5)", v => NDExpr.Sum(v, where: v > 5), v => np.sum(v, where: v > 5)),
                ("sum(v * v, 0, where=v > 5)", v => NDExpr.Sum(v * v, 0, where: v > 5), v => np.sum(v * v, 0, where: v > 5)),
                ("sum(v, 1, initial=2, where=fmax(v, x) > 5)", v => NDExpr.Sum(v, 1, initial: 2, where: NDExpr.FMax(v, x) > 5), v => np.sum(v, 1, initial: 2, where: np.fmax(v, x) > 5)),
                ("mean(v, (0, 1), where=v > 5)", v => NDExpr.Mean(v, (0, 1), where: v > 5), v => np.mean(v, (0, 1), where: v > 5)),
                ("var(v, 1, mean=mean(v, 1))", v => NDExpr.Var(v, 1, mean: NDExpr.Mean(v, 1, keepdims: true)), v => np.var(v, 1, mean: np.mean(v, 1, keepdims: true))),
                ("std(v)", v => NDExpr.Std(v), v => np.std(v)),
                ("average(v, weights=v)", v => NDExpr.Average(v, weights: v), v => np.average(v, weights: v)),
                ("average(x, 0, weights=v + 1)", v => NDExpr.Average(x, 0, v + 1), v => np.average(x, 0, v + 1)),
                ("average(v * x, 1, weights=v)", v => NDExpr.Average(v * x, 1, v), v => np.average(v * x, 1, v)),
                ("average(v, 1, weights=row)", v => NDExpr.Average(v, 1, row), v => np.average(v, 1, row)),
                ("max(v, initial=3, where=v < 9)", v => NDExpr.Max(v, initial: 3, where: v < 9), v => np.max(v, initial: 3, where: v < 9)),
                ("nansum(v)", v => NDExpr.NanSum(v), v => np.nansum(v)),
                ("nanprod(v, 1)", v => NDExpr.NanProd(v, 1), v => np.nanprod(v, 1)),
                ("nanmean(v - v * 0.5)", v => NDExpr.NanMean(v - v * 0.5), v => np.nanmean(v - v * 0.5)),
                ("ptp(v, 0)", v => NDExpr.Ptp(v, 0), v => np.ptp(v, 0)),
                ("count_nonzero(v > 5)", v => NDExpr.CountNonzero(v > 5), v => np.count_nonzero(v > 5, (NDAxis?)null)),
                ("any(v < 2, 1)", v => NDExpr.Any(v < 2, 1), v => np.any(v < 2, 1)),
                ("argmax(where(v > 5, -v, v))", v => NDExpr.ArgMax(NDExpr.Where(v > 5, -v, v)), v => np.argmax(np.where(v > 5, -v, v), (NDAxis?)null)),
            };

            using (new AssertionScope())
                foreach (var (layout, a) in new[] { ("C", x), ("F", x.copy('F')), ("reversed", x["::-1"]) })
                    foreach (var (formula, tree, function) in reductions)
                    {
                        var f = new Once();
                        var got = np.evaluate(tree(NDExpr.Call<double, double>(f.Of, NDExpr.Arr(a))));
                        f.Calls.Should().Be(24, "{0} over {1}", formula, layout);
                        // x is one array on both sides only over the C layout; the others hold its elements elsewhere.
                        if (layout == "C")
                            Text(got).Should().Be(Text(function(f.Over(a))), formula);
                    }
        }

        /// <summary>
        ///     Beside text: the nodes that compute on strings run as statements before the kernel, and a delegate's value or a
        ///     comparison that several of them read is computed once.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value or a stage computed
        ///     twice.</exception>
        [NDScoped]
        [TestMethod]
        public void TextStatements_ReadOneValue()
        {
            var x = np.array(new[] { 0.5, 1.5, 2.5, 3.5 });
            var names = np.array(new[] { "paris", "rome", "oslo", "paris" });
            var trees = new (string Formula, Func<NDExpr, NDExpr> Tree, Func<NDArray, NDArray> Statements)[]
            {
                ("where(names == 'paris', v, -v)", v => NDExpr.Where(NDExpr.Equal(names, "paris"), v, -v), v => np.where(names == "paris", v, -v)),
                ("str_len(v.astype(U8)) + v", v => NDExpr.StrLen(NDExpr.Cast(v, "U8")) + v, v => np.strings.str_len(v.astype("U8")) + v),
                ("(v.astype(U8) == names) | (v > 2)", v => NDExpr.LogicalOr(NDExpr.Equal(NDExpr.Cast(v, "U8"), names), v > 2), v => np.logical_or(v.astype("U8") == names, v > 2)),
                ("sum(v, where=names != 'rome') ", v => NDExpr.Sum(v * v, where: NDExpr.NotEqual(names, "rome")), v => np.sum(v * v, where: names != "rome")),
            };
            using (new AssertionScope())
            {
                foreach (var (formula, tree, statements) in trees)
                {
                    var f = new Once();
                    var got = np.evaluate(tree(NDExpr.Call<double, double>(f.Of, NDExpr.Arr(x))));
                    f.Calls.Should().Be(4, formula);
                    Text(got).Should().Be(Text(statements(f.Over(x))), formula);
                }

                // A length read by three nodes, one of them inside a reduction's NaN replacement, is one stage.
                var length = NDExpr.StrLen(names);
                var plan = NDExpr.NanSum(NDExpr.Where(length > 4, length * 0.5, length)).GetProgram(null).TextPlan;
                plan.Stages.Length.Should().Be(1);
                np.evaluate(NDExpr.NanSum(NDExpr.Where(length > 4, length * 0.5, length))).ToArray<double>().Should().Equal(2.5 + 4 + 4 + 2.5);
            }
        }

        // ---------------------------------------------------------------------
        // The library's factories
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Every factory that takes an expression, called with a delegate's value for each of its arguments: none reads an
        ///     argument in a way that computes it twice, though many are formulas that name it several times (<c>Gelu</c> five
        ///     times, <c>IsClose</c> four). The result is the factory's over the values the delegates gave.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception naming the factory and the calls.</exception>
        /// <remarks>By reflection, so that a new factory is held to it; of one that gives a pair, each part. The dtype each needs is
        ///     found by trying float64, int64 and bool; a function of text refuses all three and is not counted.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryFactory_ReadsEachArgumentOnce()
        {
            const int n = 12;
            var calls = new int[8];
            var seen = new double[8, n];
            // Argument k at element i: one of a few values that every function has a loop for, another at every call.
            double Real(int k, double i)
            {
                double v = ((calls[k]++ + k * 5 + (int)i) % 9) * 0.25 + 0.25;
                return seen[k, (int)i] = v;
            }

            var positions = np.arange((double)n);
            NDExpr Argument(int k, NPTypeCode dtype) => dtype switch
            {
                NPTypeCode.Double => NDExpr.Call<double, double>(i => Real(k, i), positions),
                NPTypeCode.Int64 => NDExpr.Call<double, long>(i => { long v = (long)(Real(k, i) * 4) % 5 + 1; seen[k, (int)i] = v; return v; }, positions),
                _ => NDExpr.Call<double, bool>(i => { bool v = Real(k, i) > 1; seen[k, (int)i] = v ? 1 : 0; return v; }, positions),
            };
            NDExpr Seen(int k, NPTypeCode dtype) => NDExpr.Arr(np.array(Enumerable.Range(0, n).Select(i => seen[k, i]).ToArray()).astype(dtype));

            // The arguments of one call: expressions from `make`, everything else the simplest legal value.
            object[] Arguments(MethodInfo factory, Func<int, NDExpr> make, out int count)
            {
                int k = 0;
                var arguments = factory.GetParameters().Select(p =>
                {
                    var type = p.ParameterType;
                    // An omitted argument, except the ones that decide what is computed. Weights go with one method.
                    if (p.HasDefaultValue && p.Name is not ("weights" or "prepend" or "append"))
                        return p.Name == "method" ? "inverted_cdf" : p.DefaultValue;
                    if (type == typeof(NDExpr))
                        return p.Name switch
                        {
                            "a" when factory.Name == nameof(NDExpr.MatMul) => NDExpr.Reshape(make(k++), 3, 4),
                            "b" when factory.Name == nameof(NDExpr.MatMul) => NDExpr.Reshape(make(k++), 4, 3),
                            "at" when factory.Name == nameof(NDExpr.Pick) => NDExpr.Cast(make(k++), NPTypeCode.Int64),
                            "q" => make(k++) / 4,   // a fraction is 1 at most
                            // The body of a scan reads the element before, and all of its elements are one row.
                            "body" => NDExpr.Prev + make(k++),
                            "init" => NDExpr.Max(make(k++)),
                            _ => make(k++),
                        };
                    if (type == typeof(NDExpr[]))
                        return new[] { make(k++), make(k++) };
                    if (type == typeof((NDExpr, Func<NDExpr, NDExpr, NDExpr>)[]))
                        return Array.Empty<(NDExpr, Func<NDExpr, NDExpr, NDExpr>)>();
                    if (type == typeof(long[]))
                        return new long[] { n };
                    if (type == typeof(long) && factory.Name == nameof(NDExpr.Slice))
                        return p.Name == "stop" ? (long)n : 0L;
                    if (type == typeof((NDExpr, NDExpr)[]))
                        return new[] { (make(k++), make(k++)), (make(k++), make(k++)) };
                    return type == typeof(int) ? p.Name == "decimals" ? 1 : 0 : type == typeof(int?) ? 0
                        : type == typeof(int[]) ? new[] { 0 } : type == typeof(DType) ? np.float32 : (object)null;
                }).ToArray();
                count = k;
                return arguments;
            }

            // What a call of the factory gives, or that part of the pair.
            NDExpr Made(MethodInfo factory, int part, Func<int, NDExpr> make, out int count)
            {
                object made = factory.Invoke(null, Arguments(factory, make, out count));
                return made is ITuple pair ? (NDExpr)pair[part] : (NDExpr)made;
            }

            int factories = 0, several = 0, pairs = 0;
            using (new AssertionScope())
                foreach (var (factory, part) in typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static)
                             .Where(m => (m.ReturnType == typeof(NDExpr) || m.ReturnType == typeof((NDExpr, NDExpr))) && !m.IsSpecialName && m.Name != "Call"
                                         && m.GetParameters().Any(p => p.ParameterType == typeof(NDExpr) || p.ParameterType == typeof(NDExpr[])))
                             .SelectMany(m => Enumerable.Range(0, m.ReturnType == typeof(NDExpr) ? 1 : 2).Select(i => (m, i))))
                    foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Int64, NPTypeCode.Boolean })
                    {
                        string name = $"{factory.Name}({string.Join(", ", factory.GetParameters().Select(p => p.ParameterType.Name + " " + p.Name))}) of {dtype}{(part > 0 ? ", the second" : "")}";
                        Array.Clear(calls);
                        Array.Clear(seen);
                        string got;
                        int count;
                        try
                        {
                            var tree = Made(factory, part, k => Argument(k, dtype), out count);
                            got = Text(np.evaluate(tree));
                        }
                        catch (Exception e) when ((e is TargetInvocationException ? e.InnerException : e) is TypeError or NotSupportedException)
                        {
                            continue;   // no loop for the dtype: another one has it, or the function is text's
                        }

                        // The imaginary part of a real value is 0 whatever the value is, so nothing reads it, nor what is asked of that
                        // part. Every other argument is computed, those of a choice too.
                        bool isRead = factory.Name is not (nameof(NDExpr.Imag) or nameof(NDExpr.IsReal) or nameof(NDExpr.IsComplex));
                        for (int k = 0; k < count; k++)
                            calls[k].Should().BeInRange(isRead ? n : 0, n, "{0} reads argument {1} once an element", name, k);
                        var again = Made(factory, part, k => Seen(k, dtype), out _);
                        got.Should().Be(Text(np.evaluate(again)), "{0} over the values the delegates gave", name);
                        factories++;
                        several += count > 1 ? 1 : 0;
                        pairs += factory.ReturnType == typeof(NDExpr) ? 0 : 1;
                        break;
                    }

            factories.Should().BeGreaterThan(195, "the factories of numbers");
            pairs.Should().Be(6, "both parts of divmod, modf and frexp");
            several.Should().BeGreaterThan(40, "those with several arguments");
        }

        // ---------------------------------------------------------------------
        // Identity
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Which nodes are read twice is part of what a tree is: trees that differ only in that have two programs, trees that
        ///     agree have one however they were built (at once, over a part kept from an earlier call, over a part another
        ///     thread built).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a program served to another tree, or
        ///     compiled again for the same.</exception>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize] // reads the process-wide NDExpr program cache, which another test may clear when it fills
        public void Programs_TellSharedNodesApart()
        {
            var x = np.array(new[] { 1.0, 2.0, 3.0 });
            var y = np.array(new[] { 4.0, 5.0, 6.0 });
            NDExpr Product() => (NDExpr)x * y;
            NDExpr Twice(NDExpr t) => t * t + t;
            NDExprProgram Of(NDExpr tree) => tree.GetProgram(null);

            var fresh = Of(Twice(Product()));
            var kept = Product();
            var unrelated = Enumerable.Range(0, 200).Select(i => (NDExpr)x + i).ToArray();   // far from the root in building order
            var elsewhere = Task.Run(Product).Result;
            using (new AssertionScope())
            {
                Of(Twice(Product())).Should().BeSameAs(fresh, "the same tree again");
                Of(Twice(kept)).Should().BeSameAs(fresh, "over a product built 200 nodes earlier ({0})", unrelated.Length);
                Of(Twice(elsewhere)).Should().BeSameAs(fresh, "over a product another thread built");
                Of(Product() * Product() + Product()).Should().NotBeSameAs(fresh, "three products");
                Of(kept * kept + Product()).Should().NotBeSameAs(fresh, "two products");
                Of(kept * kept + Product()).Should().NotBeSameAs(Of(kept * Product() + kept), "the same count read from other places");
                Of(kept * Product() + kept).Should().NotBeSameAs(Of(Product() * kept + kept));
                foreach (var tree in new[] { Twice(kept), Product() * Product() + Product(), kept * kept + Product(), kept * Product() + kept })
                    np.evaluate(tree).ToArray<double>().Should().Equal(20, 110, 342);
                // The kernel's own key keeps them apart as well: it is what a program is compiled under.
                static string Key(NDExpr tree) { var sb = new System.Text.StringBuilder(); tree.AppendSignature(sb); return sb.ToString(); }
                new[] { Twice(kept), Product() * Product() + Product(), kept * kept + Product(), kept * Product() + kept, Product() * kept + kept }
                    .Select(Key).Should().OnlyHaveUniqueItems();
                Key(Twice(kept)).Should().Be(Key(Twice(Product())));

                // For a delegate the difference is one of values, in either order of first use.
                for (int order = 0; order < 2; order++)
                {
                    var f = new Once();
                    NDExpr Call() => NDExpr.Call<double, double>(f.Of, NDExpr.Arr(x));
                    var v = Call();
                    var trees = new[] { (Tree: v - v, Calls: 3, Value: 0.0), (Tree: Call() - Call(), Calls: 6, Value: -0.75) };
                    foreach (var (tree, count, value) in order == 0 ? trees : Enumerable.Reverse(trees))
                    {
                        int before = f.Calls;
                        np.evaluate(tree).ToArray<double>().Should().Equal(new[] { value, value, value }, "order {0}", order);
                        (f.Calls - before).Should().Be(count, "order {0}", order);
                    }
                }
            }
        }

        /// <summary>
        ///     A literal is a Python scalar at every place it is written, one node in the hands of several readers included:
        ///     each reader's array gives it its dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a literal typed by another
        ///     reader.</exception>
        /// <remarks>Values printed by NumPy 2.5.4: float64 0.7 is not float32 0.7, and 300 fits int16 but not int8.</remarks>
        [NDScoped]
        [TestMethod]
        public void SharedLiteral_IsTypedByEachReader()
        {
            var d = np.array(new[] { 1.0, 2.0 });
            var f = np.array(new[] { 0.5f, 0.5f });
            var i1 = np.array(new sbyte[] { 1, 2 });
            var i2 = np.array(new short[] { 1, 2 });
            var k = NDExpr.Const(0.7);
            using (new AssertionScope())
            {
                foreach (var (name, tree, statements) in new (string, NDExpr, NDArray)[]
                         {
                             ("d * k + f * k", NDExpr.Arr(d) * k + NDExpr.Arr(f) * k, d * 0.7 + f * 0.7),
                             ("f * k + d * k", NDExpr.Arr(f) * k + NDExpr.Arr(d) * k, f * 0.7 + d * 0.7),
                             ("where(f < k, f * k, d)", NDExpr.Where(NDExpr.Arr(f) < k, NDExpr.Arr(f) * k, d), np.where(f < 0.7, f * 0.7, d)),
                             ("clamp(d, k, 1) * clamp(f, k, 1)", NDExpr.Clamp(d, k, 1) * NDExpr.Clamp(f, k, 1), np.clip(d, 0.7, 1) * np.clip(f, 0.7, 1)),
                         })
                {
                    Text(np.evaluate(tree)).Should().Be(Text(statements), name);
                    np.evaluate(tree).ToArray<double>().Should().Equal(statements.ToArray<double>(), name);
                }

                // An operand list, and the same tree compiled for the iterator: the literal has two readers there too.
                var positional = NDExpr.Input(0) * k + NDExpr.Input(1) * k;
                np.evaluate(positional, new[] { d, f }).ToArray<double>().Should().Equal((d * 0.7 + f * 0.7).ToArray<double>());
                positional.CompileNumPy(new[] { NPTypeCode.Double, NPTypeCode.Single }, out var resolved).Should().NotBeNull();
                resolved.Should().Be(NPTypeCode.Double);

                // Out of int8's range, inside int16's: the reader that cannot hold it refuses, whichever comes first.
                var big = NDExpr.Const(300);
                np.evaluate(NDExpr.Arr(i2) + big).ToArray<short>().Should().Equal(301, 302);
                foreach (var tree in new[] { (NDExpr.Arr(i2) + big) * (NDExpr.Arr(i1) + big), (NDExpr.Arr(i1) + big) * (NDExpr.Arr(i2) + big) })
                {
                    Action evaluate = () => np.evaluate(tree);
                    evaluate.Should().Throw<OverflowError>().WithMessage("Python integer 300 out of bounds for int8");
                }
            }
        }

        /// <summary>
        ///     One sub-expression kept in a field and combined by many threads at once: every thread's tree is its own, reads the
        ///     kept node as often as it was written to, and gives the values one thread gets.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a tree disturbed by another
        ///     thread's.</exception>
        [TestMethod]
        public void KeptNode_IsReadByManyThreads()
        {
            using var x = np.arange(64.0);
            var kept = NDExpr.Arr(x) * 0.5 + 1;
            double[] once = x.ToArray<double>().Select(e => e * 0.5 + 1).ToArray();
            Parallel.For(0, 64, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i =>
            {
                var tree = (i % 3) switch { 0 => kept * kept, 1 => kept - kept * i, _ => NDExpr.Where(kept > 9, kept, -kept) };
                using var r = np.evaluate(tree);
                r.ToArray<double>().Should().Equal(once.Select(t => (i % 3) switch { 0 => t * t, 1 => t - t * i, _ => t > 9 ? t : -t }).ToArray(), "thread item {0}", i);
            });
        }

        /// <summary>A delegate node reads its arguments when it is built: changing the array they were passed in changes
        ///     nothing afterwards.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the node still reads the caller's
        ///     array.</exception>
        [NDScoped]
        [TestMethod]
        public void DelegateNode_KeepsItsOwnArguments()
        {
            var x = np.array(new[] { 1.0, 2.0 });
            var arguments = new NDExpr[] { x, 10.0 };
            var sum = NDExpr.Call((Delegate)(Func<double, double, double>)((a, b) => a + b), arguments);
            arguments[0] = NDExpr.Const(-1.0);
            arguments[1] = null;
            np.evaluate(sum).ToArray<double>().Should().Equal(11, 12);
        }
    }
}
