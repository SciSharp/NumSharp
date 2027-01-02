using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Generic;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     np.* over an expression (np.expressions.cs): every function that has a node takes one under its own name and signature, and the
    ///     formula computes what the functions compute over arrays.
    /// </summary>
    /// <remarks>The overloads are written by <c>tools/gen_np_expressions.py</c>. Everything here asks the assembly, so a function that gets a
    ///     node later is asked for its overload.</remarks>
    [TestClass]
    public class NDExprNpFunctionTests
    {
        /// <summary>What a function over arrays has besides: where the result goes, and how one call computes it.</summary>
        private static readonly HashSet<string> OfTheCall = new() { "out", "overwrite_input", "returned", "copy", "device" };

        /// <summary>The classes with functions of NumPy.</summary>
        private static readonly Type[] Modules = { typeof(np), typeof(np.strings) };

        /// <summary>A name without underscores and capitals, as two spellings of one function are compared.</summary>
        /// <param name="name">The name.</param>
        /// <returns>The letters and digits.</returns>
        private static string Plain(string name) => name.Replace("_", "").ToLowerInvariant();

        /// <summary>Whether a type is an expression, or some of them.</summary>
        /// <param name="type">The type.</param>
        /// <returns>True for <see cref="NDExpr"/>, a type parameter that has to be one, and an array of expressions.</returns>
        private static bool IsExpression(Type type) => type == typeof(NDExpr) || type == typeof(NDExpr[]) || type.IsGenericParameter && type.GetGenericParameterConstraints().Contains(typeof(NDExpr));

        /// <summary>The overloads that build a node, those with a type parameter as they are for <see cref="NDExpr"/>.</summary>
        private static IEnumerable<MethodInfo> OverExpressions
            => Modules.SelectMany(m => m.GetMethods(BindingFlags.Public | BindingFlags.Static)).Where(m => m.Name != "evaluate" && !m.IsSpecialName && m.GetParameters().Any(p => IsExpression(p.ParameterType)))
                .Select(m => m.IsGenericMethodDefinition ? m.MakeGenericMethod(typeof(NDExpr)) : m);

        /// <summary>The function over arrays that an overload stands for.</summary>
        /// <param name="overload">The overload.</param>
        /// <returns>The method whose axis, when there is one, is of the same type; of several the one with the most parameters.</returns>
        private static MethodInfo FunctionOf(MethodInfo overload)
        {
            var axis = overload.GetParameters().FirstOrDefault(p => p.Name == "axis")?.ParameterType;
            return overload.DeclaringType!.GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == overload.Name && !m.GetParameters().Any(p => IsExpression(p.ParameterType)) && (axis is null || m.GetParameters().Any(p => p.Name == "axis" && p.ParameterType == axis)))
                .OrderByDescending(m => m.GetParameters().Length).FirstOrDefault();
        }

        /// <summary>
        ///     Track the exact set of graph-only factories. These include combinators and the narrower
        ///     array operations for differentiation, which have different contracts from the np.* APIs.
        /// </summary>
        [TestMethod]
        public void EveryFunctionWithANode_TakesAnExpression()
        {
            var overloads = OverExpressions.Select(m => Plain(m.Name)).ToHashSet();
            // Factories whose name is not their function's.
            var by = new Dictionary<string, string>
            {
                ["abs"] = "absolute", ["negate"] = "negative", ["mod"] = "remainder", ["bitwisenot"] = "invert", ["truncate"] = "trunc", ["cast"] = "astype",
            };
            var without = typeof(NDExpr).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => !m.IsSpecialName && (m.ReturnType == typeof(NDExpr) || typeof(ITuple).IsAssignableFrom(m.ReturnType)))
                .Select(m => m.Name).Distinct().Where(name => !overloads.Contains(by.GetValueOrDefault(Plain(name), Plain(name)))).OrderBy(n => n, StringComparer.Ordinal);
            without.Should().Equal("Arr", "Between", "BroadcastTo", "Bucketize", "Call", "Clamp", "ClampMax", "ClampMin", "Cmp", "Coalesce", "Complex", "Concatenate",
                "Const", "CustomGradient", "Elu", "Flip", "Gelu", "HardSigmoid", "If", "IfNot", "Implies", "Input", "IsInteger", "IsNegative",
                "IsPositive", "LeakyRelu", "Lerp", "Majority3", "MatMul", "MaxMagnitude", "Median3", "Mux", "NanTo", "Nand", "Nor", "Pick",
                "Relu", "Reshape", "SameSign", "Saturate", "Scan", "Shift", "Sigmoid", "Slice", "Softplus", "Step", "StepToward", "StopGradient",
                "Swish", "Switch", "Threshold", "Transpose", "Unless", "When", "Xnor");

            // And under every name that the function has over arrays: np.absolute is np.abs.
            foreach (var (one, other) in new[]
                     {
                         ("absolute", "abs"), ("arcsin", "asin"), ("arccos", "acos"), ("arctan", "atan"), ("arctan2", "atan2"), ("arcsinh", "asinh"), ("arccosh", "acosh"), ("arctanh", "atanh"), ("divide", "true_divide"), ("remainder", "mod"), ("power", "pow"),
                         ("invert", "bitwise_not"), ("invert", "bitwise_invert"), ("left_shift", "bitwise_left_shift"), ("right_shift", "bitwise_right_shift"), ("deg2rad", "radians"), ("rad2deg", "degrees"), ("round", "around"), ("max", "amax"), ("min", "amin"),
                         ("conjugate", "conj"),
                     })
                (overloads.Contains(Plain(one)) && overloads.Contains(Plain(other))).Should().BeTrue("{0} and {1}", one, other);
        }

        /// <summary>
        ///     An overload has the parameters of its function: the names, the order, the defaults, with expressions in the places of arrays.
        ///     Left out are the ones that belong to a call: <c>out</c>, a ufunc's <c>where</c> and <c>dtype</c>, <c>overwrite_input</c>.
        /// </summary>
        [TestMethod]
        public void EveryOverload_HasTheParametersOfItsFunction()
        {
            using var scope = new AssertionScope();
            int compared = 0;
            foreach (var overload in OverExpressions)
            {
                var function = FunctionOf(overload);
                string what = $"{overload.DeclaringType!.Name}.{overload}";
                function.Should().NotBeNull("{0}", what);
                if (function is null)
                    continue;
                // (np.clip hands its keywords on to a ufunc)
                bool isUfunc = function.GetParameters().Any(p => p.Name == "out") && function.GetParameters() is [.., { Name: "dtype" }] || function.Name == "clip";
                var names = function.GetParameters().Where(p => !OfTheCall.Contains(p.Name!) && !(isUfunc && p.Name is "where" or "dtype")).ToArray();
                var own = overload.GetParameters();
                // The operands of a ufunc have no names in NumPy: they are positional only.
                int operands = isUfunc && function.Name != "clip" ? function.GetParameters().TakeWhile(p => p.Name != "out").Count() : 0;
                own.Skip(operands).Select(p => p.Name).Should().Equal(names.Skip(operands).Select(p => p.Name), "{0}", what);
                own.Length.Should().Be(names.Length, "{0}", what);
                foreach (var (mine, its) in own.Zip(names))
                {
                    bool isOperand = IsExpression(mine.ParameterType);
                    // (np.where's and np.select's own parameters without a default stand first)
                    mine.HasDefaultValue.Should().Be(its.HasDefaultValue, "{0} of {1}", mine.Name, what);
                    if (isOperand || mine.ParameterType == typeof(NDArray) || mine.ParameterType == typeof(NDArray[]))
                        continue;
                    mine.ParameterType.Should().Be(its.ParameterType, "{0} of {1}", mine.Name, what);
                    if (mine.HasDefaultValue)
                        mine.DefaultValue.Should().Be(its.DefaultValue, "{0} of {1}", mine.Name, what);
                }

                compared++;
            }

            compared.Should().BeGreaterThan(200);
        }

        /// <summary>What an argument of a name is, when a function does not work without it.</summary>
        /// <param name="p">The parameter.</param>
        /// <param name="function">The function, whose name decides where one name means several things.</param>
        /// <param name="first">The array that comes first.</param>
        /// <param name="second">The other one.</param>
        /// <returns>An array, a list of them, or a plain value; null when the parameter keeps its default.</returns>
        private static object Give(ParameterInfo p, string function, NDArray first, NDArray second) => p.Name switch
        {
            "axis" => p.ParameterType == typeof(int[]) ? new[] { 0 } : p.ParameterType == typeof(int) || p.ParameterType == typeof(int?) ? 1 : new NDAxis(0),
            "q" => np.array(new[] { 0.25, 0.5 }) * (function.Contains("percentile") ? 100 : 1),
            "indices" => np.array(new[] { 1, 0, 1 }),
            "dtype" when function == "astype" => (DType)np.float32,
            "decimals" => 1,
            "condlist" => new[] { np.greater(first, 1), np.greater(second, 1) },
            "choicelist" => new[] { first, second },
            "condition" => np.greater(first, 1),
            "a_min" or "x" when function is "clip" or "where" => second,
            "test_elements" or "x2" or "b" or "y" or "i" => second,
            "sub" or "prefix" or "suffix" => second,
            _ when p.HasDefaultValue => null,
            _ => first,
        };

        /// <summary>Runs something and says what came of it.</summary>
        /// <param name="run">What gives an array, a pair of them or a number.</param>
        /// <returns>The dtype, the shape and the bytes of each result, or the refusal.</returns>
        private static string Outcome(Func<object> run)
        {
            try
            {
                return run() switch
                {
                    ITuple pair => string.Join(" and ", Enumerable.Range(0, pair.Length).Select(i => Text((NDArray)pair[i]))),
                    np.AverageResult mean => Text(mean),
                    var one => Text((NDArray)one),
                };
            }
            catch (Exception e)
            {
                while (e is TargetInvocationException { InnerException: { } inner })
                    e = inner;
                // (IncorrectTypeException is a TypeError with NumPy's text; and the two parts of np.divmod are two ufuncs of an expression)
                return $"{(e is TypeError ? nameof(TypeError) : e.GetType().Name)}: {e.Message.Replace("'floor_divide'", "'divmod'")}";
            }

            static string Text(NDArray r) => r.typecode == NPTypeCode.String ? r.ToString(false) : NDEvaluateSharedNodeTests.Text(r, anyNaN: true);
        }

        /// <summary>
        ///     Every overload over every dtype: np.evaluate of the node it builds is the function over the arrays, in value, dtype and shape,
        ///     and refuses what the function refuses.
        /// </summary>
        /// <param name="dtype">The dtype of the operands.</param>
        /// <exception cref="InvalidOperationException">An overload gives something that is neither a node nor a pair of them.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Double), DataRow(NPTypeCode.Single), DataRow(NPTypeCode.Half), DataRow(NPTypeCode.Int32), DataRow(NPTypeCode.Byte), DataRow(NPTypeCode.Boolean), DataRow(NPTypeCode.Complex)]
        public void EveryOverload_ComputesItsFunction(NPTypeCode dtype)
        {
            // Without ties, NaNs or infinities, in which one-element-at-a-time loops of the C library have a choice.
            NDArray first = (np.arange(12.0).reshape(3, 4) * 7 % 5 / 2 + 0.25).astype(dtype), second = (np.arange(12.0).reshape(3, 4) * 5 % 7 / 4 + 0.5).astype(dtype);
            NDArray words = np.array(new[] { "ab", "c1", "", "Abc", "12", " " }), parts = np.array(new[] { "b", "1", "x", "bc", "1", " " });
            int answers = 0, refusals = 0;
            using var scope = new AssertionScope();
            foreach (var overload in OverExpressions)
            {
                bool isText = overload.DeclaringType == typeof(np.strings);
                if (isText && (dtype != NPTypeCode.Double || overload.Name == "multiply"))
                    continue;   // np.strings.multiply repeats by integers: Strings_ComputeTheirFunctions
                var function = FunctionOf(overload);
                var (a, b) = isText ? (words, parts) : (first, second);
                object[] ofFunction = new object[function.GetParameters().Length], ofOverload = new object[overload.GetParameters().Length];
                for (int i = 0; i < ofFunction.Length; i++)
                    ofFunction[i] = function.GetParameters()[i].HasDefaultValue ? function.GetParameters()[i].DefaultValue : null;
                for (int i = 0; i < ofOverload.Length; i++)
                {
                    var p = overload.GetParameters()[i];
                    object given = Give(p, overload.Name, a, b);
                    if (given is null && p.HasDefaultValue)
                    {
                        ofOverload[i] = p.DefaultValue;
                        continue;
                    }

                    // The operands of a ufunc have other names over arrays; its others the same.
                    int at = Array.FindIndex(function.GetParameters(), its => its.Name == p.Name);
                    ofFunction[at < 0 ? i : at] = given is NDArray[] list && function.GetParameters()[at].ParameterType == typeof(object[]) ? list.Cast<object>().ToArray() : given;
                    ofOverload[i] = p.ParameterType == typeof(NDExpr) ? (NDExpr)(NDArray)given : p.ParameterType == typeof(NDExpr[]) ? Array.ConvertAll((NDArray[])given, x => (NDExpr)x) : given;
                }

                string expected = Outcome(() => function.Invoke(null, ofFunction)), actual = Outcome(() => overload.Invoke(null, ofOverload) switch
                {
                    NDExpr node => np.evaluate(node),
                    ITuple { Length: 2 } two => np.evaluate(((NDExpr)two[0], (NDExpr)two[1])),
                    var other => throw new InvalidOperationException($"{other} is no node"),
                });
                bool isRefusal = expected.Contains("Error: ") || expected.Contains("Exception: ");
                (refusals, answers) = isRefusal ? (refusals + 1, answers) : (refusals, answers + 1);
                actual.Should().Be(expected, "of {0} over {1}", overload, dtype);
            }

            answers.Should().BeGreaterThan(dtype is NPTypeCode.Complex ? 90 : 130, "and {0} refusals", refusals);
        }

        /// <summary>The formulas one writes, from NumPy's names alone.</summary>
        [NDScoped]
        [TestMethod]
        public void Formulas_ReadAsInNumPy()
        {
            NDArray a = np.array(new double[] { 3, 6 }), b = np.array(new double[] { 4, 8 }), m = np.arange(6.0).reshape(2, 3), mask = np.array(new[] { true, false });
            NDExpr x = a, y = b, z = m;
            using var scope = new AssertionScope();
            foreach (var (formula, expr, expected) in new (string, NDExpr, NDArray)[]
                     {
                         ("np.sqrt(np.square(a0) + np.square(a1))", np.sqrt(np.square(x) + np.square(y)), np.array(new double[] { 5, 10 })),
                         ("(a0 - np.mean(a0, axis=0)) / np.std(a0, axis=0)", (z - np.mean(z, 0)) / np.std(z, 0), (m - np.mean(m, 0)) / np.std(m, 0)),
                         ("np.where(a0 > 1.0, np.log(a0), 0)", np.where(z > 1.0, np.log(z), 0), np.where(m > 1.0, np.log(m), 0)),
                         ("np.maximum(0, a0 - 4.0) * np.sign(a0)", np.maximum(0, x - 4.0) * np.sign(x), np.maximum(0, a - 4.0) * np.sign(a)),
                         ("np.where(a0, a1, 7)", np.where(mask, x, 7), np.array(new double[] { 3, 7 })), ("np.where(a0, 7, a1)", np.where(mask, 7, x), np.array(new double[] { 7, 6 })), ("np.where(a0, a1, a2)", np.where(mask, x, y), np.array(new double[] { 3, 8 })),
                         ("np.where(a0, a1, a2)", np.where(mask, a, y), np.array(new double[] { 3, 8 })), ("np.clip(a0, 4, 5)", np.clip(x, 4, 5), np.array(new double[] { 4, 5 })), ("np.clip(a0, 4, None)", np.clip(x, min: 4), np.array(new double[] { 4, 6 })),
                         ("np.select([a0 > 4], [a0], -1)", np.select(new[] { x > 4 }, new[] { x }, -1), np.array(new double[] { -1, 6 })), ("np.select([a0, a0], [a1, a2], 0)", np.select(new[] { mask, mask }, new[] { x, y }), np.array(new double[] { 3, 0 })),
                         ("a0.astype(np.float32) * np.float32(2.0)", np.astype(x, np.float32) * 2f, np.array(new[] { 6f, 12f })), ("np.sum(a0 * a0, axis=1, keepdims=True)", np.sum(z * z, axis: 1, keepdims: true), np.sum(m * m, 1, keepdims: true)),
                         ("np.angle(a0) * 57.29577951308232", np.angle(np.multiply(x, new Complex(0, 1)), deg: true) is var angle ? angle : null, np.array(new double[] { 90, 90 })),
                     })
            {
                if (!formula.StartsWith("np.angle", StringComparison.Ordinal))
                    expr.ToString().Should().Be(formula);
                Outcome(() => np.evaluate(expr)).Should().Be(Outcome(() => expected), "of {0}", formula);
            }

            var (quotient, remainder) = np.divmod(y, x);
            Outcome(() => np.evaluate((quotient, remainder))).Should().Be(Outcome(() => np.divmod(b, a)));
            np.evaluate(np.maximum(x, y), @out: a).Should().BeSameAs(a);
        }

        /// <summary>
        ///     A call without an expression is the function over arrays, as before: C# finds an array nearer to a number, a string or a list than
        ///     an expression. That this compiles is the test.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ACallWithoutAnExpression_ComputesAsEver()
        {
            NDArray a = np.array(new double[] { 1, 4 });
            NDArray<bool> four = np.equal(a, (object)4), less = np.less((object)2, a);
            NDArray[] results =
            {
                np.sqrt(16.0), np.sqrt(a), np.sqrt(new[] { 1.0, 4.0 }), np.maximum(1, 2), np.maximum(a, 2), np.maximum(3, a), np.power(a, 2), np.equal(a, 4), np.equal(4, a), np.greater(1.5, 1), np.fmod(a, 3), np.floor_divide(a, 3), np.where(a > 1, a, 0),
                np.where(true, 1, 2), np.clip(a, 2, null), np.clip(a, null, 2), np.sum(a), np.sum(a, 0), np.sum(new[] { 1, 2 }), np.isin(a, new[] { 1, 2 }), np.isclose(a, 1.0), np.round(2.5), np.take(a, 1), np.strings.str_len("abc"), np.strings.add("a", "b"),
                np.diff(a, prepend: 0), np.diff(a, prepend: a), np.ediff1d(a, a), np.sum(a, initial: 5), np.max(a, 0, initial: 3), np.nan_to_num(a, nan: 1.0), np.average(a, weights: a), np.select(new[] { a > 1 }, new object[] { a }, 0), four, less,
                // Arguments by position alone, where the parameters over arrays have out= in their middle.
                np.all(a, 0, null, true), np.mean(a, 0, null, null, true), np.sum(a, 0, null, null, true), np.std(a, 0, null, null, 1), np.median(a, 0, null, true), np.argmax(a, 0, null, true), np.take(a, 1, 0, null, "clip"), np.cumulative_sum(a, 0, null, null, true),
                np.quantile(a, 0.5, 0, null, false, "linear", true),
            };
            results.Should().HaveCount(44).And.OnlyContain(r => r.size > 0);
            ((Action)(() => np.sum(null))).Should().Throw<ArgumentNullException>("null is an array that is missing");
            ((Action)(() => np.all(a, 0, true))).Should().Throw<TypeError>("true is what out= gets here, in NumPy too").WithMessage("return arrays must be of ArrayType");
            ((Action)(() => np.mean(a, 0, null, true))).Should().Throw<TypeError>().WithMessage("return arrays must be of ArrayType");
            bool any = np.any(a), all = np.all(a > 0);
            long place = np.argmax(a), count = np.count_nonzero(a);
            (any, all, place, count).Should().Be((true, true, 1, 2));
        }

        /// <summary>
        ///     An expression anywhere among the arguments makes the call an expression, whatever stands beside it, where the function over arrays
        ///     has a parameter that takes anything too. A number stays a literal, of its type: it adapts to the operand beside it. What a function
        ///     over whole arrays works on has to be the expression.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void AnExpressionAnywhere_MakesAnExpression()
        {
            NDArray f = np.array(new[] { 0.1f, 0.5f, 2.5f }), i = np.array(new[] { 1, 2, 3 });
            NDExpr x = f, n = i;
            using var scope = new AssertionScope();
            foreach (var (built, expected) in new (NDExpr, NDArray)[]
                     {
                         (np.equal(x, 0.1), np.equal(f, 0.1)), (np.equal(0.1, x), np.equal(0.1, f)), (np.equal(x, f), np.equal(f, f)), (np.equal(f, x), np.equal(f, f)), (np.not_equal(x, 0.5f), np.not_equal(f, 0.5f)), (np.less(1, x), np.less(1, f)), (np.less(x, 1), np.less(f, 1)),
                         (np.less_equal(n, 2.5), np.less_equal(i, 2.5)), (np.greater(2, n), np.greater(2, i)), (np.greater_equal(n, (short)2), np.greater_equal(i, (short)2)), (np.greater(n, true), np.greater(i, true)), (np.less(n, 'c'), np.less(i, 'c')),
                         (np.less(n, (Half)2), np.less(i, (Half)2)), (np.equal(n, new Complex(2, 0)), np.equal(i, new Complex(2, 0))), (np.greater(n, 2m), np.greater(i, 2m)), (np.greater(n, ulong.MaxValue), np.greater(i, ulong.MaxValue)),
                         (np.fmod(f, x), np.fmod(f, f)), (np.fmod(x, 2), np.fmod(f, 2)), (np.fmod(7, n), np.fmod(7, i)), (np.floor_divide(i, n), np.floor_divide(i, i)), (np.floor_divide(7.5, n), np.floor_divide(7.5, i)), (np.float_power(2, n), np.float_power(2, i)),
                         (np.float_power(f, n), np.float_power(f, i)), (np.add(x, 1), np.add(f, 1)), (np.add(1.5, n), np.add(1.5, i)), (np.multiply(x, i), np.multiply(f, i)), (np.power(2, n), np.power(2, i)), (np.maximum(x, new[] { 1.0, 1.0, 1.0 }), np.maximum(f, new[] { 1.0, 1.0, 1.0 })),
                         (np.isclose(n, f, atol: 1), np.isclose(i, f, atol: 1)), (np.take(f, n - 1), np.take(f, i - 1)), (np.sum(x, where: f > 1), np.sum(f, where: f > 1)), (np.mean((NDExpr)f, where: x > 1), np.mean(f, where: f > 1)), (np.average((NDExpr)f, weights: n), np.average(f, weights: i)), (np.isin(i, n + 1), np.isin(i, i + 1)),
                         (np.clip(f, 0.2f, x), np.clip(f, 0.2f, f)), (np.percentile(x, 50), np.percentile(f, 50)), (np.isin(n, new[] { 1, 3 }), np.isin(i, new[] { 1, 3 })), (np.add(n, new[] { 1.5, 2, 3 }), np.add(i, new[] { 1.5, 2, 3 })),
                         (np.hypot(new[] { 3f, 4f, 5f }, x), np.hypot(new[] { 3f, 4f, 5f }, f)), (np.equal(x, new[,] { { 0.1f }, { 0.5f } }), np.equal(f, new[,] { { 0.1f }, { 0.5f } })),
                     })
                Outcome(() => np.evaluate(built)).Should().Be(Outcome(() => expected), "of {0}", built);

            var words = np.array(new[] { "paris", "rome" });
            NDExpr city = words;
            np.evaluate(np.equal(city, "paris")).ToArray<bool>().Should().Equal(true, false);
            np.evaluate(np.equal("paris", city)).ToArray<bool>().Should().Equal(true, false);
            np.evaluate(np.strings.add(city, "!")).ToString(false).Should().Be("['paris!' 'rome!']");
            np.evaluate(np.strings.find(city, "o")).ToArray<long>().Should().Equal(-1, 1);
        }

        /// <summary>
        ///     A number of any C# type is a literal still where a parameter has made an array of it: beside int8 and float32 numbers the result
        ///     has the dtype that the function gives over arrays. An array of the caller's is an array, a 0-d one too.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void NumbersOfEveryType_AreTheLiteralsTheyWere()
        {
            var mask = np.array(new[] { true, false, true });
            NDArray wide = np.array(7L), tenth = np.array(0.1);
            using var scope = new AssertionScope();
            foreach (var x in new[] { np.array(new sbyte[] { 1, 5, -3 }), np.array(new[] { 0.1f, 5, -3 }) })
            {
                NDExpr n = x;
                foreach (var (type, built, expected) in new (string, NDExpr, NDArray)[]
                         {
                             ("sbyte", np.fmod((sbyte)7, n), np.fmod((sbyte)7, x)), ("byte", np.fmod((byte)7, n), np.fmod((byte)7, x)), ("short", np.fmod((short)7, n), np.fmod((short)7, x)),
                             ("ushort", np.fmod((ushort)7, n), np.fmod((ushort)7, x)), ("int", np.fmod(7, n), np.fmod(7, x)), ("uint", np.fmod(7u, n), np.fmod(7u, x)), ("long", np.fmod(7L, n), np.fmod(7L, x)),
                             ("ulong", np.fmod(7ul, n), np.fmod(7ul, x)), ("float", np.fmod(7.5f, n), np.fmod(7.5f, x)), ("double", np.fmod(7.5, n), np.fmod(7.5, x)), ("Half", np.fmod((Half)7.5, n), np.fmod((Half)7.5, x)),
                             ("decimal", np.fmod(7.5m, n), np.fmod(7.5m, x)), ("char", np.fmod('c', n), np.fmod('c', x)), ("bool", np.fmod(true, n), np.fmod(true, x)), ("an array", np.fmod(wide, n), np.fmod(wide, x)),
                             ("a short in np.where", np.where(mask, n, (short)7), np.where(mask, x, (short)7)), ("a ulong in np.where", np.where(mask, 7ul, n), np.where(mask, 7ul, x)),
                             ("a complex in np.where", np.where(mask, n, new Complex(0, 1)), np.where(mask, x, new Complex(0, 1))), ("an array in np.where", np.where(mask, n, wide), np.where(mask, x, wide)),
                             ("a number that is compared", np.equal(n, 0.1), np.equal(x, 0.1)), ("an array that is compared", np.equal(n, tenth), np.equal(x, tenth)), ("and first", np.equal(tenth, n), np.equal(tenth, x)),
                             ("a condition of numbers", np.select(new NDArray[] { mask, true }, new[] { n, n * 2 }), np.select(new NDArray[] { mask, np.array(new[] { true, true, true }) }, new[] { x, x * 2 })),
                         })
                    Outcome(() => np.evaluate(built)).Should().Be(Outcome(() => expected), "{0} beside {1}", type, x.dtype);
            }
        }

        /// <summary>A C# array is an operand by its elements at the time: what is written into it later does not reach the expression.</summary>
        [NDScoped]
        [TestMethod]
        public void CSharpArrays_AreCopied()
        {
            var numbers = new[] { 1.5, 2 };
            NDExpr x = numbers;
            numbers[0] = 9;
            np.evaluate(x * 2).ToArray<double>().Should().Equal(3, 4);
            np.evaluate((NDExpr)new[,] { { 1, 2 }, { 3, 4 } } + new[] { 10, 20 }).ToArray<int>().Should().Equal(11, 22, 13, 24);
            np.evaluate(NDExpr.StrLen(new[] { "ab", "c" })).ToArray<long>().Should().Equal(2, 1);
            ((Action)(() => _ = (NDExpr)(double[])null)).Should().Throw<ArgumentNullException>();
        }

        /// <summary>np.clip's rule for the two names of a bound, and the refusals of a missing operand.</summary>
        [TestMethod]
        public void Refusals_AreTheFunctions()
        {
            NDArray a = np.arange(3.0);
            NDExpr x = a;
            using var scope = new AssertionScope();
            foreach (var (built, computed) in new (Action, Action)[]
                     {
                         (() => np.clip(x, 1, null, min: 2), () => np.clip(a, 1, null, min: 2)), (() => np.clip(x, null, 1, max: 2), () => np.clip(a, null, 1, max: 2)), (() => np.clip(x, 1, 2, min: 0, max: 3), () => np.clip(a, 1, 2, min: 0, max: 3)),
                     })
            {
                var refusal = computed.Should().Throw<Exception>().Which;
                built.Should().Throw<Exception>().Which.Message.Should().Be(refusal.Message);
            }

            ((Action)(() => np.sqrt((NDExpr)null))).Should().Throw<ArgumentNullException>();
            ((Action)(() => np.fmod((NDArray)null, x))).Should().Throw<ArgumentNullException>();
            ((Action)(() => np.where((NDArray)null, x, x))).Should().Throw<ArgumentNullException>();
            np.evaluate(np.equal(x, (NDArray)null)).ToArray<bool>().Should().Equal(new[] { false, false, false }, "to a comparison null is Python's None, no missing operand");
            var gone = np.arange(3.0);
            gone.Dispose();
            ((Action)(() => np.equal(x, gone))).Should().Throw<ObjectDisposedException>();
        }

        /// <summary>
        ///     np.isclose as an expression, against np.isclose, over every pair of dtypes: the reference is converted to a floating-point dtype
        ///     before it is subtracted, so unsigned integers do not wrap and bools have a difference.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void IsClose_IsNumPys()
        {
            var types = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex,
            };
            double[] values = { 0, 1, 2, 100, 100.0009, 3, double.NaN, double.PositiveInfinity, double.NegativeInfinity, 1e-9, 5 }, others = { 1, 1, 2.0001, 100.001, 100, 0, double.NaN, double.PositiveInfinity, double.PositiveInfinity, 0, double.NaN };
            NDArray Of(double[] from, NPTypeCode type) => np.array(type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex ? from : from.Select(v => double.IsFinite(v) ? v : 7).ToArray()).astype(type);
            using var scope = new AssertionScope();
            foreach (var one in types)
                foreach (var other in types)
                {
                    NDArray a = Of(values, one), b = Of(others, other);
                    foreach (var (rtol, atol, nan) in new[] { (1e-5, 1e-8, false), (1e-5, 1e-8, true), (0.0, 2.0, false), (0.5, 0.0, true) })
                        np.evaluate(np.isclose((NDExpr)a, b, rtol, atol, nan)).ToArray<bool>().Should().Equal(np.isclose(a, b, rtol, atol, nan).ToArray<bool>(), "{0} and {1}, {2}, {3}, {4}", one, other, rtol, atol, nan);
                }

            np.evaluate(NDExpr.IsClose(np.array(new byte[] { 0, 10 }), np.array(new byte[] { 1, 13 }), 1e-5, 2)).ToArray<bool>().Should().Equal(new[] { true, false }, "np.isclose(uint8 [0, 10], uint8 [1, 13], atol=2)");
            np.evaluate(NDExpr.IsClose(np.array(new[] { int.MinValue }), np.array(new[] { int.MinValue }))).ToArray<bool>().Should().Equal(new[] { true }, "abs of the smallest int is itself");
        }

        /// <summary>
        ///     np.isclose with a number for one operand, which adapts to the other: 0.1 is 0.1f beside float32 numbers. The tolerance of a
        ///     number is Python's arithmetic, in which 1e300 is finite beside float32 numbers too. A 0-d array is no such number.
        /// </summary>
        /// <remarks>Printed by NumPy 2.5.4.</remarks>
        [NDScoped]
        [TestMethod]
        public void IsClose_OfNumbers()
        {
            NDArray f = np.array(new[] { 1f, 0.1f }), i = np.array(new byte[] { 1, 2 }), h = np.array(new[] { (Half)0, (Half)1e-7 }), z = np.array(new[] { new Complex(1, 1) }), nan = np.array(new[] { double.NaN }), inf = np.array(new[] { double.PositiveInfinity });
            NDExpr F = f, I = i;
            using var scope = new AssertionScope();
            foreach (var (built, expected) in new (NDExpr, bool[])[]
                     {
                         (np.isclose(F, 1e300), new[] { true, true }), (np.isclose(F, np.array(1e300)), new[] { false, false }), (np.isclose(1e300, F), new[] { false, false }),
                         (np.isclose(F, 0.1, 0, 0), new[] { false, true }), (np.isclose(F, np.array(0.1), 0, 0), new[] { false, false }), (np.isclose(0.1, F, 0, 0), new[] { false, true }),
                         (np.isclose(I, 3, atol: 2), new[] { true, true }), (np.isclose(3, I, atol: 2), new[] { true, true }), (np.isclose(I, 300), new[] { false, false }), (np.isclose(300, I, atol: 299), new[] { true, true }),
                         (np.isclose((NDExpr)np.array(new[] { true, false }), 1), new[] { true, false }), (np.isclose(true, (NDExpr)np.array(new[] { (Half)1, (Half)0.5 })), new[] { true, false }), (np.isclose((NDExpr)h, 0.0), new[] { true, false }),
                         (np.isclose((NDExpr)z, new Complex(1, 1)), new[] { true }), (np.isclose(F, new Complex(1, 1e-9)), new[] { true, false }), (np.isclose((NDExpr)nan, double.NaN, equal_nan: true), new[] { true }), (np.isclose((NDExpr)nan, double.NaN), new[] { false }),
                         (np.isclose((NDExpr)inf, 1.0, atol: double.PositiveInfinity), new[] { true }), (np.isclose(F, 1.0, rtol: double.NaN), new[] { true, false }),
                         // Tolerances that are arrays, of dtypes of their own.
                         (NDExpr.IsClose(F, F + 1, np.array(new[] { 1, 0 }), np.array(new[] { (Half)0.5, (Half)0.5 })), new[] { true, false }), (NDExpr.IsClose(I, 3, np.array(new[] { 0.5, 0.1 }), 0), new[] { false, false }), (NDExpr.IsClose(I, 3, 0, np.array(new[] { 2, 0 })), new[] { true, false }),
                     })
                np.evaluate(built).ToArray<bool>().Should().Equal(expected, "of {0}", built);

            NDArray near = np.array(new[] { 1 + 1.0005e-5, 1 + 1.0015e-5, 1 + 0.9e-5 });
            foreach (var (built, expected, because) in new (NDExpr, bool[], string)[]
                     {
                         (np.isclose((NDExpr)near, (Half)1, 1e-5, 0), new[] { true, false, true }, "a float16 is no Python number: its tolerance is computed in float16, 1.0014e-05"),
                         (np.isclose((NDExpr)near, 1.0, 1e-5, 0), new[] { false, false, true }, "Python's is 1e-05"),
                         (np.isclose(F, new Complex(1, 1)), new[] { false, false }, "the imaginary part of a number counts beside float32 numbers"),
                         (np.isclose(F, new Complex(1, 1), atol: 1), new[] { true, false }, "its distance from 1 is 1"),
                         (np.isclose((NDExpr)np.array(new[] { 0.0, 0, 1e6, 1e6 }), np.array(new[] { 0.5e-8, 5e-8, 1e6 + 5, 1e6 + 50 })), new[] { true, false, true, false }, "the tolerances that np.isclose has of its own"),
                         (NDExpr.IsClose(np.array(new[] { 0.0, 0, 1e6, 1e6 }), np.array(new[] { 0.5e-8, 5e-8, 1e6 + 5, 1e6 + 50 })), new[] { true, false, true, false }, "and so has the factory"),
                     })
                np.evaluate(built).ToArray<bool>().Should().Equal(expected, because);

            // Over every dtype the eager function, and one kernel for every number and every tolerance.
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex })
            {
                NDArray x = (np.arange(40.0) / 8).astype(type);
                foreach (var (number, rtol, atol) in new[]
                         {
                             (1.0, 1e-5, 1e-8), (2.5, 0.25, 0.0), (0.1, 0.0, 1.0), (-3.0, 2.0, 0.5), (3.000001, 1e-6, 0.0), (1e300, 1e-5, 0.0), (double.NaN, 1.0, 1.0), (double.PositiveInfinity, 0.0, 1.0),
                         })
                {
                    np.evaluate(np.isclose((NDExpr)x, number, rtol, atol)).ToArray<bool>().Should().Equal(np.isclose(x, number, rtol, atol).ToArray<bool>(), "{0} beside {1}, {2}, {3}", type, number, rtol, atol);
                    np.evaluate(np.isclose(number, (NDExpr)x, rtol, atol)).ToArray<bool>().Should().Equal(np.isclose(number, x, rtol, atol).ToArray<bool>(), "{1} beside {0}, {2}, {3}", type, number, rtol, atol);
                }
            }

            // Text, in NumPy's words and in its order.
            NDArray words = np.array(new[] { "a" }), one = np.array(new[] { 1.0 });
            foreach (var (built, computed) in new (Func<NDExpr>, Func<NDArray>)[]
                     {
                         (() => np.isclose((NDExpr)words, "a"), () => np.isclose(words, "a")), (() => np.isclose((NDExpr)words, 1.0), () => np.isclose(words, 1.0)), (() => np.isclose((NDExpr)one, words), () => np.isclose(one, words)),
                         (() => NDExpr.IsClose(words, words, rtol: "x"), () => np.isclose(words, words)),
                     })
                Outcome(() => np.evaluate(built())).Should().Contain("Error: ").And.Be(Outcome(() => computed()));
            Outcome(() => np.evaluate(NDExpr.IsClose(one, one, atol: "x"))).Should().Be("TypeError: ufunc 'isfinite' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
        }

        /// <summary>np.strings over expressions of text: the lengths, the tests, the searches, joining and repeating.</summary>
        [NDScoped]
        [TestMethod]
        public void Strings_ComputeTheirFunctions()
        {
            NDArray words = np.array(new[] { "ab", "c", "" }).astype(np.dtypes.StringDType()), times = np.array(new[] { 2, 0, 3 });
            NDExpr w = words;
            np.evaluate(np.strings.multiply(w, times)).ToString(false).Should().Be(np.strings.multiply(words, times).ToString(false));
            np.evaluate(np.strings.str_len(np.strings.add(w, "xy")) * 2).ToArray<long>().Should().Equal(8, 6, 4);
            np.evaluate(np.sum(np.strings.isalpha(w))).ToArray<long>().Should().Equal(2);
        }
    }
}
