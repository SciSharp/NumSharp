using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>np.power</c> and <c>np.clip</c> over float32 / float64 have a second loop for an exponent, or bounds, that stand
    ///     still while the elements go by: other answers, and for the powers another cost. These tests hold
    ///     <c>NDExpr.Power</c> and <c>NDExpr.Clip</c> to the loop NumPy runs, whatever the operand is: a literal, a 0-d array, a
    ///     formula of them, an array of the result's shape, or one that the call repeats.
    /// </summary>
    /// <remarks>The eager functions are the reference here: their own decision was compared with NumPy over 70,000 layouts, and the
    ///     printed values below, block C16 of the <c>evaluate.jsonl</c> corpus and <c>OpenBugs.NDExpr.ScalarOperands.cs</c> are
    ///     NumPy 2.5.4's own.</remarks>
    [TestClass]
    public class NDEvaluateStepTests
    {
        /// <summary>Bases whose power tells the two loops apart: signed zeros, infinities, NaN, and numbers whose square, root or
        ///     reciprocal has another last bit than pow's.</summary>
        private static readonly double[] Bases =
        {
            948.7720307338383, -0.0, double.NegativeInfinity, 729.8301278994721, 0.0, -2.5, double.NaN, 579.4075742763787, 1, 0.5,
            double.PositiveInfinity, 757.7617475757002, -1, 318.6221618652344, 211.95111083984375, 216.64300537109375,
        };

        /// <summary>The five exponents with a short form, their neighbours, and some without one.</summary>
        private static readonly double[] Exponents =
            { -1, 0, -0.0, 0.5, 1, 2, 3, -2, 1.0 / 3, 0.50000001, 2.0000000001, double.NaN, double.PositiveInfinity, -0.5 };

        /// <summary>An array of the given values, over and over.</summary>
        /// <param name="values">The values.</param>
        /// <param name="from">The first one to use.</param>
        /// <param name="shape">The shape.</param>
        /// <param name="dtype">The dtype; an integer or bool one truncates, NaN and the infinities as 0.</param>
        /// <returns>A new C-contiguous array.</returns>
        private static NDArray Filled(double[] values, int from, Shape shape, NPTypeCode dtype)
        {
            var data = new double[System.Math.Max(1, shape.size)];
            bool finite = dtype is not (NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex);
            for (int i = 0; i < data.Length; i++)
            {
                double v = values[(from + i) % values.Length];
                bool unsigned = dtype is NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 or NPTypeCode.Char;
                data[i] = !finite ? v : !double.IsFinite(v) ? 0 : unsigned ? System.Math.Abs(v) % 200 : v % 100;
            }

            return np.array(data).astype(dtype)[$":{shape.size}"].reshape(shape);
        }

        /// <summary>The memory layouts an operand is given.</summary>
        private static readonly string[] Layouts = { "C", "F", "stepping", "reversed", "part of a larger one" };

        /// <summary>The same values in another layout.</summary>
        /// <param name="a">The array.</param>
        /// <param name="layout">One of <see cref="Layouts"/>.</param>
        /// <returns>An equal array.</returns>
        /// <exception cref="ArgumentOutOfRangeException">An unknown name.</exception>
        private static NDArray Laid(NDArray a, string layout)
        {
            if (a.ndim == 0 || layout == "C")
                return a;
            var dims = (long[])a.shape.Clone();
            switch (layout)
            {
                case "F":
                    return a.copy('F');
                case "stepping":
                {
                    dims[^1] *= 2;
                    var twice = np.zeros(new Shape(dims), a.dtype);
                    var every = twice["..., ::2"];
                    np.copyto(every, a);
                    return every;
                }
                case "reversed":
                    return a["..., ::-1"].copy('C')["..., ::-1"];
                case "part of a larger one":
                {
                    dims[0] += 2;
                    var larger = np.zeros(new Shape(dims), a.dtype);
                    var part = larger["1:-1"];
                    np.copyto(part, a);
                    return part;
                }
                default:
                    throw new ArgumentOutOfRangeException(nameof(layout), layout, null);
            }
        }

        /// <summary>The shapes an operand can have beside a result of a given shape: the result's own, and what is repeated to fill
        ///     it.</summary>
        /// <param name="dims">The result's dimensions.</param>
        /// <returns>The shapes, the full one first, each once.</returns>
        private static List<long[]> ShapesInto(long[] dims)
        {
            var shapes = new List<long[]> { dims };
            for (int ones = 1; ones < 1 << dims.Length; ones++)
                shapes.Add(dims.Select((d, axis) => (ones >> axis & 1) != 0 ? 1 : d).ToArray());
            for (int drop = 1; drop < dims.Length; drop++)
                shapes.Add(dims.Skip(drop).ToArray());
            shapes.Add(new long[] { 1 });
            return shapes.GroupBy(s => string.Join(",", s)).Select(g => g.First()).ToList();
        }

        /// <summary>Compares two arrays byte for byte, with their dtype and shape.</summary>
        /// <param name="fused">The fused result.</param>
        /// <param name="statement">The eager function's.</param>
        /// <param name="what">The call, for the failure message.</param>
        private static void Same(NDArray fused, NDArray statement, string what)
            => NDEvaluateSharedNodeTests.Text(fused).Should().Be(NDEvaluateSharedNodeTests.Text(statement), "{0}", what);

        // ---------------------------------------------------------------------
        // np.power
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A literal exponent over every numeric dtype and layout is np.power's answer: the short form of -1, 0, 0.5, 1 and 2
        ///     in the float loops, exact products in the integer ones, pow for the rest, in the vector and in the scalar kernel.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value or dtype.</exception>
        [NDScoped]
        [TestMethod]
        public void Power_ByALiteral()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[]
                     {
                         NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half, NPTypeCode.Complex, NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
                         NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
                     })
            {
                // Longer than a vector group, with a tail.
                var x = Filled(Bases, 0, new Shape(3, 23), dtype);
                foreach (string layout in Layouts)
                {
                    var laid = Laid(x, layout);
                    foreach (double e in Exponents)
                        Check(NDExpr.Power(laid, e), () => np.power(laid, e), $"{dtype} ({layout}) ** {e:R}");
                    foreach (int e in new[] { 0, 1, 2, 3 })
                        Check(NDExpr.Power(laid, e), () => np.power(laid, e), $"{dtype} ({layout}) ** int {e}");
                }
            }

            static void Check(NDExpr tree, Func<NDArray> eager, string what)
            {
                var expected = eager();
                Same(np.evaluate(tree), expected, what);
                NDExpr.ForceScalar = true;
                try { Same(np.evaluate(tree), expected, what + ", element by element"); }
                finally { NDExpr.ForceScalar = false; }
            }
        }

        /// <summary>
        ///     An exponent that is an array: 0-d, of one element, of the result's shape, or repeated along any of its axes, and
        ///     repeated by its own strides, over shapes on both sides of the length NpyIter buffers.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where the fused call takes another loop than
        ///     np.power.</exception>
        [NDScoped]
        [TestMethod]
        public void Power_ByAnArray()
        {
            using var scope = new AssertionScope();
            var rng = new System.Random(5);
            foreach (var dims in new[] { new long[] { 7 }, new long[] { 1 }, new long[] { 3, 5 }, new long[] { 5, 1 }, new long[] { 2, 3, 4 }, new long[] { 2, 5000 } })
            {
                foreach (var (left, right) in new[]
                         {
                             (NPTypeCode.Double, NPTypeCode.Double), (NPTypeCode.Single, NPTypeCode.Single), (NPTypeCode.Double, NPTypeCode.Single),
                             (NPTypeCode.Single, NPTypeCode.Double), (NPTypeCode.Int32, NPTypeCode.Double), (NPTypeCode.Double, NPTypeCode.Int16),
                         })
                foreach (var baseDims in ShapesInto(dims))
                foreach (var exponentDims in ShapesInto(dims).Append(Array.Empty<long>()))
                {
                    var x = Laid(Filled(Bases, rng.Next(16), new Shape(baseDims), left), Layouts[rng.Next(Layouts.Length)]);
                    // One of the five for every element where the exponent is repeated: a pow shows at the first of them.
                    var e = Laid(Filled(rng.Next(3) == 0 ? new[] { 0.5 } : rng.Next(2) == 0 ? new[] { 0.5, 2, -1 } : Exponents, 0, new Shape(exponentDims), right),
                        Layouts[rng.Next(Layouts.Length)]);
                    // NumSharp's eager functions read a 0-d operand as a Python scalar; the fused typing reads an array.
                    var fused = np.evaluate(NDExpr.Power(x, e));
                    Same(fused, np.power(x, e, dtype: fused.dtype), $"{left} ({string.Join(",", baseDims)}) ** {right} ({string.Join(",", exponentDims)})");
                }
            }

            // Repeated by its own strides: the shape says nothing.
            var values = Filled(Bases, 0, new Shape(4, 6), NPTypeCode.Double);
            var column = np.array(new double[,] { { 0.5 }, { 2 }, { -1 }, { 0.5 } });
            foreach (var view in new[] { np.broadcast_to(np.array(0.5), new Shape(4, 6)), np.broadcast_to(column, new Shape(4, 6)), np.broadcast_to(np.array(new[] { 2.0, 0.5, 1, 2, 3, -1 }), new Shape(4, 6)) })
            {
                Same(np.evaluate(NDExpr.Power(values, view)), np.power(values, view), "a view that repeats itself");
                Same(np.evaluate(NDExpr.Power(values.copy('F'), view)), np.power(values.copy('F'), view), "a view that repeats itself, beside an F base");
            }
        }

        /// <summary>
        ///     The exponent of a power inside an expression: a formula of 0-d operands and literals, in a vector tree, across widths,
        ///     in a branch, in a reduction, and in a tree so large that it is several kernels.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where the power is not the loop NumPy runs for
        ///     its statement.</exception>
        [NDScoped]
        [TestMethod]
        public void Power_InsideAnExpression()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
            {
                var x = Filled(Bases, 0, new Shape(5, 40), dtype);
                var y = np.abs(Filled(Bases, 3, new Shape(5, 40), dtype));
                var wide = Filled(Bases, 7, new Shape(5, 40), NPTypeCode.Double);
                var n = np.arange(200).reshape(5, 40).astype(NPTypeCode.Int32) - 77;
                NDArray quarter = np.array(0.25).astype(dtype), three = np.array(3.0).astype(dtype), two = np.array(2.0).astype(dtype);
                var row = Filled(new[] { 0.5, 2 }, 0, new Shape(40), dtype);
                var column = Filled(new[] { 0.5, 2, -1 }, 0, new Shape(5, 1), dtype);

                foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                         {
                             ("x ** (k * 2) * y + 1", NDExpr.Power(x, NDExpr.Arr(quarter) * 2) * y + 1, () => np.power(x, quarter * 2, dtype: x.dtype) * y + 1),
                             ("x ** (k - 1) - y", NDExpr.Power(x, NDExpr.Arr(three) - 1) - y, () => np.power(x, three - 1, dtype: x.dtype) - y),
                             ("k ** x + y", NDExpr.Power(two, x) + y, () => np.power(two, x, dtype: x.dtype) + y),
                             ("x**2 + y**0.5 - y**-1 + x**1 * y**0", NDExpr.Power(x, 2) + NDExpr.Power(y, 0.5) - NDExpr.Power(y, -1) + NDExpr.Power(x, 1) * NDExpr.Power(y, 0),
                                 () => np.power(x, 2) + np.power(y, 0.5) - np.power(y, -1) + np.power(x, 1) * np.power(y, 0)),
                             ("x**2 + wide", NDExpr.Power(x, 2) + wide, () => np.power(x, 2) + wide),
                             ("x**0.5 * wide", NDExpr.Power(x, 0.5) * wide, () => np.power(x, 0.5) * wide),
                             ("y**1.5 * wide", NDExpr.Power(y, 1.5) * wide, () => np.power(y, 1.5) * wide),
                             ("n**2 * wide - n", NDExpr.Power(n, 2) * wide - n, () => np.power(n, 2) * wide - n),
                             ("n**0.5 + wide", NDExpr.Power(n, 0.5) + wide, () => np.power(n, 0.5) + wide),
                             ("where(x > 1, x ** k, y ** -1)", NDExpr.Where((NDExpr)x > 1, NDExpr.Power(x, NDExpr.Arr(quarter) * 2), NDExpr.Power(y, -1)),
                                 () => np.where(x > 1, np.power(x, quarter * 2, dtype: x.dtype), np.power(y, -1))),
                             ("(x ** row) ** column + 1", NDExpr.Power(NDExpr.Power(y, row), column) + 1, () => np.power(np.power(y, row), column) + 1),
                             ("x * y ** column", (NDExpr)x * NDExpr.Power(y, column), () => x * np.power(y, column)),
                             ("exp-like: 2 ** (x * 0.01) - 1", NDExpr.Power(2, (NDExpr)x * 0.01) - 1, () => np.power(two, x * 0.01, dtype: x.dtype) - 1),
                         })
                {
                    // Two NaNs may meet in the arithmetic around the power; which one stays is not this test's business.
                    string expected = NDEvaluateSharedNodeTests.Text(statements(), anyNaN: true);
                    NDEvaluateSharedNodeTests.Text(np.evaluate(tree), anyNaN: true).Should().Be(expected, "{0}, {1}", what, dtype);

                    // The same term deep in a tree of 100 operations: whatever part it lands in, it is the same power.
                    NDExpr large = tree;
                    var sum = statements();
                    for (int i = 0; i < 50; i++)
                    {
                        large = large * 0.5 + y;
                        sum = sum * 0.5 + y;
                    }

                    NDEvaluateSharedNodeTests.Text(np.evaluate(large), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(sum, anyNaN: true),
                        "{0} in a large tree, {1}", what, dtype);
                }

                foreach (int axis in new[] { 0, 1 })
                {
                    var terms = np.power(y, column);
                    Same(np.evaluate(NDExpr.Sum(NDExpr.Power(y, column), axis)), np.sum(terms, axis), $"sum(y ** column, {axis}), {dtype}");
                    Same(np.evaluate(NDExpr.Sum(NDExpr.Power(y, 0.5), axis)), np.sum(np.sqrt(y), axis), $"sum(y ** 0.5, {axis}), {dtype}");
                    Same(np.evaluate(NDExpr.Max(NDExpr.Power(y, quarter), axis)), np.max(np.power(y, quarter), axis), $"max(y ** k, {axis}), {dtype}");
                }
            }
        }

        /// <summary>
        ///     <c>out=</c> and <c>where=</c> are operands of the power's own call: one that is larger than the inputs repeats the
        ///     exponent, and a mask takes the call off NumPy's trivial loop.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where the call is not np.power's with the same
        ///     keywords.</exception>
        [NDScoped]
        [TestMethod]
        public void Power_WithOutAndWhere()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
            foreach (var dims in new[] { new long[] { 6 }, new long[] { 1 }, new long[] { 4, 6 } })
            foreach (string order in new[] { "C", "F" })
            {
                var x = Laid(Filled(Bases, 0, new Shape(dims), dtype), order);
                foreach (var e in new[] { Filled(new[] { 0.5, 2, -1 }, 0, new Shape(dims), dtype), np.array(new[] { 0.5 }).astype(dtype), np.array(0.5).astype(dtype) })
                foreach (var target in new[] { new Shape(dims), new Shape(new long[] { 3 }.Concat(dims).ToArray()) })
                foreach (string outOrder in new[] { "C", "F" })
                foreach (bool masked in new[] { false, true })
                {
                    NDArray Target() => Laid(np.full(target, 7.0, dtype), outOrder);
                    var mask = masked ? np.arange(target.size).reshape(target) % 3 != 1 : null;
                    NDArray fused = Target(), statement = Target();
                    np.evaluate(NDExpr.Power(x, e), @out: fused, where: mask);
                    np.power(x, e, @out: statement, where: mask);
                    Same(fused, statement, $"{dtype} {order} ({string.Join(",", dims)}) ** ({string.Join(",", e.shape)}), out ({string.Join(",", target.dimensions)}) {outOrder}, masked: {masked}");
                }
            }
        }

        /// <summary>
        ///     The loop a call takes is NumPy's for every shape and layout of the operands, although most calls are answered by a
        ///     comparison of shapes alone: the shortcut never hides an exponent that stands still, and never sends an ordinary call,
        ///     whose operands have one shape, to the other loop.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call with the wrong loop.</exception>
        /// <remarks>Against <c>DefaultEngine.NumPyPowerTakesStrideZeroLoop</c>, the port of NumPy's decision that np.power asks,
        ///     over random shapes, layouts, casts, targets and masks.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheLoop_IsNumPys()
        {
            var rng = new System.Random(77);
            int moving = 0, repeatedButMoving = 0, still = 0;
            using var scope = new AssertionScope();
            for (int round = 0; round < 4000; round++)
            {
                var dims = Enumerable.Range(0, rng.Next(1, 4)).Select(_ => (long)new[] { 1, 2, 3, 5, 9000 }[rng.Next(rng.Next(6) == 0 ? 5 : 4)]).ToArray();
                if (dims.Aggregate(1L, (a, b) => a * b) > 40000)
                    continue;
                var shapes = ShapesInto(dims);
                var loop = rng.Next(2) == 0 ? NPTypeCode.Double : NPTypeCode.Single;
                NDArray Operand(NPTypeCode dtype)
                {
                    var own = rng.Next(3) == 0 ? shapes[rng.Next(shapes.Count)] : dims;
                    var a = np.ones(new Shape(own), dtype);
                    if (rng.Next(6) == 0)
                        return np.broadcast_to(np.ones(new Shape(shapes[rng.Next(shapes.Count)]), dtype), new Shape(dims));
                    a = Laid(a, Layouts[rng.Next(Layouts.Length)]);
                    return a.ndim > 1 && rng.Next(4) == 0 && own.Distinct().Count() == 1 ? a.T : a;
                }

                NDArray x = Operand(rng.Next(4) == 0 ? NPTypeCode.Int16 : loop), e = Operand(rng.Next(4) == 0 ? NPTypeCode.Int16 : loop);
                long[] full = np.broadcast_shapes(x.shape, e.shape).dimensions;
                NDArray target = rng.Next(3) != 0 ? null
                    : Laid(np.zeros(new Shape(rng.Next(3) == 0 ? new long[] { 2 }.Concat(full).ToArray() : full), loop), Layouts[rng.Next(Layouts.Length)]);
                NDArray mask = rng.Next(4) != 0 ? null : np.ones(new Shape(target is null || rng.Next(2) == 0 ? full : target.shape), NPTypeCode.Boolean);
                var iteration = (target ?? mask)?.shape is { } joined && joined.Length >= full.Length ? joined : full;

                var tree = NDExpr.Power(NDExpr.Input(0), NDExpr.Input(1));
                var types = new[] { x.typecode, e.typecode };
                if (tree.ResolveNumPyTypes(types, out var nodeTypes) != loop)
                    continue;
                bool fused = NDExprStepNodes.Of(tree, nodeTypes, null).StandingStill(NDExprProgram.Build(tree, types), new[] { x, e }, target, mask) is not null;
                bool numPy = DefaultEngine.NumPyPowerTakesStrideZeroLoop(x, e, target, mask, loop, iteration);
                fused.Should().Be(numPy, "round {0}: {1} ** {2}, out {3}, where {4}", round, Describe(x), Describe(e),
                    target is null ? "none" : Describe(target), mask is null ? "none" : Describe(mask));
                if (numPy)
                    still++;
                else if (x.shape.SequenceEqual(e.shape))
                    moving++;
                else
                    repeatedButMoving++;
            }

            // The sweep means something only when every answer is common.
            moving.Should().BeGreaterThan(500);
            repeatedButMoving.Should().BeGreaterThan(200);
            still.Should().BeGreaterThan(200);

            static string Describe(NDArray a) => $"{a.typecode} ({string.Join(",", a.shape)}) strides ({string.Join(",", a.strides)})";
        }

        // ---------------------------------------------------------------------
        // np.clip
        // ---------------------------------------------------------------------

        /// <summary>Values that tie with the bounds below, among them both zeros, and NaN.</summary>
        private static readonly double[] Clipped = { -0.0, 0.0, 1, -2, double.NaN, 0.5, 3, -1, double.PositiveInfinity, double.NegativeInfinity, 2.5, 100, -100 };

        /// <summary>
        ///     Literal bounds over every numeric dtype and layout, absent ones, ones an integer dtype cannot hold and NaN among them:
        ///     np.clip's values and dtype, and its exception where it raises.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for any other outcome.</exception>
        [NDScoped]
        [TestMethod]
        public void Clip_BetweenLiterals()
        {
            using var scope = new AssertionScope();
            var bounds = new object[] { null, 0, 1, -5, 2, 300, -300, 100000, -100000, long.MaxValue, long.MinValue, ulong.MaxValue, 0.0, -0.0, 0.5, 1.0, double.NaN, true };
            foreach (var dtype in new[]
                     {
                         NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half, NPTypeCode.Complex, NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
                         NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
                     })
            {
                var x = Filled(Clipped, 0, new Shape(3, 23), dtype);
                foreach (object lo in bounds)
                foreach (object hi in bounds)
                {
                    string expected = Outcome(() => np.clip(x, Eager(lo), Eager(hi)));
                    Outcome(() => np.evaluate(NDExpr.Clip(x, Node(lo), Node(hi)))).Should().Be(expected, "np.clip({0}, {1}, {2})", dtype, lo ?? "None", hi ?? "None");
                }

                foreach (string layout in Layouts)
                {
                    var laid = Laid(x, layout);
                    Same(np.evaluate(NDExpr.Clip(laid, 0, 1)), np.clip(laid, 0, 1), $"{dtype} ({layout}) between 0 and 1");
                    Same(np.evaluate(NDExpr.Clip(laid, lo: 0)), np.clip(laid, 0, null), $"{dtype} ({layout}) from 0");
                }
            }

            static NDArray Eager(object bound) => bound switch
            {
                null => null, int i => i, long l => l, ulong u => u, bool b => b, _ => (NDArray)(double)bound,
            };

            static NDExpr Node(object bound) => bound switch
            {
                null => null, int i => i, long l => l, ulong u => NDExpr.Const(u), bool b => NDExpr.Const(b), _ => NDExpr.Const((double)bound),
            };
        }

        /// <summary>What a call gives: its array as one line, or the exception it raises.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The line.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                return NDEvaluateSharedNodeTests.Text(call());
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>
        ///     Bounds that are arrays, 0-d, of one element, full, or repeated along any axis: a value that equals a bound keeps its
        ///     sign of zero exactly where np.clip keeps it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where the fused call takes another loop than
        ///     np.clip.</exception>
        [NDScoped]
        [TestMethod]
        public void Clip_BetweenArrays()
        {
            using var scope = new AssertionScope();
            var rng = new System.Random(6);
            foreach (var dims in new[] { new long[] { 7 }, new long[] { 1 }, new long[] { 3, 5 }, new long[] { 2, 3, 4 }, new long[] { 2, 5000 } })
            {
                var shapes = ShapesInto(dims).Append(Array.Empty<long>()).ToArray();
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half, NPTypeCode.Int16, NPTypeCode.Complex })
                foreach (var lows in shapes)
                foreach (var highs in shapes)
                {
                    NDArray Bound(double[] values, long[] shape) => Laid(Filled(values, 0, new Shape(shape), dtype), Layouts[rng.Next(Layouts.Length)]);
                    var x = Laid(Filled(Clipped, rng.Next(13), new Shape(rng.Next(4) == 0 ? shapes[rng.Next(shapes.Length - 1)] : dims), dtype), Layouts[rng.Next(Layouts.Length)]);
                    NDArray lo = Bound(new[] { 0.0, -0.0 }, lows), hi = Bound(new[] { 0.0, 1, 2 }, highs);
                    Same(np.evaluate(NDExpr.Clip(x, lo, hi)), np.clip(x, lo, hi, dtype: dtype),
                        $"{dtype} ({string.Join(",", x.shape)}) between ({string.Join(",", lows)}) and ({string.Join(",", highs)})");
                    if (rng.Next(3) == 0)
                    {
                        Same(np.evaluate(NDExpr.Clip(x, lo)), np.maximum(x, lo, dtype: dtype), $"{dtype} from ({string.Join(",", lows)})");
                        Same(np.evaluate(NDExpr.Clip(x, 0, hi)), np.clip(x, np.array(0.0).astype(dtype), hi, dtype: dtype), $"{dtype} from 0 to ({string.Join(",", highs)})");
                    }
                }
            }
        }

        /// <summary>
        ///     A clip inside an expression: across a large tree's parts, in a reduction, beside a mask, over bool, between formulas of
        ///     0-d operands, and between NaN bounds.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where the clip is not its statement's.</exception>
        [NDScoped]
        [TestMethod]
        public void Clip_InsideAnExpression()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int32 })
            {
                var x = Filled(Clipped, 0, new Shape(5, 40), dtype);
                var y = Filled(Clipped, 5, new Shape(5, 40), dtype);
                var k = np.array(0.0).astype(dtype);
                var column = Filled(new[] { 0.0, -0.0, 1 }, 0, new Shape(5, 1), dtype);
                foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                         {
                             ("1 / clip(x, 0, 2) + y", 1 / (NDExpr.Clip(x, 0, 2) * 4) + y, () => 1 / (np.clip(x, 0, 2) * 4) + y),
                             ("copysign(1, clip(x, k * 2, 5))", NDExpr.CopySign(1, NDExpr.Clip(x, NDExpr.Arr(k) * 2, 5)), () => np.copysign(1, np.clip(x, (k * 2).astype(dtype), 5))),
                             ("clip(x * 1, y, 100) - x", NDExpr.Clip((NDExpr)x * 1, y, 100) - x, () => np.clip(x * 1, y, 100) - x),
                             ("copysign(1, clip(x, column, 5))", NDExpr.CopySign(1, NDExpr.Clip(x, column, 5)), () => np.copysign(1, np.clip(x, column, 5))),
                             ("where(clip(x, 0, 1) > 0, x, y)", NDExpr.Where(NDExpr.Clip(x, 0, 1) > 0, x, y), () => np.where(np.clip(x, 0, 1) > 0, x, y)),
                             ("clip(x > 0, false, y > 0)", NDExpr.Clip((NDExpr)x > 0, false, (NDExpr)y > 0), () => np.clip(x > 0, false, y > 0)),
                             ("clip(clip(x, -1, 1), 0, null) * 3", NDExpr.Clip(NDExpr.Clip(x, -1, 1), 0) * 3, () => np.clip(np.clip(x, -1, 1), 0, null) * 3),
                         })
                {
                    NDEvaluateSharedNodeTests.Text(np.evaluate(tree), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(statements(), anyNaN: true), "{0}, {1}", what, dtype);
                    NDExpr large = tree * 1.0;
                    var sum = statements() * 1.0;
                    for (int i = 0; i < 50; i++)
                    {
                        large = large * 0.5 + y;
                        sum = sum * 0.5 + y;
                    }

                    NDEvaluateSharedNodeTests.Text(np.evaluate(large), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(sum, anyNaN: true),
                        "{0} in a large tree, {1}", what, dtype);
                }

                Same(np.evaluate(NDExpr.Sum(NDExpr.Clip(y, column, 5), 0)), np.sum(np.clip(y, column, 5), 0), $"sum(clip(y, column, 5), 0), {dtype}");
                Same(np.evaluate(NDExpr.Mean(NDExpr.Clip(y, 0, 5))), np.mean(np.clip(y, 0, 5)), $"mean(clip(y, 0, 5)), {dtype}");
            }

            // A NaN bound that stands still fills the array with itself, sign and payload; the lower one's first.
            var values = Filled(Clipped, 0, new Shape(21), NPTypeCode.Double);
            NDArray nan = np.array(double.NaN), other = np.array(BitConverter.Int64BitsToDouble(0x7FF8000000000ABC));
            foreach (var (lo, hi) in new[] { (nan, np.array(1.0)), (np.array(-1.0), other), (nan, other), (other, nan) })
                Same(np.evaluate(NDExpr.Clip(values, lo, hi)), np.clip(values, lo, hi), "a NaN bound");
            Same(np.evaluate(NDExpr.Clip(values, double.NaN, 1)), np.clip(values, double.NaN, 1), "a NaN literal");
        }

        /// <summary>
        ///     The dtype of a clip over every pair of bounds' dtypes is one promotion over the three operands, literals among them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another dtype.</exception>
        /// <remarks><c>np.result_type</c> is the reference: it is NumPy's own sequence promotion, compared with NumPy over every
        ///     triple.</remarks>
        [NDScoped]
        [TestMethod]
        public void Clip_HasOneDtypeOverItsThreeOperands()
        {
            using var scope = new AssertionScope();
            var dtypes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64,
                NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex,
            };
            var arrays = dtypes.ToDictionary(t => t, t => np.ones(new Shape(2), t));
            foreach (var a in dtypes)
            foreach (var b in dtypes)
            {
                foreach (var c in dtypes)
                    np.evaluate(NDExpr.Clip(arrays[a], arrays[b], arrays[c])).typecode.Should().Be(np.result_type(arrays[a].dtype, arrays[b].dtype, arrays[c].dtype).typecode,
                        "np.clip({0}, {1}, {2})", a, b, c);

                // A literal adopts what the arrays make together: the float one lifts integers to float64 and leaves float16 alone.
                var both = np.result_type(arrays[a].dtype, arrays[b].dtype).typecode;
                np.evaluate(NDExpr.Clip(arrays[a], arrays[b], 1)).typecode.Should().Be(both == NPTypeCode.Boolean ? NPTypeCode.Int64 : both, "np.clip({0}, {1}, 1)", a, b);
                np.evaluate(NDExpr.Clip(arrays[a], 0.5, arrays[b])).typecode.Should().Be(
                    both is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Complex ? both : NPTypeCode.Double, "np.clip({0}, 0.5, {1})", a, b);
                // The first operand is an array to np.clip, a literal one too.
                np.evaluate(NDExpr.Clip(5, arrays[a], arrays[b])).typecode.Should().Be(np.result_type(NPTypeCode.Int64, both), "np.clip(5, {0}, {1})", a, b);
            }
        }

        // ---------------------------------------------------------------------
        // Whole expressions
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Random expressions of powers, clips and arithmetic over operands of every shape that broadcasts into the result, in
        ///     several layouts: exponents and bounds are computed from columns, rows, single elements and whole arrays, so that some
        ///     stand still, some move, and some nodes of one tree do the one while others do the other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an expression that computes other values than
        ///     its statements.</exception>
        /// <remarks>
        ///     The statements are np.power, np.clip and the operators, one after the other, over the arrays the ones before them
        ///     made; the fused evaluation makes none and has to know how those arrays would lie in memory. Every value the steps can
        ///     change is one that shows: roots of negative zeros and infinities, ties of zeros.
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void RandomExpressions_RunNumPysLoops()
        {
            var rng = new System.Random(20261223);
            using var scope = new AssertionScope();
            int settled = 0;
            for (int round = 0; round < 400; round++)
            {
                var dtype = rng.Next(2) == 0 ? NPTypeCode.Double : NPTypeCode.Single;
                var dims = round % 40 == 0 ? new long[] { 2, 4200 } : rng.Next(3) switch { 0 => new long[] { 6, 8 }, 1 => new long[] { 9 }, _ => new long[] { 3, 4, 5 } };
                var shapes = ShapesInto(dims).Append(Array.Empty<long>()).ToArray();
                NDArray Operand(double[] values)
                {
                    var own = rng.Next(3) == 0 ? dims : shapes[rng.Next(shapes.Length)];
                    var a = Laid(Filled(values, rng.Next(values.Length), new Shape(own), dtype), Layouts[rng.Next(Layouts.Length)]);
                    return rng.Next(8) == 0 && own.Length == dims.Length ? np.broadcast_to(a, new Shape(dims)) : a;
                }

                // Each node as the array its statement gives and as the expression; later nodes read earlier ones.
                var nodes = new List<(NDArray Array, NDExpr Tree, string Text)>();
                void Add(NDArray array, NDExpr tree, string text) => nodes.Add((array, tree, text));
                for (int i = 0; i < 3; i++)
                    if (Operand(i == 0 ? Bases : i == 1 ? new[] { 0.5, 2, -1 } : new[] { 0.0, -0.0, 1, 2 }) is var leaf)
                        Add(leaf, leaf, $"[{string.Join(",", leaf.shape)}]");
                (NDArray Array, NDExpr Tree, string Text) Any() => nodes[rng.Next(nodes.Count)];
                for (int step = rng.Next(2, 7); step > 0; step--)
                {
                    // Exponents and bounds come from the second and third operand every other time: those have the values that show.
                    var (a, b, c) = (Any(), rng.Next(2) == 0 ? nodes[1] : Any(), rng.Next(2) == 0 ? nodes[2] : Any());
                    switch (rng.Next(7))
                    {
                        case 0:
                        case 1:
                            Add(np.power(a.Array, b.Array), NDExpr.Power(a.Tree, b.Tree), $"power({a.Text}, {b.Text})");
                            break;
                        case 2:
                        case 3:
                            Add(np.clip(a.Array, b.Array, c.Array), NDExpr.Clip(a.Tree, b.Tree, c.Tree), $"clip({a.Text}, {b.Text}, {c.Text})");
                            break;
                        case 4: Add(a.Array * b.Array, a.Tree * b.Tree, $"({a.Text} * {b.Text})"); break;
                        case 5: Add(np.power(a.Array, 0.5), NDExpr.Power(a.Tree, 0.5), $"power({a.Text}, 0.5)"); break;
                        default: Add(np.negative(a.Array), -a.Tree, $"-{a.Text}"); break;
                    }
                }

                var (array, tree, text) = nodes[^1];
                var fused = np.evaluate(tree);
                NDEvaluateSharedNodeTests.Text(fused, anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(array, anyNaN: true),
                    "round {0}, {1}: {2}", round, dtype, text);
                if (!ReferenceEquals(tree.GetProgram(null, out var inputs, out _).ForStepsOf(inputs, null, null), tree.GetProgram(null)))
                    settled++;
            }

            settled.Should().BeGreaterThan(30, "the sweep needs calls that take the other loop");
        }

        /// <summary>
        ///     The loop follows the memory order of values the expression computes itself. NumPy walks a column-major base down its
        ///     columns, so a row of exponents stands still beside it, although it moves beside a row-major one; and the base is an
        ///     array no kernel ever makes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception where a computed operand is taken for one of
        ///     another order.</exception>
        /// <remarks>The axis that runs in memory is longer than half of <c>np.getbufsize()</c>: NumPy copies a shorter one into
        ///     its buffer together with the exponents, which then move in every order.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheLoop_FollowsTheOrderOfComputedValues()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single })
            {
                NDArray x = Filled(Bases, 0, new Shape(4200, 3), dtype), cube = Filled(Bases, 2, new Shape(2, 2, 4200), dtype);
                NDArray row = Filled(new[] { 0.5, 2, -1 }, 0, new Shape(3), dtype), column = Filled(new[] { 0.5, 2 }, 0, new Shape(4200, 1), dtype);
                NDArray low = Filled(new[] { 0.0, -0.0 }, 0, new Shape(3), dtype), zeros = Filled(Clipped, 0, new Shape(4200, 3), dtype);
                foreach (var (order, b, z) in new[] { ("C", x, zeros), ("F", x.copy('F'), zeros.copy('F')) })
                {
                    Check($"(x * 1) ** row, {order}", NDExpr.Power((NDExpr)b * 1, row), () => np.power(b * 1, row));
                    Check($"(x * 1) ** -(-row), {order}", NDExpr.Power((NDExpr)b * 1, -(-(NDExpr)row)), () => np.power(b * 1, np.negative(np.negative(row))));
                    Check($"(x * 1) ** column, {order}", NDExpr.Power((NDExpr)b * 1, column), () => np.power(b * 1, column));
                    Check($"((x * 1) ** row) ** column, {order}", NDExpr.Power(NDExpr.Power((NDExpr)b * 1, row), column), () => np.power(np.power(b * 1, row), column));
                    Check($"clip(z * 1, low, low), {order}", NDExpr.Clip((NDExpr)z * 1, low, low), () => np.clip(z * 1, low, low));
                    Check($"sum((x * 1) ** row), {order}", NDExpr.Max(NDExpr.Power(NDExpr.Abs(b), row), 0), () => np.max(np.power(np.abs(b), row), 0));
                }

                // Three axes in an order that is neither: exponents that lack the axis NumPy walks innermost, the first, or another.
                var turned = np.transpose(cube, new[] { 2, 0, 1 });
                foreach (var shape in new[] { new Shape(4200, 2, 1), new Shape(4200, 1, 2), new Shape(1, 2, 2), new Shape(2, 1), new Shape(2) })
                {
                    var e = Filled(new[] { 0.5, 2, -1 }, 0, shape, dtype);
                    Check($"(turned * 1) ** ({string.Join(",", shape.dimensions)})", NDExpr.Power((NDExpr)turned * 1, e), () => np.power(turned * 1, e));
                }

                void Check(string what, NDExpr tree, Func<NDArray> statements)
                    => NDEvaluateSharedNodeTests.Text(np.evaluate(tree), anyNaN: true).Should().Be(NDEvaluateSharedNodeTests.Text(statements(), anyNaN: true), "{0}, {1}", what, dtype);
            }
        }

        // ---------------------------------------------------------------------
        // Values that read no array
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A delegate that reads no array is called once per evaluation, as the statement it stands for: over 0-d operands,
        ///     literals or nothing, alone, inside a formula, read twice, in a branch no element takes, as an exponent, in a
        ///     reduction, and in a tree of several kernels.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another number of calls or value.</exception>
        /// <remarks>NumPy evaluates <c>f(k)</c> before the arithmetic around it, whatever that does with it.</remarks>
        [NDScoped]
        [TestMethod]
        public void Delegate_ThatReadsNoArray_IsCalledOnce()
        {
            using var scope = new AssertionScope();
            var x = np.arange(100).astype(NPTypeCode.Double);
            var k = np.array(4.0);
            int calls = 0;
            double Next(double e) => e + ++calls;     // 5, 6, 7, ... for 4
            double Bare() => ++calls;
            NDExpr long_ = x;
            for (int i = 0; i < 40; i++)
                long_ = long_ * 0.5 + x;
            var longSum = np.evaluate(long_);
            var shared = NDExpr.Call<double, double>(Next, k);

            foreach (var (what, tree, expected, count) in new (string, NDExpr, Func<NDArray>, int)[]
                     {
                         ("x + f(k)", (NDExpr)x + NDExpr.Call<double, double>(Next, k), () => x + 5.0, 1),
                         ("x + f(4)", (NDExpr)x + NDExpr.Call<double, double>(Next, 4.0), () => x + 5.0, 1),
                         ("x + f()", (NDExpr)x + NDExpr.Call(Bare), () => x + 1.0, 1),
                         ("x * (f(k) * 2 + k)", (NDExpr)x * (NDExpr.Call<double, double>(Next, k) * 2 + k), () => x * 14.0, 1),
                         ("x * f(k) - f(k)", (NDExpr)x * NDExpr.Call<double, double>(Next, k) - NDExpr.Call<double, double>(Next, k), () => x * 5.0 - 6.0, 2),
                         ("v = f(k): x * v - v", (NDExpr)x * shared - shared, () => x * 5.0 - 5.0, 1),
                         ("where(x < 0, f(k), x)", NDExpr.Where((NDExpr)x < 0, NDExpr.Call<double, double>(Next, k), x), () => x, 1),
                         ("(x ** 0.5 by f(k - 4.5)) + 1", NDExpr.Power(x, NDExpr.Call<double, double>(Next, NDExpr.Arr(k) - 4.5)) + 1, () => np.sqrt(x) + 1, 1),
                         ("sum(x + f(k))", NDExpr.Sum((NDExpr)x + NDExpr.Call<double, double>(Next, k)), () => np.sum(x + 5.0), 1),
                         ("long + f(k)", long_ + NDExpr.Call<double, double>(Next, k), () => longSum + 5.0, 1),
                     })
            {
                calls = 0;
                var fused = np.evaluate(tree);
                calls.Should().Be(count, "{0}: every call stands for one number", what);
                Same(fused, expected(), what);
            }
        }

        /// <summary>
        ///     A power by one of the short exponents runs in vectors, across widths too, and a power by any other exponent leaves the
        ///     rest of its tree in vectors.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a tree without a vector plan.</exception>
        /// <remarks>What the timings rest on: x ** 2 through pow took 11 to 45 times as long as the product. Two widths in one kernel
        ///     need vectors of 256 bits, one width has them of any size.</remarks>
        [NDScoped]
        [TestMethod]
        public void PowersAndClips_HaveVectorBodies()
        {
            using var scope = new AssertionScope();
            bool wide = DirectILKernelGenerator.FusedMixedWidthAvailable, any = System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated;
            NDExpr x = NDExpr.Input(0), y = NDExpr.Input(1);
            foreach (var (what, tree, types, expected) in new (string, NDExpr, NPTypeCode[], bool)[]
                     {
                         ("f8 ** 2 * f8", NDExpr.Power(x, 2) * y, new[] { NPTypeCode.Double, NPTypeCode.Double }, any),
                         ("f4 ** 0.5 + f8", NDExpr.Power(x, 0.5) + y, new[] { NPTypeCode.Single, NPTypeCode.Double }, wide),
                         ("f8 ** f8 + f8", NDExpr.Power(x, y) + x, new[] { NPTypeCode.Double, NPTypeCode.Double }, any),
                         ("f8 ** 1.7 + f8", NDExpr.Power(x, 1.7) + y, new[] { NPTypeCode.Double, NPTypeCode.Double }, any),
                         ("i4 ** 2 - i4", NDExpr.Power(x, 2) - y, new[] { NPTypeCode.Int32, NPTypeCode.Int32 }, any),
                         ("i4 ** 3 - i4: an integer loop", NDExpr.Power(x, 3) - y, new[] { NPTypeCode.Int32, NPTypeCode.Int32 }, false),
                         ("f2 ** 2: one loop", NDExpr.Power(x, 2) + y, new[] { NPTypeCode.Half, NPTypeCode.Half }, false),
                         ("clip(f8, 0, 1) * f8", NDExpr.Clip(x, 0, 1) * y, new[] { NPTypeCode.Double, NPTypeCode.Double }, any),
                         ("clip(i2, -5, i2)", NDExpr.Clip(x, -5, y), new[] { NPTypeCode.Int16, NPTypeCode.Int16 }, any),
                     })
            {
                tree.ResolveNumPyTypes(types, out var nodeTypes);
                NDExprVectorPlan.TryPlan(tree, types, nodeTypes, out _, out _, out _).Should().Be(expected, "{0}", what);
            }
        }
    }
}
