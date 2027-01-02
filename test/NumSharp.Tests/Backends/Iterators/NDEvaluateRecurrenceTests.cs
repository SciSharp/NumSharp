using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>NDExpr.Scan</c>: elements that are computed from the one before them (NDExpr.Recurrences.cs).
    /// </summary>
    /// <remarks>NumPy has no such function. The reference is the loop it stands for, <c>prev = y[i] = body(prev, x[i])</c>, run here with
    ///     np.* over one step at a time, and in Python by block S6 of the oracle's <c>evaluate_statements.jsonl</c>.</remarks>
    [TestClass]
    public class NDEvaluateRecurrenceTests
    {
        /// <summary>Every dtype.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half,
            NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>Bodies, each written once: over an expression it builds the node, over arrays it computes a step.</summary>
        /// <remarks>Dynamic, so that one text is both: np.* over an <see cref="NDExpr"/> is the node of the function.</remarks>
        private static readonly (string Name, int Operands, Func<dynamic, dynamic[], dynamic> Of)[] Bodies =
        {
            ("a running total", 1, (p, x) => p + x[0]),
            ("a running product", 1, (p, x) => p * x[0]),
            ("the largest so far", 1, (p, x) => np.maximum(p, x[0])),
            ("a running average", 1, (p, x) => p * 0.75 + x[0] * 0.25),
            ("a counter that some elements reset", 1, (p, x) => np.where(np.greater(x[0], 1), p + 1, 0)),
            ("two operands", 2, (p, x) => p * x[0] + x[1]),
            ("the element before, read three times", 2, (p, x) => np.where(np.less(p, 3), p * 2, p) + x[1] * x[0]),
            ("the element before last in the text", 1, (p, x) => x[0] + 1 + p),
            ("one that needs no array", 1, (p, x) => np.where(np.less(p, 5), p + 1, x[0])),
            ("a comparison", 1, (p, x) => np.not_equal(p, np.greater(x[0], 1))),
            ("a tanh", 1, (p, x) => np.tanh(p * 0.5 + x[0])),
        };

        /// <summary>The dtype, the shape and the bytes of an array.</summary>
        /// <param name="r">The array.</param>
        /// <returns>The text; every NaN is one.</returns>
        private static string Text(NDArray r) => NDEvaluateSharedNodeTests.Text(r, anyNaN: true);

        /// <summary>
        ///     The loop: for each step along an axis the body over the step's elements, its result cast to the dtype of all results.
        /// </summary>
        /// <param name="body">The body over arrays.</param>
        /// <param name="init">What comes before the first step.</param>
        /// <param name="operands">The operands.</param>
        /// <param name="axis">The axis, or null for all elements in row-major order.</param>
        /// <param name="type">The dtype of the results.</param>
        /// <returns>The results.</returns>
        private static NDArray Loop(Func<dynamic, dynamic[], dynamic> body, NDArray init, NDArray[] operands, int? axis, NPTypeCode type)
        {
            var whole = np.broadcast_arrays(operands);
            if (axis is null)
                whole = Array.ConvertAll(whole, x => np.ravel(x));
            int nd = whole[0].ndim, along = axis is { } a ? (a < 0 ? a + nd : a) : 0;
            NDArray y = np.empty(new Shape(whole[0].shape), type), previous = null;
            if (init.size != 1)
                init = np.expand_dims(init, along - (nd - 1 - init.ndim) is var at && at >= 0 ? at : 0);   // a step has the axis, with one element
            for (long i = 0; i < y.shape[along]; i++)
            {
                string step = string.Join(",", Enumerable.Range(0, nd).Select(d => d == along ? FormattableString.Invariant($"{i}:{i + 1}") : ":"));
                NDArray before = previous ?? (init.size == 1 ? init.reshape(Enumerable.Repeat(1L, nd).ToArray()) : init).astype(type);
                NDArray result = body(before, Array.ConvertAll(whole, x => (dynamic)x[step]));
                previous = y[step];
                np.copyto(previous, result, "unsafe");
            }

            return y;
        }

        /// <summary>A scan and the loop it stands for.</summary>
        /// <param name="body">The body.</param>
        /// <param name="init">What comes before the first step.</param>
        /// <param name="operands">The operands.</param>
        /// <param name="axis">The axis, or null.</param>
        /// <param name="because">What is computed, for a failure's text.</param>
        /// <returns>The scan's result.</returns>
        private static NDArray Compare(Func<dynamic, dynamic[], dynamic> body, NDExpr init, NDArray[] operands, int? axis, string because)
        {
            NDExpr built = body(NDExpr.Prev, Array.ConvertAll(operands, x => (dynamic)(NDExpr)x));
            var y = np.evaluate(NDExpr.Scan(built, init, axis));
            Text(y).Should().Be(Text(Loop(body, np.evaluate(init), operands, axis, y.typecode)), because);
            return y;
        }

        /// <summary>Small numbers of a dtype, as an array of a shape.</summary>
        /// <param name="type">The dtype.</param>
        /// <param name="shape">The shape.</param>
        /// <param name="seed">Which numbers.</param>
        /// <returns>The array.</returns>
        private static NDArray Numbers(NPTypeCode type, long[] shape, int seed = 0)
        {
            long n = 1;
            foreach (long d in shape)
                n *= d;
            var small = np.mod(np.arange(n) * (7 + seed) + seed, 5) - (type.IsUnsigned() || type is NPTypeCode.Boolean or NPTypeCode.Char ? 0 : 2);
            var x = small.reshape(shape).astype(type);
            return type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex ? (x * 0.5).astype(type) : x;
        }

        /// <summary>
        ///     Every body over every dtype, along every axis and along none: each element has the bits of the loop's.
        /// </summary>
        /// <param name="type">The dtype of the operands.</param>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void EveryBody_IsTheLoop(NPTypeCode type)
        {
            using var scope = new AssertionScope();
            foreach (var shape in new[] { new long[] { 3, 4, 5 }, new long[] { 2, 12, 3 }, new long[] { 7, 9 }, new long[] { 40 } })
            {
                NDArray[] operands = { Numbers(type, shape), Numbers(type, shape, 1) };
                foreach (var (name, count, body) in Bodies)
                    for (int axis = -1; axis <= shape.Length; axis++)
                        foreach (bool first in new[] { false, true })
                        {
                            // (An int does not go into a loop over bools.)
                            int? along = axis == shape.Length ? null : axis;
                            NDExpr init = name == "a comparison" ? first : first ? 1 : 0;
                            Compare(body, init, operands[..count], along, $"{name} over {type}, ({string.Join(",", shape)}), axis {along}, init {init}");
                        }
            }
        }

        /// <summary>The dtypes, for the tests that run once for each.</summary>
        /// <returns>A row for each.</returns>
        public static IEnumerable<object[]> EveryDtype() => Dtypes.Select(type => new object[] { type });

        /// <summary>
        ///     Random operands in every memory order, stepped, reversed, transposed and broadcast against each other; init is a number, an
        ///     array for a step, one that broadcasts into it, or a view.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void RandomLayouts_AreTheLoop()
        {
            var rng = new System.Random(27);
            var seen = new Dictionary<string, int>();
            using var scope = new AssertionScope();
            for (int round = 0; round < 900; round++)
            {
                int nd = rng.Next(1, 5);
                var whole = Enumerable.Range(0, nd).Select(_ => (long)(rng.Next(4) == 0 ? rng.Next(8, 40) : rng.Next(1, 5))).ToArray();
                var type = Dtypes[rng.Next(Dtypes.Length)];
                var (name, count, body) = Bodies[rng.Next(Bodies.Length)];
                int? axis = rng.Next(4) == 0 ? null : rng.Next(-nd, nd);
                if (type == NPTypeCode.Decimal && name is "a running product" or "two operands" or "the element before, read three times")
                    continue;   // products that grow past the largest decimal

                NDArray Operand(long[] shape, NPTypeCode of)
                {
                    // Twice as long where it is stepped, and in the order in which its axes are to lie in memory.
                    var steps = shape.Select(_ => new[] { 1, 1, -1, 2, -2 }[rng.Next(5)]).ToArray();
                    var order = Enumerable.Range(0, shape.Length).OrderBy(_ => rng.Next(rng.Next(2) == 0 ? 1 : 100)).ToArray();
                    var buffer = Numbers(of, order.Select(d => shape[d] * System.Math.Abs(steps[d])).ToArray(), rng.Next(4));
                    var view = shape.Length < 2 ? buffer : np.transpose(buffer, order.Select((_, d) => Array.IndexOf(order, d)).ToArray());
                    return shape.Length == 0 ? view : view[string.Join(",", steps.Select(step => step == 1 ? ":" : FormattableString.Invariant($"::{step}")))];
                }

                long[] Broadcast(long[] shape) => shape.Select(d => rng.Next(4) == 0 ? 1 : d).ToArray()[(rng.Next(3) == 0 ? rng.Next(shape.Length + 1) : 0)..];

                // One of them has the whole shape.
                var operands = Enumerable.Range(0, count).Select(_ => Operand(Broadcast(whole), type)).ToArray();
                operands[rng.Next(count)] = Operand(whole, type);
                NDExpr init = name == "a comparison" ? rng.Next(2) == 0 : rng.Next(2);
                if (axis is { } along && nd > 1 && rng.Next(2) == 0)
                    init = Operand(Broadcast(whole.Where((_, d) => d != (along < 0 ? along + nd : along)).ToArray()), name == "a comparison" ? NPTypeCode.Boolean : type);
                string what = $"{name} over {type}: {string.Join(" and ", operands.Select(x => $"({string.Join(",", x.shape)}) in steps of {string.Join(",", x.strides)}"))}, axis {axis}, init {init}";
                var y = Compare(body, init, operands, axis, what);
                if (axis is not null)
                {
                    // The memory order of a ufunc over the same operands (an axis of one element has no order).
                    var like = np.logical_or(operands[0], operands[^1]);
                    y.strides.Where((_, d) => y.shape[d] != 1).Select(step => step / y.dtypesize).Should().Equal(like.strides.Where((_, d) => y.shape[d] != 1).Select(step => step / like.dtypesize), what);
                }

                seen[name] = seen.GetValueOrDefault(name) + 1;
            }

            seen.Count.Should().Be(Bodies.Length);
        }

        /// <summary>
        ///     The dtype is the one the loop settles at: a C# number for init has none of its own, an array has, and what the body computes is
        ///     never narrowed.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Dtype_IsWhereTheLoopSettles()
        {
            // The results have another dtype than the first element: a complex number and a decimal have a float64 magnitude, two decimals a decimal.
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Abs(NDExpr.Prev + np.array(new[] { 1m, 2m })), np.array(new Complex(0, 1)))))).Should().Throw<TypeError>().WithMessage("NDExpr.Scan computes decimal, and its init, complex128,*");

            NDArray f4 = np.array(new[] { 1f, 2f }), i4 = np.array(new[] { 1, 2 }), i1 = np.array(new sbyte[] { 1, 2 }), b = np.array(new[] { true, false }), f8 = np.array(new[] { 0.5, 2 });
            NDExpr prev = NDExpr.Prev;
            using var scope = new AssertionScope();
            foreach (var (what, scan, type, values) in new (string, NDExpr, DType, double[])[]
                     {
                         ("float32 numbers and Python's", NDExpr.Scan(prev * 0.5 + f4, 0), np.float32, new[] { 1, 2.5 }),
                         ("a number for init is no float64", NDExpr.Scan(prev * 0.5 + f4, 4.0), np.float32, new[] { 3, 3.5 }),
                         ("a 0-d float64 is", NDExpr.Scan(prev * 0.5 + f4, np.array(4.0)), np.float64, new[] { 3, 3.5 }),
                         ("int32 stays, where np.cumsum widens", NDExpr.Scan(prev + i4, 0), np.int32, new double[] { 1, 3 }),
                         ("a float for init of ints", NDExpr.Scan(prev + i4, 0.5), np.float64, new[] { 1.5, 3.5 }),
                         ("ints beside a float number", NDExpr.Scan(prev * 0.5 + i1, 0), np.float64, new[] { 1, 2.5 }),
                         ("Python's int beside bools", NDExpr.Scan(prev + b, 0), np.int64, new double[] { 1, 1 }),
                         ("a bool for init", NDExpr.Scan(prev ^ b, true), np.bool_, new double[] { 0, 0 }),
                         ("two steps to settle", NDExpr.Scan(NDExpr.Where(NDExpr.Equal(prev, 0), i1, prev * 0.5), 0), np.float64, new[] { 1, 0.5 }),
                         ("numbers alone", NDExpr.Scan(NDExpr.Where((NDExpr)f8 > 1, prev + 1, 0), 0), np.int64, new double[] { 0, 1 }),
                         ("a cast in the body", NDExpr.Scan(NDExpr.Cast(prev + f8, np.int16), 0), np.int16, new double[] { 0, 2 }),
                         ("init is cast to it", NDExpr.Scan(prev + f4, np.array((sbyte)3)), np.float32, new double[] { 4, 6 }),
                         ("complex numbers", NDExpr.Scan(prev * Complex.ImaginaryOne + f4, 0), DType.Complex64, null),
                         ("a cast of a number", NDExpr.Scan(NDExpr.Cast(prev, np.float64) + f4, 0), np.float64, new double[] { 1, 3 }),
                         ("a delegate's value", NDExpr.Scan(NDExpr.Call((double p) => p / 2, prev) + f4, 1), np.float64, new[] { 1.5, 2.75 }),
                         ("the magnitude of one", NDExpr.Scan(NDExpr.Abs(prev + f8), np.array(new Complex(0, 1))), null, null),
                     })
            {
                if (type is null)
                {
                    // The first element would read a complex number and the others a float64, which it does not go into.
                    ((Action)(() => np.evaluate(scan))).Should().Throw<TypeError>(what).WithMessage("NDExpr.Scan computes float64, and its init, complex128, does not go into that according to the rule 'same_kind'.*");
                    continue;
                }

                var y = np.evaluate(scan);
                y.dtype.Should().Be(type, what);
                scan.GetProgram(null).ResultType.Should().Be(y.typecode, "it was announced, {0}", what);
                if (values is not null)
                    y.astype(np.float64).ToArray<double>().Should().Equal(values, what);
                else if (type == DType.Complex64)
                    y.ToArray<Complex64>().Should().Equal(new Complex64(1f, 0f), new Complex64(2f, 1f));
            }
        }

        /// <summary>One expression over operands of other dtypes, one after the other, and what its loop reads: an array that the body names twice
        ///     is one operand.</summary>
        [NDScoped]
        [TestMethod]
        public void Operands_AreTheCalls()
        {
            NDExpr given = NDExpr.Input(0), scan = NDExpr.Scan(NDExpr.Prev * given + given, 0);
            using var scope = new AssertionScope();
            foreach (var type in new[] { np.float32, np.int32, np.float64, np.int32, np.float32, np.complex128 })
            {
                var y = np.evaluate(scan, new[] { np.array(new[] { 1, 2, 3 }).astype(type) });
                y.dtype.Should().Be(type);
                y.astype(np.float64).ToArray<double>().Should().Equal(new double[] { 1, 4, 15 }, "over {0}", type);
            }

            NDArray x = np.arange(3.0);
            ((ArrayFunctionNode)scan).OperandCount.Should().Be(2, "the array and init");
            ((ArrayFunctionNode)NDExpr.Scan(NDExpr.Prev * x + (NDExpr)x * x - np.arange(3.0), x["0"])).OperandCount.Should().Be(3);
        }

        /// <summary>A scan inside expressions, reductions and scans, and what they are inside of a scan; with np.evaluate's keywords.</summary>
        [NDScoped]
        [TestMethod]
        public void PartsOfAnExpression()
        {
            NDArray x = Numbers(NPTypeCode.Double, new long[] { 4, 30 }), total = np.cumsum(x, 1), mask = x > 0;
            NDExpr X = x, scan = NDExpr.Scan(NDExpr.Prev + X, 0, 1);
            using var scope = new AssertionScope();
            foreach (var (what, expression, expected) in new (string, NDExpr, NDArray)[]
                     {
                         ("by itself", scan, total), ("in an expression", scan * 2 - X, total * 2 - x), ("reduced", NDExpr.Max(NDExpr.Abs(scan), 0), np.max(np.abs(total), 0)), ("reduced whole", NDExpr.Sum(scan), np.sum(total)),
                         ("read twice", scan * scan, total * total), ("of a scan", NDExpr.Scan(NDExpr.Prev + scan, 0, 1), np.cumsum(total, 1)), ("beside a scan", scan - NDExpr.Scan(NDExpr.Prev + X, 0, 0), total - np.cumsum(x, 0)),
                         ("over a computed operand", NDExpr.Scan(NDExpr.Prev + (X * 2 - 1), 0, 1), np.cumsum(x * 2 - 1, 1)),
                         ("over a reduction", NDExpr.Scan(NDExpr.Prev + (X - NDExpr.Mean(X, 1, keepdims: true)), 0, 1), np.cumsum(x - np.mean(x, 1, keepdims: true), 1)),
                         ("over a function of whole arrays", NDExpr.Scan(NDExpr.Prev + NDExpr.CumSum(X, 1), 0, 1), np.cumsum(total, 1)), ("over an fmax", NDExpr.Scan(NDExpr.FMax(NDExpr.Prev, X), -9, 1), Loop((p, o) => np.maximum(p, o[0]), -9, new[] { x }, 1, NPTypeCode.Double)),
                         ("init from a reduction", NDExpr.Scan(NDExpr.Prev + X, NDExpr.Mean(X, 1), 1), np.cumsum(x, 1) + np.mean(x, 1, keepdims: true)),
                     })
                Text(np.evaluate(expression)).Should().Be(Text(expected), what);

            // The keywords, a handle, a list of operands and several expressions.
            NDArray into = np.zeros(new Shape(4, 30)), single = np.empty(new Shape(4, 30), np.float32), some = np.full(new Shape(4, 30), 7.0);
            np.evaluate(scan, @out: into).Should().BeSameAs(into);
            Text(into).Should().Be(Text(total));
            Text(np.evaluate(scan, @out: single)).Should().Be(Text(total.astype(np.float32)));
            np.evaluate(scan, @out: some, where: mask);
            Text(some).Should().Be(Text(np.where(mask, total, 7.0)));
            Text(np.evaluate(scan, dtype: np.float32)).Should().Be(Text(total.astype(np.float32)));
            np.evaluate(scan, order: 'F').Shape.IsFContiguous.Should().BeTrue();
            var handle = scan.Compile();
            Text(handle.Evaluate()).Should().Be(Text(total));
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev * 0.5 + NDExpr.Input(0) * NDExpr.Input(0), NDExpr.Input(1), 0), new[] { x, np.ones(30) })).Should().Be(Text(Loop((p, o) => p * 0.5 + o[0] * o[0], np.ones(30), new[] { x }, 0, NPTypeCode.Double)));
            var positional = NDExpr.Scan(NDExpr.Prev + NDExpr.Input(0), 0, 1).Compile(np.float64);
            Text(positional.Evaluate(new[] { x })).Should().Be(Text(total));
            Text(positional.Evaluate(new[] { x * 3 })).Should().Be(Text(np.cumsum(x * 3, 1)));
            var (first, second) = np.evaluate((scan, scan + X));
            (Text(first), Text(second)).Should().Be((Text(total), Text(total + x)));

            // In place, the result over the operand it reads.
            NDArray own = x.copy();
            np.evaluate(NDExpr.Scan(NDExpr.Prev + own, 0, 1), @out: own);
            Text(own).Should().Be(Text(total));
        }

        /// <summary>
        ///     The kernel calls, which say how a scan goes through memory: rows that lie in one piece are one call, along another axis than the
        ///     innermost every step is one, a few elements side by side are computed row by row, and a wide step in tiles.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void RowsAndSteps_AreChosenByTheShape()
        {
            long Calls(NDArray x, int? axis)
            {
                var scan = NDExpr.Scan(NDExpr.Prev + (NDExpr)x, 0, axis);
                long before = NDExpr.ScanCalls;
                np.evaluate(scan);
                return NDExpr.ScanCalls - before;
            }

            NDArray wide = np.zeros(new Shape(20, 1000)), cube = np.zeros(new Shape(6, 50, 10)), thin = np.zeros(new Shape(1000, 3)), few = np.zeros(new Shape(300, 4));
            using var scope = new AssertionScope();
            Calls(np.zeros(1000), 0).Should().Be(1, "one row");
            Calls(wide, 1).Should().Be(20, "a call for each row");
            Calls(wide, 0).Should().Be(20, "a call for each step");
            Calls(wide.T, 0).Should().Be(20, "rows, which lie side by side in the transposed one");
            Calls(wide.T, 1).Should().Be(20, "steps");
            Calls(wide["::-1, ::2"], 0).Should().Be(20, "steps in a view");
            Calls(wide, null).Should().Be(1, "all elements are one row in memory");
            Calls(wide[":, ::2"], null).Should().Be(1, "in even steps too");
            Calls(wide[":, :500"], null).Should().Be(20, "as many rows as there are pieces");
            Calls(cube, 0).Should().Be(6, "a step is one piece of 500");
            Calls(cube, 1).Should().Be(6 * 50, "a step is 10 beside each other, in 6 pieces");
            Calls(cube, 2).Should().Be(6 * 50);
            Calls(thin, 1).Should().Be(3, "three steps of a thousand rows cost less than a thousand calls");
            Calls(few, 0).Should().Be(4, "four rows of 300, short enough to stay in the cache: too few beside each other for a step");
            Calls(np.zeros(new Shape(3000, 4)), 0).Should().Be(4 * 8, "in stretches of 384, or each row would fetch the others' memory again");
            Calls(np.zeros(new Shape(5, 100000)), 0).Should().Be(5 * 98, "a step in tiles of 1024 elements, which stay in the first-level cache until the next one");
            Calls(np.zeros(new Shape(0, 5)), 0).Should().Be(0, "nothing to compute");
        }

        /// <summary>
        ///     The numbers and the delegates of a body are the caller's: formulas that differ in them alone share their programs, and each is
        ///     computed with its own.
        /// </summary>
        [DoNotParallelize]
        [NDScoped]
        [TestMethod]
        public void NumbersAndDelegates_AreNoPartOfAProgram()
        {
            NDArray x = np.arange(12.0) % 5;
            NDArray Average(double k, int? axis) => np.evaluate(NDExpr.Scan((1 - k) * NDExpr.Prev + k * (NDExpr)x, k, axis) * k);
            NDArray Called(double k) => np.evaluate(NDExpr.Scan(NDExpr.Call((double p, double v) => p * k + v, NDExpr.Prev, x), 0));
            Average(0.3, null);
            Average(0.3, 0);
            Called(0.3);
            long misses = NDExprProgramCache.Misses;
            using var scope = new AssertionScope();
            for (int i = 1; i <= 60; i++)
            {
                double k = (i + 0.25) / 64;   // (0.5 would belong to the formula)
                Text(Average(k, null)).Should().Be(Text(Loop((p, o) => p * (1 - k) + o[0] * k, k, new[] { x }, null, NPTypeCode.Double) * k), "k = {0}", k);
                Text(Average(k, 0)).Should().Be(Text(Average(k, null)));
                Text(Called(k)).Should().Be(Text(Loop((p, o) => p * k + o[0], 0, new[] { x }, null, NPTypeCode.Double)), "k = {0}", k);
            }

            NDExprProgramCache.Misses.Should().Be(misses, "every formula finds the programs of the first");

            // Two of one form in one expression: each has its own numbers.
            NDExpr Of(double k) => NDExpr.Scan(k * NDExpr.Prev + x, 0);
            Text(np.evaluate(Of(0.25) - Of(0.75))).Should().Be(Text(np.evaluate(Of(0.25)) - np.evaluate(Of(0.75))));
            var twice = Of(0.375);
            Text(np.evaluate(twice - twice)).Should().Be(Text(np.zeros(12)));
        }

        /// <summary>A program outlives the expression it was built from, and keeps nothing of the body's: what a delegate has captured can
        ///     go.</summary>
        [TestMethod]
        public void Programs_KeepNothingOfTheCallers()
        {
            var captured = Evaluate();
            for (int i = 0; i < 20 && captured.IsAlive; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            captured.IsAlive.Should().BeFalse();

            // In a method of its own, whose locals are gone when it has returned.
            [MethodImpl(MethodImplOptions.NoInlining)]
            static WeakReference Evaluate()
            {
                var large = new byte[1000];
                using var x = np.arange(4.0);
                using var y = np.evaluate(NDExpr.Scan(NDExpr.Call((double p, double v) => p + v + large.Length, NDExpr.Prev, x), 0) * 2.5);
                ((double)y[3]).Should().Be(2.5 * (4 * 1000 + 6));
                return new WeakReference(large);
            }
        }

        /// <summary>A delegate is called as the loop would call it: once for each element, a step of all rows before the next one.</summary>
        [NDScoped]
        [TestMethod]
        public void Delegates_AreCalledInTheLoopsOrder()
        {
            NDArray x = np.arange(40.0).reshape(4, 10);
            using var scope = new AssertionScope();
            foreach (bool hasStatement in new[] { false, true })
            foreach (var (what, operand, axis) in new (string, NDArray, int?)[] { ("all", x, null), ("rows", x, 1), ("steps", x, 0), ("narrow steps", x[":, :3"], 0), ("a transposed one", x.T, 0), ("one row", x["1"], 0) })
            {
                var calls = new List<(double Before, double Value)>();
                var call = NDExpr.Call((double p, double v) => { calls.Add((p, v)); return p + v; }, NDExpr.Prev, operand);
                // An fmax over whole steps is a loop of its own (NDExpr.Statements.cs), so such a body has no kernel for a step and goes one
                // element at a time: still in the loop's order.
                var y = np.evaluate(NDExpr.Scan(hasStatement ? NDExpr.FMax(call, -1e300) : call, 100, axis));
                Text(y).Should().Be(Text(Loop((p, o) => p + o[0], 100.0, new[] { operand }, axis, NPTypeCode.Double)), what);
                calls.Should().HaveCount((int)operand.size, "once for each, {0}", what);

                // The steps in their order; within one the order is that of the memory, as for any delegate.
                int along = axis ?? 0;
                NDArray first = axis is null ? np.ravel(operand) : operand, before = np.concatenate(new[] { np.full_like(first.take(new[] { 0 }, along), 100.0), y }, along);
                long width = first.size / first.shape[along];
                for (long i = 0; i < first.shape[along]; i++)
                {
                    var step = calls.Skip((int)(i * width)).Take((int)width).OrderBy(call => call.Value).ToArray();
                    var values = np.sort(np.ravel(first.take(new[] { (int)i }, along))).ToArray<double>();
                    step.Select(call => call.Value).Should().Equal(values, "step {0} of {1}", i, what);
                    step.Select(call => call.Before).OrderBy(p => p).Should().Equal(np.sort(np.ravel(before.take(new[] { (int)i }, along))).ToArray<double>(), "what came before step {0} of {1}", i, what);
                }
            }

            // One that does not read the element before is a statement of its own, called once for each element of what it reads.
            int count = 0;
            var once = np.evaluate(NDExpr.Scan(NDExpr.Prev + NDExpr.Call((double v) => { count++; return v * 2; }, x["0"]) + 0 * (NDExpr)x, np.zeros(4), 1));
            Text(once).Should().Be(Text(np.cumsum(np.broadcast_to(x["0"] * 2, new Shape(4, 10)), 1)));
            count.Should().Be(10);
        }

        /// <summary>What is refused, and when: a body without the element before when it is built, dtypes and shapes when it runs.</summary>
        /// <exception cref="FormatException">Never: a delegate of the test throws it, and the test expects it.</exception>
        [NDScoped]
        [TestMethod]
        public void Refusals()
        {
            NDArray x = np.arange(6.0).reshape(2, 3), words = np.array(new[] { "a", "b" });
            NDExpr X = x, prev = NDExpr.Prev;
            using var scope = new AssertionScope();
            ((Action)(() => NDExpr.Scan(null, 0))).Should().Throw<ArgumentNullException>();
            ((Action)(() => NDExpr.Scan(prev + X, null))).Should().Throw<ArgumentNullException>();
            ((Action)(() => NDExpr.Scan(X * 2, 0))).Should().Throw<ArgumentException>().WithMessage("The body of a scan reads NDExpr.Prev, the element before.*");
            foreach (var reduces in new Func<NDExpr>[] { () => NDExpr.Sum(prev) + X, () => NDExpr.CumSum(prev + X), () => X + NDExpr.Average(prev * X, weights: X), () => NDExpr.Scan(prev + X, prev) + prev, () => prev + NDExpr.StrLen(prev) })
                ((Action)(() => NDExpr.Scan(reduces(), 0))).Should().Throw<ArgumentException>().WithMessage("NDExpr.Prev is one element: a reduction, a shift or another function over whole arrays cannot read it.*");
            foreach (var outside in new[] { prev, prev + X, NDExpr.Sum(X * prev), NDExpr.Scan(prev + X, 0) + prev, NDExpr.Scan(prev + X, prev) })
                ((Action)(() => np.evaluate(outside))).Should().Throw<InvalidOperationException>().WithMessage("NDExpr.Prev is the element before, which only the body of NDExpr.Scan has.");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + X, 0, 2)))).Should().Throw<AxisError>().WithMessage("axis 2 is out of bounds for array of dimension 2*");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + X, 0, -3)))).Should().Throw<AxisError>();
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + X, np.zeros(2), 0)))).Should().Throw<Exception>("a step along axis 0 has three elements").WithMessage("could not broadcast input array from shape (2,) into shape (3,)");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + X, np.zeros(3))))).Should().Throw<Exception>("without an axis there is one row").WithMessage("could not broadcast input array from shape (3,) into shape ()");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev * X + np.zeros(2), 0)))).Should().Throw<IncorrectShapeException>().WithMessage("operands could not be broadcast together with shapes (2,3) (2,)*");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev & X, 0)))).Should().Throw<TypeError>().WithMessage("ufunc 'bitwise_and' not supported for the input types*");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + np.zeros(3, np.uint8), 300)))).Should().Throw<OverflowError>().WithMessage("Python integer 300 out of bounds for uint8");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Maximum(prev * 0, np.zeros(3, np.uint8)), 300)))).Should().Throw<OverflowError>("it does not go into the loop's dtype, though no statement reads it beside the array").WithMessage("Python integer 300 out of bounds for uint8");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + np.zeros(3, np.uint8) + 300, 0)))).Should().Throw<OverflowError>("the number is the caller's in the text too").WithMessage("Python integer 300 out of bounds for uint8");
            ((Action)(() => np.evaluate(2 * NDExpr.Scan(prev + np.zeros(3, np.uint8) + 300, 0) - 700.5))).Should().Throw<OverflowError>("not one of the formula around it").WithMessage("Python integer 300 out of bounds for uint8");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.NotEqual(prev, X > 1), 0)))).Should().Throw<TypeError>("5 is no bool").WithMessage("NDExpr.Scan computes bool, and its init, a number of dtype int64, does not go into that*");
            ((Action)(() => np.evaluate(NDExpr.Scan(prev + X, 0) + np.zeros(4)))).Should().Throw<IncorrectShapeException>("without an axis the result is one row").WithMessage("operands could not be broadcast together with shapes (6,) (4,)*");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Cast(prev + X, np.int32), 0.5)))).Should().Throw<TypeError>().WithMessage("NDExpr.Scan computes int32, and its init, a number of dtype float64, does not go into that*");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Where(NDExpr.Equal(words, "a"), prev + 1, 0), 0)))).Should().NotThrow("the comparison is a number");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Where(prev > 0, words, words), 0)))).Should().Throw<StringComputationNotSupportedException>();
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Power(prev, NDExpr.Cast(X, np.int64) - 4), 2)))).Should().Throw<ValueError>().WithMessage("Integers to negative integer powers are not allowed.");
            ((Action)(() => np.evaluate(NDExpr.Scan(NDExpr.Call((double p, double v) => v > 3 ? throw new FormatException("mine") : p + v, prev, X), 0)))).Should().Throw<FormatException>().WithMessage("mine");
            var gone = np.zeros(3);
            var over = NDExpr.Scan(prev + gone, 0);
            gone.Dispose();
            ((Action)(() => np.evaluate(over))).Should().Throw<ObjectDisposedException>();
        }

        /// <summary>Nothing to scan, one element, no array at all, and a body that is the element before alone.</summary>
        [NDScoped]
        [TestMethod]
        public void SmallAndEmpty()
        {
            using var scope = new AssertionScope();
            foreach (var shape in new[] { new long[] { 0 }, new long[] { 0, 3 }, new long[] { 3, 0 }, new long[] { 1 }, new long[] { 1, 1 }, new long[] { 2, 1, 1 } })
                foreach (int? axis in new int?[] { null, 0, -1 })
                    Compare((p, x) => p * 0.5 + x[0], 1, new[] { np.ones(new Shape(shape)) }, axis, $"({string.Join(",", shape)}), axis {axis}");
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev + 1, 5))).Should().Be(Text(np.array(new long[] { 6 })), "np.cumsum(5) is a row of one too");
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev + np.array(1.5), 5, 0))).Should().Be(Text(np.array(new[] { 6.5 })));
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev, 5))).Should().Be(Text(np.array(new long[] { 5 })));
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev + 0 * (NDExpr)np.zeros(new Shape(2, 3)), np.array(new[] { 7.0, 8, 9 }), 0))).Should().Be(Text(np.array(new[,] { { 7.0, 8, 9 }, { 7, 8, 9 } })));
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev + np.ones(3), np.array(new[,] { { 2.0 } })))).Should().Be(Text(np.array(new[] { 3.0, 4, 5 })), "one element is one element");
        }

        /// <summary>The scans of a matrix: along an axis a matrix, without one a row, as np.cumsum has it; a matrix by position too.</summary>
        [NDScoped]
        [TestMethod]
        public void Matrices_StayMatrices()
        {
            NDArray m = np.asmatrix(np.arange(6.0).reshape(2, 3)), plain = np.arange(6.0).reshape(2, 3);
            NDExpr scan = NDExpr.Scan(NDExpr.Prev + (NDExpr)m, 0, 1), given = NDExpr.Scan(NDExpr.Prev + NDExpr.Input(0), 0, 1);
            using var scope = new AssertionScope();
            foreach (var y in new[] { np.evaluate(scan), np.evaluate(given, new[] { m }), np.evaluate(scan * 1.0) })
            {
                y.Should().BeOfType<NDMatrix>();
                Text(y).Should().Be(Text(np.cumsum(plain, 1)));
            }

            var row = np.evaluate(NDExpr.Scan(NDExpr.Prev + (NDExpr)m, 0));
            row.Should().BeOfType<NDMatrix>();
            row.shape.Should().Equal(1, 6);
            // np.cumsum of a matrix is a row of two dimensions, which the scan then has an axis 1 of.
            var total = np.evaluate(NDExpr.Scan(NDExpr.Prev + NDExpr.CumSum(m), 0, 1));
            total.Should().BeOfType<NDMatrix>();
            Text(total).Should().Be(Text(np.cumsum(np.cumsum(plain)).reshape(1, 6)));
            np.evaluate(given, new[] { plain }).Should().NotBeOfType<NDMatrix>();
        }

        /// <summary>The text of a scan is the call that makes it: NumPy has no function that the text could name.</summary>
        [TestMethod]
        public void ToString_IsTheCall()
        {
            NDArray x = np.zeros(3), y = np.zeros(3);
            NDExpr X = x, Y = y;
            using var scope = new AssertionScope();
            NDExpr.Prev.ToString().Should().Be("NDExpr.Prev");
            NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * X, 0).ToString().Should().Be("NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * a0, 0)");
            (NDExpr.Scan(NDExpr.Maximum(Y, NDExpr.Prev) * X - Y, Y * 2, -1) + X).ToString().Should().Be("NDExpr.Scan(np.maximum(a0, NDExpr.Prev) * a1 - a0, a0 * 2, axis=-1) + a1");
            NDExpr.Scan(NDExpr.Prev + NDExpr.Mean(X * 2), NDExpr.Input(3)).ToString().Should().Be("NDExpr.Scan(NDExpr.Prev + np.mean(a0 * 2), in3)");
            NDExpr.Scan(NDExpr.Prev + NDExpr.Scan(NDExpr.Prev * X, 1), 0).ToString().Should().Be("NDExpr.Scan(NDExpr.Prev + NDExpr.Scan(NDExpr.Prev * a0, 1), 0)");
        }

        /// <summary>One expression on several threads at a time, and a body with thousands of nodes.</summary>
        /// <returns>The test.</returns>
        [TestMethod]
        public async Task ManyThreadsAndLargeBodies()
        {
            using var x = np.arange(2000.0) % 7;
            var scan = NDExpr.Scan(NDExpr.Call((double p, double v) => p * 0.5 + v, NDExpr.Prev, x) + 0.25, 0);
            string expected = Text(np.evaluate(scan));
            var texts = await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(() => Text(np.evaluate(scan)))));
            texts.Should().AllBe(expected);

            NDExpr body = NDExpr.Prev * 0.5;
            for (int i = 0; i < 3000; i++)
                body += x;
            using var y = np.evaluate(NDExpr.Scan(body, 0));
            double prev = 0;
            for (int i = 0; i < 2000; i++)
            {
                prev *= 0.5;
                for (int k = 0; k < 3000; k++)
                    prev += i % 7;
                ((double)y[i]).Should().Be(prev);
            }
        }
    }
}
