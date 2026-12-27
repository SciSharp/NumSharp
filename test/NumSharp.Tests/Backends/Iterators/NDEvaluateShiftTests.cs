using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>NDExpr.Shift</c>: formulas over neighbours (NDExpr.Shifts.cs).
    /// </summary>
    /// <remarks>
    ///     The reference is np.roll, which shifts alike and wraps around: <see cref="Rolled"/> computes a formula over whole arrays, notes
    ///     how far from its place it has read each operand, and cuts the result down to the places at which that was there. It knows nothing
    ///     of slices. The formulas one writes are compared with NumPy's slices besides, and block S6 of the oracle's
    ///     <c>evaluate_statements.jsonl</c> does that in Python.
    /// </remarks>
    [TestClass]
    public class NDEvaluateShiftTests
    {
        /// <summary>An array with what it was read from, for the reference.</summary>
        private sealed class Rolled
        {
            /// <summary>The elements, those that wrapped around included.</summary>
            internal readonly NDArray Value;

            /// <summary>Per operand that was read how many places back, along each axis: shifts on the way to it add up.</summary>
            private readonly long[][] _back;

            /// <summary>Stores the two.</summary>
            /// <param name="value">The elements.</param>
            /// <param name="back">How far back each operand was read; null for an operand itself.</param>
            internal Rolled(NDArray value, long[][] back = null)
            {
                Value = value;
                _back = back ?? new[] { new long[value.ndim] };
            }

            /// <summary>The places along an axis at which every operand has an element.</summary>
            /// <param name="axis">The axis.</param>
            /// <returns>Per place whether it is one.</returns>
            internal bool[] Exists(int axis) => Enumerable.Range(0, (int)Value.shape[axis]).Select(i => _back.All(back => i - back[axis] >= 0 && i - back[axis] < Value.shape[axis])).ToArray();

            /// <summary>The elements some places further on.</summary>
            /// <param name="by">How many places.</param>
            /// <param name="axis">The axis.</param>
            /// <returns>The elements, those that wrapped around among them.</returns>
            internal Rolled Shift(long by, int axis)
            {
                axis = axis < 0 ? axis + Value.ndim : axis;
                return new Rolled(np.roll(Value, (int)(by % System.Math.Max(Value.shape[axis], 1)), axis), _back.Select(back => back.Select((far, d) => d == axis ? far + by : far).ToArray()).ToArray());
            }

            /// <summary>An operation on two operands.</summary>
            /// <param name="other">The other one: another of these, an array, or a number.</param>
            /// <param name="operation">The operation over arrays, whose first argument is this one.</param>
            /// <returns>The result, which has read what both have.</returns>
            /// <exception cref="NotSupportedException">The other one is none of these: a formula of the tests has a new kind of
            ///     operand.</exception>
            private Rolled With(object other, Func<NDArray, NDArray, NDArray> operation)
            {
                if (other is not Rolled right)
                    return new Rolled(operation(Value, other switch { NDArray a => a, int i => i, double d => d, _ => throw new NotSupportedException($"{other}") }), _back);
                return new Rolled(operation(Value, right.Value), _back.Concat(right._back).ToArray());
            }

            /// <summary>The sum.</summary>
            /// <param name="a">The first operand.</param><param name="b">The second.</param><returns>The result.</returns>
            public static Rolled operator +(Rolled a, object b) => a.With(b, (x, y) => x + y);

            /// <summary>The difference.</summary>
            /// <param name="a">The first operand.</param><param name="b">The second.</param><returns>The result.</returns>
            public static Rolled operator -(Rolled a, object b) => a.With(b, (x, y) => x - y);

            /// <summary>The product.</summary>
            /// <param name="a">The first operand.</param><param name="b">The second.</param><returns>The result.</returns>
            public static Rolled operator *(Rolled a, object b) => a.With(b, (x, y) => x * y);

            /// <summary>What is left when every place is cut away at which something is missing.</summary>
            /// <returns>The elements.</returns>
            internal NDArray Cut()
            {
                // The places that are left along an axis follow each other.
                return Value[string.Join(", ", Enumerable.Range(0, Value.ndim).Select(Exists).Select(along => (First: System.Math.Max(Array.IndexOf(along, true), 0), Count: along.Count(there => there))).Select(left => FormattableString.Invariant($"{left.First}:{left.First + left.Count}")))];
            }
        }

        /// <summary>A shift of an expression or of the reference, for formulas that are written once for both.</summary>
        /// <param name="x">What is shifted.</param>
        /// <param name="by">How many places.</param>
        /// <param name="axis">The axis.</param>
        /// <returns>The node, or the reference's array.</returns>
        private static dynamic Shift(dynamic x, long by, int axis = -1) => x is Rolled rolled ? rolled.Shift(by, axis) : NDExpr.Shift((NDExpr)x, by, axis);

        /// <summary>The dtype, the shape and the bytes of an array.</summary>
        /// <param name="r">The array.</param>
        /// <returns>The text; every NaN is one.</returns>
        private static string Text(NDArray r) => NDEvaluateSharedNodeTests.Text(r, anyNaN: true);

        /// <summary>The formulas one writes: each is NumPy's over slices.</summary>
        [NDScoped]
        [TestMethod]
        public void Formulas_AreNumPysSlices()
        {
            NDArray x = np.array(new[] { 1, 4, 9.5, 16, 2, -3, 8 }), y = np.arange(7.0) + 0.5, u = (np.arange(30.0) * 7 % 11).reshape(5, 6);
            NDExpr X = x, U = u;
            using var scope = new AssertionScope();
            foreach (var (what, expression, expected) in new (string, NDExpr, NDArray)[]
                     {
                         ("the differences", X - NDExpr.Shift(x, 1), np.diff(x)), ("the differences ahead", NDExpr.Shift(x, -1) - X, np.diff(x)), ("the second differences", NDExpr.Shift(x, -1) - 2 * X + NDExpr.Shift(x, 1), x["2:"] - 2 * x["1:-1"] + x[":-2"]),
                         ("the slope", (NDExpr.Shift(x, -1) - NDExpr.Shift(x, 1)) / 0.5, (x["2:"] - x[":-2"]) / 0.5), ("over a grid", (NDExpr.Shift(x, -1) - NDExpr.Shift(x, 1)) / (NDExpr.Shift(y, -1) - NDExpr.Shift(y, 1)), (x["2:"] - x[":-2"]) / (y["2:"] - y[":-2"])),
                         ("a filter", 0.5 * X + 0.25 * NDExpr.Shift(x, 1) + 0.125 * NDExpr.Shift(x, 3), 0.5 * x["3:"] + 0.25 * x["2:-1"] + 0.125 * x[":-3"]),
                         ("a plain operand is shortened too", X - NDExpr.Shift(y, 2), x["2:"] - y[":-2"]), ("alone", NDExpr.Shift(x, 2), x[":-2"]), ("alone, the other way", NDExpr.Shift(x, -2), x["2:"]), ("by nothing", NDExpr.Shift(x, 0) + X, x + x),
                         ("a shift of a shift", X - NDExpr.Shift(NDExpr.Shift(x, 1), 1), x["2:"] - x[":-2"]), ("there and back", X + NDExpr.Shift(NDExpr.Shift(x, 1), -1), x + x), ("a shift of a formula", X * NDExpr.Shift(X * y + 1, 1), x["1:"] * (x * y + 1)[":-1"]),
                         ("rows", U - NDExpr.Shift(u, 1, 0), np.diff(u, axis: 0)), ("columns", U - NDExpr.Shift(u, 1, 1), np.diff(u, axis: 1)),
                         ("a Laplacian", NDExpr.Shift(u, 1, 0) + NDExpr.Shift(u, -1, 0) + NDExpr.Shift(u, 1, 1) + NDExpr.Shift(u, -1, 1) - 4 * U,
                             u[":-2, 1:-1"] + u["2:, 1:-1"] + u["1:-1, :-2"] + u["1:-1, 2:"] - 4 * u["1:-1, 1:-1"]),
                         ("a row beside a matrix", U - NDExpr.Shift(u["0"], 1), u[":, 1:"] - u["0, :-1"]), ("its axis is its own", U - NDExpr.Shift(u["0"], 1, 0), u[":, 1:"] - u["0, :-1"]), ("a column", U - NDExpr.Shift(u[":, 0:1"], 1, 0), u["1:"] - u[":-1, 0:1"]),
                         ("a column has one element along the rows", U - NDExpr.Shift(u[":, 0:1"], 1, 1), u[":, 1:"] - u[":, 0:1"]), ("a 0-d array beside it", X - NDExpr.Shift(x, 1) * np.array(2.0), x["1:"] - x[":-1"] * 2),
                         ("a comparison", NDExpr.Where(X > NDExpr.Shift(x, 1), 1, 0), np.where(x["1:"] > x[":-1"], 1, 0)), ("an fmax", NDExpr.FMax(NDExpr.Shift(x, 1), y) - X, np.fmax(x[":-1"], y["1:"]) - x["1:"]),
                         ("a round of a cast", NDExpr.Round(NDExpr.Cast(NDExpr.Shift(x, 1), np.float32) * 0.3f, 1), np.round(x[":-1"].astype(np.float32) * 0.3f, 1)),
                     })
                Text(np.evaluate(expression)).Should().Be(Text(expected), what);
        }

        /// <summary>
        ///     Random formulas over one to three operands: of every rank to three, in every memory order, with axes of one element that are
        ///     repeated, shifted along any axis, further than an operand is long now and then.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void RandomFormulas_AreTheRolledOnes()
        {
            var rng = new System.Random(28);
            int empty = 0, shorter = 0;
            using var scope = new AssertionScope();
            for (int round = 0; round < 1200; round++)
            {
                int nd = rng.Next(1, 4), leaves = 0;
                var whole = Enumerable.Range(0, nd).Select(_ => (long)(rng.Next(12) == 0 ? rng.Next(0, 2) : rng.Next(2, 9))).ToArray();
                var types = new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int32, NPTypeCode.Half, NPTypeCode.Complex, NPTypeCode.Byte };
                var operands = Enumerable.Range(0, rng.Next(1, 4)).Select(k =>
                {
                    var shape = k == 0 ? whole : whole.Select(d => rng.Next(4) == 0 ? 1 : d).Skip(rng.Next(nd)).ToArray();
                    long n = shape.Aggregate(1L, (a, b) => a * b);
                    NDArray x = (np.arange(n) * 7 % 11).reshape(shape).astype(types[rng.Next(types.Length)]);
                    return rng.Next(4) switch { 0 => x.copy('F'), 1 => x["::-1"].copy()["::-1"], _ => x };
                }).ToArray();

                // A formula as a function of the operands, so that it is built twice alike.
                Func<dynamic[], dynamic> Draw(int depth)
                {
                    if (depth == 0 || rng.Next(5) == 0)
                    {
                        int k = leaves++ == 0 ? 0 : rng.Next(operands.Length);
                        return x => x[k];
                    }

                    var left = Draw(depth - 1);
                    if (rng.Next(5) < 2)
                    {
                        long by = rng.Next(20) == 0 ? rng.Next(-12, 13) : rng.Next(-2, 3);
                        // Counted from the last axis: the reference knows the rank of the whole, not of an operand.
                        int axis = -1 - rng.Next(operands.Min(x => x.ndim));
                        return x => Shift(left(x), by, axis);
                    }

                    var right = Draw(depth - 1);
                    return rng.Next(3) switch { 0 => x => left(x) + right(x), 1 => x => left(x) - right(x), _ => x => left(x) * right(x) };
                }

                var formula = Draw(rng.Next(1, 5));
                NDExpr built = formula(Array.ConvertAll(operands, x => (dynamic)(NDExpr)x));
                Rolled rolled = formula(Array.ConvertAll(operands, x => (dynamic)new Rolled(np.broadcast_to(x, new Shape(whole)))));
                var expected = rolled.Cut();
                string what = $"{built} over {string.Join(" and ", operands.Select(x => $"{x.dtype} ({string.Join(",", x.shape)})"))}";
                var y = np.evaluate(built);
                Text(y).Should().Be(Text(expected), what);
                empty += y.size == 0 ? 1 : 0;
                shorter += y.size < rolled.Value.size ? 1 : 0;
            }

            shorter.Should().BeGreaterThan(400);
            empty.Should().BeGreaterThan(60);
        }

        /// <summary>
        ///     With a fill the result is as long as the operand: np.roll with the fill in the places of what wrapped around. The dtype is that of
        ///     both together.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Fill_StandsWhereNothingIs()
        {
            NDArray u = np.arange(12).reshape(3, 4), f = np.array(new[] { 1.5f, 2.5f, 3.5f });
            using var scope = new AssertionScope();
            foreach (var x in new[] { u, u.astype(np.float32), u.T, u["::-1, ::2"], u["1"], u.astype(np.complex128), u.astype(np.uint8), u["0:0"] })
                for (int axis = -x.ndim; axis < x.ndim; axis++)
                    foreach (int by in new[] { 0, 1, -1, 2, -3, 9, -9 })
                    {
                        var shifted = new Rolled(x).Shift(by, axis);
                        // The places along the axis as a mask that broadcasts with the array.
                        int own = axis < 0 ? axis + x.ndim : axis;
                        var there = np.array(shifted.Exists(own)).reshape(Enumerable.Range(0, x.ndim).Select(d => d == own ? x.shape[d] : 1L).ToArray());
                        foreach (var (fill, value) in new (NDExpr, NDArray)[] { (0, 0), (7, 7), (2.5, 2.5), (double.NaN, double.NaN), (np.array(9L), np.array(9L)) })
                            Text(np.evaluate(NDExpr.Shift(x, by, axis, fill))).Should().Be(Text(np.where(there, shifted.Value, value)), "({0}) {1} by {2} along {3}, filled with {4}", string.Join(",", x.shape), x.dtype, by, axis, fill);
                    }

            // An array for a fill has the elements for the places, or is repeated.
            Text(np.evaluate(NDExpr.Shift(u, 1, 1, np.array(new[,] { { 10 }, { 20 }, { 30 } })))).Should().Be(Text(np.array(new long[,] { { 10, 0, 1, 2 }, { 20, 4, 5, 6 }, { 30, 8, 9, 10 } })));
            Text(np.evaluate(NDExpr.Shift(u, -2, 1, -(NDExpr)u))).Should().Be(Text(np.array(new long[,] { { 2, 3, -2, -3 }, { 6, 7, -6, -7 }, { 10, 11, -10, -11 } })));
            Text(np.evaluate(NDExpr.Shift(f, 2, 0, NDExpr.Mean(f)) + f)).Should().Be(Text(np.array(new[] { 4f, 5f, 5f })), "in a formula it is an operand like any other");
            Text(np.evaluate(NDExpr.Shift(f, 1) + NDExpr.Shift(f, 1, 0, 0))).Should().Be(Text(np.array(new[] { 2.5f + 1.5f, 3.5f + 2.5f }) - np.array(new[] { 1f, 1f })), "and is shortened like one");

            ((Action)(() => np.evaluate(NDExpr.Shift(u.astype(np.uint8), 1, 0, 300)))).Should().Throw<OverflowError>().WithMessage("Python integer 300 out of bounds for uint8");
            ((Action)(() => np.evaluate(NDExpr.Shift(u, 1, 0, np.zeros(3))))).Should().Throw<Exception>().WithMessage("could not broadcast input array from shape (3,) into shape (1,4)");
            ((Action)(() => np.evaluate(NDExpr.Shift(u, 1, 2, 0)))).Should().Throw<AxisError>();
            ((Action)(() => np.evaluate(NDExpr.Shift(np.array(new[] { "a" }), 1, 0, 0)))).Should().Throw<StringComputationNotSupportedException>();
        }

        /// <summary>
        ///     What is shortened together ends at a reduction and at a function over whole arrays, inside and around; what they give is an operand
        ///     that can be shifted itself.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Reductions_AreExpressionsOfTheirOwn()
        {
            NDArray x = np.array(new[] { 1, 4, 9.5, 16, 2, -3, 8 }), u = (np.arange(30.0) * 7 % 11).reshape(5, 6), mask = u > 4;
            NDExpr X = x, U = u;
            NDArray d = np.diff(x), total = np.cumsum(x), rows = np.sum(u, 1, keepdims: true);
            using var scope = new AssertionScope();
            foreach (var (what, expression, expected) in new (string, NDExpr, NDArray)[]
                     {
                         ("the sum of the differences", NDExpr.Sum(X - NDExpr.Shift(x, 1)), np.sum(d)), ("along an axis", NDExpr.Max(NDExpr.Abs(U - NDExpr.Shift(u, 1, 0)), 0), np.max(np.abs(np.diff(u, axis: 0)), 0)),
                         ("a mean of shifted elements", X - NDExpr.Mean(NDExpr.Shift(x, 1)), x - np.mean(x[":-1"])), ("the variance", NDExpr.Var(NDExpr.Shift(x, -2)), np.var(x["2:"])), ("a mask is an argument of its own", NDExpr.Sum(U, 0, where: mask) - 0, np.sum(u, 0, where: mask)),
                         ("both", NDExpr.Sum(X - NDExpr.Shift(x, 1)) - NDExpr.Shift(x, 1) + X, np.sum(d) - x[":-1"] + x["1:"]), ("a running total shifted", X - NDExpr.Shift(NDExpr.CumSum(x), 1), x["1:"] - total[":-1"]),
                         ("a running total of differences", NDExpr.CumSum(X - NDExpr.Shift(x, 1)), np.cumsum(d)), ("shifted sums of rows", U - NDExpr.Shift(NDExpr.Sum(U, 1, keepdims: true), 1, 0), u["1:"] - rows[":-1"]),
                         ("in a formula", NDExpr.Sqrt(NDExpr.Sum((X - NDExpr.Shift(x, 1)) * (X - NDExpr.Shift(x, 1)))) * X, np.sqrt(np.sum(d * d)) * x), ("an average", NDExpr.Average(X - NDExpr.Shift(x, 1), weights: NDExpr.Shift(x, 1) * 0 + 2), np.average(d, weights: d * 0 + 2)),
                         ("an argmax", NDExpr.ArgMax(X - NDExpr.Shift(x, 1)), np.array(np.argmax(d))), ("a quantile", NDExpr.Median(X - NDExpr.Shift(x, 1)), np.median(d)), ("np.take at shifted places", NDExpr.Take(x, NDExpr.Shift(np.arange(7), 1)), x[":-1"]),
                     })
                Text(np.evaluate(expression)).Should().Be(Text(expected), what);
        }

        /// <summary>
        ///     Shifts and functions over whole arrays inside each other, over an array in every order that its axes can have in memory: what is
        ///     shortened on the way decides the shape, and the elements lie as NumPy's functions leave them.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryMemoryOrder_HasTheSameShape()
        {
            NDArray c = (np.arange(60.0) * 7 % 11).reshape(3, 4, 5);
            using var scope = new AssertionScope();
            foreach (var order in new[] { new[] { 0, 1, 2 }, new[] { 0, 2, 1 }, new[] { 1, 0, 2 }, new[] { 1, 2, 0 }, new[] { 2, 0, 1 }, new[] { 2, 1, 0 } })
            {
                NDArray x = np.transpose(np.transpose(c, order).copy(), order.Select((_, d) => Array.IndexOf(order, d)).ToArray()), cut = x[":, :, :-1"], total = np.cumsum(cut, 0);
                foreach (var (what, expression, expected) in new (string, NDExpr, NDArray)[]
                         {
                             ("two totals", NDExpr.CumSum(NDExpr.CumSum(NDExpr.Shift(x, 1), 0), 1), np.cumsum(total, 1)), ("a shift between them", NDExpr.CumSum(NDExpr.Shift(NDExpr.CumSum(x, 0), 1), 1), np.cumsum(np.cumsum(x, 0)[":, :, :-1"], 1)),
                             ("over a shorter array", NDExpr.CumSum(NDExpr.Shift(NDExpr.Diff(x, 1, 1), 1), 0), np.cumsum(np.diff(x, 1, 1)[":, :, :-1"], 0)), ("in a formula", NDExpr.CumSum(NDExpr.CumSum(NDExpr.Shift(x, 1), 0) * 2, 1), np.cumsum(total * 2, 1)), ("a fill of a fill", NDExpr.Shift(NDExpr.Shift(NDExpr.Shift(x, 1), 0, 0, 3), -1, 2, 0), np.concatenate(new[] { cut[":, :, 1:"], np.zeros(new Shape(3, 4, 1)) }, 2)),
                             ("a scan", NDExpr.CumSum(NDExpr.Scan(NDExpr.Prev + NDExpr.Shift(x, 1), 0, 0), 1), np.cumsum(total, 1)), ("a delegate", NDExpr.CumSum(NDExpr.Shift(NDExpr.Call((double v) => v + 1, NDExpr.CumSum(x, 0)), 1), 1), np.cumsum(np.cumsum(x, 0)[":, :, :-1"] + 1, 1)),
                         })
                {
                    var y = np.evaluate(expression);
                    Text(y).Should().Be(Text(expected), "{0}, axes {1}", what, string.Join(",", order));
                    if (what != "a fill of a fill")   // np.concatenate orders the axes by both of its arrays
                        y.strides.Should().Equal(expected.strides, "{0}, axes {1}", what, string.Join(",", order));
                }
            }
        }

        /// <summary>
        ///     Several statements of a formula may read one value with a shift in it. Whether that is evaluated first, which pays over large
        ///     arrays, does not show: beside something else it is as much shorter as that is.
        /// </summary>
        /// <remarks>
        ///     Six elements are too few for an evaluation of their own, and a thousand are enough. The formulas that worked over six raised
        ///     over a thousand: an array of the value lacked a place that the array beside it had. <c>Shift(v, -1)</c> was one element too
        ///     short without a word, and a sum of it another number.
        /// </remarks>
        /// <param name="n">The number of elements.</param>
        [DataRow(6)]
        [DataRow(1000)]
        [NDScoped]
        [TestMethod]
        public void AValueThatIsSharedStaysInItsPlace(int n)
        {
            var random = np.random.default_rng(7);
            NDArray x = random.normal(size: n), w = random.normal(size: n), m = random.normal(size: new Shape(n / 2, 5));
            NDExpr X = x, W = w, M = m, v = NDExpr.Tanh(X - NDExpr.Shift(X, 1)), u = NDExpr.Tanh(X), rows = NDExpr.Tanh(M - NDExpr.Shift(M, 1, axis: 0));
            NDArray d = np.tanh(x["1:"] - x[":-1"]), t = np.tanh(x), e = np.tanh(m["1:"] - m[":-1"]);
            using var scope = new AssertionScope();
            foreach (var (what, expression, expected) in new (string, NDExpr, NDArray)[]
                     {
                         ("beside an array", NDExpr.Sum(v) + v * W, np.sum(d) + d * w["1:"]), ("beside its own operand", v * X / NDExpr.Sum(v), d * x["1:"] / np.sum(d)), ("in two reductions", NDExpr.Sum(v * W) + NDExpr.Sum(v), np.sum(d * w["1:"]) + np.sum(d)),
                         ("read ahead", NDExpr.Sum(v) + NDExpr.Shift(v, -1), np.sum(d) + d), ("the sum of it read ahead", NDExpr.Sum(NDExpr.Shift(v, -1)) + NDExpr.Sum(v * v), np.sum(d) + np.sum(d * d)), ("read further back", NDExpr.Sum(v) + NDExpr.Shift(v, 1), np.sum(d) + d[":-1"]),
                         ("beside an array that is made of a number", NDExpr.Sum(v) + v * NDExpr.BroadcastTo(2.0, n), np.sum(d) + d * 2), ("beside a shift the other way", NDExpr.Sum(v) + v * NDExpr.Shift(W, -1), np.sum(d) + d[":-1"] * w["2:"]), ("with itself, read back", NDExpr.Sum(v * NDExpr.Shift(v, 1)) / NDExpr.Sum(v * v), np.sum(d["1:"] * d[":-1"]) / np.sum(d * d)),
                         ("in an fmax", NDExpr.FMax(u, NDExpr.Shift(u, 1)) * NDExpr.Max(u), np.fmax(t["1:"], t[":-1"]) * np.max(t)), ("in a running total", NDExpr.Sum(v) + NDExpr.CumSum(v), np.sum(d) + np.cumsum(d)),
                         ("a matrix beside itself", NDExpr.Sum(rows) + rows * M, np.sum(e) + e * m["1:"]), ("beside its own sums", rows * M / NDExpr.Sum(rows, 0), e * m["1:"] / np.sum(e, 0)), ("alone but for them", rows / NDExpr.Sum(rows, 0), e / np.sum(e, 0)),
                     })
                np.allclose(np.evaluate(expression), expected, rtol: 1e-12, atol: 1e-12).Should().BeTrue("{0}: {1} over {2} elements", what, expression, n);

            // A row's own sum has as many rows as the array of v, one less than what the shift reads: refused at every size.
            ((Action)(() => np.evaluate(rows / NDExpr.Sum(rows, 1, keepdims: true)))).Should().Throw<IncorrectShapeException>("every operand beside a shift has the length before it is shortened");
        }

        /// <summary>
        ///     The operands of a scan are read side by side, whatever is evaluated before the scan: a scan of a scan, each over a value and the
        ///     one before it, at a size at which the inner scan is a value of its own.
        /// </summary>
        /// <param name="depth">How many scans there are, one in the other.</param>
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [NDScoped]
        [TestMethod]
        public void AScanOfAScan_KeepsItsOperandsTogether(int depth)
        {
            var x = np.random.default_rng(3).normal(size: new Shape(30, 50));
            NDExpr tree = NDExpr.Tanh(x);
            var level = np.tanh(x);
            for (int k = 0; k < depth; k++)
            {
                tree = NDExpr.Scan(0.3 * NDExpr.Prev + tree * NDExpr.Shift(tree, 1), 0.2, -1);
                // The same step written out, over the slices.
                NDArray product = level[":, 1:"] * level[":, :-1"], next = np.empty(product.shape), last = np.full(30, 0.2);
                for (int i = 0; i < product.shape[1]; i++)
                    next[$":, {i}"] = last = 0.3 * last + product[$":, {i}"];
                level = next;
            }

            var y = np.evaluate(NDExpr.Sum(tree * tree) + tree * 0);
            y.shape.Should().Equal(30, 50 - depth);
            np.allclose(y, np.sum(level * level) + level * 0, rtol: 1e-12).Should().BeTrue();
        }

        /// <summary>
        ///     Random formulas that read their own parts several times, with everything evaluated first that may be, with what pays, and with
        ///     nothing: the numbers are the same, and so is a refusal.
        /// </summary>
        /// <remarks>The last of the three evaluates region by region, which <see cref="RandomFormulas_AreTheRolledOnes"/> compares with the
        ///     reference. Each formula is built for each limit: it keeps the program that it had, and what that decided.</remarks>
        [DoNotParallelize]
        [NDScoped]
        [TestMethod]
        public void WhatIsEvaluatedFirst_DoesNotShow()
        {
            var limit = NDExprRepeats.WorthAnEvaluation;
            int refused = 0, shorter = 0;
            using var scope = new AssertionScope();
            try
            {
                for (int seed = 0; seed < 1500; seed++)
                {
                    long[] whole = null, left = null;
                    string[] texts = new[] { long.MaxValue, 0, limit }.Select(worth =>
                    {
                        NDExprRepeats.WorthAnEvaluation = worth;
                        NDExprProgramCache.Clear();
                        try
                        {
                            var y = np.evaluate(Draw(seed, out whole));
                            left = y.shape;
                            return Text(y);
                        }
                        catch (IncorrectShapeException) { return "refused"; }
                    }).ToArray();
                    texts.Should().AllBe(texts[0], "{0}, formula {1}", Draw(seed, out _), seed);
                    refused += left is null ? 1 : 0;
                    shorter += left is { Length: 2 } && (left[0] < whole[0] || left[1] < whole[1]) ? 1 : 0;
                }
            }
            finally
            {
                NDExprRepeats.WorthAnEvaluation = limit;
            }

            refused.Should().BeInRange(1, 300, "most formulas have a value");
            shorter.Should().BeGreaterThan(300);

            // A formula, with the shape of its largest operands. Half of the parts are ones that it has already.
            static NDExpr Draw(int seed, out long[] whole)
            {
                var rng = new System.Random(seed);
                var data = np.random.default_rng(seed);
                long[] shape = whole = new long[] { rng.Next(1, 6), rng.Next(1, 7) };
                NDExpr[] operands = { data.normal(size: new Shape(shape)), data.normal(size: new Shape(shape)), data.normal(size: new Shape(shape[1])), data.normal(size: new Shape(shape[0], 1)), np.array(0.7) };
                int[] ranks = { 2, 2, 1, 2, 0 };
                var parts = new List<(NDExpr Tree, int Rank)>();
                return Part(rng.Next(3, 7)).Tree;

                (NDExpr Tree, int Rank) Part(int depth)
                {
                    if (parts.Count > 0 && rng.Next(3) == 0)
                        return parts[rng.Next(parts.Count)];
                    if (depth == 0 || rng.Next(10) == 0)
                    {
                        int k = rng.Next(operands.Length);
                        return (operands[k], ranks[k]);
                    }

                    var (x, rank) = Part(depth - 1);
                    (NDExpr Tree, int Rank) made;
                    switch (rng.Next(13))
                    {
                        case 0: made = (NDExpr.Tanh(x), rank); break;
                        case 1 or 2 or 3 or 4 when rank > 0: made = (NDExpr.Shift(x, rng.Next(-2, 3), rng.Next(-rank, rank)), rank); break;
                        case 5 when rank > 0: made = (NDExpr.Sum(x, rng.Next(-rank, rank), keepdims: true), rank); break;
                        case 6: made = (NDExpr.Mean(x), 0); break;
                        case 7 when rank > 0: made = (NDExpr.CumSum(x, rng.Next(-rank, rank)), rank); break;
                        default:
                            var (y, other) = Part(depth - 1);
                            int most = System.Math.Max(rank, other);
                            made = (rng.Next(5) switch { 0 => x + y, 1 => x * y, 2 => NDExpr.FMax(x, y), 3 when most > 0 => NDExpr.Scan(0.3 * NDExpr.Prev + x * y, 0.2, rng.Next(-most, most)), _ => NDExpr.Where(x > y, x, y * 0.5) }, most);
                            break;
                    }

                    parts.Add(made);
                    return made;
                }
            }
        }

        /// <summary>
        ///     What stands alone is evaluated once all the same. The formulas over returns, <c>r = log(p / p[-1])</c>, read them several times and
        ///     compute one logarithm for each, here a delegate that counts.
        /// </summary>
        /// <remarks>An answer does not show it, and neither does a small array: over ten returns the loops compute them again.</remarks>
        [NDScoped]
        [TestMethod]
        public void AValueThatStandsAlone_IsComputedOnce()
        {
            const int n = 1000;
            int calls = 0;
            var random = np.random.default_rng(1);
            NDExpr price = np.exp(np.cumsum(random.normal(0, 0.01, new Shape(n)))), prices = np.exp(np.cumsum(random.normal(0, 0.01, new Shape(n / 10, 10)), 0)), volume = random.normal(size: n);
            NDExpr r = Log(price / NDExpr.Shift(price, 1)), rows = Log(prices / NDExpr.Shift(prices, 1, axis: 0)), ahead = Log(NDExpr.Shift(price, -1) / price);
            using var scope = new AssertionScope();
            foreach (var (what, formula, returns, times) in new (string, NDExpr, int, int)[]
                     {
                         ("a standard score", (r - NDExpr.Mean(r)) / NDExpr.Std(r), n - 1, 1), ("of each column", (rows - NDExpr.Mean(rows, 0)) / NDExpr.Std(rows, 0), n - 10, 1), ("with an axis of one element", (rows - NDExpr.Mean(rows, 0, keepdims: true)) / NDExpr.Std(rows, 0), n - 10, 1),
                         ("gains over losses", NDExpr.Sum(NDExpr.Where(r > 0, r, 0)) / NDExpr.Sum(NDExpr.Where(r < 0, -r, 0)), n - 1, 1), ("of each column", NDExpr.Sum(NDExpr.Where(rows > 0, rows, 0), 0) / NDExpr.Sum(NDExpr.Where(rows < 0, -rows, 0), 0), n - 10, 1),
                         ("an autocorrelation", NDExpr.Sum(r * NDExpr.Shift(r, 1)) / NDExpr.Sum(r * r), n - 1, 1), ("the other way", NDExpr.Sum(ahead * NDExpr.Shift(ahead, -1)) / NDExpr.Sum(ahead * ahead), n - 1, 1),
                         ("beside another array", NDExpr.Sum(r * volume) / NDExpr.Sum(r), n - 1, 2),
                     })
            {
                calls = 0;
                np.evaluate(formula);
                calls.Should().Be(times * returns, what);
            }

            NDExpr Log(NDExpr x) => NDExpr.Call((double v) => { calls++; return System.Math.Log(v); }, x);
        }

        /// <summary>
        ///     One handle over operands of many shapes, in turns: whether a value stands alone is another question for each of them. A row beside
        ///     a matrix has the axis of the shift, and a column has not.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void AHandle_AsksForEachShape()
        {
            NDExpr x = NDExpr.Input(0), y = NDExpr.Input(1), v = NDExpr.Tanh(x - NDExpr.Shift(x, 1));
            var handle = (NDExpr.Sum(v) + v * y).Compile(np.float64, np.float64);
            var random = np.random.default_rng(4);
            using var scope = new AssertionScope();
            for (int round = 0; round < 3; round++)
                foreach (var (left, right) in new (long[], long[])[]
                         {
                             (new long[] { 60, 50 }, new long[] { 60, 50 }), (new long[] { 60, 50 }, new long[] { 60, 1 }), (new long[] { 60, 50 }, new long[] { 50 }), (new long[] { 60, 50 }, new long[] { 1 }), (new long[] { 70, 40 }, new long[] { 70, 1 }),
                             (new long[] { 60, 2 }, new long[] { 60, 2 }), (new long[] { 60, 2 }, new long[] { 60, 1 }), (new long[] { 3000 }, new long[] { 3000 }), (new long[] { 3000 }, new long[] { 40, 1 }), (new long[] { 3, 20, 50 }, new long[] { 20, 1 }),
                         })
                {
                    NDArray a = random.normal(size: new Shape(left)), b = random.normal(size: new Shape(right)), d = np.tanh(a["..., 1:"] - a["..., :-1"]);
                    var expected = np.sum(d) + d * (right[^1] == 1 ? b : b["..., 1:"]);
                    np.allclose(handle.Evaluate(new[] { a, b }), expected, rtol: 1e-12, atol: 1e-12).Should().BeTrue("({0}) beside ({1})", string.Join(",", left), string.Join(",", right));
                }
        }

        /// <summary>
        ///     A delegate over shifted operands that two expressions of one call read. Where it stands alone in both it is there before them, once
        ///     for each element; where one of them shortens it further, or reads a whole array beside it, each computes its own.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ADelegateOfSeveralExpressions_IsShortenedInEach()
        {
            NDArray x = np.array(new[] { 1, 4, 9.5, 16, 2, -3, 8 }), w = np.arange(7.0) + 0.5, d = x["1:"] - x[":-1"];
            NDExpr X = x, W = w;
            int calls = 0;
            NDExpr inner = NDExpr.Call((double v) => { calls++; return v + 1; }, W), step = NDExpr.Call((double v) => { calls++; return v * v; }, X - NDExpr.Shift(X, 1)), both = NDExpr.Call((double v) => v * v, X - NDExpr.Shift(X, 1)) * NDExpr.Shift(inner, 1);
            var square = d * d;
            using var scope = new AssertionScope();
            foreach (var (what, expressions, expected, count) in new (string, NDExpr[], NDArray[], int)[]
                     {
                         ("beside an array", new[] { step * W, NDExpr.Sum(step) }, new[] { square * w["1:"], np.sum(square) }, 12), ("beside a shift the other way", new[] { step * NDExpr.Shift(W, -1), step }, new[] { square[":-1"] * w["2:"], square }, 11),
                         ("read ahead", new[] { NDExpr.Shift(step, -1) + 0, step }, new[] { square, square }, 12), ("alone", new[] { step, step + 1 }, new[] { square, square + 1 }, 6), ("with its own sum", new[] { step / NDExpr.Sum(step), step * 2 }, new[] { square / np.sum(square), square * 2 }, 6),
                         ("read further back", new[] { step * NDExpr.Shift(step, 1), step }, new[] { square["1:"] * square[":-1"], square }, 6), ("beside an array that is made of a number", new[] { step * NDExpr.BroadcastTo(2.0, 7), step }, new[] { square * 2, square }, 12),
                         ("a delegate inside a value of two expressions", new[] { both * X, NDExpr.Sum(both) }, new[] { square * (w[":-1"] + 1) * x["1:"], np.sum(square * (w[":-1"] + 1)) }, 7),
                     })
            {
                calls = 0;
                var results = np.evaluate(expressions);
                for (int i = 0; i < results.Length; i++)
                    Text(results[i]).Should().Be(Text(expected[i]), "{0}, expression {1}", what, i);
                calls.Should().Be(count, what);
            }
        }

        /// <summary>
        ///     Over an np.matrix or a chararray an expression is taken apart by another hand (np.evaluate.Subclass.cs), which evaluates what
        ///     several read before the rest as well. The elements are those over the plain array.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void OverAClassOfArrays_ValuesStayInTheirPlaceToo()
        {
            NDArray plain = (np.arange(15.0) * 7 % 11).reshape(3, 5), w = np.arange(15.0).reshape(3, 5) + 0.5, words = np.array(new[] { "a", "a", "b", "b", "b", "c" });
            NDExpr W = w;
            using var scope = new AssertionScope();
            foreach (var (what, of) in new (string, Func<NDExpr, NDExpr[]>)[]
                     {
                         ("a delegate's value and its sum", x => { var v = Squared(x - NDExpr.Shift(x, 1)); return new[] { NDExpr.Sum(v) + NDExpr.Multiply(v, W) }; }), ("in two reductions", x => { var v = Squared(x - NDExpr.Shift(x, 1)); return new[] { NDExpr.Sum(NDExpr.Multiply(v, W)) + NDExpr.Max(v) }; }),
                         ("in two expressions", x => { var v = Squared(x - NDExpr.Shift(x, 1)); return new[] { NDExpr.Multiply(v, W), NDExpr.Sum(v) }; }), ("one of them shorter", x => { var v = Squared(x - NDExpr.Shift(x, 1)); return new[] { NDExpr.Multiply(v, NDExpr.Shift(W, -1)), v }; }),
                         ("rows", x => { var v = Squared(x - NDExpr.Shift(x, 1, axis: 0)); return new[] { NDExpr.Multiply(v, W), v / NDExpr.Sum(v) }; }), ("one in the other", x => { var v = Squared(x - NDExpr.Shift(Squared(x), 1)); return new[] { NDExpr.Multiply(v, W), NDExpr.Sum(v) + NDExpr.Multiply(W, v) }; }),
                     })
            {
                NDArray[] expected = np.evaluate(of(plain)), results = np.evaluate(of(np.asmatrix(plain)));
                for (int i = 0; i < results.Length; i++)
                    Text(np.asarray(results[i])).Should().Be(Text(expected[i]), "{0}, expression {1}", what, i);
            }

            // The product with numbers might be a chararray's, which repeats text: that is known when its left side is computed.
            var weights = np.arange(6.0) + 0.5;
            foreach (var t in new[] { words, np.@char.array(words) })
                Text(np.evaluate(NDExpr.Equal(t, NDExpr.Shift(t, 1)) * weights)).Should().Be(Text(np.array(new[] { 1.5, 0, 3.5, 4.5, 0 })), "of a {0}", t.GetType());

            static NDExpr Squared(NDExpr x) => NDExpr.Call((double v) => v * v, x);
        }

        /// <summary>A value that calls a delegate is computed once for each of its elements, however often it is read shifted; a delegate beside a
        ///     shift is asked for what is needed.</summary>
        [NDScoped]
        [TestMethod]
        public void Delegates_AreCalledOnce()
        {
            var x = np.arange(8.0);
            var seen = new List<double>();
            var value = NDExpr.Call((double v) => { seen.Add(v); return v * v; }, x);
            using var scope = new AssertionScope();
            np.evaluate(NDExpr.Shift(value, -1) - NDExpr.Shift(value, 1)).ToArray<double>().Should().Equal(Enumerable.Range(1, 6).Select(v => 4.0 * v));
            seen.Should().Equal(Enumerable.Range(0, 8).Select(v => (double)v));
            seen.Clear();
            np.evaluate(value - NDExpr.Shift(value + 1, 1)).ToArray<double>().Should().Equal(Enumerable.Range(1, 7).Select(v => 2.0 * v - 2));
            seen.Should().HaveCount(8);
            seen.Clear();
            var twice = value * 2;
            np.evaluate(twice - NDExpr.Shift(twice, 1)).ToArray<double>().Should().Equal(Enumerable.Range(1, 7).Select(v => 2.0 * (2 * v - 1)));
            seen.Should().HaveCount(8, "in place it is met first, and shifted afterwards");
            seen.Clear();
            var step = NDExpr.Call((double v) => { seen.Add(v); return v * v; }, x - NDExpr.Shift(x * x, 1));
            np.evaluate(step - NDExpr.Shift(step, 1)).ToArray<double>().Should().Equal(Enumerable.Range(2, 6).Select(v => System.Math.Pow(v - (v - 1.0) * (v - 1), 2) - System.Math.Pow(v - 1 - (v - 2.0) * (v - 2), 2)));
            seen.Should().HaveCount(12, "over shifted operands a delegate has six places here and six there: as an array it would be a part of nothing");
            seen.Clear();
            np.evaluate(value - NDExpr.Shift(x, 3)).ToArray<double>().Should().Equal(Enumerable.Range(3, 5).Select(v => v * v - (v - 3.0)));
            seen.Should().Equal(new double[] { 3, 4, 5, 6, 7 }, "the first three have no result");
            seen.Clear();
            var (ahead, behind) = np.evaluate((NDExpr.Shift(value, -1), NDExpr.Shift(value, 1)));
            (ahead.ToArray<double>().First(), behind.ToArray<double>().First()).Should().Be((1, 0));
            seen.Should().HaveCount(8);
        }

        /// <summary>A shift in the body of a scan: a filter over the last inputs and the last results. What it shortens is every operand of the
        ///     loop, not what comes before the first element.</summary>
        [NDScoped]
        [TestMethod]
        public void InAScan()
        {
            var x = np.array(new[] { 1, 4, 9.5, 16, 2, -3, 8 });
            NDExpr X = x;
            double[] v = x.ToArray<double>(), filled = new double[7], cut = new double[5];
            for (int i = 0; i < 7; i++)
                filled[i] = 0.5 * v[i] + 0.25 * (i > 0 ? v[i - 1] : 0) - 0.125 * (i > 0 ? filled[i - 1] : 0);
            for (int i = 2; i < 7; i++)
                cut[i - 2] = v[i] - v[i - 2] + 0.5 * (i > 2 ? cut[i - 3] : 10);
            using var scope = new AssertionScope();
            np.evaluate(NDExpr.Scan(0.5 * X + 0.25 * NDExpr.Shift(x, 1, fill: 0) - 0.125 * NDExpr.Prev, 0)).ToArray<double>().Should().Equal(filled, "a first-order filter");
            np.evaluate(NDExpr.Scan(X - NDExpr.Shift(x, 2) + 0.5 * NDExpr.Prev, 10)).ToArray<double>().Should().Equal(cut, "without a fill the loop starts where everything is there");
            var u = (np.arange(30.0) * 7 % 11).reshape(5, 6);
            NDArray init = np.array(new[] { 0.5, 1, 2, 3, 4 }), rows = np.diff(u);
            Text(np.evaluate(NDExpr.Scan(NDExpr.Prev + ((NDExpr)u - NDExpr.Shift(u, 1)), init, 0))).Should().Be(Text(np.cumsum(np.concatenate(new[] { init.reshape(1, 5), rows }, 0), 0)["1:"]), "init is no part of what is shortened: it is as long as the rows are then");
            np.evaluate(NDExpr.Scan(X - NDExpr.Shift(x, 2) + 0.5 * NDExpr.Prev, 10, 0) - NDExpr.Shift(np.array(cut), 0)).ToArray<double>().Should().Equal(new double[5], "the expression around a scan is another one");
        }

        /// <summary>The keywords, a list of operands, handles over arrays of other lengths, and several expressions.</summary>
        [NDScoped]
        [TestMethod]
        public void Keywords_AndHandles()
        {
            NDArray x = np.array(new[] { 1, 4, 9.5, 16, 2, -3, 8 }), d = np.diff(x), u = (np.arange(30.0) * 7 % 11).reshape(5, 6);
            NDExpr X = x, differences = X - NDExpr.Shift(x, 1), positional = NDExpr.Input(0) - NDExpr.Shift(NDExpr.Input(0), 1);
            NDArray into = np.zeros(6), single = np.zeros(6, np.float32), some = np.full(6, 7.0);
            using var scope = new AssertionScope();
            np.evaluate(differences, @out: into).Should().BeSameAs(into);
            Text(into).Should().Be(Text(d));
            Text(np.evaluate(differences, @out: single)).Should().Be(Text(d.astype(np.float32)));
            np.evaluate(differences, @out: some, where: d > 0);
            Text(some).Should().Be(Text(np.where(d > 0, d, 7.0)));
            Text(np.evaluate(differences, dtype: np.float32)).Should().Be(Text(d.astype(np.float32)));
            np.evaluate((NDExpr)u - NDExpr.Shift(u, 1), order: 'F').Shape.IsFContiguous.Should().BeTrue();
            np.evaluate((NDExpr)u.T - NDExpr.Shift(u.T, 1)).Shape.IsFContiguous.Should().BeTrue("the slices are column-major like the array");
            // NumPy's np.subtract(f[1:], f[:-1], order='A') is row-major: rows cut off a column-major matrix leave gaps in each column.
            np.evaluate((NDExpr)u.T - NDExpr.Shift(u.T, 1, 0), order: 'A').Shape.IsContiguous.Should().BeTrue("the slices are not contiguous, whatever the array is");
            np.evaluate((NDExpr)u.T - NDExpr.Shift(u.T, 1, 1), order: 'A').Shape.IsFContiguous.Should().BeTrue("whole columns are");

            var handle = positional.Compile(np.float64);
            (handle.ResultType, handle.IsReduction).Should().Be((NPTypeCode.Double, false));
            NDExpr.Sum(positional).Compile(np.float64).IsReduction.Should().BeTrue();
            ((Action)(() => np.evaluate(NDExpr.Sum(positional), new[] { x }, order: 'F'))).Should().Throw<NotSupportedException>("a reduction takes no order=");
            foreach (long n in new long[] { 7, 2, 1, 0, 100 })
                Text(handle.Evaluate(new[] { np.arange((double)n) * 3 })).Should().Be(Text(np.full(new Shape(System.Math.Max(n - 1, 0)), 3.0)), "{0} elements", n);
            Text(handle.Evaluate(new[] { u })).Should().Be(Text(np.diff(u)));
            Text(np.evaluate(positional, new[] { x })).Should().Be(Text(d));
            Text(differences.Compile().Evaluate()).Should().Be(Text(d));

            var (first, total) = np.evaluate((differences, NDExpr.Sum(differences)));
            (Text(first), Text(total)).Should().Be((Text(d), Text(np.sum(d))));
            var (one, two, three) = np.evaluate((X * 2, differences * 2, NDExpr.Shift(NDExpr.FMax(x, 3.0), 1)));
            (Text(one), Text(two), Text(three)).Should().Be((Text(x * 2), Text(d * 2), Text(np.fmax(x, 3.0)[":-1"])));

            // Written over the array that it reads.
            NDArray own = x.copy(), inside = own["1:-1"];
            np.evaluate(NDExpr.Shift(own, -1) - NDExpr.Shift(own, 1), @out: inside).Should().BeSameAs(inside);
            Text(inside).Should().Be(Text(x["2:"] - x[":-2"]));
        }

        /// <summary>
        ///     When an evaluation is over nothing holds its operands: a view that was left behind would refuse the resize of the array it looks at.
        ///     That goes for every way to evaluate, and for a call that a delegate ends.
        /// </summary>
        /// <exception cref="InvalidOperationException">Never: a delegate of the test throws it, and the test expects it.</exception>
        /// <remarks>Not [NDScoped], which would release what the engine forgot.</remarks>
        [TestMethod]
        public void Operands_AreFreeAfterwards()
        {
            using var scope = new AssertionScope();
            foreach (var (what, formula) in new (string, Func<NDExpr, NDExpr>)[]
                     {
                         ("a difference", x => x - NDExpr.Shift(x, 1)), ("a view as it is", x => NDExpr.CumSum(NDExpr.Shift(x, 1))), ("a view of a view", x => NDExpr.Median(NDExpr.Shift(NDExpr.Shift(x, 1, 0), 2, 0))),
                         ("a reduction inside", x => x - NDExpr.Mean(NDExpr.Shift(x, 1) * x)), ("a fill", x => NDExpr.Shift(x, 1, fill: 0) * 2), ("a scan", x => NDExpr.Scan(NDExpr.Prev + NDExpr.Shift(x, 1), 0)),
                         ("a delegate that throws", x => NDExpr.Scan(NDExpr.Call((double p, double v) => v > 3 ? throw new InvalidOperationException() : p + v, NDExpr.Prev, NDExpr.Shift(x, 1)), 0)),
                     })
                foreach (var (way, evaluate) in new (string, Action<NDArray>)[]
                         {
                             ("by itself", x => np.evaluate(formula(x)).Dispose()), ("over positional operands", x => np.evaluate(formula(NDExpr.Input(0)), new[] { x }).Dispose()),
                             ("by a handle", x => formula(NDExpr.Input(0)).Compile(np.float64).Evaluate(new[] { x }).Dispose()),
                             ("beside another", x =>
                             {
                                 var (one, two) = np.evaluate((formula(x), (NDExpr)x * 2));
                                 one.Dispose();
                                 two.Dispose();
                             }),
                         })
                {
                    var x = np.arange(12.0);
                    try { evaluate(x); }
                    catch (InvalidOperationException) { what.Should().Be("a delegate that throws"); }
                    ((Action)(() => x.resize(new Shape(20)))).Should().NotThrow("{0}, {1}", what, way);
                    x.Dispose();
                }
        }

        /// <summary>
        ///     How far a shift goes says which part of an operand is read and nothing about the kernel: every distance runs the same one, and a
        ///     handle's lengths may change.
        /// </summary>
        [DoNotParallelize]
        [NDScoped]
        [TestMethod]
        public void EveryDistance_HasOneKernel()
        {
            var x = np.arange(3000.0);
            var over = NDExpr.Shift(x, 1) * 1.5 - x;
            np.evaluate(over);
            long misses = NDExprProgramCache.Misses;
            using var scope = new AssertionScope();
            for (int by = 2; by < 40; by++)
                Text(np.evaluate(NDExpr.Shift(x, by) * 1.5 - x)).Should().Be(Text(x[$":-{by}"] * 1.5 - x[$"{by}:"]));
            (NDExprProgramCache.Misses - misses).Should().Be(38, "one for the shape of each formula, none for the loop");
        }

        /// <summary>Text can be compared with its neighbours too, and a matrix stays one.</summary>
        [NDScoped]
        [TestMethod]
        public void TextAndMatrices()
        {
            NDArray words = np.array(new[] { "a", "a", "b", "b", "b", "c" }), m = np.asmatrix(np.arange(6.0).reshape(2, 3));
            NDExpr w = words;
            using var scope = new AssertionScope();
            np.evaluate(NDExpr.NotEqual(w, NDExpr.Shift(words, 1))).ToArray<bool>().Should().Equal(false, true, false, false, true);
            np.evaluate(NDExpr.Sum(NDExpr.NotEqual(w, NDExpr.Shift(words, 1)))).ToArray<long>().Should().Equal(2);
            np.evaluate(NDExpr.Add(w, NDExpr.Shift(words, -1))).ToString(false).Should().Be("['aa' 'ab' 'bb' 'bb' 'bc']");
            foreach (var y in new[] { np.evaluate((NDExpr)m - NDExpr.Shift(m, 1)), np.evaluate(NDExpr.Input(0) - NDExpr.Shift(NDExpr.Input(0), 1), new[] { m }) })
            {
                y.Should().BeOfType<NDMatrix>();
                Text(y).Should().Be(Text(np.ones(new Shape(2, 2))));
            }

            var filled = np.evaluate((NDExpr)m - NDExpr.Shift(m, 1, 1, 0));
            filled.Should().BeOfType<NDMatrix>();
            Text(filled).Should().Be(Text(np.array(new[,] { { 0.0, 1, 1 }, { 3, 1, 1 } })));
        }

        /// <summary>The text of a shift is the call that makes it, and what is refused.</summary>
        [NDScoped]
        [TestMethod]
        public void ToString_AndRefusals()
        {
            NDArray x = np.zeros(3), y = np.zeros(4), k = np.array(2.0);
            NDExpr X = x;
            using var scope = new AssertionScope();
            (X - NDExpr.Shift(x, 1)).ToString().Should().Be("a0 - NDExpr.Shift(a0, 1)");
            NDExpr.Shift(X + 1, -2, 0, fill: 0).ToString().Should().Be("NDExpr.Shift(a0 + 1, -2, axis=0, fill=0)");
            ((Action)(() => NDExpr.Shift(null, 1))).Should().Throw<ArgumentNullException>();
            ((Action)(() => NDExpr.Shift(null, 1, fill: 0))).Should().Throw<ArgumentNullException>();
            ((Action)(() => np.evaluate(NDExpr.Shift(x, 1, 1)))).Should().Throw<AxisError>().WithMessage("axis 1 is out of bounds for array of dimension 1*");
            ((Action)(() => np.evaluate(X + NDExpr.Shift(k, 1)))).Should().Throw<AxisError>().WithMessage("axis -1 is out of bounds for array of dimension 0*");
            ((Action)(() => np.evaluate(NDExpr.Shift(NDExpr.Const(2) * 3, 1)))).Should().Throw<AxisError>();
            ((Action)(() => np.evaluate(X - NDExpr.Shift(y, 1)))).Should().Throw<IncorrectShapeException>().WithMessage("operands could not be broadcast together with shapes (3,) (4,)*");
            ((Action)(() => np.evaluate((X - NDExpr.Shift(x, 1)) * np.zeros(2)))).Should().Throw<IncorrectShapeException>("every operand beside a shift has the length before it is shortened").WithMessage("operands could not be broadcast together with shapes (3,) (3,) (2,)*");
            // The running total has the two elements that the product needs, so the product is not what NumPy would refuse.
            ((Action)(() => np.evaluate(NDExpr.CumSum(X - NDExpr.Shift(x, 1)) * np.zeros(2) + np.zeros(7)))).Should().Throw<IncorrectShapeException>().WithMessage("operands could not be broadcast together with shapes (2,) (2,) (7,)*");
            Text(np.evaluate(NDExpr.CumSum(X - NDExpr.Shift(x, 1)) * np.zeros(2))).Should().Be(Text(np.zeros(2)));
            ((Action)(() => np.evaluate(X - NDExpr.Shift(x, 1), @out: np.zeros(3)))).Should().Throw<ArgumentException>("the result has two elements");
            ((Action)(() => (NDExpr.Input(0) - NDExpr.Shift(NDExpr.Input(0), 1)).CompileNumPy(new[] { NPTypeCode.Double }, out _))).Should().Throw<NotSupportedException>().WithMessage("NDExpr.Shift reads its operand at another place than the others*");
            ((Action)(() => NDExpr.Scan(NDExpr.Shift(NDExpr.Prev, 1) + X, 0))).Should().Throw<ArgumentException>().WithMessage("NDExpr.Prev is one element: a reduction, a shift or another function over whole arrays cannot read it.*");
            Text(np.evaluate(NDExpr.Shift(x, long.MaxValue))).Should().Be(Text(np.zeros(0)));
            Text(np.evaluate(NDExpr.Shift(NDExpr.Shift(x, long.MinValue), long.MinValue))).Should().Be(Text(np.zeros(0)));
        }
    }
}
