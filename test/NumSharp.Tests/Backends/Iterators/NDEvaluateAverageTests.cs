using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>NDExpr.Average(values, axis, weights)</c> is <c>np.average(values, axis, weights)</c> over the two trees'
    ///     values — the rule for the weights' SHAPE included: weights of the values' shape stand as they are, weights of
    ///     another shape must be one-dimensional with the axis's length and stand along that axis, and without an axis they
    ///     are refused. Until 2026-12-22 the node broadcast the two trees together, so one-dimensional weights met the last
    ///     axis whatever axis was asked.
    /// </summary>
    /// <remarks>
    ///     Two kinds of proof: values printed by NumPy 2.5.4, and sweeps against NumSharp's own <c>np.average</c>, whose bits
    ///     the oracle holds to NumPy. The NumPy differential of the node itself is block C11 of the <c>evaluate.jsonl</c>
    ///     corpus (590 cells).
    /// </remarks>
    [TestClass]
    public class NDEvaluateAverageTests
    {
        /// <summary>An array's elements in logical order as raw bytes: the comparison that sees a last bit and the sign of a
        ///     zero, for every dtype.</summary>
        /// <param name="a">The array, any layout.</param>
        /// <returns>The bytes, <c>size * itemsize</c> of them.</returns>
        private static unsafe byte[] Bytes(NDArray a)
        {
            using var c = a.copy('C');
            var b = new byte[c.size * c.dtypesize];
            if (b.Length > 0)
                Marshal.Copy((IntPtr)((byte*)c.Address + c.Shape.offset * c.dtypesize), b, 0, b.Length);
            return b;
        }

        /// <summary>
        ///     What a call gives: the dtype, shape, strides and bytes of its result, or the class and text of its exception —
        ///     so "the same as np.average" covers the answers and the refusals with one comparison.
        /// </summary>
        /// <param name="call">The call; its result is released here.</param>
        /// <returns>One line of text.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                using var r = call();
                return $"{r.typecode} ({string.Join(",", r.shape)}) strides [{string.Join(",", r.strides)}] {Convert.ToHexString(Bytes(r))}";
            }
            catch (Exception e) when (e is not AssertFailedException)
            {
                // An AxisError is an ArgumentOutOfRangeException too: .NET appends the parameter's name and value to NumPy's
                // text, which is all that is compared here.
                int tail = e.Message.IndexOf(" (Parameter '", StringComparison.Ordinal);
                return $"{e.GetType().Name}: {(tail < 0 ? e.Message : e.Message[..tail])}";
            }
        }

        /// <summary>The bits of each element of a float64 result, as <c>0x…</c> text.</summary>
        /// <param name="a">The result; released here.</param>
        /// <returns>One text per element, in logical order.</returns>
        private static string[] Bits(NDArray a)
        {
            using (a)
                return a.ToArray<double>().Select(v => "0x" + BitConverter.DoubleToInt64Bits(v).ToString("x16")).ToArray();
        }

        /// <summary>
        ///     Every spelling of one array's memory a reduction treats differently: C, F, every second column, both axes
        ///     reversed, a permuted copy, and a view that starts inside its buffer.
        /// </summary>
        /// <param name="a">The array (1-D to 3-D, any dtype).</param>
        /// <returns>The layout's name and a view or copy equal to <paramref name="a"/>, left to the caller's scope.</returns>
        private static IEnumerable<(string Name, NDArray View)> Layouts(NDArray a)
        {
            yield return ("C", a.copy('C'));
            var twice = np.repeat(a, 2, axis: a.ndim - 1);
            yield return ("every second column", twice["..., ::2"]);
            var back = a["::-1"].copy();
            yield return ("reversed first axis", back["::-1"]);
            yield return ("reversed last axis", a["..., ::-1"].copy()["..., ::-1"]);
            var padded = np.concatenate(new[] { a["0:1"], a }, 0);
            yield return ("offset", padded["1:"]);
            if (a.ndim > 1)
                yield return ("F", a.copy('F'));
            if (a.ndim > 2)
                yield return ("permuted", a.transpose(new[] { 1, 2, 0 }).copy('C').transpose(new[] { 2, 0, 1 }));
        }

        /// <summary>
        ///     One weight per row, per column or per layer: NumPy's values for a (2, 3, 4) block and a (3, 4) matrix, whose
        ///     axes all differ in length, so weights standing on the wrong axis cannot pass.
        /// </summary>
        [TestMethod]
        public void OneDimensionalWeights_StandAlongEveryAxis()
        {
            using var cells = np.arange(24).astype(np.float64);
            using var block = (cells.reshape(2, 3, 4) % 7.0) - 2.0;
            using var m = np.arange(12).astype(np.float64).reshape(3, 4);
            using var w2 = np.array(new[] { 1.0, 3.0 });
            using var w3 = np.array(new[] { 1.0, 2.0, 4.0 });
            using var w4 = np.array(new[] { 1.0, 2.0, 4.0, 0.5 });
            using var rows = np.array(new[] { 1.0, 2.0, 5.0 });
            using var columns = np.array(new[] { 1.0, 0.0, 2.0, 1.0 });

            void Gives(NDExpr average, long[] shape, params double[] want)
            {
                using var r = np.evaluate(average);
                r.shape.Should().Equal(shape);
                r.ToArray<double>().Should().Equal(want);
            }

            using (new AssertionScope())
            {
                Gives(NDExpr.Average(block, 0, w2), new long[] { 3, 4 },
                    1.75, 2.75, -1.5, -0.5, 0.5, 1.5, 2.5, 1.75, 2.75, -1.5, -0.5, 0.5);
                Gives(NDExpr.Average(block, 1, w3), new long[] { 2, 4 },
                    -0.2857142857142857, 0.7142857142857143, 1.7142857142857142, 0.7142857142857143,
                    2.7142857142857144, -0.2857142857142857, -0.2857142857142857, 0.7142857142857143);
                Gives(NDExpr.Average(block, 2, w4), new long[] { 2, 3 },
                    -0.4666666666666667, 3.066666666666667, 0.5333333333333333, 0.3333333333333333, 1.5333333333333334, -0.5333333333333333);
                Gives(NDExpr.Average(block, -1, w4, keepdims: true), new long[] { 2, 3, 1 },
                    -0.4666666666666667, 3.066666666666667, 0.5333333333333333, 0.3333333333333333, 1.5333333333333334, -0.5333333333333333);
                Gives(NDExpr.Average(m, 0, rows), new long[] { 4 }, 6, 7, 8, 9);
                Gives(NDExpr.Average(m, 1, columns), new long[] { 3 }, 1.75, 5.75, 9.75);
                Gives(NDExpr.Average(NDExpr.Arr(m) * m + 1, 0, NDExpr.Sqrt(np.array(new[] { 1.0, 4.0, 16.0 }))), new long[] { 4 },
                    42.142857142857146, 54.57142857142857, 69, 85.42857142857143);
            }
        }

        /// <summary>
        ///     Every pair of layouts, every axis, both keepdims: the node's dtype, shape, strides and bits are
        ///     <c>np.average</c>'s. The values span 40 binades, so another order of the additions, or a sum over a copy in
        ///     another layout, changes a last bit.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryLayoutAndAxis_GivesNpAveragesResult()
        {
            var rng = new System.Random(11);
            NDArray Wide(params int[] shape)
            {
                var v = new double[shape.Aggregate(1, (x, y) => x * y)];
                for (int i = 0; i < v.Length; i++)
                    v[i] = System.Math.ScaleB(rng.NextDouble() - 0.4, rng.Next(-20, 20));
                return np.array(v).reshape(shape);
            }

            int cells = 0;
            using (new AssertionScope())
            {
                foreach (var shape in new[] { new[] { 150 }, new[] { 4, 5 }, new[] { 3, 3 }, new[] { 2, 140 }, new[] { 140, 2 }, new[] { 140, 30 }, new[] { 3, 4, 5 } })
                {
                    var a = Wide(shape);
                    var same = np.abs(Wide(shape)) + 0.25;
                    foreach (var (vName, v) in Layouts(a))
                    {
                        for (int axis = -shape.Length; axis < shape.Length; axis++)
                        {
                            var w = np.abs(Wide(shape[axis < 0 ? axis + shape.Length : axis])) + 0.25;
                            foreach (var (wName, weights) in Layouts(w))
                                foreach (bool keepdims in new[] { false, true })
                                {
                                    cells++;
                                    Outcome(() => np.evaluate(NDExpr.Average(v, axis, weights, keepdims))).Should().Be(
                                        Outcome(() => np.average(v, axis, weights, keepdims: keepdims)),
                                        "({0}) {1} values, {2} weights along axis {3}, keepdims {4}", string.Join(",", shape), vName, wName, axis, keepdims);
                                }
                        }
                        foreach (var (wName, weights) in Layouts(same))
                        {
                            cells++;
                            Outcome(() => np.evaluate(NDExpr.Average(v, weights: weights, keepdims: true))).Should().Be(
                                Outcome(() => np.average(v, weights: weights, keepdims: true)),
                                "({0}) {1} values, {2} weights of the same shape", string.Join(",", shape), vName, wName);
                            Outcome(() => np.evaluate(NDExpr.Average(v, 0, weights))).Should().Be(
                                Outcome(() => np.average(v, 0, weights)),
                                "({0}) {1} values, {2} weights of the same shape along axis 0", string.Join(",", shape), vName, wName);
                        }
                    }
                }
            }
            cells.Should().BeGreaterThan(700, "the sweep must have run");
        }

        /// <summary>
        ///     The products of values and weights in different memory orders are streamed, and each of the two sums keeps the order of
        ///     its own array: the products lie row-major then, the weights as they are, or as their own statement leaves them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another average than np.average's, for
        ///     products that were written, or for weights whose order does not show.</exception>
        [NDScoped]
        [TestMethod]
        public void ValuesAndWeightsInDifferentOrders()
        {
            var rng = new System.Random(12);
            NDArray Wide(params int[] shape) => np.array(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(_ => System.Math.ScaleB(rng.NextDouble() - 0.4, rng.Next(-20, 20))).ToArray()).reshape(shape);
            using (new AssertionScope())
                foreach (var shape in new[] { new[] { 140, 30 }, new[] { 30, 140 }, new[] { 20, 30, 40 } })
                {
                    NDArray v = Wide(shape), w = np.abs(Wide(shape)) + 0.25, turned = w.copy('F'), part = np.repeat(w, 2, axis: 0)["::2"];
                    NDArray cast = np.abs(Wide(shape)).astype(np.float32).copy('F');
                    for (int axis = -1; axis < shape.Length; axis++)
                    {
                        NDAxis? ax = axis < 0 ? null : axis;
                        foreach (var (name, tree, weights) in new[]
                                 {
                                     ("column-major weights", (NDExpr)turned, turned), ("computed column-major weights", (NDExpr)turned * 1.5, np.multiply(turned, 1.5)),
                                     ("weights with gaps", part, part), ("column-major float32 weights", cast, cast),
                                 })
                        {
                            int before = NDExpr.StreamingReductions;
                            string fused = Outcome(() => np.evaluate(NDExpr.Average((NDExpr)v * 2.0, ax, tree)));
                            (NDExpr.StreamingReductions - before).Should().BeGreaterThan(0, "({0}), {1}, axis {2}: the products are not written", string.Join(",", shape), name, axis);
                            fused.Should().Be(Outcome(() => np.average(np.multiply(v, 2.0), ax, weights)), "({0}), {1}, axis {2}", string.Join(",", shape), name, axis);
                        }

                        // (the average over everything is one number, and the sums along the middle axis go row by row either way)
                        if (axis >= 0 && (axis != 1 || shape.Length == 2))
                            Outcome(() => np.average(v, ax, turned)).Should().NotBe(Outcome(() => np.average(v, ax, w)), "the control: the weights' order shows, ({0}), axis {1}", string.Join(",", shape), axis);
                    }
                }
        }

        /// <summary>
        ///     Every dtype beside every dtype (NumSharp's 15, char and decimal included), with weights along an axis and of
        ///     the values' shape: the same result dtype and bits as <c>np.average</c>, or the same refusal.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryDtypePair_GivesNpAveragesResult()
        {
            var dtypes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32,
                NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single,
                NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
            };
            var values = np.array(new double[,] { { 3, 7, 1, 5 }, { 2, 0, 6, 4 }, { 9, 8, 11, 10 } });
            var line = np.array(new double[] { 2, 3, 5 });
            var full = np.array(new double[,] { { 1, 2, 3, 4 }, { 4, 3, 2, 1 }, { 5, 5, 1, 2 } });
            using (new AssertionScope())
            {
                foreach (var vt in dtypes)
                    foreach (var wt in dtypes)
                    {
                        NDArray v = values.astype(vt), w = line.astype(wt), f = full.astype(wt);
                        Outcome(() => np.evaluate(NDExpr.Average(v, 0, w))).Should().Be(
                            Outcome(() => np.average(v, 0, w)), "{0} values, one {1} weight per row", vt, wt);
                        Outcome(() => np.evaluate(NDExpr.Average(v, 1, f))).Should().Be(
                            Outcome(() => np.average(v, 1, f)), "{0} values, {1} weights of their shape, axis 1", vt, wt);
                        Outcome(() => np.evaluate(NDExpr.Average(v, weights: f))).Should().Be(
                            Outcome(() => np.average(v, weights: f)), "{0} values, {1} weights of their shape", vt, wt);
                    }
            }
        }

        /// <summary>
        ///     float16 and decimal averages are computed: NumPy's float16 values, and the decimal ones decimal arithmetic gives.
        ///     Until 2026-12-22 both raised <see cref="NotSupportedException"/> and sent the caller to np.average.
        /// </summary>
        [TestMethod]
        public void Float16AndDecimal_AreComputed()
        {
            using var h = np.arange(12).reshape(3, 4).astype(np.float16);
            using var rows = np.array(new[] { 1.0, 2.0, 5.0 }).astype(np.float16);
            using var columns = np.array(new[] { 1.0, 0.0, 2.0, 1.0 }).astype(np.float16);
            using var money = np.array(new decimal[] { 0.1m, 0.2m, 0.7m });
            using var shares = np.array(new decimal[] { 1, 1, 2 });

            using (new AssertionScope())
            {
                using var down = np.evaluate(NDExpr.Average(h, 0, rows));
                down.typecode.Should().Be(NPTypeCode.Half);
                Convert.ToHexString(Bytes(down)).Should().Be("0046004700488048");
                using var across = np.evaluate(NDExpr.Average(h, 1, columns));
                Convert.ToHexString(Bytes(across)).Should().Be("003FC045E048");
                using var flat = np.evaluate(NDExpr.Average(h, weights: NDExpr.Arr(h) + 1));
                flat.typecode.Should().Be(NPTypeCode.Half, "a Python int beside float16 keeps float16");
                Convert.ToHexString(Bytes(flat)).Should().Be("5547");
                using var paid = np.evaluate(NDExpr.Average(money, weights: shares));
                paid.typecode.Should().Be(NPTypeCode.Decimal);
                paid.ToArray<decimal>().Should().Equal(0.425m);
            }
        }

        /// <summary>
        ///     Each tree has its own broadcast: values made of a matrix and a row, or a matrix and a column, keep the matrix's
        ///     shape beside one-dimensional weights, and weights computed from one-dimensional operands stay one-dimensional.
        ///     A weight tree that broadcasts to the values' shape is weights of that shape.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ComputedSides_KeepTheirOwnShapes()
        {
            var m = np.arange(12).astype(np.float64).reshape(3, 4) * 0.3;
            var row = np.array(new[] { 0.5, 1.5, -2.0, 3.0 });
            var column = np.array(new double[,] { { 2 }, { 0.25 }, { 1 } });
            var w3 = np.array(new[] { 1.0, 2.0, 5.0 });
            var w4 = np.array(new[] { 1.0, 2.0, 5.0, 0.5 });
            var k = NDArray.Scalar(1.5);
            using (new AssertionScope())
            {
                void Same(string what, NDExpr values, NDExpr weights, int axis) =>
                    Outcome(() => np.evaluate(NDExpr.Average(values, axis, weights))).Should().Be(
                        Outcome(() => np.average(np.evaluate(values), axis, np.evaluate(weights))), what);

                Same("a row in the values, weights per row", NDExpr.Arr(m) * row, w3, 0);
                Same("a column in the values, weights per column", NDExpr.Arr(m) + column, w4, 1);
                Same("a column in the values, weights per row", NDExpr.Arr(m) + column, w3, 0);
                Same("computed weights per row", m, NDExpr.Arr(w3) * w3 + 1, 0);
                Same("a 0-d array on both sides", NDExpr.Arr(m) * k, NDExpr.Arr(w3) * k, 0);
                Same("one array on both sides", NDExpr.Arr(m) * 2, NDExpr.Arr(m) + 1, 0);
                Same("weights that broadcast to the values' shape", NDExpr.Arr(m), NDExpr.Arr(row) * 0 + column + 1, 1);
                Same("masks as weights", m, NDExpr.Arr(w3) > 1.5, 0);
                Same("a conversion on each side", NDExpr.Cast(m, np.float32), NDExpr.Cast(w3, np.int8), 0);
            }
        }

        /// <summary>
        ///     Every refusal of <c>np.average</c>, class and text: weights of another shape without an axis, of another length,
        ///     of a shape that would broadcast, scalars and literals, an axis out of the VALUES' rank (reported before the
        ///     shape), and a zero total weight, one slice's included.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Refusals_AreNumPys()
        {
            const string needsAxis = "TypeError: Axis must be specified when shapes of a and weights differ.";
            const string shape = "ValueError: Shape of weights must be consistent with shape of a along specified axis.";
            const string zero = "ZeroDivisionError: Weights sum to zero, can't be normalized";
            var m = np.arange(9).astype(np.float64).reshape(3, 3);
            var w = np.array(new[] { 1.0, 2.0, 4.0 });
            var balanced = np.array(new[] { 1.0, -2.0, 1.0 });
            var oneBalancedRow = np.array(new double[,] { { 1, 2, 4 }, { 1, -2, 1 }, { 1, 2, 4 } });
            var empty = np.zeros(new Shape(0, 3));
            string Of(NDExpr average) => Outcome(() => np.evaluate(average));

            using (new AssertionScope())
            {
                Of(NDExpr.Average(m, weights: w)).Should().Be(needsAxis);
                Of(NDExpr.Average(m, weights: w, keepdims: true)).Should().Be(needsAxis);
                Of(NDExpr.Average(m, weights: 2.0)).Should().Be(needsAxis, "a scalar weight is another shape too");
                Of(NDExpr.Average(m, weights: NDArray.Scalar(2.0))).Should().Be(needsAxis, "a 0-d array as the weight");
                Of(NDExpr.Average(2.0, weights: w)).Should().Be(needsAxis, "a scalar value");
                Of(NDExpr.Average(m, 0, w["0:2"])).Should().Be(shape, "two weights for three rows");
                Of(NDExpr.Average(m, 0, w["0:1"])).Should().Be(shape, "one weight never broadcasts");
                Of(NDExpr.Average(m, 0, w.reshape(1, 3))).Should().Be(shape, "a row of weights would broadcast");
                Of(NDExpr.Average(m, 0, w.reshape(3, 1))).Should().Be(shape, "a column of weights would broadcast");
                Of(NDExpr.Average(m, 0, 1)).Should().Be(shape, "a literal weight along an axis");
                Of(NDExpr.Average(m, 2, w)).Should().Be("AxisError: axis: axis 2 is out of bounds for array of dimension 2");
                Of(NDExpr.Average(m, -3, m)).Should().Be("AxisError: axis: axis -3 is out of bounds for array of dimension 2");
                Of(NDExpr.Average(w, 1, m)).Should().Be("AxisError: axis: axis 1 is out of bounds for array of dimension 1",
                    "the axis is the values', whatever rank the weights have");
                Of(NDExpr.Average(m, 0, balanced)).Should().Be(zero);
                Of(NDExpr.Average(m, 1, balanced)).Should().Be(zero);
                Of(NDExpr.Average(m, 1, oneBalancedRow)).Should().Be(zero, "one slice of three sums to zero");
                Of(NDExpr.Average(m, 0, NDExpr.Arr(w) - w)).Should().Be(zero, "computed weights");
                Of(NDExpr.Average(empty, weights: empty)).Should().Be(zero, "no element, no weight");
                Of(NDExpr.Average(NDExpr.Arr(m) + np.arange(4), 0, w)).Should().StartWith("IncorrectShapeException: operands could not be broadcast",
                    "a side's own mistake comes first");
            }
        }

        /// <summary>
        ///     An <c>out=</c> is checked against the VALUES' reduced shape before anything runs, so weights along the axis do
        ///     not change what fits, and a refused call leaves the array as it was.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Out_HasTheValuesReducedShape()
        {
            var m = np.arange(12).astype(np.float64).reshape(3, 4);
            var rows = np.array(new[] { 1.0, 2.0, 5.0 });
            using (new AssertionScope())
            {
                var fits = np.zeros(4);
                np.evaluate(NDExpr.Average(m, 0, rows), @out: fits).Should().BeSameAs(fits);
                fits.ToArray<double>().Should().Equal(6, 7, 8, 9);

                var kept = np.zeros(new Shape(1, 4), np.float32);
                np.evaluate(NDExpr.Average(m, 0, rows, keepdims: true), @out: kept);
                kept.ToArray<float>().Should().Equal(6, 7, 8, 9);

                var strided = np.zeros(8);
                np.evaluate(NDExpr.Average(m, 0, rows), @out: strided["::2"]);
                strided.ToArray<double>().Should().Equal(6, 0, 7, 0, 8, 0, 9, 0);

                var three = np.full(new Shape(3), -1.0);
                Action wrongShape = () => np.evaluate(NDExpr.Average(m, 0, rows), @out: three);
                wrongShape.Should().Throw<Exception>("the average over the rows has four elements, not three");
                three.ToArray<double>().Should().Equal(new[] { -1.0, -1.0, -1.0 }, "nothing was written");

                var whole = np.full(new Shape(4), -1);
                Action wrongDtype = () => np.evaluate(NDExpr.Average(m, 0, rows), @out: whole);
                wrongDtype.Should().Throw<Exception>("float64 does not go into int32 under same_kind");
                whole.ToArray<int>().Should().Equal(new[] { -1, -1, -1, -1 }, "nothing was written");
                np.evaluate(NDExpr.Average(m, 0, rows), @out: whole, casting: "unsafe").ToArray<int>().Should().Equal(6, 7, 8, 9);

                // out= over the memory being averaged: every value is read before the first write.
                var shared = np.arange(12).astype(np.float64).reshape(3, 4);
                np.evaluate(NDExpr.Average(shared, 0, rows), @out: shared["0"]);
                shared["0"].ToArray<double>().Should().Equal(6, 7, 8, 9);
            }
        }

        /// <summary>
        ///     The other ways to run a tree meet the same rule: a compiled handle over embedded arrays, a positional tree, and
        ///     a positional list whose extra operand neither side reads (it must not join either side's shape).
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void HandlesAndPositionalOperands_FollowTheSameRule()
        {
            var m = np.arange(12).astype(np.float64).reshape(3, 4);
            var rows = np.array(new[] { 1.0, 2.0, 5.0 });
            var unread = np.zeros(new Shape(5, 7));
            using (new AssertionScope())
            {
                var handle = NDExpr.Average(m, 0, rows).Compile();
                handle.Evaluate().ToArray<double>().Should().Equal(6, 7, 8, 9);
                handle.IsReduction.Should().BeTrue();
                handle.ResultType.Should().Be(NPTypeCode.Double);

                var tree = NDExpr.Average(NDExpr.Input(0), 0, NDExpr.Input(1));
                np.evaluate(tree, new[] { m, rows }).ToArray<double>().Should().Equal(6, 7, 8, 9);
                np.evaluate(tree, new[] { m, rows, unread }).ToArray<double>().Should().Equal(new double[] { 6, 7, 8, 9 }, "an unread operand");
                np.evaluate(tree, new[] { m, m }).ToArray<double>().Should().Equal(
                    np.average(m, 0, m).ToArray<double>(), "one tree serves weights of either shape");

                var pinned = tree.Compile(NPTypeCode.Double, NPTypeCode.Double);
                pinned.Evaluate(new[] { m, rows }).ToArray<double>().Should().Equal(6, 7, 8, 9);
                pinned.Evaluate(new[] { m.T.copy(), np.arange(4).astype(np.float64) }).ToArray<double>().Should().Equal(
                    np.average(m.T, 0, np.arange(4).astype(np.float64)).ToArray<double>(), "the handle pins dtypes, not shapes");
            }
        }

        /// <summary>
        ///     Weights that need a cast are added as NumPy adds them, one <c>np.getbufsize()</c> fill at a time: 100,000 float32
        ///     weights beside float64 values end in …05d, where one pairwise sum over the cast weights (what the node ran until
        ///     2026-12-22) ends in …05f. Rows longer than a fill, and one-dimensional weights longer than one, are cut the same way.
        /// </summary>
        [TestMethod]
        public void CastWeights_AreSummedInNumPysBufferFills()
        {
            using var v = np.array(NDEvaluateReferenceData.Unit(100_000, 1));
            using var w = np.array(NDEvaluateReferenceData.Wide(100_000, 2));
            using var longValues = v["0:60000"];
            using var longWeights = w["0:60000"];
            using var rows = longValues.reshape(3, 20_000);
            using var rowWeights = longWeights.reshape(3, 20_000);
            using var line = w["0:20000"];
            using (new AssertionScope())
            {
                Bits(np.evaluate(NDExpr.Average(v, weights: w))).Should().Equal(new[] { "0x3fdfe33636a4f05d" }, "every element");
                Bits(np.evaluate(NDExpr.Average(NDExpr.Arr(v) * 1.0, weights: NDExpr.Arr(w) * 1))).Should().Equal(
                    new[] { "0x3fdfe33636a4f05d" }, "computed sides, the weights still float32");
                Bits(np.evaluate(NDExpr.Average(rows, 1, rowWeights))).Should().Equal(
                    "0x3fe02b5e75f9479e", "0x3fdfab2405373b8a", "0x3fdf4b95091129b9");
                Bits(np.evaluate(NDExpr.Average(rows, 1, line))).Should().Equal(
                    "0x3fe02b5e75f9479e", "0x3fe01a67ed675a00", "0x3fdfc425be1faf60");
            }
        }

        /// <summary>
        ///     Weights computed by the caller's own function are computed once per element: both sums read them, and
        ///     <c>np.average(x, weights=f(x))</c> calls <c>f</c> once. Until 2026-12-22 the fused form called it twice, so a
        ///     function with a state gave the two sums different weights.
        /// </summary>
        [TestMethod]
        public void WeightsThatCallADelegate_AreEvaluatedOnce()
        {
            int calls = 0;
            Func<double, double> next = _ => ++calls;
            using var x = np.arange(6).astype(np.float64);
            using var block = x.reshape(2, 3);
            using (new AssertionScope())
            {
                using var flat = np.evaluate(NDExpr.Average(x, weights: NDExpr.Call(next, NDExpr.Arr(x))));
                calls.Should().Be(6, "one call per element");
                flat.ToArray<double>().Should().Equal(new[] { 3.3333333333333335 }, "weights 1..6 over 0..5");

                calls = 0;
                using var perRow = np.evaluate(NDExpr.Average(block, 1, NDExpr.Call(next, NDExpr.Arr(block))));
                calls.Should().Be(6);
                perRow.ToArray<double>().Should().Equal(new[] { 8.0 / 6, 62.0 / 15 }, "weights 1..3, then 4..6");

                calls = 0;
                using var values = np.evaluate(NDExpr.Average(NDExpr.Call(next, NDExpr.Arr(x)), weights: x));
                calls.Should().Be(6, "a function in the values is read by one sum only");
                values.ToArray<double>().Should().Equal(70.0 / 15);
            }
        }

        /// <summary>
        ///     Nodes that run as NumPy statements of their own (a float <c>FMax</c>, a text comparison) work on either side of an
        ///     average whose weights stand along an axis.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void StagedNodesOnEitherSide_KeepTheRule()
        {
            var m = np.arange(12).astype(np.float64).reshape(3, 4);
            var other = m["::-1"].copy();
            var w = np.array(new[] { 1.0, double.NaN, 5.0 });
            var ones = np.array(new[] { 1.0, 1.0, 1.0 });
            var cities = np.array(new[] { "paris", "rome", "paris" });
            using (new AssertionScope())
            {
                Outcome(() => np.evaluate(NDExpr.Average(NDExpr.FMax(m, other), 0, NDExpr.FMax(w, ones)))).Should().Be(
                    Outcome(() => np.average(np.fmax(m, other), 0, np.fmax(w, ones))));
                Outcome(() => np.evaluate(NDExpr.Average(NDExpr.FMin(m, other), weights: NDExpr.FMin(w, ones)))).Should().Be(
                    "TypeError: Axis must be specified when shapes of a and weights differ.");
                np.evaluate(NDExpr.Average(m, 0, NDExpr.Equal(cities, "paris"))).ToArray<double>().Should().Equal(
                    new double[] { 4, 5, 6, 7 }, "the mean of the two Paris rows");
            }
        }

        /// <summary>
        ///     The answer does not depend on which route computed it: with the streamed sums switched off
        ///     (<c>NDExpr.DisableStreamingReduce</c>) the engine's np.average gives the same dtype, shape, layout and bits, for
        ///     operands in C order and in F order.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void StreamedAndUnstreamedRoutes_Agree()
        {
            var rng = new System.Random(5);
            NDArray Wide(int rows, int columns, NPTypeCode dtype)
            {
                var v = new double[rows * columns];
                for (int i = 0; i < v.Length; i++)
                    v[i] = System.Math.ScaleB(rng.NextDouble() + 0.1, rng.Next(-12, 12));
                return np.array(v).reshape(rows, columns).astype(dtype);
            }

            using (new AssertionScope())
            {
                foreach (var dtype in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Int32 })
                    foreach (var (rows, columns) in new[] { (1, 7), (5, 9), (3, 300), (300, 3), (40, 257) })
                    {
                        NDArray c = Wide(rows, columns, dtype), d = Wide(rows, columns, dtype);
                        foreach (char order in "CF")
                        {
                            NDArray v = c.copy(order), w = d.copy(order);
                            foreach (var (what, make) in new (string, Func<NDExpr>)[]
                                     {
                                         ("flat", () => NDExpr.Average(v, weights: NDExpr.Arr(w) + 1)),
                                         ("axis 0", () => NDExpr.Average(NDExpr.Arr(v) * v, 0, NDExpr.Arr(w) + 1)),
                                         ("axis 1, kept", () => NDExpr.Average(v, 1, NDExpr.Arr(w) + 1, keepdims: true)),
                                     })
                            {
                                string streamed = Outcome(() => np.evaluate(make()));
                                string plain;
                                NDExpr.DisableStreamingReduce = true;
                                try
                                {
                                    plain = Outcome(() => np.evaluate(make()));
                                }
                                finally
                                {
                                    NDExpr.DisableStreamingReduce = false;
                                }
                                streamed.Should().Be(plain, "{0} ({1},{2}) in {3} order, {4}", dtype, rows, columns, order, what);
                            }
                        }
                    }
            }
        }
    }

    /// <summary>
    ///     Operands that C# and Python build bit for bit from a seed (a 64-bit linear congruential generator), for tests whose
    ///     expected bits NumPy printed over operands too long to write down.
    /// </summary>
    /// <remarks>
    ///     The Python twin: <c>s = (s * 6364136223846793005 + 1442695040888963407) mod 2**64</c>, the first element after one
    ///     step; <c>unit = (x >> 11) * 2**-53</c>; <c>wide = (unit(seed) * exp2(floor(unit(seed + 100) * 60) - 30)).astype('f4')</c>.
    /// </remarks>
    internal static class NDEvaluateReferenceData
    {
        /// <summary>The generator's raw 64-bit stream.</summary>
        /// <param name="n">Element count.</param>
        /// <param name="seed">The start state (the first element is one step after it).</param>
        /// <returns>A new array.</returns>
        internal static ulong[] Raw(int n, ulong seed)
        {
            var x = new ulong[n];
            for (int i = 0; i < n; i++)
            {
                seed = unchecked(seed * 6364136223846793005UL + 1442695040888963407UL);
                x[i] = seed;
            }
            return x;
        }

        /// <summary>float64 values in [0, 1).</summary>
        /// <param name="n">Element count.</param>
        /// <param name="seed">The seed.</param>
        /// <returns>A new array.</returns>
        internal static double[] Unit(int n, ulong seed)
        {
            var raw = Raw(n, seed);
            var x = new double[n];
            for (int i = 0; i < n; i++)
                x[i] = (raw[i] >> 11) * (1.0 / (1L << 53));
            return x;
        }

        /// <summary>float32 values spread over 60 binades, so that a float64 sum of them rounds and its bits show the order
        ///     of the additions.</summary>
        /// <param name="n">Element count.</param>
        /// <param name="seed">The seed.</param>
        /// <returns>A new array.</returns>
        internal static float[] Wide(int n, ulong seed)
        {
            double[] unit = Unit(n, seed), exponent = Unit(n, seed + 100);
            var x = new float[n];
            for (int i = 0; i < n; i++)
                x[i] = (float)(unit[i] * System.Math.ScaleB(1.0, (int)System.Math.Floor(exponent[i] * 60) - 30));
            return x;
        }
    }
}
