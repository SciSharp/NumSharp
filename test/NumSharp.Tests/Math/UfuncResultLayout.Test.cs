using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     The memory layout of FRESH results (parity QA-36): a NumPy ufunc allocates its output through NpyIter in the K
    ///     order of its operands (<c>npyiter_find_best_axis_ordering</c> + <c>npyiter_new_temp_array</c>: the axes sorted by
    ///     the operands' strides, negative strides flipped, a broadcast axis abstaining), and the functions built on ufuncs
    ///     inherit it, so a permuted, F or flipped-F operand keeps its memory order. Every expectation is NumPy 2.4.2's
    ///     <c>(flags.c_contiguous, flags.f_contiguous, strides)</c> for the same call.
    /// </summary>
    /// <remarks>
    ///     The operands: <c>P = np.arange(24.).reshape(3, 2, 4).transpose(1, 0, 2)</c> (strides (32, 64, 8)),
    ///     <c>F = np.asfortranarray(np.arange(1., 25.).reshape(2, 3, 4))</c> (strides (8, 16, 48)), <c>FF = np.flip(F, 2)</c>
    ///     (strides (8, 16, -48)), <c>B = np.broadcast_to(np.arange(1., 5.), (2, 3, 4))</c> (strides (0, 0, 8)), and the
    ///     int64 <c>Pi</c> laid out as P.
    /// </remarks>
    [TestClass]
    public class UfuncResultLayoutTests
    {
        /// <summary>A permuted float64 operand, strides (32, 64, 8): neither C nor F, dense.</summary>
        /// <returns>A fresh view (its own buffer kept alive by it).</returns>
        private static NDArray P() => np.arange(24.0).reshape(3, 2, 4).transpose(new[] { 1, 0, 2 });

        /// <summary>An F-contiguous float64 operand, strides (8, 16, 48).</summary>
        /// <returns>A fresh array.</returns>
        private static NDArray F() => np.asfortranarray(np.arange(1.0, 25.0).reshape(2, 3, 4));

        /// <summary>An F operand flipped on its last axis, strides (8, 16, -48): NpyIter flips the negative stride back.</summary>
        /// <returns>A fresh view.</returns>
        private static NDArray FF() => np.flip(F(), 2);

        /// <summary>A row broadcast to (2, 3, 4), strides (0, 0, 8): its stride-0 axes abstain in NpyIter's vote.</summary>
        /// <returns>A fresh read-only view.</returns>
        private static NDArray B() => np.broadcast_to(np.arange(1.0, 5.0), new Shape(2, 3, 4));

        /// <summary>The int64 twin of <see cref="P"/>, strides (32, 64, 8).</summary>
        /// <returns>A fresh view.</returns>
        private static NDArray Pi() => np.arange(1L, 25L).reshape(3, 2, 4).transpose(new[] { 1, 0, 2 });

        /// <summary>Asserts NumPy's flags and byte strides for a result.</summary>
        /// <param name="r">The result.</param>
        /// <param name="c">NumPy's <c>flags.c_contiguous</c>.</param>
        /// <param name="f">NumPy's <c>flags.f_contiguous</c>.</param>
        /// <param name="strides">NumPy's byte strides.</param>
        private static void Layout(NDArray r, bool c, bool f, params long[] strides)
        {
            r.strides.Should().Equal(strides);
            r.flags.c_contiguous.Should().Be(c);
            r.flags.f_contiguous.Should().Be(f);
        }

        /// <summary>
        ///     Unary ufuncs keep a permuted input's order and lay a flipped F input out as F; a K-order ravel then reads the
        ///     result in memory order (<c>np.ravel(np.negative(P), order='K')</c> is <c>-0, -1, -2, …</c>).
        /// </summary>
        [TestMethod]
        public void Unary_KeepsTheInputsMemoryOrder()
        {
            using var p = P();
            using var ff = FF();
            using var negative = np.negative(p);
            using var positive = np.positive(p);
            using var sqrt = np.sqrt(ff);
            using var positiveFF = np.positive(ff);
            using var memoryOrder = np.ravel(negative, 'K');

            Layout(negative, false, false, 32, 64, 8);
            Layout(positive, false, false, 32, 64, 8);
            Layout(sqrt, false, true, 8, 16, 48);
            Layout(positiveFF, false, true, 8, 16, 48);
            memoryOrder.ToArray<double>().Take(6).Should().Equal(-0.0, -1.0, -2.0, -3.0, -4.0, -5.0);
        }

        /// <summary>
        ///     Binary ufuncs — arithmetic, the float-tier family, ldexp and the shifts — keep the operands' K order, with a
        ///     0-d operand that never votes.
        /// </summary>
        [TestMethod]
        public void Binary_KeepsTheOperandsMemoryOrder()
        {
            using var p = P();
            using var f = F();
            using var pi = Pi();
            using var two = np.array(2.0);
            using var minusP = -p;
            using var sum = p + p;
            using var withScalar = p + two;
            using var copysign = np.copysign(p, minusP);
            using var hypot = np.hypot(f, f);
            using var arctan2 = np.arctan2(f, two);
            using var piAsDouble = pi.astype(np.float64);
            using var ldexp = np.ldexp(piAsDouble, np.array(2L));
            using var shifted = np.left_shift(pi, np.array(1L));

            Layout(sum, false, false, 32, 64, 8);
            Layout(withScalar, false, false, 32, 64, 8);
            Layout(copysign, false, false, 32, 64, 8);
            Layout(hypot, false, true, 8, 16, 48);
            Layout(arctan2, false, true, 8, 16, 48);
            Layout(ldexp, false, false, 32, 64, 8);
            Layout(shifted, false, false, 32, 64, 8);
        }

        /// <summary>Comparison and logical ufuncs and np.isclose: a bool result in the operands' K order.</summary>
        [TestMethod]
        public void ComparisonAndLogical_KeepTheOperandsMemoryOrder()
        {
            using var p = P();
            using var greater = p > 3.0;
            using var low = p > 2.0;
            using var high = p < 20.0;
            using var logicalAnd = np.logical_and(low, high);
            using var isclose = np.isclose(p, p);

            Layout(greater, false, false, 4, 8, 1);
            Layout(logicalAnd, false, false, 4, 8, 1);
            Layout(isclose, false, false, 4, 8, 1);
        }

        /// <summary>The operands of <see cref="EveryPairOfLayouts_GivesNumPysOrder"/>, all of shape (2, 3, 4) but the last.</summary>
        private static readonly string[] Laid =
        {
            "C", "F", "stepped", "reversed", "window", "inner window", "stepped F", "reversed F", "permuted", "row", "column", "number",
        };

        /// <summary>
        ///     The axes of NumPy 2.5.4's result by falling stride, for a first operand (row) and a second (column) in the order of
        ///     <see cref="Laid"/>. "102" is a result whose second axis steps farthest.
        /// </summary>
        private static readonly string[] NumPysOrders =
        {
            "012 012 012 012 012 012 012 012 012 012 012 012",
            "012 210 012 012 012 012 210 210 102 210 201 210",
            "012 012 012 012 012 012 012 012 012 012 012 012",
            "012 012 012 012 012 012 012 012 012 012 012 012",
            "012 012 012 012 012 012 012 012 012 012 012 012",
            "012 012 012 012 012 012 012 012 012 012 012 012",
            "012 210 012 012 012 012 210 210 102 210 201 210",
            "012 210 012 012 012 012 210 210 102 210 201 210",
            "012 102 012 012 012 012 102 102 102 102 012 102",
            "012 210 012 012 012 012 210 210 102 012 012 012",
            "012 201 012 012 012 012 201 201 012 012 012 012",
            "012 210 012 012 012 012 210 210 102 012 012 -",
        };

        /// <summary>An operand of <see cref="Laid"/>.</summary>
        /// <param name="layout">Its name there.</param>
        /// <param name="dtype">Its dtype.</param>
        /// <returns>Values of 1 to 7 in that layout.</returns>
        /// <exception cref="ArgumentException">There is no such layout.</exception>
        private static NDArray Lay(string layout, NPTypeCode dtype)
        {
            NDArray Of(params long[] dims) => (np.arange(dims.Aggregate(1L, (a, b) => a * b)) % 7 + 1).astype(dtype).reshape(dims);
            return layout switch
            {
                "C" => Of(2, 3, 4),
                "F" => Of(2, 3, 4).copy('F'),
                "stepped" => Of(2, 3, 8)[":, :, ::2"],
                "reversed" => Of(2, 3, 4)["::-1"],
                "window" => Of(4, 3, 4)["1:3"],
                "inner window" => Of(2, 3, 7)[":, :, 1:5"],
                "stepped F" => Of(4, 3, 4).copy('F')["::2"],
                "reversed F" => Of(2, 3, 4).copy('F')[":, ::-1"],
                "permuted" => Of(3, 2, 4).transpose(new[] { 1, 0, 2 }),
                "row" => np.broadcast_to(Of(4), new Shape(2, 3, 4)),
                "column" => np.broadcast_to(Of(2, 3, 1), new Shape(2, 3, 4)),
                "number" => Of(1).reshape(new long[0]),
                _ => throw new ArgumentException(layout),
            };
        }

        /// <summary>
        ///     Every function of two operands gives NumPy's order for every pair of layouts, and the values of the same call over
        ///     row-major copies. Row-major order wins where two operands disagree, whether or not its operand is contiguous; one
        ///     that repeats along an axis has no say about it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another order or value.</exception>
        /// <remarks>A column-major operand beside a stepped, reversed or windowed row-major one gave a column-major result (parity
        ///     QB-07), and one beside a repeated column gave np.logical_and and its siblings a row-major one.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryPairOfLayouts_GivesNumPysOrder()
        {
            var functions = new (string Name, Func<NDArray, NDArray, NDArray> Call)[]
            {
                ("add", (a, b) => np.add(a, b)), ("multiply", (a, b) => a * b), ("divide", (a, b) => np.divide(a, b)), ("floor_divide", (a, b) => np.floor_divide(a, b)),
                ("mod", (a, b) => np.mod(a, b)), ("fmod", (a, b) => np.fmod(a, b)), ("power", (a, b) => np.power(a, b)), ("maximum", (a, b) => np.maximum(a, b)),
                ("fmin", (a, b) => np.fmin(a, b)), ("arctan2", (a, b) => np.arctan2(a, b)), ("hypot", (a, b) => np.hypot(a, b)), ("copysign", (a, b) => np.copysign(a, b)),
                ("less", (a, b) => np.less(a, b)), ("greater_equal", (a, b) => a >= b), ("not_equal", (a, b) => np.not_equal(a, b)),
                ("logical_and", (a, b) => np.logical_and(a, b)), ("logical_or", (a, b) => np.logical_or(a, b)), ("logical_xor", (a, b) => np.logical_xor(a, b)),
                ("clip", (a, b) => np.clip(a, null, b)), ("divmod", (a, b) => np.divmod(a, b).Item2), ("evaluate", (a, b) => np.evaluate((NDExpr)a * b)),
                ("left_shift", (a, b) => np.left_shift(a, b)), ("gcd", (a, b) => np.gcd(a, b)), ("bitwise_or", (a, b) => np.bitwise_or(a, b)),
            };
            using var scope = new AssertionScope();
            foreach (var (first, second) in new[] { (NPTypeCode.Double, NPTypeCode.Double), (NPTypeCode.Int32, NPTypeCode.Int32), (NPTypeCode.Int32, NPTypeCode.Single) })
                for (int i = 0; i < Laid.Length; i++)
                    for (int j = 0; j < Laid.Length; j++)
                    {
                        string expected = NumPysOrders[i].Split(' ')[j];
                        if (expected == "-")
                            continue;   // two numbers give a number
                        NDArray a = Lay(Laid[i], first), b = Lay(Laid[j], second);
                        foreach (var (name, call) in functions)
                        {
                            if (first != NPTypeCode.Int32 || second != NPTypeCode.Int32)
                                if (name is "left_shift" or "gcd" or "bitwise_or")
                                    continue;   // integers only
                            var result = call(a, b);
                            string.Concat(Enumerable.Range(0, 3).OrderByDescending(k => result.strides[k])).Should().Be(expected, "{0} of {1} ({2}) and {3} ({4})", name, first, Laid[i], second, Laid[j]);
                            np.array_equal(result, call(a.copy(), b.copy())).Should().BeTrue("{0} of {1} ({2}) and {3} ({4}) computes the same", name, first, Laid[i], second, Laid[j]);
                        }
                    }
        }

        /// <summary>np.power's shortcuts for the exponents 0, 1 and 2 of integers lay their results out like the loop they stand for:
        ///     <c>np.power(f_ordered, 1)</c> was a row-major copy.</summary>
        /// <param name="exponent">The exponent, as a 0-d array.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another order or value.</exception>
        /// <remarks>NumPy 2.5.4: strides (4, 8, 24), (4, 8, 24) and (32, 64, 8) for int32, a stepped int32 and a permuted int64.</remarks>
        [NDScoped]
        [TestMethod]
        [DataRow(0), DataRow(1), DataRow(2), DataRow(3)]
        public void PowerByASmallInteger_KeepsTheBasesOrder(int exponent)
        {
            foreach (var (layout, dtype, strides) in new[] { ("F", NPTypeCode.Int32, new long[] { 4, 8, 24 }), ("stepped F", NPTypeCode.Int32, new long[] { 4, 8, 24 }), ("permuted", NPTypeCode.Int64, new long[] { 32, 64, 8 }) })
            {
                var x = Lay(layout, dtype);
                var result = np.power(x, NDArray.Scalar(exponent).astype(dtype));
                result.typecode.Should().Be(dtype);
                result.strides.Should().Equal(strides, "{0} ** {1}", layout, exponent);
                result.astype(np.int64).ToArray<long>().Should().Equal(x.astype(np.int64).ToArray<long>().Select(v => (long)System.Math.Pow(v, exponent)));
            }
        }

        /// <summary>np.where allocates through a KEEPORDER iterator over (condition, x, y).</summary>
        [TestMethod]
        public void Where_KeepsTheOperandsMemoryOrder()
        {
            using var p = P();
            using var f = F();
            using var pCond = p > 3.0;
            using var fCond = f > 3.0;
            using var minusF = -f;
            using var fromP = np.where(pCond, p, 0.0);
            using var fromF = np.where(fCond, f, minusF);

            Layout(fromP, false, false, 32, 64, 8);
            Layout(fromF, false, true, 8, 16, 48);
            fromP.ToArray<double>().Should().Equal(p.ToArray<double>().Select(v => v > 3.0 ? v : 0.0));
        }

        /// <summary>
        ///     The scans along an axis: PyUFunc_Accumulate's outer iterator allocates the output in the input's K order (the
        ///     NaN scans inherit it from NumPy's <c>np.array(a, copy=True)</c> of the input, which lays a broadcast input out
        ///     by its stride ranking).
        /// </summary>
        [TestMethod]
        public void Scans_KeepTheInputsMemoryOrder()
        {
            using var p = P();
            using var f = F();
            using var ff = FF();
            using var b = B();
            using var cumsum2 = np.cumsum(p, axis: 2);
            using var cumsum0 = np.cumsum(p, axis: 0);
            using var cumprodF = np.cumprod(f, axis: 0);
            using var cumprodFF = np.cumprod(ff, axis: 2);
            using var nancumsumB = np.nancumsum(b, axis: 1);
            using var nancumprodP = np.nancumprod(p, axis: 1);

            Layout(cumsum2, false, false, 32, 64, 8);
            Layout(cumsum0, false, false, 32, 64, 8);
            Layout(cumprodF, false, true, 8, 16, 48);
            Layout(cumprodFF, false, true, 8, 16, 48);
            Layout(nancumsumB, false, false, 24, 8, 48);
            Layout(nancumprodP, false, false, 32, 64, 8);
            // NumPy: np.cumprod(np.flip(F, 2), axis=2)[1, 2] is [24, 552, 12144, 255024] (the row 21..24 reversed, then
            // multiplied up): the relabelled result reads in logical order.
            cumprodFF["1, 2"].ToArray<double>().Should().Equal(24.0, 552.0, 12144.0, 255024.0);
        }

        /// <summary>np.diff (a subtract of two slices) and np.nan_to_num (np.array's K copy) keep the input's order.</summary>
        [TestMethod]
        public void DiffAndNanToNum_KeepTheInputsMemoryOrder()
        {
            using var p = P();
            using var f = F();
            using var ff = FF();
            using var diffP = np.diff(p, axis: 1);
            using var diffF = np.diff(f, axis: 1);
            using var nanToNumP = np.nan_to_num(p);
            using var nanToNumFF = np.nan_to_num(ff);

            Layout(diffP, false, false, 32, 64, 8);
            Layout(diffF, false, true, 8, 16, 32);
            Layout(nanToNumP, false, false, 32, 64, 8);
            Layout(nanToNumFF, false, true, 8, 16, 48);
        }

        /// <summary>
        ///     np.isreal is <c>imag(x) == 0</c> and np.iscomplex <c>imag(x) != 0</c>: of a real array the first compares fresh zeros,
        ///     which are column-major only where the array is that and not row-major (<c>PyArray_ISFORTRAN</c>), and the second answers
        ///     with zeros of its own, always row-major. A complex array has an imaginary part whose order both keep.
        /// </summary>
        /// <remarks>Strides printed by NumPy 2.5.4. np.isreal was row-major over every real array until 2026-12-23.</remarks>
        [TestMethod]
        public void IsRealAndIsComplex_HaveNumPysOrders()
        {
            using var plain = np.arange(12.0);
            using var c = plain.reshape(3, 4);
            using var turned = c.T;
            using var fortran = np.asfortranarray(c);
            using var step = fortran[":, ::2"];
            using var flipped = np.flip(fortran);
            using var row = plain["0:4"];
            using var rows = np.broadcast_to(row, new Shape(3, 4));
            using var p = P();
            using var f = F();
            using var complexF = f.astype(np.complex128);
            using var complexP = p.astype(np.complex128);
            using var ints = np.asfortranarray(np.arange(6).reshape(2, 3));

            using var scope = new AssertionScope();
            foreach (var (what, x, isreal, iscomplex) in new (string, NDArray, long[], long[])[]
                     {
                         ("row-major", c, new long[] { 4, 1 }, new long[] { 4, 1 }), ("transposed", turned, new long[] { 1, 4 }, new long[] { 3, 1 }), ("column-major", fortran, new long[] { 1, 3 }, new long[] { 4, 1 }),
                         ("every other column", step, new long[] { 2, 1 }, new long[] { 2, 1 }), ("reversed", flipped, new long[] { 4, 1 }, new long[] { 4, 1 }), ("broadcast", rows, new long[] { 4, 1 }, new long[] { 4, 1 }),
                         ("permuted", p, new long[] { 12, 4, 1 }, new long[] { 12, 4, 1 }), ("column-major, three axes", f, new long[] { 1, 2, 6 }, new long[] { 12, 4, 1 }), ("integers", ints, new long[] { 1, 2 }, new long[] { 3, 1 }),
                         ("complex, column-major", complexF, new long[] { 1, 2, 6 }, new long[] { 1, 2, 6 }), ("complex, permuted", complexP, new long[] { 4, 8, 1 }, new long[] { 4, 8, 1 }),
                     })
            {
                using var real = np.isreal(x);
                using var complex = np.iscomplex(x);
                real.strides.Should().Equal(isreal, "np.isreal, {0}", what);
                complex.strides.Should().Equal(iscomplex, "np.iscomplex, {0}", what);
            }
        }

        /// <summary>The two-output ufuncs lay both fresh outputs out in the operands' K order.</summary>
        [TestMethod]
        public void TwoOutputUfuncs_KeepTheOperandsMemoryOrder()
        {
            using var p = P();
            using var f = F();
            var (mantissa, exponent) = np.frexp(p);
            var (fractional, integral) = np.modf(f);
            var (quotient, remainder) = np.divmod(p, 3.0);

            Layout(mantissa, false, false, 32, 64, 8);
            Layout(exponent, false, false, 16, 32, 4);
            Layout(integral, false, true, 8, 16, 48);
            Layout(fractional, false, true, 8, 16, 48);
            Layout(quotient, false, false, 32, 64, 8);
            Layout(remainder, false, false, 32, 64, 8);
            foreach (var r in new[] { mantissa, exponent, fractional, integral, quotient, remainder })
                r.Dispose();
        }

        /// <summary>
        ///     The other direction: np.around with decimals != 0 allocates <c>PyArray_Empty(..., PyArray_ISFORTRAN(a))</c>,
        ///     C unless the input is F-only, never the input's K order (an integer input's cast back keeps that layout).
        /// </summary>
        [TestMethod]
        public void AroundWithDecimals_IsCUnlessTheInputIsFOnly()
        {
            using var p = P();
            using var f = F();
            using var b = B();
            using var pi = Pi();
            using var aroundP = np.around(p, 2);
            using var aroundF = np.around(f, 2);
            using var aroundB = np.around(b, 2);
            using var aroundInt = np.around(pi, -1);

            Layout(aroundP, true, false, 96, 32, 8);
            Layout(aroundF, false, true, 8, 16, 48);
            Layout(aroundB, true, false, 96, 32, 8);
            Layout(aroundInt, true, false, 96, 32, 8);
        }

        /// <summary>
        ///     np.asarray with a dtype change under <c>order='A'</c> copies in K order (PyArray_FromArray without a contiguity
        ///     flag), while the same dtype copies C (<c>PyArray_NewCopy(order='A')</c>).
        /// </summary>
        [TestMethod]
        public void AsarrayOrderA_CastCopiesInKOrder()
        {
            using var p = P();
            using var b = B();
            using var castP = np.asarray(p, np.float32, 'A');
            using var castB = np.asarray(b, np.float32, 'A');
            using var anyP = np.asanyarray(p, np.float32, 'A');
            using var sameP = np.asarray(p, np.float64, 'A', copy: true);

            Layout(castP, false, false, 16, 32, 4);
            Layout(castB, false, false, 12, 4, 24);
            Layout(anyP, false, false, 16, 32, 4);
            Layout(sameP, true, false, 96, 32, 8);
        }

        /// <summary>
        ///     Compositions: np.angle of a real input is <c>arctan2(0, z)</c> (an F input stays F; a broadcast one is C, as
        ///     the cast to float64 does not vote), and einsum's allocated output keeps a permuted operand's order.
        /// </summary>
        [TestMethod]
        public void Compositions_InheritTheUfuncLayout()
        {
            using var p = P();
            using var f = F();
            using var b = B();
            using var angleF = np.angle(f);
            using var angleB = np.angle(b);
            using var einsum = np.einsum("ijk,ijk->ijk", p, p);

            Layout(angleF, false, true, 8, 16, 48);
            Layout(angleB, true, false, 96, 32, 8);
            Layout(einsum, false, false, 32, 64, 8);
        }

        /// <summary>
        ///     Past NumPy's 64 dimensions the same rule holds through the long-axes sort: a 70-dimensional array whose three
        ///     long axes are swapped out of C order keeps their memory order through unary and binary ufuncs and a scan,
        ///     and a K-order ravel of the result reads the input's memory order.
        /// </summary>
        [TestMethod, Misaligned]
        public void SeventyDimensions_KeepTheMemoryOrderOfTheLongAxes()
        {
            var dims = Enumerable.Repeat(1L, 70).ToArray();
            dims[10] = 3;
            dims[40] = 2;
            dims[69] = 4;
            using var c = np.arange(24.0).reshape(new Shape(dims));
            using var x = np.swapaxes(c, 10, 40);   // axis 40 (extent 3) is now outermost in memory, axis 10 (extent 2) next

            using var negative = np.negative(x);
            using var sum = x + x;
            using var scan = np.cumsum(x, axis: 40);

            foreach (var r in new[] { negative, sum, scan })
            {
                r.strides[40].Should().Be(64);
                r.strides[10].Should().Be(32);
                r.strides[69].Should().Be(8);
            }
            using var memoryOrder = np.ravel(negative, 'K');
            memoryOrder.ToArray<double>().Should().Equal(Enumerable.Range(0, 24).Select(v => -(double)v));
        }

        /// <summary>
        ///     The owner's reach (about 200,000 dimensions): the K-order plan stays linear in the rank, so a permuted
        ///     200,000-dimensional operand keeps its long axes' memory order through a unary and a binary ufunc.
        /// </summary>
        [TestMethod, Misaligned]
        public void TwoHundredThousandDimensions_KeepTheMemoryOrderOfTheLongAxes()
        {
            const int rank = 200_000;
            var dims = Enumerable.Repeat(1L, rank).ToArray();
            dims[0] = 3;
            dims[100_000] = 2;
            dims[rank - 1] = 4;
            using var c = np.arange(24.0).reshape(new Shape(dims));
            using var x = np.swapaxes(c, 0, 100_000);

            using var negative = np.negative(x);
            using var sum = x + x;

            foreach (var r in new[] { negative, sum })
            {
                r.ndim.Should().Be(rank);
                var strides = r.strides;
                strides[100_000].Should().Be(64);
                strides[0].Should().Be(32);
                strides[rank - 1].Should().Be(8);
            }
        }
    }
}
