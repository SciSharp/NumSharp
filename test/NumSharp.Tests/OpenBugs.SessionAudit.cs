using System;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.Intrinsics.X86;
using AwesomeAssertions.Execution;
using NumSharp.Tests.Others;

namespace NumSharp.Tests
{
    /// <summary>
    ///     Open bugs found by the 2026-11-19 audit of the month's sessions (2026-10-19 to 2026-11-19): problems a session
    ///     reported and left without a pin. Each was reproduced on journey5 <c>76d80d36</c> before its test was written, and
    ///     every expected value, dtype and text below was printed by NumPy 2.5.4 (the oracle pin) the same day, so each
    ///     test fails until NumSharp gives NumPy's answer.
    /// </summary>
    /// <remarks>
    ///     The audit's other pins live with their areas: the empty reshape's strides in <c>OpenBugs.EmptyStrides.cs</c>, the
    ///     Debug-only complex convolution NaN in <c>LinearAlgebra/NDDotTests.cs</c>, and the analyzer, weaver and packaging
    ///     findings in <c>NumSharp.Tests.Build.Analyzer/SessionAuditOpenBugsTests.cs</c>.
    /// </remarks>
    [TestClass]
    public class OpenBugsSessionAuditTests : TestClass
    {
        // ============================================================================
        //  BUG: np.dot of an N-D array (ndim >= 3) and a vector is not NumPy's one ?dot per output.
        //
        //  NumPy's PyArray_MatrixProduct2 sends operands of at most two dimensions to cblas_matrixproduct; a larger one
        //  takes the dotfunc tail: one DOUBLE_dot / FLOAT_dot (cblas_ddot / cblas_sdot) per output element, over that
        //  element's row. NumSharp's 1-D np.dot reproduces that ?dot bit for bit (PA3a), and so does its N-D by 2-D route,
        //  but its N-D by 1-D route sums in another order: on this test's data 6 of the 15 float64 outputs of (3, 5, 64)
        //  differ in the last bits, 10 of 15 float32, 19 of 28 for (4, 7, 100) (2026-11-19), while NumSharp's own 1-D dot
        //  of each row gives NumPy's bits. Reported by the 10-30 dot session (PA3's "strided / N-D routes");
        //  NDDotTests.NDRoute_* covers the N-D by 2-D route only.
        // ============================================================================

        /// <summary>
        ///     <c>np.dot</c> of a 3-D float64 / float32 array and a vector gives NumPy's bits in every output: each output is
        ///     NumPy's 1-D dot of its row (NumPy 2.5.4 win-amd64; the operands come from <see cref="LcgArray"/>, whose
        ///     Python twin recorded the expected bytes).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the N-D by 1-D route sums in its own
        ///     order.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-dot-nd-by-vector")]
        public void Dot_NdArrayByVector_IsNumPysOneDotPerOutput()
        {
            if (!HostCpu.IsX86)
                Assert.Inconclusive("the expected bits are NumPy's OpenBLAS ?dot kernels on win-amd64 (Haswell)");

            var cases = new (ulong Seed, bool Float32, long[] Shape, string NumPyHex)[]
            {
                (91001, false, new long[] { 3, 5, 64 },
                    "d1c1355a46c3c340e7f412c6bd5d1bc1c7a0fed6a84b0f4149de441b80ff0041b82aae54554b0341234d04f12051d040a5a1d6a80c25cc40" +
                    "31c59da4b27801c1f07ecaac0093e3c0bb312a8f5d20c1c08de5e2a434fc014143a4bc08a5c50441b2fac0b468cebbc0e94a3cbdb6080041" +
                    "66da7efdd3ec2241"),
                (91002, true, new long[] { 3, 5, 64 },
                    "fb38d8478f721f45a6216ac62758c047d0f12cc97fffe84704e73e45608fbfc594933148b78c97c89f2b31c7f4b7e14790c027c8ab509748" +
                    "9df61b47"),
                (91003, false, new long[] { 4, 7, 100 },
                    "924923f7889f034184d4bf87a1e2f9405dc6d3862b2dfa40cfec34a385d732c1f6534e384604b740c20bb036678f0cc1b366134196eadc40" +
                    "03c266dbed6c1941f3cd6ab5a13cf140aa7ab8f2af9538c14a3c6407f8d2e0c01c3b40c7f7cd20c13bb7e173496aad403546cb63dc39e040" +
                    "337c072e1943514114769bb59c5f4441d5105b95807924c144e6315e5ce41941e3c67e15159e33410ad8ae1d5c5543c134da1903bbb11ec1" +
                    "9fdfe878061525c1a3cb1a83b37a02c1608f78b60b6d06415e146f8ce2fd13413bfc1b698117154193d7b04e863d4b41ce86a5b5573e35c1"),
            };

            using (new AssertionScope())
            {
                foreach (var (seed, float32, shape, numpyHex) in cases)
                {
                    // The operands in the order the Python twin drew them: the N-D array first, then the vector.
                    ulong state = seed;
                    using var a = LcgArray(ref state, shape, float32);
                    using var b = LcgArray(ref state, new[] { shape[^1] }, float32);
                    using var r = np.dot(a, b);
                    BitsShouldBe(r, numpyHex, float32 ? 4 : 8,
                        $"np.dot({(float32 ? "float32" : "float64")} ({string.Join(", ", shape)}), ({shape[^1]},))");
                }
            }
        }

        // ============================================================================
        //  BUG: a SINGLE kth places tied values in another arrangement than NumPy's.
        //
        //  NumPy's introselect_noarg / introselect_arg hand one kth of a 32- or 64-bit type to x86-simd-sort (whose
        //  network SORTS a short line), and run their scalar introselect_ for every other dtype (bool, the 8- and 16-bit
        //  integers for argpartition, complex). NumSharp's single kth keeps its own select (QuickSelect.SingleKth.cs, which
        //  says so in its header): a window of up to 16 is insertion-sorted (a stable order), a longer line is only
        //  partitioned around its kth. Probed 2026-11-19 over 779 tied rows per dtype: argpartition differs in 665 to 773
        //  of them for every dtype, partition's arrangement in 218 to 733; NumPy 2.4.2 and 2.5.4 give identical rows. The
        //  several-kth case is NumPy's exactly since QB43 (2026-11-12); the 11-12 session left this half open.
        // ============================================================================

        /// <summary>
        ///     A single kth of bool, int8, uint8, int16 or complex128 runs NumPy's scalar <c>introselect_</c> on every host
        ///     (<c>dumb_select_</c> for a kth within three of the window's start): ties land where its swaps put them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the single kth keeps NumSharp's own
        ///     arrangement.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-single-kth-ties")]
        public void PartitionSingleKth_IntroselectDtypes_PlaceTiesAsNumPy()
        {
            using (new AssertionScope())
            {
                ExpectSelect("bool [T, T, F, F]", np.array(new[] { true, true, false, false }), 0,
                    new long[] { 2, 1, 0, 3 }, np.array(new[] { false, true, true, false }));
                ExpectSelect("int8 [2, 2, 2, 2]", np.array(new sbyte[] { 2, 2, 2, 2 }), 3,
                    new long[] { 1, 0, 2, 3 }, np.array(new sbyte[] { 2, 2, 2, 2 }));
                ExpectSelect("uint8 [1, 2, 0, 1]", np.array(new byte[] { 1, 2, 0, 1 }), 0,
                    new long[] { 2, 1, 0, 3 }, np.array(new byte[] { 0, 2, 1, 1 }));
                ExpectSelect("int16 [1, 2, 0]", np.array(new short[] { 1, 2, 0 }), 0,
                    new long[] { 2, 1, 0 }, np.array(new short[] { 0, 2, 1 }));
                ExpectSelect("int16 [1, 0, 1, 0, 2]", np.array(new short[] { 1, 0, 1, 0, 2 }), 1,
                    new long[] { 1, 3, 2, 0, 4 }, np.array(new short[] { 0, 0, 1, 1, 2 }));
                ExpectSelect("complex128 [1+1j, 2, 1+1j]", np.array(new[] { new Complex(1, 1), new Complex(2, 0), new Complex(1, 1) }), 0,
                    new long[] { 0, 1, 2 }, np.array(new[] { new Complex(1, 1), new Complex(2, 0), new Complex(1, 1) }));
            }
        }

        /// <summary>
        ///     A single kth of int32, int64 or float64 goes to x86-simd-sort, whose sorting network SORTS a short line: a
        ///     17-element line comes back fully sorted on every x86 host, and on an AVX2 host (no AVX-512) its ties land in
        ///     the network's order. NumPy 2.5.4 on this machine (i9-13900K, AVX2).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a short line is only partitioned.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-single-kth-ties")]
        public void PartitionSingleKth_SimdSortDtypes_ShortLineIsNumPysSortedLine()
        {
            if (!HostCpu.IsX86)
                Assert.Inconclusive("NumPy hands a 32- / 64-bit single kth to x86-simd-sort on x86 hosts only");

            var seventeen = new long[] { 0, 2, 1, 1, 1, 2, 0, 1, 1, 1, 0, 2, 0, 1, 0, 2, 0 };
            var floats17 = new double[] { 0, 2, 1, 2, 1, 1, 2, 1, 2, 2, 2, 0, 1, 1, 0, 1, 2 };
            using (new AssertionScope())
            {
                // The values: a line of 17 is within every x86-simd-sort network, so it is sorted whatever the vector width.
                np.array_equal(np.partition(np.array(seventeen.Select(v => (int)v).ToArray()), 0),
                        np.array(new[] { 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2 }))
                    .Should().BeTrue("np.partition(int32 line of 17, 0) is the sorted line in NumPy");
                np.array_equal(np.partition(np.array(seventeen), 0),
                        np.array(new long[] { 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2 }))
                    .Should().BeTrue("np.partition(int64 line of 17, 0) is the sorted line in NumPy");
                np.array_equal(np.partition(np.array(floats17), 0),
                        np.array(new double[] { 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2 }))
                    .Should().BeTrue("np.partition(float64 line of 17, 0) is the sorted line in NumPy");

                // The tie order is the AVX2 network's; an AVX-512 host's network orders ties its own way.
                if (!Avx512F.IsSupported)
                {
                    np.argpartition(np.array(new[] { 0, 1, 2, 0, 1, 1, 1 }), 0).ToArray<long>()
                        .Should().Equal(new long[] { 0, 3, 1, 4, 6, 5, 2 }, "np.argpartition(int32 [0,1,2,0,1,1,1], 0)");
                    np.argpartition(np.array(new long[] { 1, 1, 0, 0 }), 0).ToArray<long>()
                        .Should().Equal(new long[] { 3, 2, 1, 0 }, "np.argpartition(int64 [1,1,0,0], 0)");
                    np.argpartition(np.array(new[] { 2.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 2.0 }), 0).ToArray<long>()
                        .Should().Equal(new long[] { 6, 4, 1, 3, 5, 0, 2, 7 }, "np.argpartition(float64 [2,1,2,1,0,1,0,2], 0)");
                    np.argpartition(np.array(seventeen), 0).ToArray<long>()
                        .Should().Equal(new long[] { 0, 6, 12, 10, 14, 16, 3, 7, 13, 9, 4, 8, 2, 5, 11, 1, 15 },
                            "np.argpartition(int64 line of 17, 0)");
                    np.argpartition(np.array(floats17), 0).ToArray<long>()
                        .Should().Equal(new long[] { 0, 11, 14, 2, 7, 12, 5, 4, 15, 13, 1, 3, 6, 10, 8, 9, 16 },
                            "np.argpartition(float64 line of 17, 0)");
                }
            }
        }

        // ============================================================================
        //  BUG: a non-native byte order survives np.dtype but not the arrays built with it.
        //
        //  np.dtype(">i4") keeps byteorder '>' since the dtype-system Stage A (AuditV2 T1.51 is a regression pin), but
        //  every allocator and astype stores the array native: np.zeros / np.empty / np.ones / np.full / np.array /
        //  astype with '>i4' all report '<i4' and hold little-endian bytes. NumPy keeps '>i4' and stores big-endian.
        //  Reported by the 11-08 port-map probe ("np.zeros(3, '>i4') silently native byte order").
        // ============================================================================

        /// <summary>
        ///     Every array built with <c>'&gt;i4'</c> keeps it: <c>dtype.str</c> is <c>'&gt;i4'</c>, <c>byteorder</c> is
        ///     <c>'&gt;'</c>, and the buffer holds big-endian elements (NumPy 2.5.4's <c>tobytes()</c>).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the allocators store native.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-byte-order")]
        public void NonNativeDtype_IsKeptByTheAllocatorsAndAstype()
        {
            var bigEndian = np.dtype(">i4");
            var cases = new (string Name, Func<NDArray> Make, string NumPyBytes)[]
            {
                ("np.zeros(3, '>i4')", () => np.zeros(3, bigEndian), "000000000000000000000000"),
                ("np.empty(3, '>i4')", () => np.empty(new Shape(3), bigEndian), null),
                ("np.ones(3, '>i4')", () => np.ones(new Shape(3), bigEndian), "000000010000000100000001"),
                ("np.full(3, 7, '>i4')", () => np.full(new Shape(3), 7, bigEndian), "000000070000000700000007"),
                ("np.array([1, 2], dtype='>i4')", () => np.array(new[] { 1, 2 }, dtype: bigEndian), "0000000100000002"),
                ("np.arange(3).astype('>i4')", () => np.arange(3).astype(bigEndian), "000000000000000100000002"),
            };

            using (new AssertionScope())
            {
                foreach (var (name, make, numpyBytes) in cases)
                {
                    using var x = make();
                    x.dtype.str.Should().Be(">i4", "{0}: NumPy keeps the requested byte order", name);
                    x.dtype.byteorder.Should().Be('>', "{0}", name);
                    // np.empty's bytes are whatever the buffer held, so only its descriptor is compared.
                    if (numpyBytes != null)
                        Convert.ToHexString(x.tobytes()).ToLowerInvariant().Should().Be(numpyBytes, "{0}: big-endian elements", name);
                }
            }
        }

        // ============================================================================
        //  BUG: StringDType() < StringDType() answers instead of raising.
        //
        //  NumPy's dtype richcompare gives NotImplemented for two StringDType descriptors under every ordering, so Python
        //  raises its own TypeError; DType's ordering operators (DType.cs) answer by safe casting instead: < False, <= True,
        //  > False, >= True. Equality and the mixed comparisons (StringDType against f8 or U3) are NumPy's already.
        //  Reported by the 11-02 strings session ("not pinned by any test").
        // ============================================================================

        /// <summary>
        ///     Ordering two <c>StringDType()</c> descriptors raises NumPy's TypeError with Python's text, for all four
        ///     operators; <c>==</c>, <c>StringDType() &lt; f8</c> and <c>U3 &lt; StringDType()</c> keep answering.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the operators answer.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-stringdtype-ordering")]
        public void StringDTypeOrdering_RaisesNumPysTypeError()
        {
            const string between = " not supported between instances of 'numpy.dtypes.StringDType' and 'numpy.dtypes.StringDType'";
            DType t = np.dtypes.StringDType();
            DType other = np.dtypes.StringDType();

            using (new AssertionScope())
            {
                new Action(() => _ = t < other).Should().Throw<TypeError>().WithMessage("'<'" + between);
                new Action(() => _ = t <= other).Should().Throw<TypeError>().WithMessage("'<='" + between);
                new Action(() => _ = t > other).Should().Throw<TypeError>().WithMessage("'>'" + between);
                new Action(() => _ = t >= other).Should().Throw<TypeError>().WithMessage("'>='" + between);

                // What NumPy answers without raising stays answered (NumPy 2.5.4: True, False, False).
                (t == other).Should().BeTrue("StringDType() == StringDType()");
                (t < np.dtype("f8")).Should().BeFalse("StringDType() < f8");
                (np.dtype("U3") < t).Should().BeFalse("U3 < StringDType()");
            }
        }

        // ============================================================================
        //  BUG: np.vectorize / np.frompyfunc refuse a function over text.
        //
        //  NumPy's vectorize and frompyfunc call the Python function per element of any dtype; NumSharp's Vectorized
        //  accepts only the 15 numeric NPTypeCode element types, so a Func<string, long> (or a string result with
        //  otypes='U') throws ArgumentException ("Parameter 0 type String is not one of the 15 supported NPTypeCode
        //  dtypes") when the call starts. Reported by the 11-08 text-support session; the owner placed vectorize and
        //  frompyfunc over text with the B4 work (decided, not built).
        // ============================================================================

        /// <summary>
        ///     <c>np.vectorize(len)</c> over a <c>&lt;U3</c> array is int64 <c>[1, 2, 3]</c>; a function returning text
        ///     with <c>otypes=['U']</c> over int64 is <c>&lt;U1</c> <c>['0', '1', '2']</c>; <c>np.frompyfunc(len, 1, 1)</c>
        ///     gives the lengths <c>[1, 2]</c> (an object array in NumPy, which NumSharp does not have: its values are
        ///     compared).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception (or the ArgumentException) while text
        ///     element types are refused.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-vectorize-text")]
        public void VectorizeAndFrompyfunc_OverText_ComputeAsNumPy()
        {
            using var words = np.array(new[] { "a", "bb", "ccc" });
            using var lengths = np.vectorize((Func<string, long>)(s => s.Length))(words);
            lengths.dtype.str.Should().Be("<i8");
            lengths.ToArray<long>().Should().Equal(1L, 2L, 3L);

            using var digits = np.vectorize((Delegate)(Func<long, string>)(v => v.ToString(CultureInfo.InvariantCulture)),
                new[] { np.dtype("U") }).Call(np.arange(3));
            digits.dtype.str.Should().Be("<U1", "otypes=['U'] lets the results size the text (NumPy: <U1)");
            NDArray.AsStringArray(digits).Should().Equal("0", "1", "2");

            using var fromPy = np.frompyfunc((Func<string, long>)(s => s.Length), 1, 1).Call(np.array(new[] { "a", "bb" }));
            fromPy.astype(np.int64).ToArray<long>().Should().Equal(1L, 2L);
        }

        // ============================================================================
        //  BUG: np.array of a C# array whose element type NumSharp cannot store throws ArgumentNullException('descr').
        //
        //  np.array(DateTime[]) / np.array(Guid[]) / np.array(TimeSpan[]) reach the typed route with no descriptor for the
        //  element type and fail on a null argument. NumPy builds an object array from datetime / uuid / timedelta items,
        //  and NumSharp's object[] route already refuses that with its own text ("a DateTime item makes NumPy build an
        //  object array, a dtype NumSharp does not have"); the typed route should give the same refusal. With
        //  dtype='M8[us]' NumPy builds datetime64[us]; NumSharp has that descriptor but no storage yet, and its storage
        //  refusal (or NumPy's array, once Stage C lands) is the answer. Reported by the 11-08 StringDType-NA session.
        // ============================================================================

        /// <summary>
        ///     <c>np.array</c> of a <c>DateTime[]</c>, <c>Guid[]</c> or <c>TimeSpan[]</c> raises the object-array
        ///     NotSupportedException the <c>object[]</c> route raises; with <c>dtype='M8[us]'</c> it is the datetime64
        ///     storage refusal, or NumPy's <c>&lt;M8[us]</c> array.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the typed route throws
        ///     ArgumentNullException.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-unsupported-element-type")]
        public void ArrayOfAnUnsupportedElementType_IsTheObjectArrayRefusal()
        {
            using (new AssertionScope())
            {
                new Action(() => np.array(new[] { new DateTime(2020, 1, 1) }).Dispose()).Should().Throw<NotSupportedException>()
                    .WithMessage("a DateTime item makes NumPy build an object array, a dtype NumSharp does not have");
                new Action(() => np.array(new[] { Guid.Empty }).Dispose()).Should().Throw<NotSupportedException>()
                    .WithMessage("a Guid item makes NumPy build an object array, a dtype NumSharp does not have");
                new Action(() => np.array(new[] { TimeSpan.FromSeconds(1) }).Dispose()).Should().Throw<NotSupportedException>()
                    .WithMessage("a TimeSpan item makes NumPy build an object array, a dtype NumSharp does not have");

                NDArray stamped = null;
                Exception refused = null;
                try
                {
                    stamped = np.array(new[] { new DateTime(2020, 1, 1) }, dtype: np.dtype("M8[us]"));
                }
                catch (Exception e)
                {
                    refused = e;
                }

                if (refused != null)
                    refused.Should().BeOfType<NotSupportedException>("datetime64 has a descriptor but no storage yet")
                        .Which.Message.Should().StartWith("dtype dtype('<M8[us]') has no NumSharp storage yet");
                else
                    using (stamped)
                        stamped.dtype.str.Should().Be("<M8[us]", "NumPy: np.array([datetime(2020, 1, 1)], dtype='M8')");
            }
        }

        // ============================================================================
        //  BUG: ddof and correction take only integers, so NumPy's fractional divisor cannot be asked for.
        //
        //  NumPy's var / std divide by max(N - ddof, 0) with any real ddof (np.var([1, 2, 3], ddof=1.5) is 1.333...);
        //  NumSharp's np.var / np.std / np.nanvar / np.nanstd declare `int ddof` and `int? correction`. The
        //  api-parameter-parity plan lists "a fractional ddof / correction is still open". Reported by the 10-31
        //  np-layer session (P10). The test finds the overload by reflection so that it compiles before the fix.
        // ============================================================================

        /// <summary>
        ///     <c>np.var([1, 2, 3], ddof=1.5)</c> is 1.3333333333333333, <c>np.std</c> with it 1.1547005383792515, and
        ///     <c>np.var(..., correction=1.5)</c> 1.3333333333333333 (NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while no overload takes a fraction.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-fractional-ddof")]
        public void VarStd_FractionalDdofAndCorrection_AreNumPysDivisor()
        {
            using var a = np.array(new[] { 1.0, 2.0, 3.0 });
            using (new AssertionScope())
            {
                ReduceWithFraction("var", a, "ddof", 1.5).Should().Be(1.3333333333333333);
                ReduceWithFraction("std", a, "ddof", 1.5).Should().Be(1.1547005383792515);
                ReduceWithFraction("var", a, "correction", 1.5).Should().Be(1.3333333333333333);
            }
        }

        // ============================================================================
        //  BUG: the no-loop TypeError names a C# int literal int32, where NumPy names a Python int int64.
        //
        //  A C# integer literal is NumSharp's Python int (weak under NEP 50, ufuncs.md), and NumPy's no-loop text names a
        //  Python int by its default descriptor, int64. NumSharp names the literal's C# width: "(dtype('S1'),
        //  dtype('int32'))". A C# double literal already gives NumPy's float64. Reported by the 10-29 strings session (78
        //  replay cases, "not fixed"); the existing text tests pass an explicit int64 operand (NDArray.Scalar(1L)).
        // ============================================================================

        /// <summary>
        ///     <c>S1 + 1</c>, <c>1 + S1</c>, <c>U1 + 1</c> and <c>np.add(U1, 1)</c> raise NumPy's no-loop text naming
        ///     <c>dtype('int64')</c>; <c>U1 * 2.5</c> keeps naming <c>dtype('float64')</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the text names int32.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-noloop-int-literal")]
        public void NoLoopError_NamesAnIntLiteralAsNumPysInt64()
        {
            using var s1 = np.array(new[] { "a" }).astype(np.dtype("S1"));
            using var u1 = np.array(new[] { "a" });
            const string Add = "ufunc 'add' did not contain a loop with signature matching types ";

            using (new AssertionScope())
            {
                new Action(() => (s1 + 1).Dispose()).Should().Throw<UFuncTypeError>()
                    .WithMessage(Add + "(dtype('S1'), dtype('int64')) -> None");
                new Action(() => (1 + s1).Dispose()).Should().Throw<UFuncTypeError>()
                    .WithMessage(Add + "(dtype('int64'), dtype('S1')) -> None");
                new Action(() => (u1 + 1).Dispose()).Should().Throw<UFuncTypeError>()
                    .WithMessage(Add + "(dtype('<U1'), dtype('int64')) -> None");
                new Action(() => np.add(u1, 1).Dispose()).Should().Throw<UFuncTypeError>()
                    .WithMessage(Add + "(dtype('<U1'), dtype('int64')) -> None");
                new Action(() => (u1 * 2.5).Dispose()).Should().Throw<UFuncTypeError>()
                    .WithMessage("ufunc 'multiply' did not contain a loop with signature matching types (dtype('<U1'), dtype('float64')) -> None");
            }
        }

        // ============================================================================
        //  BUG: GetData<T>() writes through an array whose WRITEABLE flag is off.
        //
        //  GetData<T>() returns the live ArraySlice<T> of a contiguous array of T, and its setter writes the buffer whatever
        //  the array's flags say: after a.setflags(write: false), a write through it lands. NumPy's only window onto the
        //  buffer, memoryview(a), is read-only for such an array (TypeError: cannot modify read-only memory), and an item
        //  write raises ValueError: assignment destination is read-only. Reported by the 11-09 TensorFlow.NET migration
        //  (25 of 29 tried writes were stopped; this one was not).
        // ============================================================================

        /// <summary>
        ///     A write through <c>GetData&lt;double&gt;()</c> of a read-only array never reaches the array: either the
        ///     access or the write is refused, or the slice is a copy.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the write lands.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-getdata-readonly")]
        public void GetData_OfAReadOnlyArray_DoesNotWriteThrough()
        {
            using var a = np.arange(3.0);
            a.setflags(write: false);
            try
            {
                var data = a.GetData<double>();
                data[0] = 99.0;
            }
            catch (Exception e) when (e is ValueError or TypeError or InvalidOperationException or NotSupportedException)
            {
                // A refusal is NumPy's behavior (a read-only memoryview); the array must be unchanged either way.
            }

            a.flags.writeable.Should().BeFalse();
            a.GetAtIndex<double>(0).Should().Be(0.0, "a read-only array keeps its values (NumPy 2.5.4: [0.0, 1.0, 2.0])");
        }

        // ============================================================================
        //  BUG: the multi-dimensional export is spelled ToMuliDimArray.
        //
        //  NDArray's public ToMuliDimArray<T>() (Casting/NDArrayToMultiDimArray.cs) carries the typo GitHub issues #428 and
        //  #499 report; 0.80.0 and 0.81.0 still ship it, with no correctly spelled member beside it. Reported again by the
        //  11-08 issue triage.
        // ============================================================================

        /// <summary>NDArray has a public <c>ToMultiDimArray</c>, the name issue #428 asks for.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception while only the misspelled name exists.</exception>
        [TestMethod, OpenBugs(IssueUrl = "https://github.com/SciSharp/NumSharp/issues/428")]
        public void ToMultiDimArray_IsSpelledAsItsName()
        {
            var exports = typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Instance)
                .Select(m => m.Name).Where(n => n.StartsWith("ToMul", StringComparison.Ordinal)).Distinct().ToArray();
            exports.Should().Contain("ToMultiDimArray", "issues #428 / #499: ToMuliDimArray is a typo; today NDArray has {0}",
                string.Join(", ", exports));
        }

        // ============================================================================
        //  BUG: the README example's LinearRegression (Others/ReadmeExample.cs) is not its Python twin.
        //
        //  ReadmeExample.py standardizes with (X - np.mean(X, 0)) / np.std(X, 0); the C# port writes
        //  (X - np.mean(X, 0) / np.std(X, 0)) in its constructor, score() and predict() (C#'s precedence divides first,
        //  issue #580). score(X, y) also assigns the standardized matrix to this.X instead of the local, so it multiplies
        //  the raw 3-column X by the 4-row params and throws. Reported by the 11-08 issue triage.
        // ============================================================================

        /// <summary>
        ///     Fitted on deterministic data, the C# example gives its Python twin's answers (NumPy 2.5.4, the twin minus its
        ///     unused imports): the parameters, <c>score()</c>, the first predictions and <c>score(X2, y2)</c> on other data.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception (or the shape error of score(X, y)) while
        ///     the port differs from its twin.</exception>
        [TestMethod, OpenBugs(IssueUrl = "https://github.com/SciSharp/NumSharp/issues/580")]
        public void ReadmeExample_LinearRegression_MatchesItsPythonTwin()
        {
            var (x, y) = ReadmeData(40, 0);
            var (x2, y2) = ReadmeData(25, 5);
            var model = new LinearRegression(x, y).fit();

            // NumPy 2.5.4; the C# alpha is a float (0.03f), which moves the converged parameters by under 1e-15 relative.
            double[] numpyParams = { 4.396874999999986, 2.519719060635437, -1.2222012989276096, 0.5880891912518722 };
            double[] numpyPredict = { -0.6720768704315021, 6.208165619833744, 6.805615306521041, 5.066834379020783, 5.664284065708081 };

            var fitted = model.get_params().astype(np.float64).flatten().ToArray<double>();
            for (int i = 0; i < numpyParams.Length; i++)
                fitted[i].Should().BeApproximately(numpyParams[i], 1e-9 * System.Math.Abs(numpyParams[i]), "params[{0}]", i);

            // score() before predict(): the C# predict() overwrites the model's y with its result.
            model.score().Should().BeApproximately(0.99764246f, 1e-6f, "score() on the training data");

            var predicted = model.predict(x).astype(np.float64).flatten().ToArray<double>();
            for (int i = 0; i < numpyPredict.Length; i++)
                predicted[i].Should().BeApproximately(numpyPredict[i], 1e-9 * System.Math.Abs(numpyPredict[i]), "predict(X)[{0}]", i);

            model.score(x2, y2).Should().BeApproximately(0.9922093f, 1e-6f, "score(X2, y2) standardizes X2 itself");
        }

        // ============================================================================
        //  BUG: the missing-backend message says Core has no factorisation, while its LU family computes without one.
        //
        //  DefaultLinalgEngine's MissingBackend text (and the OpenBlasMissingBackendException / np.linalg remarks) says
        //  "NumSharp.Core is 100 % managed C# and ships no matrix factorisation of its own", but det, slogdet, solve and inv
        //  compute through the managed LU (ManagedLu.cs, linalg-einsum.md). Reported by the 11-04 docs review; the message
        //  is NumSharp's own (NumPy always has LAPACK), so the pin asserts the false claim is gone.
        // ============================================================================

        /// <summary>
        ///     <c>np.linalg.det</c> computes without a backend (NumPy 2.5.4: 5.000000000000001 for <c>[[2, 1], [1, 3]]</c>),
        ///     so the message a backend-only call raises does not say Core ships no factorisation.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the message denies the managed LU.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-missing-backend-text")]
        public void MissingBackendMessage_DoesNotDenyTheManagedLuFamily()
        {
            using var square = np.array(new[,] { { 2.0, 1.0 }, { 1.0, 3.0 } });
            // Read the settable property once (a test-then-call races OpenBlasEngine.Disable(), CLAUDE.md).
            var backend = square.TensorEngine.Blas;
            if (backend != null)
                Assert.Inconclusive("a matrix backend is installed in this process, so no call raises the missing-backend message");

            using (var det = np.linalg.det(square))
                det.GetDouble().Should().Be(5.000000000000001, "the LU family computes without a backend");

            new Action(() => np.linalg.cholesky(square)).Should().Throw<OpenBlasMissingBackendException>()
                .Which.Message.Should().NotContain("ships no matrix factorisation of its own",
                    "det / slogdet / solve / inv factorise through the managed LU");
        }

        // ============================================================================
        //  BUG (Debug builds): np.array(T[][]) asserts strides[1] == 1, false for an empty level.
        //
        //  np.array<T>(T[][]) (Creation/np.array.cs) checks Debug.Assert(strides[1] == 1) after allocating its result, but a
        //  zero-size result gets all-zero strides since the allocation rule of 2026-11-08 (Shape.ForFreshAllocation,
        //  NumPy's), so [[], []] trips it: a Debug build fails Creation's EmptyLevels_EndTheDims with the assertion, a
        //  Release build compiles the assert out and passes. Reported by the 11-10 Gym.NET session ("5 unit failures on
        //  untouched base ... one Debug.Assert").
        // ============================================================================

        /// <summary>
        ///     <c>np.array(new int[][] { [], [] })</c> is NumPy's empty <c>(2, 0)</c> array with strides <c>(0, 0)</c>
        ///     (NumPy 2.5.4: <c>np.array([[], []], dtype=np.int32)</c>) in every build: passes in Release, fails in Debug
        ///     until the assertion accepts an empty level.
        /// </summary>
        /// <exception cref="Exception">The test host's translated Debug.Assert failure in a Debug build.</exception>
        [TestMethod, OpenBugs(IssueUrl = "session-audit-2026-11-19-jagged-empty-level-assert")]
        public void ArrayOfJaggedRows_EmptyLevel_KeepsItsDebugInvariant()
        {
            using var rows = np.array(new int[][] { new int[0], new int[0] });
            rows.shape.Should().Equal(2L, 0L);
            rows.strides.Should().Equal(0L, 0L);
        }

        // ---- helpers ------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     One double of NDDotTests' generator: Knuth's MMIX LCG drawn twice, the sign and an exponent in [-10, 10] from
        ///     the first draw, a full mantissa from the second, the integer arithmetic the Python twin repeats.
        /// </summary>
        /// <param name="state">The stream's state, advanced two steps.</param>
        /// <returns>The next double of the stream.</returns>
        private static double LcgValue(ref ulong state)
        {
            ulong a = state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
            ulong b = state = unchecked(state * 6364136223846793005UL + 1442695040888963407UL);
            ulong sign = a >> 63;
            long e = (long)((a >> 52) & 0x1F) % 21 - 10;
            return BitConverter.Int64BitsToDouble((long)((sign << 63) | ((ulong)(e + 1023) << 52) | (b >> 12)));
        }

        /// <summary>
        ///     A C-contiguous array of <paramref name="shape"/> filled from the stream in C order: float64 as drawn, float32
        ///     rounded from each double (as NumPy's astype rounds it).
        /// </summary>
        /// <param name="state">The stream's state, advanced two steps per element.</param>
        /// <param name="shape">The array's shape.</param>
        /// <param name="float32">True for float32, false for float64.</param>
        /// <returns>The fresh array (the caller owns it).</returns>
        private static NDArray LcgArray(ref ulong state, long[] shape, bool float32)
        {
            long n = shape.Aggregate(1L, (p, d) => p * d);
            if (float32)
            {
                var f = new float[n];
                for (long i = 0; i < n; i++)
                    f[i] = (float)LcgValue(ref state);
                return np.array(f).reshape(shape);
            }

            var d64 = new double[n];
            for (long i = 0; i < n; i++)
                d64[i] = LcgValue(ref state);
            return np.array(d64).reshape(shape);
        }

        /// <summary>
        ///     Compares <paramref name="r"/>'s bytes with NumPy's element by element and reports how many elements differ and
        ///     the first of them, so a failure shows the size of the divergence rather than one mismatched hash.
        /// </summary>
        /// <param name="r">NumSharp's result.</param>
        /// <param name="numpyHex">NumPy's <c>tobytes().hex()</c> of the same result.</param>
        /// <param name="itemSize">The element size in bytes (4 for float32, 8 for float64).</param>
        /// <param name="what">The call, for the failure message.</param>
        private static void BitsShouldBe(NDArray r, string numpyHex, int itemSize, string what)
        {
            byte[] got = r.tobytes();
            byte[] want = Convert.FromHexString(numpyHex);
            got.Length.Should().Be(want.Length, "{0}: NumPy's result size", what);
            if (got.Length != want.Length)
                return;

            int differ = 0, first = -1;
            for (int i = 0; i < want.Length; i += itemSize)
            {
                if (got.AsSpan(i, itemSize).SequenceEqual(want.AsSpan(i, itemSize)))
                    continue;
                differ++;
                if (first < 0)
                    first = i / itemSize;
            }

            differ.Should().Be(0, "{0} must be NumPy's bits in all {1} outputs; the first differing output is flat index {2}",
                what, want.Length / itemSize, first);
        }

        /// <summary>
        ///     Asserts NumPy's single-kth <c>argpartition</c> indices and <c>partition</c> values for one input.
        /// </summary>
        /// <param name="what">The input, for the failure message.</param>
        /// <param name="a">The line (the helper disposes it).</param>
        /// <param name="kth">The single kth.</param>
        /// <param name="numpyArg">NumPy's <c>np.argpartition(a, kth)</c>.</param>
        /// <param name="numpyPart">NumPy's <c>np.partition(a, kth)</c> (the helper disposes it).</param>
        private static void ExpectSelect(string what, NDArray a, int kth, long[] numpyArg, NDArray numpyPart)
        {
            using (a)
            using (numpyPart)
            using (var arg = np.argpartition(a, kth))
            using (var part = np.partition(a, kth))
            {
                arg.ToArray<long>().Should().Equal(numpyArg, "np.argpartition({0}, {1})", what, kth);
                np.array_equal(part, numpyPart).Should().BeTrue("np.partition({0}, {1}) is NumPy's {2}, NumSharp gives {3}",
                    what, kth, numpyPart.ToString(), part.ToString());
            }
        }

        /// <summary>
        ///     Calls <c>np.&lt;name&gt;(a, …)</c> through the first overload whose <paramref name="keyword"/> parameter takes a
        ///     fraction (double, float, or their nullables), every other parameter at its default, so the test compiles while
        ///     the parameter is still an integer and fails with a named reason instead.
        /// </summary>
        /// <param name="name">The np function: var, std, nanvar or nanstd.</param>
        /// <param name="a">The operand (not disposed here).</param>
        /// <param name="keyword">ddof or correction.</param>
        /// <param name="value">The fractional value to pass.</param>
        /// <returns>The 0-d result as a double.</returns>
        /// <exception cref="Exception">The assertion framework's failure exception when no overload takes a fraction.</exception>
        private static double ReduceWithFraction(string name, NDArray a, string keyword, double value)
        {
            static bool IsFraction(Type t) => (Nullable.GetUnderlyingType(t) ?? t) is var u && (u == typeof(double) || u == typeof(float));

            // An overload qualifies when its first parameter is the array and everything but the keyword has a default.
            var method = typeof(np).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == name)
                .FirstOrDefault(m =>
                {
                    var ps = m.GetParameters();
                    return ps.Length > 0 && ps[0].ParameterType == typeof(NDArray)
                           && ps.Any(p => p.Name == keyword && IsFraction(p.ParameterType))
                           && ps.Skip(1).All(p => p.Name == keyword || p.HasDefaultValue);
                });
            method.Should().NotBeNull("np.{0} has no overload whose {1}= takes a fraction (NumPy's {1}=1.5); today it is an int",
                name, keyword);
            if (method == null)
                return double.NaN;

            var parameters = method.GetParameters();
            var args = new object[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
            {
                var p = parameters[i];
                args[i] = i == 0 ? a
                    : p.Name == keyword ? Convert.ChangeType(value, Nullable.GetUnderlyingType(p.ParameterType) ?? p.ParameterType, CultureInfo.InvariantCulture)
                    : p.DefaultValue;
            }

            using var r = (NDArray)method.Invoke(null, args);
            return r.GetDouble();
        }

        /// <summary>
        ///     The README example's data, built with the same IEEE operations as the Python twin's:
        ///     <c>X[i, j] = ((i*7 + j*13 + shift) % 17) / 4 + j</c> (exact) and
        ///     <c>y[i] = 1.5 + 2*X0 - X1 + 0.5*X2 + ((i % 5) - 2) * 0.1</c>, evaluated left to right in both languages.
        /// </summary>
        /// <param name="n">The number of samples.</param>
        /// <param name="shift">Offsets the pattern, so a second data set differs from the first.</param>
        /// <returns>X as an (n, 3) float64 array and y as an (n,) float64 array.</returns>
        private static (NDArray X, NDArray y) ReadmeData(int n, int shift)
        {
            var x = new double[n, 3];
            var y = new double[n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < 3; j++)
                    x[i, j] = ((i * 7 + j * 13 + shift) % 17) / 4.0 + j;
                y[i] = 1.5 + 2.0 * x[i, 0] - x[i, 1] + 0.5 * x[i, 2] + ((i % 5) - 2) * 0.1;
            }

            return (np.array(x), np.array(y));
        }
    }
}
