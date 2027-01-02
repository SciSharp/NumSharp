using System;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    /// <summary>
    ///     The bugs found by the 2026-11-21 review of <c>NDExpr</c> / <c>np.evaluate</c> on journey5 <c>bb8593f8</c>: a
    ///     differential fuzz of 64,000 random expression trees against NumPy 2.5.4 (every tree replayed through the default,
    ///     forced-scalar, no-trivial-loop, no-streaming, no-direct-op, positional and compiled routes), plus a read of the
    ///     binding, typing, program-cache and host code. Every expected value, dtype and text below was printed by NumPy
    ///     2.5.4 (the oracle pin) the same day, and every test was run and seen to fail before it was committed.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     All are fixed and stay as regression pins (no <c>[OpenBugs]</c> tag, a "FIXED" header). Twelve the same day: the
    ///     0-d-parameter cast, generic Call kernels, the binding check without an operand list, Average's unread 0-d
    ///     operand and its axis rank, Min / Max / Mean along an empty axis, the axis reductions' out= shape and
    ///     casting=, the no-loop TypeErrors, compiled-expression delegates, and np.real / np.imag of a literal, with
    ///     <see cref="FixedReview_EdgeCases_AreNumPys"/> holding their corners and
    ///     <see cref="FlatReduction_OutOfAnotherRank_IsNumPys"/> the flat out= texts found while fixing the axis ones. The
    ///     others on 2026-12-22, with the findings of the next review (<c>OpenBugs.NDExpr.cs</c>) that had their causes.
    ///     </para>
    ///     <para>
    ///     The two-process hazards first: a kernel is cached per STRUCTURE (the program cache and the kernel cache are
    ///     process-wide), so a test whose defect depends on which spelling of a structure compiled first uses literal values
    ///     no other test uses; nothing here clears a cache, and no test needs <c>[DoNotParallelize]</c>.
    ///     </para>
    ///     <para>
    ///     Found by the same review and NOT pinned here, because they are the library's and not the fused path's:
    ///     <c>np.clip(int16, uint16, float16)</c> was float64 where NumPy's three-input ufunc gives float32, and
    ///     <c>np.power(empty int64, -1)</c> raised where NumPy returns the empty array (both fixed on 2026-12-22 with their
    ///     nodes); a non-bool <c>where=</c> raises <see cref="ArgumentException"/> where NumPy raises <c>TypeError</c>.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class OpenBugsNDExprReviewTests : TestClass
    {
        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): the vectorized fused kernel's stack frame grew with the tree (about quadratically
        //  with the operand count), and a tree of some 85 array operands or 600 nodes ended the PROCESS with a stack overflow.
        //
        //  Measured 2026-11-21 (net10.0, x64, DOTNET_JitDisasm of NDInnerLoop_Fused_*): a sum of 10 / 20 / 40 / 80
        //  distinct float64 arrays compiles to 27 KB / 81 KB / 355 KB / 1.1 MB of machine code with a frame of
        //  13 KB / 62 KB / 416 KB / 1.35 MB. On the default 1.5 MB stack `a0 + a1 + ... + a89` (float64, float32 or
        //  int32) is a stack overflow, which .NET cannot catch: the process dies with exit code 0xC00000FD and no
        //  exception. A chain `((x + 1) + 1) + ...` of 600 additions does the same (550 survives), a balanced sum of
        //  1,000 leaves too, and one of 4,000 leaves is an InvalidProgramException. A thread with a smaller stack (a
        //  macOS secondary thread has 512 KB) dies at about half those sizes. The scalar body is not affected
        //  (NDExpr.ForceScalar evaluates 1,000 operands and a 5,000-node chain), so the growth is the SIMD shell's.
        //  NumPy has no limit of the kind below its 64-operand NPY_MAXARGS per ufunc call, which a chain of binary
        //  ufuncs never meets.
        //
        //  The square came from the loop for repeating operands: it chose per operand, with a branch, between the vector it had
        //  loaded and the one it had repeated, while the operands loaded so far waited on the evaluation stack, and the JIT
        //  spills the whole stack where branches meet. Which operands repeat is part of a loop's identity now, an operand is
        //  loaded where the tree reads it, and a large tree is several kernels (DirectILKernelGenerator.FusedLoop.cs,
        //  NDExpr.Blocks.cs). NDEvaluateLargeTreeTests evaluates 300 arrays and 60,000 levels.
        //
        //  A stack overflow cannot be asserted in-process, so the test measures the stack the kernel WRITES on a thread
        //  whose stack is large enough to survive it: 4.5 KB for either tree, where a plain np.add writes 5.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): evaluating a sum of 64 arrays, or a chain of 300 additions, does not need
        ///     hundreds of kilobytes of stack. The first wrote 813 KB and the second 370 KB below the caller, and about a third
        ///     more operands or twice the nodes overflowed the default stack and ended the process.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a kernel's frame grows with the tree
        ///     again.</exception>
        [TestMethod]
        public void FusedKernel_StackFrame_DoesNotGrowWithTheTree()
        {
            var arrays = Enumerable.Range(0, 64).Select(i => np.array(new double[] { i, i + 1 })).ToArray();
            using var x = np.array(new double[] { 1, 2, 3 });
            try
            {
                NDExpr sum = NDExpr.Arr(arrays[0]);
                for (int i = 1; i < arrays.Length; i++)
                    sum = sum + NDExpr.Arr(arrays[i]);

                NDExpr chain = NDExpr.Arr(x);
                for (int i = 0; i < 300; i++)
                    chain = chain + 1;

                using (new AssertionScope())
                {
                    // A stack probe can touch a full OS page below the frame. Compare to a
                    // small expression on the same thread setup, including on 16 KiB pages.
                    NDExpr small = NDExpr.Arr(arrays[0]) + NDExpr.Arr(arrays[1]);
                    long baseline = StackBytesWrittenBy(() => np.evaluate(small).Dispose());
                    long limit = System.Math.Max(16 * 1024L, baseline + 8 * 1024L);
                    StackBytesWrittenBy(() => np.evaluate(sum).Dispose()).Should().BeLessThan(limit,
                        "a fused sum of 64 float64 arrays must fit a small frame; 90 operands overflowed the 1.5 MB default stack");
                    StackBytesWrittenBy(() => np.evaluate(chain).Dispose()).Should().BeLessThan(limit,
                        "a fused chain of 300 additions must fit a small frame; 600 overflowed the 1.5 MB default stack");
                }
            }
            finally
            {
                foreach (var a in arrays)
                    a.Dispose();
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): a 0-d operand bound BEFORE an array operand of another dtype made a cast
        //  result garbage.
        //
        //  A 0-d input is hoisted into the kernel as a parameter and leaves the iterator's operand list
        //  (NDExprProgram.IteratorOperands). When the result needs a cast (dtype=, or an out= of another dtype) the host
        //  handed NDIter the operand dtypes with `Array.Copy(program.InputTypes, opDtypes, nData)`: the first nData INPUT
        //  dtypes, parameters included, instead of the dtypes of the nData iterator operands. With the parameter first,
        //  the array operand was named with the parameter's dtype, the buffered iterator cast it to that dtype, and the
        //  kernel read the cast bytes as the array's own dtype: `k * x` (k a 0-d int64, x float32) with dtype=float32 gave
        //  [3e-45, 6e-45, 8e-45, 1.1e-44]. EvaluateCore now names each iterator operand with its own dtype.
        // ============================================================================

        /// <summary>
        ///     Guards the iterator operands' dtypes on the cast route: <c>np.evaluate(k * x, dtype: X)</c> and
        ///     <c>np.evaluate(k * x, out: o)</c> with a 0-d <c>k</c> bound first are the uncast result cast to the target, as
        ///     <c>(k * x).astype(X)</c> is in NumPy 2.5.4: [3, 5, 7, 9] and [2, 4, 6, 8].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an iterator operand is named with
        ///     a parameter's dtype again.</exception>
        [TestMethod]
        public void ZeroDimOperandBeforeAnArray_WithACastResult_IsTheUncastResultCast()
        {
            using var k = NDArray.Scalar(2L);
            using var x = np.array(new float[] { 1.5f, 2.5f, 3.5f, 4.5f });
            using var kd = NDArray.Scalar(2.0);
            using var xi = np.array(new sbyte[] { 1, 2, 3, 4 });
            using var target = np.zeros(new Shape(4), NPTypeCode.Single);

            using (new AssertionScope())
            {
                using var viaDtype = np.evaluate(NDExpr.Arr(k) * NDExpr.Arr(x), dtype: np.float32);
                viaDtype.ToArray<float>().Should().Equal(new[] { 3f, 5f, 7f, 9f },
                    "(np.array(2) * float32[1.5, 2.5, 3.5, 4.5]).astype(float32)");

                np.evaluate(NDExpr.Arr(k) * NDExpr.Arr(x), @out: target);
                target.ToArray<float>().Should().Equal(new[] { 3f, 5f, 7f, 9f },
                    "np.multiply(np.array(2), float32[...], out=float32)");

                using var narrower = np.evaluate(NDExpr.Arr(kd) * NDExpr.Arr(xi), dtype: np.float32);
                narrower.ToArray<float>().Should().Equal(new[] { 2f, 4f, 6f, 8f },
                    "(np.array(2.0) * int8[1, 2, 3, 4]).astype(float32)");
            }
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): a literal node used at two places of one tree got ONE dtype, the last
        //  place's.
        //
        //  A weak literal adopts the dtype of the operand it meets, so one ConstNode instance used twice can need two
        //  dtypes. The typing pass records dtypes in a dictionary keyed by NODE REFERENCE
        //  (ConstNode.AdoptWeakType: `nodeTypes[this] = adopted`), so the second adoption overwrote the first and
        //  both uses emitted the literal at that dtype; the first use then converted it to its own dtype.
        //    - NDExpr.MaxMagnitude(a, b) = Where(|a| >= |b|, a, b) uses b twice: |b| types the literal int64 (np.abs of a
        //      Python int), the Where branch types it float64. Emitted as float64, 9223372036854775806 is 2**63, which
        //      does not fit the int64 |b| read it back as, so the condition was true and the answer was `a`.
        //      NDExpr.Coalesce(literal, x) and NDExpr.IsClose(a, literal, ..) share the shape.
        //    - A user's own `var k = NDExpr.Const(0.7); a64 * k + a32 * k` computed the float64 product with
        //      float32(0.7), wrong from the 8th digit.
        //  The program and kernel caches keyed on structure, not on node sharing, so whichever spelling of a structure
        //  compiled first decided the kernel for both. Binding gives each reader of a literal a literal of its own now
        //  (NDExprBindContext.ForReader), so a bound tree never types one twice. More cases, an operand list and the
        //  iterator's CompileNumPy among them: NDEvaluateSharedNodeTests.SharedLiteral_IsTypedByEachReader.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): one literal node in two dtype contexts is typed per use, as NumPy types each
        ///     statement: <c>np.where(np.abs(d) &gt;= np.abs(9223372036854775806), d, 9223372036854775806)</c> is the literal
        ///     twice, and <c>d * 0.7 + f * 0.7</c> multiplies the float64 array by float64 0.7 (NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a shared literal takes the dtype
        ///     of its last use again.</exception>
        [TestMethod]
        public void OneLiteralNodeInTwoDtypeContexts_IsTypedPerUse()
        {
            using var d = np.array(new double[] { 3, 4 });
            using var d2 = np.array(new double[] { 1, 2 });
            using var f = np.array(new float[] { 0.5f, 0.5f });

            using (new AssertionScope())
            {
                // The combinator shares its second argument between np.abs (int64) and the where branch (float64).
                using var magnitude = np.evaluate(NDExpr.MaxMagnitude(NDExpr.Arr(d), NDExpr.Const(9223372036854775806L)));
                magnitude.ToArray<double>().Should().Equal(new[] { 9.223372036854776E+18, 9.223372036854776E+18 },
                    "np.where(np.abs(d) >= np.abs(9223372036854775806), d, 9223372036854775806)");

                // The caller's own shared literal: a float64 use first, a float32 use last.
                var k = NDExpr.Const(0.7);
                using var mixed = np.evaluate(NDExpr.Arr(d2) * k + NDExpr.Arr(f) * k);
                BitsShouldBe(mixed, "333333cbccccf03f666666fefffffb3f", "float64[1, 2] * 0.7 + float32[0.5, 0.5] * 0.7");
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): two instantiations of one generic method passed to NDExpr.Call shared a
        //  kernel.
        //
        //  A static method compiles to a direct `call`, and the kernel's identity carried the method as
        //  DeclaringType.FullName + Name + MetadataToken + the module's MVID (CallNode.BuildMethodSignatureId), the same
        //  for every instantiation of a generic METHOD (a generic TYPE's arguments are in FullName). So the second
        //  instantiation was served the first one's kernel and called the first one's code. The id now carries the
        //  method's type arguments (CallNode.StructureEquals compares the same text, so the program cache follows).
        // ============================================================================

        /// <summary>
        ///     Guards the Call node's method identity: <c>NDExpr.Call(TimesSizeOf&lt;int&gt;, x)</c> and
        ///     <c>NDExpr.Call(TimesSizeOf&lt;long&gt;, x)</c> are two functions, x times 4 and x times 8.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the second instantiation runs the
        ///     first one's kernel again.</exception>
        [TestMethod]
        public void Call_GenericMethodInstantiations_AreSeparateKernels()
        {
            using var x = np.array(new double[] { 1, 2, 3 });
            using (new AssertionScope())
            {
                using var four = np.evaluate(NDExpr.Call<double, double>(TimesSizeOf<int>, NDExpr.Arr(x)));
                four.ToArray<double>().Should().Equal(new double[] { 4, 8, 12 }, "TimesSizeOf<int> multiplies by sizeof(int)");

                using var eight = np.evaluate(NDExpr.Call<double, double>(TimesSizeOf<long>, NDExpr.Arr(x)));
                eight.ToArray<double>().Should().Equal(new double[] { 8, 16, 24 }, "TimesSizeOf<long> multiplies by sizeof(long)");
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): a positional leaf in a tree evaluated WITHOUT an operand list bound to an
        //  embedded array.
        //
        //  With an operand list, a tree that mixes NDExpr.Input(i) and embedded arrays is refused ("expression mixes
        //  embedded array leaves with a positional operand list - use one binding style"). Without one, binding numbers
        //  the embedded arrays 0, 1, ... and an Input(i) leaf already carries a number, so Input(0) silently read the
        //  first embedded array: `Input(0) + Arr(a)` was a + a, and `Arr(a) * Arr(b) + Input(1)` was a * b + b.
        //  NDExpr.ResolveSlow checked the mix only for `positional is not null`; the structural walk now records a
        //  positional leaf and the embedded form refuses it.
        // ============================================================================

        /// <summary>
        ///     Guards the binding check in both directions: <c>np.evaluate(NDExpr.Input(0) + NDExpr.Arr(a))</c> has no operand
        ///     for its positional leaf and is refused, as the same tree is when an operand list is given.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the positional leaf reads the
        ///     first embedded array again.</exception>
        [TestMethod]
        public void PositionalLeafWithoutAnOperandList_IsRefused()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            Action evaluate = () => np.evaluate(NDExpr.Input(0) + NDExpr.Arr(a)).Dispose();
            evaluate.Should().Throw<ArgumentException>("the positional leaf names an operand the call does not have")
                .WithMessage("*mixes embedded array leaves with a positional operand list*");
        }

        // ============================================================================
        //  FIXED (regression pins): an operand the tree (or one sub-program) did not read still took part in it.
        //
        //  (1) FIXED 2026-12-22. Every array of a positional operand list joined the iterator, read or not: an unread operand
        //      stretched the result's shape, and a reduction then counted the stretched elements
        //      (np.evaluate(Sum(Input(0)), [a, a2]) with a of shape (3,) and a2 of shape (2, 3) was 12, not np.sum(a) = 6).
        //      Only the operands that leaves name are inputs of the program now.
        //  (2) FIXED 2026-11-21. A 0-d operand is hoisted as a kernel parameter whether the tree reads it or not, and the
        //      vector prologue broadcast it at "its own dtype's container": VectorBits * sizeof(param) / sizeof(lane)
        //      (NDExprParamPlan.EmitPrologue). The mixed-width plan only admits NODE dtypes of half the lane, so an
        //      unread parameter of another ratio asked for a 64-, 1024- or 2048-bit vector and the kernel build threw
        //      NotSupportedException("SIMD width 1024 not supported"). The prologue now builds no vector for a parameter
        //      the tree does not read (the typing pass's node table names the read inputs).
        //  (2) is what NDExpr.Average hit without any positional list: its values and weights trees are built as two
        //  programs over the call's WHOLE input list (NDExprProgram.AvgValuesProgram / AvgWeightsProgram), so a 0-d
        //  operand read by only one of them is an unread parameter of the other.
        // ============================================================================

        /// <summary>
        ///     Regression pin of (2): <c>NDExpr.Average(x, weights: k * x)</c> with a 0-d <c>k</c> computes, NumPy 2.5.4's
        ///     <c>np.average(int16[1..17], weights=np.array(3, uint64) * x)</c> being 11.666666666666666.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the values program fails to build
        ///     its unread parameter's vector again.</exception>
        [TestMethod]
        public void Average_ZeroDimOperandInOneOfItsTrees_Computes()
        {
            using var x = np.array(Enumerable.Range(1, 17).Select(v => (short)v).ToArray());
            using var k = NDArray.Scalar(3UL);
            using var r = np.evaluate(NDExpr.Average(NDExpr.Arr(x), weights: NDExpr.Arr(k) * NDExpr.Arr(x)));
            using (new AssertionScope())
            {
                r.typecode.Should().Be(NPTypeCode.Double, "np.average of an integer array is float64");
                BitsShouldBe(r, "5555555555552740", "np.average(x, weights=np.array(3, np.uint64) * x)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a positional operand the tree does not read changes neither the result's shape
        ///     nor a reduction's value, and does not make the kernel build fail: the unfused statement over the operands the tree
        ///     names. Every listed operand joined the iterator. The wider coverage is <c>NDEvaluateInputTests</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an unread operand takes part
        ///     again.</exception>
        [TestMethod]
        public void PositionalOperandTheTreeDoesNotRead_DoesNotTakePart()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var wider = np.arange(6).reshape(2, 3).astype(NPTypeCode.Double);
            using var x = np.array(Enumerable.Range(1, 17).Select(v => (short)v).ToArray());
            using var k = NDArray.Scalar(3UL);

            using (new AssertionScope())
            {
                using var sum = np.evaluate(NDExpr.Sum(NDExpr.Input(0)), new[] { a, wider });
                sum.ToArray<double>().Should().Equal(new[] { 6.0 }, "np.sum(a) of [1, 2, 3]");

                using var doubled = np.evaluate(NDExpr.Input(0) * 2, new[] { a, wider });
                doubled.shape.Should().Equal(new long[] { 3 }, "a * 2 has a's shape");

                Action unreadScalar = () => np.evaluate(NDExpr.Input(0) * 2, new[] { x, k }).Dispose();
                unreadScalar.Should().NotThrow("an unread 0-d operand has no vector to build");
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): NDExpr.Average checked its axis against the rank of the first operand bound,
        //  not of the values.
        //
        //  A valid axis raised AxisError("axis 1 is out of bounds for array of dimension 1") when the first array the
        //  tree mentions has a lower rank than the broadcast values (a (4,) row against a (2, 3, 4) block). The streamed
        //  route (TryStreamWeightedAverage) normalized the axis against ops[0]'s rank before declining operands of
        //  different dims; it now declines them first, and the materialize route checks the axis in the broadcast rank.
        // ============================================================================

        /// <summary>
        ///     Guards the average's axis rank: <c>NDExpr.Average(values, axis, weights)</c> takes its axis in the broadcast
        ///     values' rank, NumPy 2.5.4's <c>np.average(w1 * 0 + v, weights=v + 1, axis=1)</c> for a (4,) <c>w1</c> and a
        ///     (2, 3, 4) <c>v</c>, and the same for <c>axis=-2</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the axis is checked against the
        ///     first operand's rank again.</exception>
        [TestMethod]
        public void Average_AxisIsTakenInTheBroadcastRank()
        {
            const string NumPyBytes =
                "8988888888881840c7711cc7711c1b408661188661181e40abaaaaaaaaaa2040a1a0a0a0a0a030407b09ed25b4973140fc08ee23b88f3240" +
                "8988888888883340";
            using var v = np.arange(24).reshape(2, 3, 4).astype(NPTypeCode.Double);
            using var row = np.array(new double[] { 1, 2, 3, 4 });

            using (new AssertionScope())
            {
                foreach (int axis in new[] { 1, -2 })
                {
                    // The (4,) row is the first array the tree mentions.
                    using var r = np.evaluate(NDExpr.Average(NDExpr.Arr(row) * 0 + NDExpr.Arr(v), axis, NDExpr.Arr(v) + 1, false));
                    r.shape.Should().Equal(new long[] { 2, 4 }, "axis {0} of a (2, 3, 4) block", axis);
                    BitsShouldBe(r, NumPyBytes, $"np.average(row * 0 + v, weights=v + 1, axis={axis})");
                }
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pins): an axis reduction over an EMPTY axis returned its seed.
        //
        //  DefaultEngine.EvaluateAxisReduce (gone since 2026-12-22) seeded the accumulator with the reduction's identity and
        //  skipped the fold when the reduced axis had no elements. Sum, Prod, Any and All have an identity and NumPy returns it. Max and Min
        //  have none (NumPy: ValueError "zero-size array to reduction operation maximum which has no identity", raised
        //  even when the result itself is empty), and the seed came back as the answer: -inf / +inf for floats, the
        //  dtype's extremes for integers. Mean returned the seed 0 where NumPy divides 0 by 0 (NaN, with a
        //  RuntimeWarning). The route then raised NumPy's error for Min / Max and wrote NaN for Mean; since 2026-12-22 the
        //  engine's own np.min / np.max / np.mean answer.
        // ============================================================================

        /// <summary>
        ///     Guards the no-identity rule: <c>Min</c> / <c>Max</c> along an empty axis raise NumPy's <c>ValueError</c> (a
        ///     bare leaf and a computed child), and an axis whose RESULT is empty still reduces to the empty array.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the seed is returned again.</exception>
        [TestMethod]
        public void MinMax_AlongAnEmptyAxis_RaiseNumPysValueError()
        {
            using var empty = np.zeros(new Shape(0), NPTypeCode.Double);
            using var block = np.zeros(new Shape(3, 0, 2), NPTypeCode.Double);

            using (new AssertionScope())
            {
                Action min = () => np.evaluate(NDExpr.Min(NDExpr.Arr(empty), 0, false)).Dispose();
                min.Should().Throw<ValueError>("np.min(np.zeros(0), axis=0)")
                    .WithMessage("zero-size array to reduction operation minimum which has no identity");

                Action max = () => np.evaluate(NDExpr.Max(NDExpr.Arr(block), 1, false)).Dispose();
                max.Should().Throw<ValueError>("np.max(np.zeros((3, 0, 2)), axis=1)")
                    .WithMessage("zero-size array to reduction operation maximum which has no identity");

                Action computed = () => np.evaluate(NDExpr.Max(NDExpr.Arr(block) * 2, 1, false)).Dispose();
                computed.Should().Throw<ValueError>("np.max(np.zeros((3, 0, 2)) * 2, axis=1)")
                    .WithMessage("zero-size array to reduction operation maximum which has no identity");

                // The control: reducing a non-empty axis of an empty array has nothing to refuse.
                using var none = np.evaluate(NDExpr.Max(NDExpr.Arr(block), 0, false));
                none.shape.Should().Equal(new long[] { 0, 2 }, "np.max(np.zeros((3, 0, 2)), axis=0) is the empty (0, 2) array");
            }
        }

        /// <summary>
        ///     Guards the empty mean: <c>Mean</c> along an empty axis is NaN in the result dtype for float64, float32,
        ///     float16 and integer children, as <c>np.mean(np.zeros((0, 2), dtype), axis=0)</c> is.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the zero seed is returned again.</exception>
        [TestMethod]
        public void Mean_AlongAnEmptyAxis_IsNaN()
        {
            using (new AssertionScope())
            {
                foreach (var (dtype, result) in new[]
                         {
                             (NPTypeCode.Double, NPTypeCode.Double), (NPTypeCode.Single, NPTypeCode.Single),
                             (NPTypeCode.Half, NPTypeCode.Half), (NPTypeCode.Int32, NPTypeCode.Double),
                         })
                {
                    using var empty = np.zeros(new Shape(0, 2), dtype);
                    using var mean = np.evaluate(NDExpr.Mean(NDExpr.Arr(empty), 0, keepdims: false));
                    mean.typecode.Should().Be(result, "np.mean of {0} along an empty axis", dtype);
                    using var asDouble = mean.astype(NPTypeCode.Double);
                    asDouble.ToArray<double>().Should().OnlyContain(v => double.IsNaN(v),
                        "np.mean(np.zeros((0, 2), {0}), axis=0) is [nan, nan]", dtype);
                }
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pins): an axis reduction's out= was checked for its dtype only.
        //
        //  The flat reductions validated out= (ValidateFlatReduceOut); the axis forms ended in
        //  `UnmanagedStorage.Copyto(@out, reduced, NPY_SAME_KIND_CASTING)` (the axis, delegating, stat and average routes of
        //  the time), a broadcasting copy with a fixed rule. So:
        //    - an out= of another rank was filled by BROADCASTING the result into it (Sum(a, 0) of a (3, 4) array into a
        //      (2, 4) out wrote the four sums twice), where NumPy raises "output parameter for reduction operation add
        //      has the wrong number of dimensions: Found 2 but expected 1"; a keepdims result went into a (4,) out,
        //      where NumPy says "Found 1 but expected 2 (must match the operand's when keepdims=True)";
        //    - casting='unsafe' passed the keyword check and then the copy raised InvalidCastException("... according
        //      to the rule 'same_kind'"), while the flat form of the same reduction wrote the cast value.
        //  Every axis route then checked out='s shape before computing with NumPy's reduction checks
        //  (ReductionArguments.ValidateOperands, the ufunc each kind reduces through; np.argmax's own text for the index
        //  kinds). Since 2026-12-22 the reduction IS np.sum / np.max / ... with its out=; an explicit casting= is np.evaluate's
        //  own keyword and decides instead of the function's rule.
        // ============================================================================

        /// <summary>
        ///     Guards the axis out= shape check: an axis reduction refuses an <c>out=</c> of another rank with NumPy's
        ///     <c>ValueError</c> instead of broadcasting its result into it (texts of NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the result is broadcast into the
        ///     out array again.</exception>
        [TestMethod]
        public void AxisReduction_OutOfAnotherRank_IsRefused()
        {
            using var a = np.arange(12).reshape(3, 4).astype(NPTypeCode.Double);
            NDExpr leaf = NDExpr.Arr(a);
            var reductions = new (string Name, Func<NDExpr> Tree, NPTypeCode Out, string Text)[]
            {
                ("sum", () => NDExpr.Sum(leaf, 0, keepdims: false), NPTypeCode.Double, "output parameter for reduction operation add has the wrong number of dimensions: Found 2 but expected 1"),
                ("max", () => NDExpr.Max(leaf, 0, false), NPTypeCode.Double, "output parameter for reduction operation maximum has the wrong number of dimensions: Found 2 but expected 1"),
                ("mean", () => NDExpr.Mean(leaf, 0, keepdims: false), NPTypeCode.Double, "output parameter for reduction operation add has the wrong number of dimensions: Found 2 but expected 1"),
                ("any", () => NDExpr.Any(leaf, 0, false), NPTypeCode.Boolean, "output parameter for reduction operation logical_or has the wrong number of dimensions: Found 2 but expected 1"),
                ("ptp", () => NDExpr.Ptp(leaf, 0, false), NPTypeCode.Double, "output parameter for reduction operation maximum has the wrong number of dimensions: Found 2 but expected 1"),
                ("nanmax", () => NDExpr.NanMax(leaf, 0, false), NPTypeCode.Double, "output parameter for reduction operation fmax has the wrong number of dimensions: Found 2 but expected 1"),
                ("var", () => NDExpr.Var(leaf, 0, keepdims: false, ddof: 0), NPTypeCode.Double, "output parameter for reduction operation add has the wrong number of dimensions: Found 2 but expected 1"),
                ("nanmean", () => NDExpr.NanMean(leaf, 0, keepdims: false), NPTypeCode.Double, "output parameter for reduction operation add has the wrong number of dimensions: Found 2 but expected 1"),
                ("argmax", () => NDExpr.ArgMax(leaf, 0, false), NPTypeCode.Int64, "output array does not match result of np.argmax."),
            };

            using (new AssertionScope())
            {
                foreach (var (name, tree, outType, text) in reductions)
                {
                    using var twoRows = np.zeros(new Shape(2, 4), outType);
                    Action evaluate = () => np.evaluate(tree(), @out: twoRows);
                    evaluate.Should().Throw<ValueError>("np.{0}(a, axis=0, out=<a (2, 4) array>) has a (4,) result", name)
                        .WithMessage(text);
                }

                using var flat = np.zeros(new Shape(4), NPTypeCode.Double);
                Action keepdims = () => np.evaluate(NDExpr.Sum(leaf, 0, keepdims: true), @out: flat);
                keepdims.Should().Throw<ValueError>("np.sum(a, axis=0, keepdims=True, out=<a (4,) array>) has a (1, 4) result")
                    .WithMessage("output parameter for reduction operation add has the wrong number of dimensions: Found 1 but " +
                                 "expected 2 (must match the operand's when keepdims=True)");
            }
        }

        /// <summary>
        ///     Guards the FLAT twin of the out= checks, found while fixing the axis form: a flat reduction's out of another
        ///     rank is NumPy's <see cref="ValueError"/>, naming the ufunc the kind reduces through (np.mean / np.var
        ///     through <c>add</c>, np.ptp through <c>maximum</c>, np.nanmax through <c>fmax</c>; the route used to name
        ///     <c>mean</c>, <c>var</c>, <c>ptp</c>, <c>nanmax</c> and raise a bare <see cref="ArgumentException"/>), with
        ///     the keepdims suffix, and np.argmax's own text (texts of NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a flat out= text regresses.</exception>
        [TestMethod]
        public void FlatReduction_OutOfAnotherRank_IsNumPys()
        {
            using var a = np.arange(12).reshape(3, 4).astype(NPTypeCode.Double);
            NDExpr leaf = NDExpr.Arr(a);
            const string Rank = " has the wrong number of dimensions: Found 1 but expected 0";
            var reductions = new (string Call, Func<NDExpr> Tree, string Text)[]
            {
                ("np.mean(a, out=np.zeros(2))", () => NDExpr.Mean(leaf), "output parameter for reduction operation add" + Rank),
                ("np.var(a, out=np.zeros(2))", () => NDExpr.Var(leaf), "output parameter for reduction operation add" + Rank),
                ("np.ptp(a, out=np.zeros(2))", () => NDExpr.Ptp(leaf), "output parameter for reduction operation maximum" + Rank),
                ("np.nanmax(a, out=np.zeros(2))", () => NDExpr.NanMax(leaf), "output parameter for reduction operation fmax" + Rank),
                ("np.prod(a, out=np.zeros(2))", () => NDExpr.Prod(leaf), "output parameter for reduction operation multiply" + Rank),
            };

            using (new AssertionScope())
            {
                foreach (var (call, tree, text) in reductions)
                {
                    using var two = np.zeros(new Shape(2));
                    Action evaluate = () => np.evaluate(tree(), @out: two);
                    evaluate.Should().Throw<ValueError>(call).WithMessage(text);
                }

                using var threeAxes = np.zeros(new Shape(1, 1, 1));
                Action keepdims = () => np.evaluate(NDExpr.Sum(leaf, keepdims: true), @out: threeAxes);
                keepdims.Should().Throw<ValueError>("np.sum(a, keepdims=True, out=np.zeros((1, 1, 1)))")
                    .WithMessage("output parameter for reduction operation add has the wrong number of dimensions: Found 3 " +
                                 "but expected 2 (must match the operand's when keepdims=True)");

                using var indices = np.zeros(new Shape(2), NPTypeCode.Int64);
                Action argmax = () => np.evaluate(NDExpr.ArgMax(leaf), @out: indices);
                argmax.Should().Throw<ValueError>("np.argmax(a, out=np.zeros(2, intp))")
                    .WithMessage("output array does not match result of np.argmax.");
            }
        }

        /// <summary>
        ///     Guards the axis out= cast: <c>casting: "unsafe"</c> lets an axis reduction write a float result into an
        ///     integer <c>out=</c>, as it lets the flat reduction: [12, 15, 18, 21] and [8, 9, 10, 11].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the final copy applies
        ///     <c>same_kind</c> whatever the keyword says again.</exception>
        [TestMethod]
        public void AxisReduction_UnsafeCasting_WritesTheCastResult()
        {
            using var a = np.arange(12).reshape(3, 4).astype(NPTypeCode.Double);
            using var sums = np.zeros(new Shape(4), NPTypeCode.Int32);
            using var maxima = np.zeros(new Shape(4), NPTypeCode.Int32);

            using (new AssertionScope())
            {
                Action sum = () => np.evaluate(NDExpr.Sum(NDExpr.Arr(a), 0, keepdims: false), @out: sums, casting: "unsafe");
                sum.Should().NotThrow("casting='unsafe' was accepted for this out=");
                sums.ToArray<int>().Should().Equal(new[] { 12, 15, 18, 21 }, "the column sums cast to int32");

                Action max = () => np.evaluate(NDExpr.Max(NDExpr.Arr(a), 0, false), @out: maxima, casting: "unsafe");
                max.Should().NotThrow("casting='unsafe' was accepted for this out=");
                maxima.ToArray<int>().Should().Equal(new[] { 8, 9, 10, 11 }, "the column maxima cast to int32");
            }
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): a reduction's out= followed the elementwise rule, not NumPy's reduction rule.
        //
        //  np.evaluate validated a reduction's out= with the ufunc default `same_kind` and refused a float result into an
        //  integer out. NumPy's reductions cast into out= with the UNSAFE rule (PyUFunc_Reduce), so
        //  np.sum(float64, out=int32) is the truncated sum, np.max(..., out=int32) the truncated maximum; np.argmax is
        //  the exception, it takes out= through a SAFE cast to intp and refuses a float64 out (TypeError), which
        //  np.evaluate accepted. NumPy also accumulates at out's dtype when the input casts to it safely, so
        //  np.sum(float32[0.1] * 10, out=float64) is 1.0000000149011612, the float64 sum of the float32 values. The
        //  function gets the out= itself now (DefaultEngine.Evaluate.Reduce.cs); every reduction against its function, over six
        //  out dtypes: NDEvaluateReductionTests.Out_FollowsTheFunctionsOwnRule.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a reduction writes into an <c>out=</c> of another kind as NumPy's does:
        ///     <c>np.sum(float64, out=int32)</c> is 2 and [1, 1] for four halves, <c>np.sum(float32, out=float64)</c> adds in
        ///     float64, and <c>np.argmax(..., out=float64)</c> is NumPy's <c>TypeError</c>.
        /// </summary>
        [TestMethod]
        public void Reduction_OutOfAnotherKind_FollowsNumPysReductionRule()
        {
            using var halves = np.full(new Shape(2, 2), 0.5);
            using var a = np.arange(12).reshape(3, 4).astype(NPTypeCode.Double);
            using var total = np.zeros(new Shape(), NPTypeCode.Int32);
            using var columns = np.zeros(new Shape(2), NPTypeCode.Int32);
            using var floatIndices = np.zeros(new Shape(4), NPTypeCode.Double);
            using var tenths = np.full(new Shape(10), 0.1f);
            using var wide = np.zeros(new Shape(), NPTypeCode.Double);

            using (new AssertionScope())
            {
                np.evaluate(NDExpr.Sum(tenths), @out: wide);
                wide.ToArray<double>().Should().Equal(new[] { 1.0000000149011612 }, "the loop is float64, float32's own sum is 1.0");
                np.evaluate(NDExpr.Sum(NDExpr.Arr(tenths) * 1), @out: wide);
                wide.ToArray<double>().Should().Equal(new[] { 1.0000000149011612 }, "and so it is for a computed operand");

                Action flat = () => np.evaluate(NDExpr.Sum(NDExpr.Arr(halves)), @out: total);
                flat.Should().NotThrow("np.sum(float64, out=int32) casts unsafely");
                total.ToArray<int>().Should().Equal(new[] { 2 }, "np.sum of four halves into an int32 out");

                Action axis = () => np.evaluate(NDExpr.Sum(NDExpr.Arr(halves), 0, keepdims: false), @out: columns);
                axis.Should().NotThrow("np.sum(float64, axis=0, out=int32) casts unsafely");
                columns.ToArray<int>().Should().Equal(new[] { 1, 1 }, "the two column sums into an int32 out");

                Action argmax = () => np.evaluate(NDExpr.ArgMax(NDExpr.Arr(a), 0, false), @out: floatIndices);
                argmax.Should().Throw<TypeError>("np.argmax casts out= to intp with the safe rule")
                    .WithMessage("Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'");
            }
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pins): NDExpr.Clip was two pairwise min / max nodes where np.clip is ONE three-input
        //  ufunc. It is a node of its own now (NDExpr.Clip.cs).
        //
        //  NDExpr.Clip(x, lo, hi) lowered to Min(Max(x, lo), hi), each half typed over its own two operands. NumPy's clip
        //  resolves one loop over result_type(x, lo, hi) and casts all three operands to it first. The two differ when:
        //    - the promotion is not associative: (int16, uint16, float16) is float32 in NumPy and float64 pairwise
        //      (int16 with uint16 is int32, int32 with float16 is float64). np.clip itself promoted pairwise too. NDExpr.Select,
        //      a chain of Where nodes, had the same typing against np.select's result_type(*choices, default), fixed the same
        //      day (OpenBugsNDExprTests.Select_HasOneDtypeOverAllItsChoices);
        //    - a weak literal bound meets x before it meets the wider bound: Clip(float32, 0.1, float64) clips to
        //      float32(0.1) = 0.10000000149011612 where NumPy clips to 0.1;
        //    - x and lo are float16 and hi is wider: the first half runs NumPy's HALF tie rule (a tie keeps x) where
        //      NumPy's float32 loop takes the bound, so the sign of a zero differs.
        //  Two more differences of NDExpr.Clip: a Python-int bound outside x's dtype is DROPPED by NumPy
        //  (_methods._clip: `min <= iinfo.min` / `max >= iinfo.max` become None) where NDExpr.Clip raised OverflowError, or
        //  clamped a wider operand's values to it; and np.clip(a, None, None) is a copy since NumPy 2.1 where NDExpr.Clip
        //  raised "One of max or min must be given".
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Clip</c> has np.clip's three-operand typing: the result dtype, a weak
        ///     bound's value and a float16 tie (NumPy 2.5.4). Each half was typed over two operands.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the three are promoted two at a time
        ///     again.</exception>
        [TestMethod]
        public void Clip_IsOneThreeInputUfunc()
        {
            using var x16 = np.array(new short[] { -5, 0, 5 });
            using var lo16 = np.array(new ushort[] { 1, 1, 1 });
            using var hi16 = np.array(new[] { (Half)2, (Half)2, (Half)2 });
            using var x32 = np.array(new float[] { 0.05f, 0.5f });
            using var hi64 = np.array(new double[] { 1, 1 });
            using var zeros = np.array(new[] { (Half)(-0.0), (Half)0.0 });
            using var otherZeros = np.array(new[] { (Half)0.0, (Half)(-0.0) });
            using var five = np.array(new float[] { 5, 5 });

            using (new AssertionScope())
            {
                using var triple = np.evaluate(NDExpr.Clip(NDExpr.Arr(x16), NDExpr.Arr(lo16), NDExpr.Arr(hi16)));
                triple.typecode.Should().Be(NPTypeCode.Single, "np.clip(int16, uint16, float16) is float32");
                using var eager = np.clip(x16, lo16, hi16);
                eager.typecode.Should().Be(NPTypeCode.Single, "np.clip itself");

                using var weakBound = np.evaluate(NDExpr.Clip(NDExpr.Arr(x32), NDExpr.Const(0.1), NDExpr.Arr(hi64)));
                BitsShouldBe(weakBound, "9a9999999999b93f000000000000e03f", "np.clip(float32[0.05, 0.5], 0.1, float64[1, 1])");

                using var tie = np.evaluate(NDExpr.Clip(NDExpr.Arr(zeros), NDExpr.Arr(otherZeros), NDExpr.Arr(five)));
                BitsShouldBe(tie, "0000000000000080", "np.clip(float16[-0.0, 0.0], float16[0.0, -0.0], float32[5, 5])");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Clip</c> drops a Python-int bound outside the clipped dtype's range and
        ///     accepts two absent bounds, as <c>np.clip</c> does (NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an out-of-range literal bound is packed
        ///     into the loop dtype again.</exception>
        [TestMethod]
        public void Clip_PythonIntBoundOutsideTheDtype_IsDropped()
        {
            using var small = np.array(new sbyte[] { 1, 2, 3 });
            using var bytes = np.array(new byte[] { 200, 100 });
            using var wide = np.array(new ulong[] { 9223372036854775808UL, 1 });

            using (new AssertionScope())
            {
                Func<NDArray> both = () => np.evaluate(NDExpr.Clip(NDExpr.Arr(small), NDExpr.Const(-1000), NDExpr.Const(1000)));
                both.Should().NotThrow("np.clip(int8, -1000, 1000) drops both bounds")
                    .Which.ToArray<sbyte>().Should().Equal(new sbyte[] { 1, 2, 3 });

                Func<NDArray> lower = () => np.evaluate(NDExpr.Clip(NDExpr.Arr(small), NDExpr.Const(-1000), NDExpr.Const(2)));
                lower.Should().NotThrow("np.clip(int8, -1000, 2) drops the lower bound")
                    .Which.ToArray<sbyte>().Should().Equal(new sbyte[] { 1, 2, 2 });

                Func<NDArray> none = () => np.evaluate(NDExpr.Clip(NDExpr.Arr(small), null, null));
                none.Should().NotThrow("np.clip(a, None, None) is a copy since NumPy 2.1")
                    .Which.ToArray<sbyte>().Should().Equal(new sbyte[] { 1, 2, 3 });

                // The upper bound is past uint8's range, so NumPy drops it and the uint64 lower bound's values stay.
                using var kept = np.evaluate(NDExpr.Clip(NDExpr.Arr(bytes), NDExpr.Arr(wide), NDExpr.Const(long.MaxValue)));
                kept.ToArray<ulong>().Should().Equal(new[] { 9223372036854775808UL, 100UL },
                    "np.clip(uint8[200, 100], uint64[2**63, 1], 2**63 - 1)");
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): eleven fused nodes raised NotSupportedException where NumPy and NumSharp's
        //  own function raise TypeError.
        //
        //  The typing pass (NDExpr.Typing.cs) raised TypeError for the shifts, copysign / nextafter / heaviside / fmod
        //  and the bool rules, and UFuncNoLoopError for gcd / lcm / sign / positive, but NotSupportedException for: the
        //  three bitwise ufuncs and invert of floats, fabs / spacing / signbit / isposinf / isneginf of complex and
        //  bitwise_count of floats (each with NumPy's text). floor / ceil / trunc, floor_divide and remainder of complex
        //  got past typing and failed in the emitter with its own text ("Unary operation Floor not supported for
        //  Complex"). Every one now raises NumPy's plain TypeError with NumPy's text, at typing.
        // ============================================================================

        /// <summary>
        ///     Guards the no-loop error class: a fused node NumPy has no loop for raises <see cref="TypeError"/>, as the
        ///     node's own <c>np.*</c> function does, and the five that failed in the emitter carry NumPy's text.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one of these nodes raises
        ///     <see cref="NotSupportedException"/> again.</exception>
        [TestMethod]
        public void NodeWithoutANumPyLoop_RaisesTypeError()
        {
            const string Tail = " not supported for the input types, and the inputs could not be safely coerced to any " +
                                "supported types according to the casting rule ''safe''";
            using var floats = np.array(new double[] { 1.5, 2.5 });
            using var complexes = np.array(new[] { new Complex(1, 2), new Complex(3, 4) });
            NDExpr d = NDExpr.Arr(floats), c = NDExpr.Arr(complexes);

            var typeOnly = new (string Call, Func<NDExpr> Tree)[]
            {
                ("np.bitwise_and(float64, float64)", () => d & d),
                ("np.bitwise_or(float64, float64)", () => d | d),
                ("np.bitwise_xor(float64, float64)", () => d ^ d),
                ("np.invert(float64)", () => ~d),
                ("np.fabs(complex128)", () => NDExpr.Fabs(c)),
                ("np.spacing(complex128)", () => NDExpr.Spacing(c)),
                ("np.signbit(complex128)", () => NDExpr.SignBit(c)),
                ("np.isposinf(complex128)", () => NDExpr.IsPosInf(c)),
                ("np.isneginf(complex128)", () => NDExpr.IsNegInf(c)),
                ("np.bitwise_count(float64)", () => NDExpr.BitwiseCount(d)),
            };
            var withText = new (string Call, Func<NDExpr> Tree, string Text)[]
            {
                ("np.floor(complex128)", () => NDExpr.Floor(c), "ufunc 'floor'" + Tail),
                ("np.ceil(complex128)", () => NDExpr.Ceil(c), "ufunc 'ceil'" + Tail),
                ("np.trunc(complex128)", () => NDExpr.Truncate(c), "ufunc 'trunc'" + Tail),
                ("np.floor_divide(complex128, complex128)", () => NDExpr.FloorDivide(c, c), "ufunc 'floor_divide'" + Tail),
                ("np.remainder(complex128, complex128)", () => c % c, "ufunc 'remainder'" + Tail),
            };

            using (new AssertionScope())
            {
                foreach (var (call, tree) in typeOnly)
                {
                    Action evaluate = () => np.evaluate(tree()).Dispose();
                    evaluate.Should().Throw<TypeError>("{0} raises TypeError", call);
                }

                foreach (var (call, tree, text) in withText)
                {
                    Action evaluate = () => np.evaluate(tree()).Dispose();
                    evaluate.Should().Throw<TypeError>("{0} raises TypeError", call).WithMessage(text);
                }
            }
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): NDExpr.Call counted a compiled expression tree's hidden closure parameter.
        //
        //  CallNode read the callee's signature from `func.Method.GetParameters()`. A delegate compiled from a LINQ
        //  expression tree (Expression<T>.Compile()) is bound to a DynamicMethod whose first parameter is the runtime's
        //  Closure object, so a Func<double, double> reported two parameters and was refused: "Delegate lambda_method1
        //  expects 2 arg(s), got 1." (an interpreted compile's closed static delegate the same). A delegate called
        //  through its slot now takes its parameters from its own Invoke, and a DynamicMethod (no metadata token to name
        //  it) always goes through the slot.
        // ============================================================================

        /// <summary>
        ///     Guards the Call node's signature source: <c>NDExpr.Call</c> accepts a delegate compiled from an expression
        ///     tree, x times 7.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the closure parameter is counted
        ///     as an argument again.</exception>
        [TestMethod]
        public void Call_DelegateCompiledFromAnExpressionTree_IsAccepted()
        {
            System.Linq.Expressions.Expression<Func<double, double>> timesSeven = v => v * 7;
            Func<double, double> compiled = timesSeven.Compile();
            using var x = np.array(new double[] { 1, 2, 3 });

            Func<NDArray> evaluate = () => np.evaluate(NDExpr.Call(compiled, NDExpr.Arr(x)));
            evaluate.Should().NotThrow("a Func<double, double> takes one argument")
                .Which.ToArray<double>().Should().Equal(new double[] { 7, 14, 21 });
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): a C# string could not be written into a positional tree.
        //
        //  The implicit string conversion builds an embedded ARRAY leaf (NDArray.PythonStrLiteral: the text is an input
        //  of the evaluation, so one program serves every value). Beside NDExpr.Input leaves that was "mixed binding", so
        //  `NDExpr.Equal(NDExpr.Input(0), "paris")` with an operand list raised "expression mixes embedded array leaves
        //  with a positional operand list": the form np.evaluate's own documentation gives for text had no positional
        //  spelling, and neither had a pinned Compile(types) handle. Both kinds of leaf are inputs of one numbering now.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): a positional tree compares its operand with a C# string as an embedded tree
        ///     does: <c>np.equal(names, "paris")</c> is [True, False].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the string literal counts as an
        ///     embedded array again.</exception>
        [TestMethod]
        public void PositionalTree_ComparesWithAStringLiteral()
        {
            using var names = np.array(new[] { "paris", "rome" });
            Func<NDArray> evaluate = () => np.evaluate(NDExpr.Equal(NDExpr.Input(0), "paris"), new[] { names });
            evaluate.Should().NotThrow("a Python str is a literal, not an operand")
                .Which.ToArray<bool>().Should().Equal(new[] { true, false });
        }

        // ============================================================================
        //  FIXED 2026-11-21 (regression pin): np.real / np.imag of a literal made it a strong scalar.
        //
        //  np.real and np.imag are functions, not ufuncs: for a Python scalar they return the Python scalar
        //  (type(np.real(7)) is int, np.imag(7.5) is the float 0.0), which stays WEAK in the next statement. NDExpr typed
        //  every unary node of a literal as its default dtype (UnaryNode.InferType resolves a weak child to
        //  DefaultCode), so Real(7) + uint8 was int64 and Imag(7.5) + float32 float64. NDExpr.Real / NDExpr.Imag of a
        //  weak literal now return the literal of its part, as np.real returns the scalar's .real; every other unary node
        //  of a literal is a NumPy ufunc call and strong in NumPy too.
        // ============================================================================

        /// <summary>
        ///     Guards the weak parts: <c>np.real(7) + uint8</c> stays uint8 and <c>np.imag(7.5) + float32</c> stays float32
        ///     (NumPy 2.5.4).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the part of a literal turns strong
        ///     again.</exception>
        [TestMethod]
        public void RealAndImagOfALiteral_StayWeak()
        {
            using var bytes = np.array(new byte[] { 1, 2, 3 });
            using var singles = np.array(new float[] { 1, 2 });

            using (new AssertionScope())
            {
                using var real = np.evaluate(NDExpr.Real(NDExpr.Const(7)) + NDExpr.Arr(bytes));
                real.typecode.Should().Be(NPTypeCode.Byte, "np.real(7) + uint8[1, 2, 3] is uint8[8, 9, 10]");

                using var imag = np.evaluate(NDExpr.Imag(NDExpr.Const(7.5)) + NDExpr.Arr(singles));
                imag.typecode.Should().Be(NPTypeCode.Single, "np.imag(7.5) + float32[1, 2] is float32[1, 2]");
            }
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): Mean along an axis of an INTEGER child was not summed in NumPy's order.
        //
        //  NumPy's np.mean of an integer array is np.add.reduce with dtype=float64: each element cast, then the pairwise
        //  sum. The fused flat Mean reproduced it, and so did the 1-D axis form. Along an axis of a multi-dimensional integer
        //  child the fused path folded through its four accumulators, so the sum differed in the last bits whenever it was
        //  not exact in float64, and by any amount under cancellation: a row [2**63 - 1, -(2**63 - 1), 1, 2, 3, 4, 5, 6, 7]
        //  has the mean 28 / 9 in NumPy (the two big values meet first and cancel) and had 14 / 9 here (the small addends
        //  were absorbed by the big accumulators). It is np.mean over the child's values now, and so are the float cousins the
        //  fuzz met, Var / Std along an axis of a non-C-contiguous child (NDEvaluateReductionTests, the corpus block C12).
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>Mean</c> along an axis of an int64 block is NumPy's pairwise float64 sum
        ///     over each row: the bits of <c>np.mean(rows, axis=1)</c> (NumPy 2.5.4), for the block itself and a computed one.
        /// </summary>
        [TestMethod]
        public void Mean_AlongAnAxisOfAnIntegerBlock_IsNumPysPairwiseSum()
        {
            using var rows = np.array(new long[,]
            {
                { 9007199254740993, 1, 1, 1, 1, 1, 1, 1, 1 },
                { 4611686018427387905, 3, 2305843009213693953, 5, 1152921504606846979, 7, 11, 13, 9007199254740993 },
                { 9223372036854775807, -9223372036854775807, 1, 2, 3, 4, 5, 6, 7 },
            });
            using var mean = np.evaluate(NDExpr.Mean(NDExpr.Arr(rows), 1, keepdims: false));
            // 1000799917193444.5, 8.977175257225189e+17, 3.111111111111111
            BitsShouldBe(mean, "24c7711cc7710c43abaaaaaaaaeaa843398ee3388ee30840", "np.mean(rows, axis=1)");
            using var computed = np.evaluate(NDExpr.Mean(NDExpr.Arr(rows) + 0, 1, keepdims: false));
            BitsShouldBe(computed, "24c7711cc7710c43abaaaaaaaaeaa843398ee3388ee30840", "np.mean(rows + 0, axis=1)");
        }

        // ============================================================================
        //  FIXED 2026-12-22 (regression pin): the fresh result's K-order layout was taken over the tree's leaves, not over
        //  NumPy's statements (now NDExpr.Layouts.cs and DefaultEngine.Evaluate.Layouts.cs).
        //
        //  The fuzz found the tree. A broadcast operand abstains from NpyIter's axis ordering, but the INTERMEDIATE NumPy
        //  computes from it is a fresh C-ordered array that does not: `(a * 2) + b` with a row broadcast to (3, 17) and an
        //  F-ordered b is C-contiguous in NumPy (C wins the conflict between the C intermediate and b), and was F-contiguous
        //  fused, where a still abstained. The values were equal, and a sum over them was not: 57 of 4,000 random sums had
        //  other last bits. More in NDEvaluateStatementLayoutTests.
        // ============================================================================

        /// <summary>
        ///     <c>(a * 2) + b</c> with a broadcast <c>a</c> and an F-ordered <c>b</c> is laid out as NumPy lays out the
        ///     statement sequence: C-contiguous (NumPy 2.5.4: <c>flags.c_contiguous</c> True, <c>f_contiguous</c> False).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the broadcast leaf abstains for
        ///     the whole tree.</exception>
        [TestMethod]
        public void KeepOrderLayout_ThroughABroadcastOperandsIntermediate_IsNumPys()
        {
            using var row = np.arange(17).astype(NPTypeCode.Double);
            using var a = np.broadcast_to(row, new Shape(3, 17));
            using var c = np.arange(51).reshape(3, 17).astype(NPTypeCode.Double);
            using var b = np.asfortranarray(c);
            using var r = np.evaluate(NDExpr.Arr(a) * 2 + NDExpr.Arr(b));
            using (new AssertionScope())
            {
                r.Shape.IsContiguous.Should().BeTrue("NumPy's (a * 2) is a C-ordered array, and C wins its conflict with b");
                r.Shape.IsFContiguous.Should().BeFalse("the result is C-ordered in NumPy");
            }
        }

        // ============================================================================
        //  Regression: the corners around the 2026-11-21 fixes that no pin above reaches, each printed by NumPy 2.5.4
        //  the same day — an empty axis whose RESULT is empty too, keepdims and complex empty means, the out= checks
        //  NumPy runs before its zero-size check (and np.argmax's that run after it), the parts of a complex / bool /
        //  out-of-range literal, the 0-d-parameter cast beside a where= mask and a third dtype, an Average whose
        //  unread operand is STREAMED (the 0-d one is pinned above), an interpreted lambda, and the binding check's
        //  second shape.
        // ============================================================================

        /// <summary>
        ///     Guards the edges of the twelve fixes above against NumPy 2.5.4's answers (see the block comment).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one of the edges regresses.</exception>
        [TestMethod]
        public void FixedReview_EdgeCases_AreNumPys()
        {
            using var a = np.arange(12).reshape(3, 4).astype(NPTypeCode.Double);
            using var singles = np.array(new float[] { 1, 2 });
            using var signedZeros = np.array(new float[] { -0.0f, 2 });
            using var bytes = np.array(new byte[] { 1, 2 });
            using var complexes = np.array(new[] { new Complex(1, 2) });
            using var x16 = np.array(Enumerable.Range(1, 17).Select(v => (short)v).ToArray());
            using var threes = np.array(Enumerable.Repeat(3UL, 17).ToArray());
            using var k = NDArray.Scalar(2L);
            using var x = np.array(new float[] { 1.5f, 2.5f, 3.5f, 4.5f });

            using (new AssertionScope())
            {
                // Min / Max refuse an empty axis even when the result is empty too (PyArray_CopyInitialReduceValues).
                using var emptySquare = np.zeros(new Shape(0, 0));
                Action emptyResult = () => np.evaluate(NDExpr.Max(NDExpr.Arr(emptySquare), 1, false)).Dispose();
                emptyResult.Should().Throw<ValueError>("np.max(np.zeros((0, 0)), axis=1)")
                    .WithMessage("zero-size array to reduction operation maximum which has no identity");
                using var emptyInts = np.zeros(new Shape(2, 0), NPTypeCode.Int32);
                Action intMin = () => np.evaluate(NDExpr.Min(NDExpr.Arr(emptyInts), 1, false)).Dispose();
                intMin.Should().Throw<ValueError>("np.min(np.zeros((2, 0), int32), axis=1)")
                    .WithMessage("zero-size array to reduction operation minimum which has no identity");

                using var emptyRows = np.zeros(new Shape(2, 0));
                using var keptMean = np.evaluate(NDExpr.Mean(NDExpr.Arr(emptyRows), 1, keepdims: true));
                keptMean.shape.Should().Equal(new long[] { 2, 1 }, "np.mean(np.zeros((2, 0)), axis=1, keepdims=True)");
                BitsShouldBe(keptMean, "000000000000f8ff000000000000f8ff", "np.mean(np.zeros((2, 0)), axis=1, keepdims=True)");
                using var emptyComplex = np.zeros(new Shape(0, 2), NPTypeCode.Complex);
                using var complexMean = np.evaluate(NDExpr.Mean(NDExpr.Arr(emptyComplex), 0, keepdims: false));
                BitsShouldBe(complexMean, "000000000000f8ff000000000000f8ff000000000000f8ff000000000000f8ff",
                    "np.mean(np.zeros((0, 2), complex128), axis=0)");

                // out= checks: a length-1 axis where the result is longer; np.argmax's empty check comes first.
                using var one = np.zeros(new Shape(1));
                Action lengthOne = () => np.evaluate(NDExpr.Sum(NDExpr.Arr(a), 0, keepdims: false), @out: one);
                lengthOne.Should().Throw<ValueError>("np.sum(a, axis=0, out=np.zeros(1))")
                    .WithMessage("output operand requires a reduction along dimension 0, but the reduction is not enabled. " +
                                 "The dimension size of 1 does not match the expected output shape.");
                using var five = np.zeros(new Shape(5), NPTypeCode.Int64);
                Action argmaxEmpty = () => np.evaluate(NDExpr.ArgMax(NDExpr.Arr(emptyRows), 1, false), @out: five);
                argmaxEmpty.Should().Throw<ValueError>("np.argmax(np.zeros((2, 0)), axis=1, out=np.zeros(5, intp))")
                    .WithMessage("attempt to get argmax of an empty sequence");
                using var variances = np.zeros(new Shape(4), NPTypeCode.Int32);
                np.evaluate(NDExpr.Var(NDExpr.Arr(a), 0, keepdims: false, ddof: 0), @out: variances, casting: "unsafe");
                variances.ToArray<int>().Should().Equal(new[] { 10, 10, 10, 10 }, "np.var(a, axis=0, out=int32)");

                // The parts of literals NDExpr.Real / NDExpr.Imag fold: weak, value and sign kept.
                using var realOfComplex = np.evaluate(NDExpr.Real(NDExpr.Const(new Complex(1, 2))) + NDExpr.Arr(singles));
                BitsShouldBe(realOfComplex, "0000004000004040", "np.real(1+2j) + float32[1, 2]");
                using var imagSignedZero = np.evaluate(NDExpr.Imag(NDExpr.Const(new Complex(1, -0.0))) + NDExpr.Arr(signedZeros));
                BitsShouldBe(imagSignedZero, "0000008000000040", "np.imag(complex(1, -0.0)) + float32[-0.0, 2]");
                using var realOfBool = np.evaluate(NDExpr.Real(NDExpr.Const(true)) + NDExpr.Arr(bytes));
                realOfBool.typecode.Should().Be(NPTypeCode.Byte, "np.real(True) + uint8 is uint8");
                realOfBool.ToArray<byte>().Should().Equal(new byte[] { 2, 3 }, "np.real(True) + uint8[1, 2]");
                Action outOfRange = () => np.evaluate(NDExpr.Real(NDExpr.Const(300)) + NDExpr.Arr(bytes)).Dispose();
                outOfRange.Should().Throw<OverflowError>("np.real(300) + uint8").WithMessage("Python integer 300 out of bounds for uint8");

                Action complexFloorDivide = () => np.evaluate(NDExpr.FloorDivide(NDExpr.Arr(complexes), 2)).Dispose();
                complexFloorDivide.Should().Throw<TypeError>("complex128 // 2").WithMessage(
                    "ufunc 'floor_divide' not supported for the input types, and the inputs could not be safely coerced to " +
                    "any supported types according to the casting rule ''safe''");

                // The 0-d parameter bound first, under a where= mask and beside a third dtype.
                using var masked = np.zeros(new Shape(4), NPTypeCode.Single);
                using var mask = np.array(new[] { true, false, true, false });
                np.evaluate(NDExpr.Arr(k) * NDExpr.Arr(x), @out: masked, where: mask);
                masked.ToArray<float>().Should().Equal(new[] { 3f, 0f, 7f, 0f }, "np.multiply(np.array(2), x, out=float32, where=m)");
                using var shorts = np.array(new short[] { 1, 2, 3, 4 });
                using var threeDtypes = np.evaluate(NDExpr.Arr(k) * NDExpr.Arr(x) * NDExpr.Arr(shorts), dtype: np.float32);
                threeDtypes.ToArray<float>().Should().Equal(new[] { 3f, 10f, 21f, 36f }, "(np.array(2) * x * int16[1..4]).astype(float32)");

                // An Average whose weights read a streamed uint64 array the values program does not read.
                using var average = np.evaluate(NDExpr.Average(NDExpr.Arr(x16), weights: NDExpr.Arr(threes) * NDExpr.Arr(x16)));
                BitsShouldBe(average, "5555555555552740", "np.average(x, weights=np.full(17, 3, np.uint64) * x)");

                // A lambda compiled for the interpreter is a closed static delegate: its Invoke has one parameter.
                System.Linq.Expressions.Expression<Func<double, double>> timesSeven = v => v * 7;
                using var interpreted = np.evaluate(NDExpr.Call(timesSeven.Compile(preferInterpretation: true), NDExpr.Arr(a)));
                interpreted.GetDouble(2, 3).Should().Be(77.0, "a[2, 3] * 7");

                // The binding check's other shape: a positional leaf AFTER the embedded arrays.
                Action positionalLast = () => np.evaluate(NDExpr.Arr(a) * NDExpr.Arr(a) + NDExpr.Input(1)).Dispose();
                positionalLast.Should().Throw<ArgumentException>("Input(1) names an operand list the call does not have")
                    .WithMessage("*mixes embedded array leaves with a positional operand list*");
            }
        }

        // ============================================================================
        //  Helpers
        // ============================================================================

        /// <summary>
        ///     A generic static method whose instantiations differ only in their type argument: the callee of
        ///     <see cref="Call_GenericMethodInstantiations_AreSeparateKernels"/>.
        /// </summary>
        /// <typeparam name="T">The type whose size scales the value.</typeparam>
        /// <param name="value">The element.</param>
        /// <returns><paramref name="value"/> times <c>sizeof(T)</c>.</returns>
        private static double TimesSizeOf<T>(double value) where T : unmanaged => value * Unsafe.SizeOf<T>();

        /// <summary>
        ///     Asserts that <paramref name="r"/>'s elements, in C order, are NumPy's bytes: a failure shows both byte
        ///     strings, so a difference in the last bits or in a zero's sign is visible.
        /// </summary>
        /// <param name="r">NumSharp's result.</param>
        /// <param name="numpyHex">NumPy's <c>tobytes().hex()</c> of the same result.</param>
        /// <param name="what">The NumPy call, for the failure message.</param>
        internal static void BitsShouldBe(NDArray r, string numpyHex, string what)
            => Convert.ToHexString(r.tobytes()).ToLowerInvariant().Should().Be(numpyHex, "{0} must be NumPy's bits", what);

        /// <summary>
        ///     How many bytes of stack <paramref name="call"/> writes below its caller, measured on a thread whose 64 MB
        ///     stack no kernel of these tests can exhaust: the safe way to see a frame that, a little larger, ends the
        ///     process on a default stack.
        /// </summary>
        /// <param name="call">The call to measure; it runs five times (twice first, so no JIT compilation is measured).</param>
        /// <returns>The distance from the caller's frame to the deepest byte the call wrote.</returns>
        /// <exception cref="InvalidOperationException"><paramref name="call"/> threw on the measuring thread; the original
        ///     exception is the <see cref="Exception.InnerException"/>.</exception>
        /// <remarks>
        ///     The measuring thread fills the 16 MB below it with a sentinel (<see cref="StackSentinel"/>), runs the call, and
        ///     looks for the deepest byte that changed (<see cref="StackWritten"/>). A frame's untouched padding is not counted, so
        ///     the number is a lower bound of the frame, which is the direction the assertions need.
        ///     <para>The least of three is returned: a collection that the call sets off runs on its stack, some 30 KB of it, and
        ///     another test may empty the program cache in between, which makes the call compile its kernel again.</para>
        /// </remarks>
        internal static unsafe long StackBytesWrittenBy(Action call)
        {
            const int Region = 16 << 20;
            long written = long.MaxValue;
            Exception failure = null;
            var thread = new Thread(() =>
            {
                try
                {
                    // The JIT compiles on the calling thread and uses its stack: compile everything before measuring.
                    call();
                    call();
                    for (int turn = 0; turn < 3; turn++)
                    {
                        byte* region = StackSentinel(Region);
                        call();
                        written = System.Math.Min(written, StackWritten(region, Region));
                    }
                }
                catch (Exception e)
                {
                    failure = e;
                }
            }, 64 << 20);
            thread.Start();
            thread.Join();
            if (failure is not null)
                throw new InvalidOperationException("the measured call failed: " + failure.Message, failure);
            return written;
        }

        /// <summary>
        ///     Fills the <paramref name="bytes"/> of stack below the caller with a sentinel.
        /// </summary>
        /// <param name="bytes">The size of the region.</param>
        /// <returns>The region's lowest address. It lies in a frame that is gone when this returns: every call the thread makes
        ///     from now on may write there, and <see cref="StackWritten"/> says how far they have.</returns>
        [MethodImpl(MethodImplOptions.NoInlining), SkipLocalsInit]
        private static unsafe byte* StackSentinel(int bytes)
        {
            byte* region = stackalloc byte[bytes];
            new Span<byte>(region, bytes).Fill(StackSentinelByte);
            return region;
        }

        /// <summary>What <see cref="StackSentinel"/> fills the stack with.</summary>
        private const byte StackSentinelByte = 0xA5;

        /// <summary>
        ///     How deep the calls made since <see cref="StackSentinel"/> have written into its region.
        /// </summary>
        /// <param name="region">What <see cref="StackSentinel"/> returned to the caller of this.</param>
        /// <param name="bytes">Its size.</param>
        /// <returns>The number of bytes between the caller and the deepest overwritten one.</returns>
        /// <remarks>
        ///     It reads below its own frame and must not make room there: while a <c>stackalloc</c> of the region goes down page
        ///     by page, a collection on another thread suspends this one, and what the runtime then puts on the stack looks like
        ///     a call that had written megabytes deep (one run in ten of the whole suite, before 2026-12-23).
        ///     <para>It is optimized from its first call for the same reason: a loop that is not calls into the runtime now and then,
        ///     which saves the registers in the region that the loop has yet to read (7 KB with AVX-512, twice what the measured
        ///     calls wrote).</para>
        /// </remarks>
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private static unsafe long StackWritten(byte* region, int bytes)
        {
            // region[0] is the deepest byte: the first one that lost the sentinel bounds what the calls wrote.
            long untouched = 0;
            while (untouched < bytes && region[untouched] == StackSentinelByte)
                untouched++;
            return bytes - untouched;
        }
    }
}
