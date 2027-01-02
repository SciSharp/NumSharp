using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

// =============================================================================
// DefaultEngine.InnerLoops.cs — the engine's functions as inner loops
// =============================================================================
//
// NumPy keeps one loop per ufunc and dtype, and everything that computes the ufunc calls it. The engine's functions carry their
// fast routes in their own methods: a table of the function over small integers or over every float16, a vector logarithm, a
// float16 bit kernel, a vector hypot. A fused expression (NDExpr.Routes.cs) needs those routes one block at a time, on memory of
// its own, and must not carry a second implementation of every function beside them.
//
// So here is each such route as an NDInnerLoopFunc: null where the engine has nothing better than one element after another,
// which the caller then does itself. np.sin and its likes run the same code (RunDenseUnary); an array handed over in pieces gives
// the bytes it gives in one, because the pieces are told the size of the whole (StagedLoop's total).
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>The elements a piece of a call needs for the vector and table routes, which look at a run's first elements
        ///     before they decide.</summary>
        private const int DenseProbe = 32;

        /// <summary>The elements a call needs for them: below, choosing costs more than it saves.</summary>
        internal const int DenseMinimum = 512;

        /// <summary>
        ///     Whether the engine computes a function in registers twice as wide as those of the emitted kernels. .NET keeps its vectors to
        ///     256 bits on processors that run slower under wider ones (Skylake and Cascade Lake servers), and the engine's functions take
        ///     the 512 that are there: what they save in instructions is more than the clock loses. An expression with such a function
        ///     leaves it to them (NDExpr.Routes.cs).
        /// </summary>
        /// <param name="op">The function.</param>
        /// <param name="type">The dtype it is computed in.</param>
        /// <returns>True for the float32 functions that have a vector body in a kernel and a faster loop here. False without AVX-512, where
        ///     both take the same time, and where the kernels have 512 bits themselves.</returns>
        internal static bool HasWiderLoop(UnaryOp op, NPTypeCode type)
            => Avx512F.IsSupported && type == NPTypeCode.Single && DirectILKernelGenerator.VectorBits == 256 && DirectILKernelGenerator.Enabled && op switch
            {
                UnaryOp.Tanh => DenseUnaryLookup.CanVectorizeHyperbolic(op, type),
                UnaryOp.Exp or UnaryOp.Exp2 => Exponentials.Supported(op, type),
                UnaryOp.Log => Logarithms.Supported(op, type),
                UnaryOp.Sin or UnaryOp.Cos => SingleAngles.Supports(op),
                _ => false,
            };

        // ---------------------------------------------------------------------------------------------------------
        //  One dense run of a unary function
        // ---------------------------------------------------------------------------------------------------------

        /// <summary>The table of a function over 32- and 64-bit integers, for a call large enough to read one.</summary>
        /// <param name="op">The function.</param>
        /// <param name="input">The input's dtype.</param>
        /// <param name="output">The loop's dtype.</param>
        /// <param name="total">The elements of the call.</param>
        /// <returns>The table, or null.</returns>
        private static DenseUnaryLookup WideTableFor(UnaryOp op, NPTypeCode input, NPTypeCode output, long total)
            => output == NPTypeCode.Double && DirectILKernelGenerator.Enabled
               && input is NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64
               && DenseUnaryLookup.For(op) is { } table && table.CanUseWide(total)
                ? table
                : null;

        /// <summary>The loop of a unary function over adjacent elements.</summary>
        /// <param name="key">The function and its dtypes, contiguous.</param>
        /// <param name="count">The elements about to be computed.</param>
        /// <param name="total">The elements of the call they are a piece of: a float16 function reads its table once the calls so
        ///     far have paid for it.</param>
        /// <returns>The loop, or null when runtime code generation has none.</returns>
        /// <exception cref="NotSupportedException">The function has no loop for the dtypes.</exception>
        private static UnaryKernel DenseUnaryKernel(in UnaryKernelKey key, long count, long total)
            => key.OutputType switch
            {
                NPTypeCode.Boolean => DirectILKernelGenerator.GetPredicateContiguousKernel(key.Op, key.InputType),
                NPTypeCode.Half when key.InputType == NPTypeCode.Half => HalfUnaryLookup.For(key.Op)?.GetKernel(count, total),
                _ => null,
            } ?? DirectILKernelGenerator.GetUnaryKernel(key);

        /// <summary>
        ///     Computes a unary function over a dense run by the fastest route its dtypes and values have.
        /// </summary>
        /// <param name="key">The function and its dtypes, contiguous.</param>
        /// <param name="kernel">Its ordinary loop (<see cref="DenseUnaryKernel"/>).</param>
        /// <param name="src">The first input element.</param>
        /// <param name="dst">The first output element. A route may write a part of the run and leave the whole to the ordinary loop, so
        ///     it must not share memory with the input.</param>
        /// <param name="count">The elements of the run.</param>
        /// <param name="total">The elements of the call the run is a piece of.</param>
        /// <remarks>Every route gives the ordinary loop's bytes: a vector function only serves a host whose math library it was
        ///     checked against (<c>Supported</c>).</remarks>
        private static unsafe void RunDenseUnary(in UnaryKernelKey key, UnaryKernel kernel, byte* src, byte* dst, long count, long total)
        {
            if (total >= DenseMinimum && count >= DenseProbe)
            {
                var (input, output, op) = (key.InputType, key.OutputType, key.Op);
                if (input != NPTypeCode.Half && DenseUnaryLookup.For(op) is { } lookup && lookup.TryApply(input, output, src, dst, count, total, kernel))
                    return;
                if (input == output && Logarithms.Supported(op, input)
                    && (input == NPTypeCode.Single
                        ? Logarithms.TryContiguous((float*)src, (float*)dst, count, op)
                        : Logarithms.TryContiguous((double*)src, (double*)dst, count, op)))
                    return;
                // After the table and the repeated values above, which cost less.
                if (input == NPTypeCode.Double && output == input && SupportsWideAngles(op) && ApplyWideAngles(op, (double*)src, (double*)dst, count))
                    return;
                if (op == UnaryOp.ASin && input == NPTypeCode.Double && output == input && DoubleAsin.Supported
                    && DoubleAsin.TryApply((double*)src, (double*)dst, count))
                    return;
            }

            // A contiguous loop reads neither strides nor a shape.
            kernel(src, dst, null, null, 0, count);
        }

        // ---------------------------------------------------------------------------------------------------------
        //  Inner loops
        // ---------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     The inner loop of a unary function, when the engine has a better one than computing its elements one by one.
        /// </summary>
        /// <param name="op">The function.</param>
        /// <param name="input">The input's dtype.</param>
        /// <param name="output">The dtype of the function's loop for it (float64 for the sine of an int32).</param>
        /// <returns>The loop over [input, output], or null. Its auxiliary data is null or the address of the whole call's element
        ///     count (<see cref="StagedLoop.InnerLoop"/>).</returns>
        internal static unsafe NDInnerLoopFunc UnaryInnerLoop(UnaryOp op, NPTypeCode input, NPTypeCode output)
        {
            if (!DirectILKernelGenerator.Enabled)
                return null;
            int from = DirectILKernelGenerator.GetTypeSize(input), to = DirectILKernelGenerator.GetTypeSize(output);
            switch (op)
            {
                case UnaryOp.Real or UnaryOp.Imag:
                {
                    if (input != NPTypeCode.Complex)
                        return null;
                    bool imaginary = op == UnaryOp.Imag;
                    return new StagedLoop((at, _, n, _) => CopyParts((double*)at[0], imaginary, (double*)at[1], n), 0, from, to).InnerLoop;
                }
                case UnaryOp.Angle:
                    if (input is NPTypeCode.Complex or NPTypeCode.Decimal)
                        return null;   // an arctangent per element
                    // arctan2(0, x) of an x without a sign is 0.
                    return input is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.Char or NPTypeCode.UInt32 or NPTypeCode.UInt64
                        ? new StagedLoop((at, _, n, _) => NativeMemory.Clear(at[1], (nuint)(n * to)), 0, from, to).InnerLoop
                        : new StagedLoop((at, _, n, _) => DirectILKernelGenerator.RealAngle(input, at[0], at[1], n), 0, from, to).InnerLoop;
                case UnaryOp.Reciprocal when IsNumPyIntegerKind(input):
                    return input == output || (input == NPTypeCode.Boolean && output == NPTypeCode.SByte)
                        ? new StagedLoop((at, _, n, _) => IntegerReciprocals(input, at[0], at[1], n), 0, from, to).InnerLoop
                        : null;
            }

            return DenseUnaryLoop.TryCreate(op, input, output) is { } loop ? new StagedLoop(loop.Run, 0, from, to).InnerLoop : null;
        }

        /// <summary>Copies the real or the imaginary parts of a dense run of complex numbers.</summary>
        /// <param name="numbers">The first number's real part.</param>
        /// <param name="imaginary">Which part.</param>
        /// <param name="parts">The first part copied.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void CopyParts(double* numbers, bool imaginary, double* parts, long count)
        {
            long i = 0;
            if (Avx2.IsSupported)
                for (; i <= count - 4; i += 4)
                {
                    // Four numbers in two vectors; the parts come out as 0 2 1 3.
                    Vector256<double> low = Vector256.Load(numbers + 2 * i), high = Vector256.Load(numbers + 2 * i + 4);
                    Avx2.Permute4x64(imaginary ? Avx.UnpackHigh(low, high) : Avx.UnpackLow(low, high), 0b11_01_10_00).Store(parts + i);
                }
            for (; i < count; i++)
                parts[i] = numbers[2 * i + (imaginary ? 1 : 0)];
        }

        /// <summary>
        ///     The inner loop of a binary function, when the engine has a better one than computing its elements one by one.
        /// </summary>
        /// <param name="op">The function.</param>
        /// <param name="input">Both inputs' dtype.</param>
        /// <param name="output">The dtype of the function's loop for it: another one only for arctan2 of integers.</param>
        /// <returns>The loop over [left, right, output], or null.</returns>
        internal static unsafe NDInnerLoopFunc BinaryInnerLoop(BinaryOp op, NPTypeCode input, NPTypeCode output)
        {
            if (!DirectILKernelGenerator.Enabled)
                return null;
            int from = DirectILKernelGenerator.GetTypeSize(input), to = DirectILKernelGenerator.GetTypeSize(output);
            const ulong either = 0b11;
            switch (op)
            {
                case BinaryOp.Hypot or BinaryOp.Heaviside when input == output && VectorLoop(op, input) is { } vectors:
                    return new StagedLoop(vectors, either, from, from, to).InnerLoop;
                case BinaryOp.ATan2 when input == output && DirectILKernelGenerator.IsVectorizedSameTypeBinary(op, input):
                {
                    var angles = DirectILKernelGenerator.GetMixedTypeKernel(new MixedTypeKernelKey(input, input, output, op, ExecutionPath.SimdFull));
                    return new StagedLoop((at, _, n, _) => angles(at[0], at[1], at[2], null, null, null, 1, n), 0, from, from, to).InnerLoop;
                }
                case BinaryOp.ATan2 when input is >= NPTypeCode.Boolean and <= NPTypeCode.UInt64 && output == input.PromoteToFloatLoop():
                {
                    var key = new MixedTypeKernelKey(input, input, output, op, ExecutionPath.SimdFull);
                    return new StagedLoop((at, _, n, total) =>
                    {
                        long done = total >= DenseMinimum ? IntegerAtan2.WritePrefix(input, at[0], at[1], at[2], n) : 0;
                        if (done < n)
                            DirectILKernelGenerator.GetMixedTypeKernel(key)(at[0] + done * from, at[1] + done * from, at[2] + done * to, null, null, null, 1, n - done);
                    }, 0, from, from, to).InnerLoop;
                }
                case BinaryOp.Mod or BinaryOp.FloorDivide when input == output && DirectILKernelGenerator.IsVectorizedSameTypeBinary(op, input):
                case BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply when input == output && input == NPTypeCode.Complex && Avx2.IsSupported && Fma.IsSupported:
                case BinaryOp.Maximum or BinaryOp.Minimum or BinaryOp.FMax or BinaryOp.FMin or BinaryOp.Power when input == output && input == NPTypeCode.Half:
                {
                    var (full, right, left) = KernelsOf(op, input);
                    return new StagedLoop((at, repeating, n, _) => (repeating switch { 0 => full, 1 => left, _ => right })(at[0], at[1], at[2], null, null, null, 1, n),
                        either, from, from, to).InnerLoop;
                }
                case BinaryOp.Hypot or BinaryOp.Heaviside or BinaryOp.LogAddExp or BinaryOp.LogAddExp2 or BinaryOp.ATan2 or BinaryOp.Mod or BinaryOp.FloorDivide
                    or BinaryOp.Fmod when input == output && input == NPTypeCode.Half:
                    return HalfThroughSingle(op) is { } single ? new StagedLoop(single, either, from, from, to).InnerLoop : null;
                default:
                    return null;
            }
        }

        /// <summary>The vector loop of hypot or heaviside.</summary>
        /// <param name="op">One of the two.</param>
        /// <param name="type">The dtype.</param>
        /// <returns>The loop, which takes one value in place of either operand, or null.</returns>
        private static unsafe DenseLoop VectorLoop(BinaryOp op, NPTypeCode type) => (op, type) switch
        {
            // The value that repeats may stand on either side. The hypotenuse is the same, but of two NaNs the first operand's is returned.
            (BinaryOp.Hypot, NPTypeCode.Double) when NDHypotMath.SimdAvailable => static (at, repeating, n, _) =>
            {
                double* a = (double*)at[0], b = (double*)at[1], r = (double*)at[2];
                if (repeating == 0) NDHypotMath.HypotContiguousF64(a, b, r, n);
                else if (repeating == 1) NDHypotMath.HypotXScalarF64(*a, b, r, n);
                else NDHypotMath.HypotScalarF64(a, *b, r, n);
            },
            (BinaryOp.Hypot, NPTypeCode.Single) when NDHypotMath.SimdAvailable => static (at, repeating, n, _) =>
            {
                float* a = (float*)at[0], b = (float*)at[1], r = (float*)at[2];
                if (repeating == 0) NDHypotMath.HypotContiguousF32(a, b, r, n);
                else if (repeating == 1) NDHypotMath.HypotXScalarF32(*a, b, r, n);
                else NDHypotMath.HypotScalarF32(a, *b, r, n);
            },
            (BinaryOp.Heaviside, NPTypeCode.Double) when NDHeavisideMath.SimdAvailable => static (at, repeating, n, _) =>
            {
                double* x = (double*)at[0], atZero = (double*)at[1], r = (double*)at[2];
                if (repeating == 0) NDHeavisideMath.HeavisideContiguousF64(x, atZero, r, n);
                else if (repeating == 1) NDHeavisideMath.HeavisideXScalarF64(*x, atZero, r, n);
                else NDHeavisideMath.HeavisideH0ScalarF64(x, *atZero, r, n);
            },
            (BinaryOp.Heaviside, NPTypeCode.Single) when NDHeavisideMath.SimdAvailable => static (at, repeating, n, _) =>
            {
                float* x = (float*)at[0], atZero = (float*)at[1], r = (float*)at[2];
                if (repeating == 0) NDHeavisideMath.HeavisideContiguousF32(x, atZero, r, n);
                else if (repeating == 1) NDHeavisideMath.HeavisideXScalarF32(*x, atZero, r, n);
                else NDHeavisideMath.HeavisideH0ScalarF32(x, *atZero, r, n);
            },
            _ => null,
        };

        /// <summary>
        ///     The loop of a float16 function that NumPy computes in float32 (its HALF loops: <c>npy_half_to_float</c>, the function,
        ///     <c>npy_float_to_half</c>), a block at a time: the two conversions have vector loops, where one element's conversion
        ///     costs more than most of the functions.
        /// </summary>
        /// <param name="op">The function.</param>
        /// <returns>The loop, which takes one value in place of either operand; null without the conversions.</returns>
        private static unsafe DenseLoop HalfThroughSingle(BinaryOp op)
        {
            if (DirectILKernelGenerator.TryGetCastKernel(NPTypeCode.Half, NPTypeCode.Single) is not { } widen
                || DirectILKernelGenerator.TryGetCastKernel(NPTypeCode.Single, NPTypeCode.Half) is not { } narrow)
                return null;
            var compute = VectorLoop(op, NPTypeCode.Single);
            if (compute is null)
            {
                MixedTypeKernel full = Of(ExecutionPath.SimdFull), right = Of(ExecutionPath.SimdScalarRight), left = Of(ExecutionPath.SimdScalarLeft);
                compute = (at, repeating, n, _) => (repeating switch { 0 => full, 1 => left, _ => right })(at[0], at[1], at[2], null, null, null, 1, n);
            }

            return (at, repeating, n, total) => ComputeInSingle(widen, compute, narrow, at, repeating, n, total);

            MixedTypeKernel Of(ExecutionPath path)
                => DirectILKernelGenerator.GetMixedTypeKernel(new MixedTypeKernelKey(NPTypeCode.Single, NPTypeCode.Single, NPTypeCode.Single, op, path));
        }

        /// <summary>Computes a run of a float16 function in float32.</summary>
        /// <param name="widen">Converts float16 to float32.</param>
        /// <param name="compute">The function's float32 loop.</param>
        /// <param name="narrow">Converts float32 to float16.</param>
        /// <param name="at">The operands and the output.</param>
        /// <param name="repeating">The operands that are one value.</param>
        /// <param name="count">The elements of the run.</param>
        /// <param name="total">The elements of the whole call.</param>
        [SkipLocalsInit]
        private static unsafe void ComputeInSingle(DirectILKernelGenerator.CastKernel widen, DenseLoop compute, DirectILKernelGenerator.CastKernel narrow,
            byte** at, ulong repeating, long count, long total)
        {
            const int block = 1024;
            float* values = stackalloc float[3 * block];
            byte** singles = stackalloc byte*[3];
            for (int op = 0; op < 3; op++)
                singles[op] = (byte*)(values + op * block);
            for (int op = 0; op < 2; op++)
                if ((repeating & (1UL << op)) != 0)
                    widen(at[op], singles[op], 1);
            for (long done = 0; done < count; done += block)
            {
                long n = Math.Min(block, count - done);
                for (int op = 0; op < 2; op++)
                    if ((repeating & (1UL << op)) == 0)
                        widen(at[op] + done * sizeof(ushort), singles[op], n);
                compute(singles, repeating, n, total);
                narrow(singles[2], at[2] + done * sizeof(ushort), n);
            }
        }

        /// <summary>The loops of a binary function whose operands and result are of one dtype.</summary>
        /// <param name="op">The function.</param>
        /// <param name="type">The dtype.</param>
        /// <returns>The loops over two runs, over a run and one value, and over one value and a run.</returns>
        private static (MixedTypeKernel Full, MixedTypeKernel ScalarRight, MixedTypeKernel ScalarLeft) KernelsOf(BinaryOp op, NPTypeCode type)
        {
            return (Of(ExecutionPath.SimdFull), Of(ExecutionPath.SimdScalarRight), Of(ExecutionPath.SimdScalarLeft));

            MixedTypeKernel Of(ExecutionPath path) => DirectILKernelGenerator.GetMixedTypeKernel(new MixedTypeKernelKey(type, type, type, op, path));
        }

        /// <summary>The inner loop of a comparison of any two dtypes, each operand read as it is stored.</summary>
        /// <param name="op">The comparison.</param>
        /// <param name="left">The left operand's dtype.</param>
        /// <param name="right">The right operand's dtype.</param>
        /// <returns>The loop over [left, right, bool output], or null when this host has none.</returns>
        internal static NDInnerLoopFunc ComparisonInnerLoop(ComparisonOp op, NPTypeCode left, NPTypeCode right)
            => ComparisonRun.Get(op, StoredAs(left), StoredAs(right))?.InnerLoop;

        /// <summary>The dtype whose loops read a dtype's memory: a char is a uint16 to every one of them, and that one's are
        ///     vectorized.</summary>
        /// <param name="type">A dtype.</param>
        /// <returns>uint16 for char, else the dtype.</returns>
        private static NPTypeCode StoredAs(NPTypeCode type) => type == NPTypeCode.Char ? NPTypeCode.UInt16 : type;

        /// <summary>The inner loop of a selection between values that have no vector lanes of their own: it moves bytes, whatever they
        ///     mean.</summary>
        /// <param name="type">The values' dtype, of 2 or 16 bytes.</param>
        /// <returns>The loop over [bool condition, value where it holds, value elsewhere, output], or null.</returns>
        internal static unsafe NDInnerLoopFunc WhereInnerLoop(NPTypeCode type)
        {
            int size = DirectILKernelGenerator.GetTypeSize(type);
            if (size == sizeof(ushort) && DirectILKernelGenerator.GetWhereKernel<ushort>() is { } runs
                                       && DirectILKernelGenerator.GetWhereScalarXKernel<ushort>() is { } oneX
                                       && DirectILKernelGenerator.GetWhereScalarYKernel<ushort>() is { } oneY
                                       && DirectILKernelGenerator.GetWhereScalarXYKernel<ushort>() is { } two)
                return new StagedLoop((at, repeating, n, _) =>
                {
                    var condition = (bool*)at[0];
                    ushort* x = (ushort*)at[1], y = (ushort*)at[2], r = (ushort*)at[3];
                    switch (repeating)
                    {
                        case 0: runs(condition, x, y, r, n); break;
                        case 0b010: oneX(condition, *x, y, r, n); break;
                        case 0b100: oneY(condition, x, *y, r, n); break;
                        default: two(condition, *x, *y, r, n); break;
                    }
                }, 0b110, 1, size, size, size).InnerLoop;

            return size == 16
                ? new StagedLoop(static (at, repeating, n, _) => SelectPairs(at[0], (long*)at[1], (repeating & 0b010) != 0, (long*)at[2], (repeating & 0b100) != 0,
                    (long*)at[3], n), 0b110, 1, size, size, size).InnerLoop
                : null;
        }

        /// <summary>Selects between values of 16 bytes, without a branch: half of a random condition would be predicted wrong.</summary>
        /// <param name="condition">The first bool; any nonzero byte is true.</param>
        /// <param name="x">The first value where it holds.</param>
        /// <param name="oneX">Whether that is the only one.</param>
        /// <param name="y">The first value elsewhere.</param>
        /// <param name="oneY">Whether that is the only one.</param>
        /// <param name="result">The first result.</param>
        /// <param name="count">The number of elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void SelectPairs(byte* condition, long* x, bool oneX, long* y, bool oneY, long* result, long count)
        {
            long i = 0;
            if (Avx2.IsSupported)
            {
                var valueX = Vector256.Create(x[0], x[1], x[0], x[1]);
                var valueY = Vector256.Create(y[0], y[1], y[0], y[1]);
                for (; i <= count - 4; i += 4)
                {
                    // Four bytes become four masks of 64 bits, and each of those two.
                    var taken = ~Vector256.Equals(Avx2.ConvertToVector256Int64(condition + i), Vector256<long>.Zero);
                    var first = Avx2.Permute4x64(taken, 0b01_01_00_00);
                    var second = Avx2.Permute4x64(taken, 0b11_11_10_10);
                    long* here = result + 2 * i;
                    Vector256.ConditionalSelect(first, oneX ? valueX : Vector256.Load(x + 2 * i), oneY ? valueY : Vector256.Load(y + 2 * i)).Store(here);
                    Vector256.ConditionalSelect(second, oneX ? valueX : Vector256.Load(x + 2 * i + 4), oneY ? valueY : Vector256.Load(y + 2 * i + 4)).Store(here + 4);
                }
            }

            for (; i < count; i++)
            {
                long* from = condition[i] != 0 ? oneX ? x : x + 2 * i : oneY ? y : y + 2 * i;
                result[2 * i] = from[0];
                result[2 * i + 1] = from[1];
            }
        }

        /// <summary>The inner loop of <c>np.clip</c> over float16, whose order is that of its bits.</summary>
        /// <param name="lower">Whether there is a lower bound.</param>
        /// <param name="upper">Whether there is an upper bound; one of them at least.</param>
        /// <returns>The loop over [value, the bounds there are, output].</returns>
        internal static unsafe NDInnerLoopFunc HalfClipInnerLoop(bool lower, bool upper)
        {
            const int size = 2;
            // NumPy's min(max(x, lower), upper), bound by bound.
            var (maxRuns, maxOne, _) = KernelsOf(BinaryOp.Maximum, NPTypeCode.Half);
            var (minRuns, minOne, _) = KernelsOf(BinaryOp.Minimum, NPTypeCode.Half);
            if (!(lower && upper))
            {
                var (runs, one) = lower ? (maxRuns, maxOne) : (minRuns, minOne);
                return new StagedLoop((at, repeating, n, _) => (repeating != 0 ? one : runs)(at[0], at[1], at[2], null, null, null, 1, n), 0b10, size, size, size).InnerLoop;
            }

            return new StagedLoop((at, repeating, n, _) =>
            {
                ((repeating & 0b010) != 0 ? maxOne : maxRuns)(at[0], at[1], at[3], null, null, null, 1, n);
                ((repeating & 0b100) != 0 ? minOne : minRuns)(at[3], at[2], at[3], null, null, null, 1, n);
            }, 0b110, size, size, size, size).InnerLoop;
        }

        /// <summary>The inner loop of <c>astype</c> between two dtypes.</summary>
        /// <param name="from">The input's dtype.</param>
        /// <param name="to">Another dtype.</param>
        /// <returns>The loop over [input, output], or null for a pair that is converted one element after another.</returns>
        internal static unsafe NDInnerLoopFunc CastInnerLoop(NPTypeCode from, NPTypeCode to)
        {
            // These have a kernel that converts element by element too, through more code than a fused one needs.
            if (to == NPTypeCode.Complex || from == NPTypeCode.Complex && to is NPTypeCode.Boolean or NPTypeCode.Int64 or NPTypeCode.UInt64)
                return null;
            int size = DirectILKernelGenerator.GetTypeSize(from), result = DirectILKernelGenerator.GetTypeSize(to);
            if (StoredAs(from) == StoredAs(to))
                return new StagedLoop((at, _, n, _) => Buffer.MemoryCopy(at[0], at[1], n * size, n * size), 0, size, size).InnerLoop;
            return DirectILKernelGenerator.TryGetCastKernel(StoredAs(from), StoredAs(to)) is { } kernel
                ? new StagedLoop((at, _, n, _) => kernel(at[0], at[1], n), 0, size, result).InnerLoop
                : null;
        }

        /// <summary>The inner loop of <c>np.round</c> of integers to tens, hundreds and so on, which NumPy computes in float64 and
        ///     casts back.</summary>
        /// <param name="type">The integers' dtype.</param>
        /// <param name="decimals">The decimals.</param>
        /// <returns>The loop over [input, output]; null unless the decimals are negative and the dtype an integer one.</returns>
        internal static unsafe NDInnerLoopFunc RoundInnerLoop(NPTypeCode type, int decimals)
        {
            if (decimals >= 0 || type == NPTypeCode.Boolean || !IsNumPyIntegerKind(type)
                || DirectILKernelGenerator.TryGetCastKernel(StoredAs(type), NPTypeCode.Double) is not { } widen
                || DirectILKernelGenerator.TryGetCastKernel(NPTypeCode.Double, StoredAs(type)) is not { } back)
                return null;
            int size = DirectILKernelGenerator.GetTypeSize(type);
            double scale = PowerOfTen(decimals == int.MinValue ? int.MaxValue : -decimals);
            return new StagedLoop((at, _, n, _) => RoundInDouble(widen, back, at[0], at[1], size, n, scale), 0, size, size).InnerLoop;
        }

        /// <summary>Rounds a run of integers to multiples of a power of ten, halves to even.</summary>
        /// <param name="widen">Converts the integers to float64.</param>
        /// <param name="back">Converts float64 to the integers' dtype.</param>
        /// <param name="src">The first integer.</param>
        /// <param name="dst">The first result.</param>
        /// <param name="size">An integer's bytes.</param>
        /// <param name="count">The elements of the run.</param>
        /// <param name="scale">The power of ten.</param>
        [SkipLocalsInit]
        private static unsafe void RoundInDouble(DirectILKernelGenerator.CastKernel widen, DirectILKernelGenerator.CastKernel back, byte* src, byte* dst, int size,
            long count, double scale)
        {
            const int block = 512;
            double* values = stackalloc double[block];
            for (long done = 0; done < count; done += block)
            {
                long n = Math.Min(block, count - done), i = 0;
                widen(src + done * size, values, n);
                if (Avx.IsSupported)
                {
                    var ten = Vector256.Create(scale);
                    for (; i <= n - 4; i += 4)
                        (Avx.RoundToNearestInteger(Vector256.Load(values + i) / ten) * ten).Store(values + i);
                }

                for (; i < n; i++)
                    values[i] = Math.Round(values[i] / scale, MidpointRounding.ToEven) * scale;
                back(values, dst + done * size, n);
            }
        }

        /// <summary>A unary function's dense loop with its routes looked up once (<see cref="UnaryInnerLoop"/>).</summary>
        private sealed unsafe class DenseUnaryLoop
        {
            private readonly UnaryKernelKey _key;
            private readonly HalfUnaryLookup _halves;   // the table over every float16, or null
            private UnaryKernel _kernel;                // the ordinary loop; compiled when the tables first leave it something

            /// <summary>Prepares the loop.</summary>
            /// <param name="key">The function and its dtypes, contiguous.</param>
            /// <param name="kernel">A loop to use for all of it, or null.</param>
            private DenseUnaryLoop(in UnaryKernelKey key, UnaryKernel kernel)
            {
                _key = key;
                _kernel = kernel;
                _halves = kernel is null && key.InputType == NPTypeCode.Half && key.OutputType == NPTypeCode.Half ? HalfUnaryLookup.For(key.Op) : null;
            }

            /// <summary>The loop, when it is more than the function called once per element.</summary>
            /// <param name="op">The function.</param>
            /// <param name="input">The input's dtype.</param>
            /// <param name="output">The loop's dtype.</param>
            /// <returns>The loop, or null.</returns>
            internal static DenseUnaryLoop TryCreate(UnaryOp op, NPTypeCode input, NPTypeCode output)
            {
                var key = new UnaryKernelKey(input, output, op, IsContiguous: true);
                if (output == NPTypeCode.Boolean)
                    // Float16 and complex128 are only classified; the sign predicates have a kernel for the numbers with vectors.
                    return (IsClassification(op) ? DirectILKernelGenerator.GetDenseClassificationKernel(op, input)
                            : DirectILKernelGenerator.GetPredicateContiguousKernel(op, input)) is { } predicate
                        ? new DenseUnaryLoop(key, predicate)
                        : null;
                bool better = op switch
                {
                    UnaryOp.BitwiseCount => true,
                    UnaryOp.Sign when input == output => input is NPTypeCode.Half or NPTypeCode.Char || DirectILKernelGenerator.CanUseUnarySimd(key),
                    // Float16's own bit kernels (DirectILKernelGenerator.GetUnaryKernel) and its tables.
                    _ when input == NPTypeCode.Half => output == input && (HalfUnaryLookup.For(op) is not null || op is UnaryOp.Conjugate or UnaryOp.Negate
                        or UnaryOp.Abs or UnaryOp.Fabs or UnaryOp.Floor or UnaryOp.Ceil or UnaryOp.Truncate or UnaryOp.Round or UnaryOp.Spacing),
                    // An integer function's table is of the dtype NumPy computes it in.
                    _ when input != output => op != UnaryOp.Sign && DenseUnaryLookup.For(op) is not null && output == input switch
                    {
                        NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte => NPTypeCode.Half,
                        NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char => NPTypeCode.Single,
                        NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64 => NPTypeCode.Double,
                        _ => NPTypeCode.Empty,
                    },
                    _ => DirectILKernelGenerator.CanUseUnarySimd(key) || Logarithms.Supported(op, input) || Exponentials.Supported(op, input)
                         || (op == UnaryOp.Cbrt && CubeRoots.Supported(input)) || DenseUnaryLookup.CanVectorizeHyperbolic(op, input)
                         || (op == UnaryOp.ASin && input == NPTypeCode.Double && DoubleAsin.Supported)
                         || (input == NPTypeCode.Double ? SupportsWideAngles(op) : input == NPTypeCode.Single && SingleAngles.Supports(op)),
                };
                return better ? new DenseUnaryLoop(key, null) : null;
            }

            /// <summary>Computes one run.</summary>
            /// <param name="at">The first input element and the first output element, in memory of its own.</param>
            /// <param name="repeating">Nothing: the loop takes a run.</param>
            /// <param name="count">The elements of the run.</param>
            /// <param name="total">The elements of the whole call.</param>
            internal void Run(byte** at, ulong repeating, long count, long total)
            {
                if (count >= DenseProbe && WideTableFor(_key.Op, _key.InputType, _key.OutputType, total) is { } wide)
                {
                    wide.ApplyWide(_key, at[0], (double*)at[1], count);
                    return;
                }

                var kernel = _halves?.GetKernel(count, total) ?? (_kernel ??= DirectILKernelGenerator.GetUnaryKernel(_key));
                RunDenseUnary(_key, kernel, at[0], at[1], count, total);
            }
        }
    }
}
