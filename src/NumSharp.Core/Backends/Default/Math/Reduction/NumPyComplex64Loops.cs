using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    internal static unsafe class NumPyComplex64Loops
    {
        private const int Lanes = 4;
        private const int PairwiseBlock = 64;

        internal static NumPyReduceIterator.Loop<Complex64, Complex64> Add() => new(&AddReduce, &AddBinary);

        internal static NumPyReduceIterator.Loop<Complex64, Complex64> Multiply() => new(&MultiplyReduce, &MultiplyBinary);

        internal static NumPyReduceIterator.Loop<Complex64, Complex64> Extremum(MinMaxOp op)
            => op switch
            {
                MinMaxOp.Max => NumPyMinMaxLoops.Seq<Complex64, Complex64MaxRule>(),
                MinMaxOp.Min => NumPyMinMaxLoops.Seq<Complex64, Complex64MinRule>(),
                MinMaxOp.FMax => NumPyMinMaxLoops.Seq<Complex64, Complex64FMaxRule>(),
                _ => NumPyMinMaxLoops.Seq<Complex64, Complex64FMinRule>()
            };

        private static Complex64 AddReduce(Complex64 accumulator, Complex64* x, long stride, long length)
            => NDComplexMath.Add64(accumulator, PairwiseSum(x, stride, length), preferRightNaN: true);

        // CFLOAT_pairwise_sum counts two float slots per complex value. Each leaf folds
        // four independent complex lanes and then adds the tail in order.
        private static Complex64 PairwiseSum(Complex64* x, long stride, long length)
        {
            if (length < Lanes)
            {
                Complex64 sum = new(-0f, -0f);
                for (long i = 0; i < length; i++)
                    sum = NDComplexMath.Add64Scalar(sum, x[i * stride]);
                return sum;
            }
            if (length <= PairwiseBlock)
            {
                long alignedLength = length - length % Lanes;
                if (stride != 1 || !Avx.IsSupported || !TryFoldPackedLanes(x, alignedLength, out Complex64 sum))
                    sum = FoldLanes(x, stride, alignedLength);
                for (long i = alignedLength; i < length; i++)
                    sum = NDComplexMath.Add64Scalar(sum, x[i * stride]);
                return sum;
            }

            long leftLength = length / 2;
            leftLength -= leftLength % Lanes;
            return NDComplexMath.Add64(PairwiseSum(x, stride, leftLength),
                PairwiseSum(x + leftLength * stride, stride, length - leftLength), preferRightNaN: true);
        }

        private static Complex64 FoldLanes(Complex64* x, long stride, long length)
        {
            Complex64 a = x[0];
            Complex64 b = x[stride];
            Complex64 c = x[2 * stride];
            Complex64 d = x[3 * stride];
            for (long i = Lanes; i < length; i += Lanes)
            {
                Complex64* block = x + i * stride;
                a = NDComplexMath.Add64(a, block[0], preferRightNaN: false);
                b = NDComplexMath.Add64(b, block[stride], preferRightNaN: false);
                c = NDComplexMath.Add64(c, block[2 * stride], preferRightNaN: false);
                d = NDComplexMath.Add64(d, block[3 * stride], preferRightNaN: false);
            }
            return FinishLanes(a, b, c, d);
        }

        private static bool TryFoldPackedLanes(Complex64* x, long length, out Complex64 sum)
        {
            Vector256<float> lanes = Avx.LoadVector256((float*)x);
            for (long i = Lanes; i < length; i += Lanes)
                lanes = Avx.Add(lanes, Avx.LoadVector256((float*)(x + i)));

            // A lane that encounters a NaN stays NaN. Replay that leaf with the scalar
            // operations when the vector's operand order could change a NaN payload.
            Vector256<float> hasNaN = Avx.Compare(lanes, lanes, FloatComparisonMode.UnorderedNonSignaling);
            if (Avx.MoveMask(hasNaN) != 0)
            {
                sum = default;
                return false;
            }
            sum = FinishLanes(new Complex64(lanes.GetElement(0), lanes.GetElement(1)),
                new Complex64(lanes.GetElement(2), lanes.GetElement(3)),
                new Complex64(lanes.GetElement(4), lanes.GetElement(5)),
                new Complex64(lanes.GetElement(6), lanes.GetElement(7)));
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Complex64 FinishLanes(Complex64 a, Complex64 b, Complex64 c, Complex64 d)
        {
            Complex64 first = NDComplexMath.Add64(a, b, preferRightNaN: true);
            Complex64 second = NDComplexMath.Add64(c, d, preferRightNaN: true);
            return NDComplexMath.Add64(first, second, preferRightNaN: true);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static Complex64 MultiplyReduce(Complex64 accumulator, Complex64* x, long stride, long length)
        {
            for (long i = 0; i < length; i++)
                accumulator = NDComplexMath.Multiply64Scalar(accumulator, x[i * stride]);
            return accumulator;
        }

        private static void AddBinary(Complex64* output, long outputStride, Complex64* x, long stride, long length)
            => DefaultEngine.RunComplex64ReductionChunk(output, outputStride, x, stride, length, multiply: false);

        private static void MultiplyBinary(Complex64* output, long outputStride, Complex64* x, long stride, long length)
            => DefaultEngine.RunComplex64ReductionChunk(output, outputStride, x, stride, length, multiply: true);
    }

    internal readonly struct Complex64MaxRule : ISequentialNanRule<Complex64>
    {
        public static Complex64 Fold(Complex64 a, Complex64 b)
            => NDComplexMath.Extremum64(a, b, maximum: true, ignoreNaN: false);
    }

    internal readonly struct Complex64MinRule : ISequentialNanRule<Complex64>
    {
        public static Complex64 Fold(Complex64 a, Complex64 b)
            => NDComplexMath.Extremum64(a, b, maximum: false, ignoreNaN: false);
    }

    internal readonly struct Complex64FMaxRule : ISequentialNanRule<Complex64>
    {
        public static Complex64 Fold(Complex64 a, Complex64 b)
            => NDComplexMath.Extremum64(a, b, maximum: true, ignoreNaN: true);
    }

    internal readonly struct Complex64FMinRule : ISequentialNanRule<Complex64>
    {
        public static Complex64 Fold(Complex64 a, Complex64 b)
            => NDComplexMath.Extremum64(a, b, maximum: false, ignoreNaN: true);
    }
}
