using System;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static unsafe void RunComplexBinary(NDArray lhs, NDArray rhs, NDArray target, BinaryOp op,
            NPTypeCode loopType, NDArray where)
        {
            NDInnerLoopFunc complex64Kernel = loopType == NPTypeCode.Complex64
                ? op switch
                {
                    BinaryOp.Add => RunComplex64Chunk<Complex64Add>,
                    BinaryOp.Subtract => RunComplex64Chunk<Complex64Subtract>,
                    BinaryOp.Multiply => RunComplex64Chunk<Complex64Multiply>,
                    BinaryOp.Divide => RunComplex64Chunk<Complex64Divide>,
                    BinaryOp.Power => RunComplex64Chunk<Complex64Power>,
                    BinaryOp.Maximum => RunComplex64Chunk<Complex64Maximum>,
                    BinaryOp.Minimum => RunComplex64Chunk<Complex64Minimum>,
                    BinaryOp.FMax => RunComplex64Chunk<Complex64FMax>,
                    BinaryOp.FMin => RunComplex64Chunk<Complex64FMin>,
                    _ => throw new NotSupportedException($"{op} has no complex64 loop"),
                }
                : null;

            if (complex64Kernel is not null && where is null && TryRunDenseComplex64(lhs, rhs, target, complex64Kernel))
                return;

            NDArray[] operands = where is null ? new[] { lhs, rhs, target } : new[] { lhs, rhs, target, where };
            NDIterPerOpFlags[] operandFlags = where is null ? s_ufuncBinaryOutFlags : s_ufuncBinaryOutMaskedFlags;
            bool buffered = lhs.typecode != loopType || rhs.typecode != loopType || target.typecode != loopType;
            NDIterGlobalFlags flags = NDIterGlobalFlags.COPY_IF_OVERLAP | NDIterGlobalFlags.EXTERNAL_LOOP;
            NPTypeCode[] operandTypes = null;
            if (buffered)
            {
                flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.DELAY_BUFALLOC | NDIterGlobalFlags.GROWINNER;
                operandTypes = where is null
                    ? new[] { loopType, loopType, loopType }
                    : new[] { loopType, loopType, loopType, NPTypeCode.Empty };
            }
            else if (complex64Kernel is not null && target.ndim > 1)
            {
                // NpyIter can buffer a non-coalescing view even when its dtype matches. Match
                // that traversal because the packed and signed-stride C64 loops round differently.
                flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.DELAY_BUFALLOC | NDIterGlobalFlags.GROWINNER;
            }

            using NDIterRef iter = NDIterRef.UfuncNew(operands.Length, operands, flags, NPY_ORDER.NPY_KEEPORDER,
                buffered ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING, operandFlags, operandTypes,
                byteStridedLoop: complex64Kernel is not null);

            if (complex64Kernel is not null)
            {
                iter.ForEach(complex64Kernel);
                return;
            }

            Action<ILGenerator> scalar = SameDtypeBinaryScalarBody(op, loopType);
            InnerLoopKernelKey key = InnerLoopKernelKey.Binary(op, loopType, loopType, loopType);
            if (where is null)
                iter.ExecuteElementWiseBinary(loopType, loopType, loopType, scalar, null, key);
            else
                iter.ExecuteElementWise(new[] { loopType, loopType, loopType }, scalar, null, key);
        }

        [NDAnchored]
        private static unsafe bool TryRunDenseComplex64(NDArray lhs, NDArray rhs, NDArray target, NDInnerLoopFunc kernel)
        {
            if (lhs.typecode != NPTypeCode.Complex64 || rhs.typecode != NPTypeCode.Complex64 || target.typecode != NPTypeCode.Complex64
                || !SameDims(lhs.Shape, rhs.Shape) || !SameDims(lhs.Shape, target.Shape)
                || (!(lhs.Shape.IsContiguous && rhs.Shape.IsContiguous && target.Shape.IsContiguous)
                    && !(lhs.Shape.IsFContiguous && rhs.Shape.IsFContiguous && target.Shape.IsFContiguous))
                || lhs.Storage.UsesByteStrides || rhs.Storage.UsesByteStrides || target.Storage.UsesByteStrides
                || !lhs.dtype.isnative || !rhs.dtype.isnative || !target.dtype.isnative)
                return false;

            Complex64* left = (Complex64*)lhs.Address + lhs.Shape.offset;
            Complex64* right = (Complex64*)rhs.Address + rhs.Shape.offset;
            Complex64* output = (Complex64*)target.Address + target.Shape.offset;
            long count = target.size;
            if ((left != output && left < output + count && output < left + count)
                || (right != output && right < output + count && output < right + count))
                return false;

            void** pointers = stackalloc void*[3] { left, right, output };
            long* strides = stackalloc long[3] { sizeof(Complex64), sizeof(Complex64), sizeof(Complex64) };
            kernel(pointers, strides, count, null);
            return true;
        }

        private interface IComplex64Binary
        {
            static abstract Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder);
        }

        private readonly struct Complex64Add : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool preferRightNaN)
                => NDComplexMath.Add64(a, b, preferRightNaN);
        }

        private readonly struct Complex64Subtract : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool preferRightNaN)
                => NDComplexMath.Subtract64(a, b);
        }

        private readonly struct Complex64Multiply : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool crossProductFirst)
                => useSimdArithmetic
                    ? NDComplexMath.Multiply64(a, b, crossProductFirst)
                    : NDComplexMath.Multiply64Scalar(a, b);
        }

        private readonly struct Complex64Divide : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool preferRightNaN)
                => NDComplexMath.Divide64(a, b);
        }

        private readonly struct Complex64Power : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder)
                => NDComplexMath.Power64(a, b);
        }

        internal static unsafe void RunComplex64ReductionChunk(Complex64* output, long outputStride, Complex64* input,
            long inputStride, long length, bool multiply)
        {
            if (!multiply && (outputStride != 1 || inputStride is not (0 or 1)))
            {
                for (long i = 0; i < length; i++)
                    output[i * outputStride] = NDComplexMath.Add64Scalar(output[i * outputStride], input[i * inputStride]);
                return;
            }

            void** pointers = stackalloc void*[3] { output, input, output };
            long outputStep = outputStride * sizeof(Complex64);
            long* strides = stackalloc long[3] { outputStep, inputStride * sizeof(Complex64), outputStep };
            if (multiply)
                RunComplex64Chunk<Complex64Multiply>(pointers, strides, length, null);
            else
                RunComplex64Chunk<Complex64Add>(pointers, strides, length, null);
        }

        private readonly struct Complex64Maximum : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder)
                => NDComplexMath.Extremum64(a, b, maximum: true, ignoreNaN: false);
        }

        private readonly struct Complex64Minimum : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder)
                => NDComplexMath.Extremum64(a, b, maximum: false, ignoreNaN: false);
        }

        private readonly struct Complex64FMax : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder)
                => NDComplexMath.Extremum64(a, b, maximum: true, ignoreNaN: true);
        }

        private readonly struct Complex64FMin : IComplex64Binary
        {
            public static Complex64 Compute(Complex64 a, Complex64 b, bool useSimdArithmetic, bool alternateNaNOrder)
                => NDComplexMath.Extremum64(a, b, maximum: false, ignoreNaN: true);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void RunComplex64Chunk<TOp>(void** pointers, long* strides, long count, void* unused)
            where TOp : struct, IComplex64Binary
        {
            byte* left = (byte*)pointers[0], right = (byte*)pointers[1], destination = (byte*)pointers[2];
            int cellSize = sizeof(Complex64);
            long leftStep = strides[0], rightStep = strides[1], destinationStep = strides[2];
            bool packed = leftStep == cellSize && rightStep == cellSize && destinationStep == cellSize;
            // NumPy's packed add and right-broadcast add choose the right NaN. The generic
            // scalar loop and left-broadcast SIMD loop choose the left NaN.
            bool addRightNaN = typeof(TOp) == typeof(Complex64Add)
                && (packed || (leftStep > 0 && rightStep == 0));
            bool useFusedMultiply = typeof(TOp) == typeof(Complex64Multiply)
                && NDComplexMath.UseFusedComplex64Multiply
                && leftStep >= 0 && rightStep >= 0;
            // The AVX2 full unroll consumes eight complex cells. The partial load for a
            // packed tail changes operand order on competing NaNs. A left scalar uses that
            // same order for the whole chunk, while generic and right-scalar loads do not.
            long crossProductFirstCount = useFusedMultiply && (Fma.IsSupported || NDComplexMath.WindowsX64ComplexContraction) && leftStep != 0
                ? (packed ? count - count % 8 : count)
                : 0;
            if (Avx.IsSupported && (typeof(TOp) == typeof(Complex64Add) || typeof(TOp) == typeof(Complex64Subtract)
                    || (useFusedMultiply && Fma.IsSupported))
                && destinationStep == cellSize
                && (leftStep == cellSize || leftStep == 0)
                && (rightStep == cellSize || rightStep == 0))
            {
                const int width = 4;
                while (count >= width)
                {
                    Vector256<float> a = LoadComplex64Vector(left, leftStep);
                    Vector256<float> b = LoadComplex64Vector(right, rightStep);
                    Vector256<float> value;
                    if (typeof(TOp) == typeof(Complex64Multiply))
                    {
                        Vector256<float> unordered = Avx.Compare(a, b, FloatComparisonMode.UnorderedNonSignaling);
                        if (Avx.MoveMask(unordered) != 0)
                            break;
                        Vector256<float> cross = Avx.Multiply(Avx.Permute(a, 0xF5), Avx.Permute(b, 0xB1));
                        value = Fma.MultiplyAddSubtract(Avx.Permute(a, 0xA0), b, cross);
                    }
                    else
                    {
                        bool add = typeof(TOp) == typeof(Complex64Add);
                        Vector256<float> winner = addRightNaN ? b : a;
                        Vector256<float> hasNaN = Avx.Compare(winner, winner, FloatComparisonMode.UnorderedNonSignaling);
                        Vector256<float> quiet = Avx.Or(winner, Vector256.Create(BitConverter.Int32BitsToSingle(0x00400000)));
                        value = Avx.BlendVariable(add ? Avx.Add(a, b) : Avx.Subtract(a, b), quiet, hasNaN);
                    }
                    Avx.Store((float*)destination, value);
                    left += width * leftStep;
                    right += width * rightStep;
                    destination += width * destinationStep;
                    count -= width;
                    crossProductFirstCount -= width;
                }
            }

            for (long i = 0; i < count; i++)
            {
                Complex64 a = Unsafe.ReadUnaligned<Complex64>(left);
                Complex64 b = Unsafe.ReadUnaligned<Complex64>(right);
                Unsafe.WriteUnaligned(destination, TOp.Compute(a, b, useFusedMultiply,
                    addRightNaN || (typeof(TOp) == typeof(Complex64Multiply) && i < crossProductFirstCount)));
                left += leftStep;
                right += rightStep;
                destination += destinationStep;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<float> LoadComplex64Vector(byte* cell, long stride)
            => stride == 0
                ? Vector256.Create(Unsafe.ReadUnaligned<ulong>(cell)).AsSingle()
                : Avx.LoadVector256((float*)cell);
    }
}
