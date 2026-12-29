using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     Element-wise complex conjugate (np.conjugate / np.conj) using the IL-generated
        ///     unary kernel. Identity at every real dtype (int/char/half/single/double/decimal — the
        ///     value is copied unchanged, dtype preserved; bool, which has no loop, resolves to int8
        ///     without dtype=, as NumPy's ufunc does); for Complex it flips the sign of the imaginary
        ///     part. Handles every memory layout (contiguous / strided / transposed /
        ///     broadcast / sliced) through the shared unary dispatch, and honours out=/where=.
        /// </summary>
        [NDScoped]
        public override NDArray Conjugate(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            // NumPy's `conjugate` ufunc has NO bool loop: a plain bool input resolves to the smallest
            // matching loop — int8 — so the result is int8 (values 0/1), NOT bool (probed against
            // NumPy 2.4.2). The loop casts its operand, so the bools' own strides lay the result out. An explicit dtype=
            // selects the loop instead, exactly as NumPy does (e.g. conjugate(bool, dtype: Double) -> float64).
            if (nd.typecode == NPTypeCode.Boolean)
                dtype ??= np.int8;
            dtype ??= NDArray.LoopOfInt(nd);
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "conjugate", nd, null, @out, where);
            if ((typeCode ?? nd.typecode) == NPTypeCode.Complex64)
                return ConjugateComplex64(nd, @out, where);
            if (typeCode.HasValue && nd.typecode == NPTypeCode.Complex64)
            {
                ValidateUnaryInputCast(nd.typecode, typeCode.Value, "conjugate");
                nd = nd.astype(typeCode.Value, copy: false);
            }

            return ExecuteUnaryOp(nd, UnaryOp.Conjugate, typeCode, @out, where);
        }

        private unsafe NDArray ConjugateComplex64(NDArray source, NDArray @out, NDArray where)
        {
            const NPTypeCode type = NPTypeCode.Complex64;
            ValidateUnaryInputCast(source.typecode, type, "conjugate");
            if (source.typecode == type && where is null && ReferenceEquals(source, @out)
                && (source.Shape.IsContiguous || source.Shape.IsFContiguous) && source.dtype.isnative)
            {
                byte* first = (byte*)source.Address + source.Shape.offset * sizeof(Complex64);
                FlipComplex64ImaginarySign(first, first, sizeof(Complex64), sizeof(Complex64), source.size);
                return source;
            }

            return ExecuteComplex64Unary("conjugate", source, type, @out, where, ConjugateComplex64Loop);
        }

        private static unsafe void ConjugateComplex64Loop(void** pointers, long* strides, long count, void* unused)
            => FlipComplex64ImaginarySign((byte*)pointers[0], (byte*)pointers[1], strides[0], strides[1], count);

        private static unsafe void FlipComplex64ImaginarySign(byte* source, byte* destination,
            long sourceStride, long destinationStride, long count)
        {
            ulong imaginarySign = BitConverter.IsLittleEndian ? 0x8000000000000000UL : 0x80000000UL;
            for (long i = 0; i < count; i++)
            {
                ulong bits = Unsafe.ReadUnaligned<ulong>(source);
                Unsafe.WriteUnaligned(destination, bits ^ imaginarySign);
                source += sourceStride;
                destination += destinationStride;
            }
        }
    }
}
