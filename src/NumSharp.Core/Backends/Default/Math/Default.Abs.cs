using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise absolute value using IL-generated kernels.
        /// NumPy behavior: preserves input dtype (unlike sin/cos which promote to float).
        /// A complex operand returns the magnitude in its matching real dtype.
        /// </summary>
        public override unsafe NDArray Abs(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype ?? NDArray.LoopOfInt(nd), "absolute", nd, null, @out, where);
            // absolute has no string loop (NumPy's class-named UFuncTypeError); checked before the dtype-specific rules.
            Strings.NDStringUfuncs.ThrowIfUnary("absolute", nd, typeCode);
            NPTypeCode inputType = nd.GetTypeCode;

            if (inputType is NPTypeCode.Complex64 or NPTypeCode.Complex)
            {
                if (typeCode is NPTypeCode.Complex64 or NPTypeCode.Complex)
                    throw new IncorrectTypeException(
                        "No loop matching the specified signature and casting was found for ufunc absolute");

                if (inputType == NPTypeCode.Complex64)
                {
                    if (typeCode is null or NPTypeCode.Single)
                        return ExecuteComplex64Unary("absolute", nd, NPTypeCode.Single, @out, where, AbsComplex64Loop);
                    if (typeCode == NPTypeCode.Double)
                        return ExecuteComplex64Unary("absolute", nd, NPTypeCode.Double, @out, where, AbsComplex64WideLoop);
                }

                if (typeCode.HasValue && typeCode.Value != NPTypeCode.Double)
                    ValidateUnaryInputCast(inputType, typeCode.Value, "absolute");

                return ExecuteUnaryOp(nd, UnaryOp.Abs, NPTypeCode.Double, @out, where);
            }

            // absolute registers a loop for every real/int/bool dtype (D->D) plus the
            // complex magnitude loops (D->d) — but NO loop with a COMPLEX output. So a
            // real input with dtype=complex128 never resolves even though real→complex IS
            // a same_kind cast (which would wrongly satisfy the generic check below). NumPy
            // reports the signature-specific "did not contain a loop" form here, distinct
            // from the complex-INPUT "No loop matching the specified signature" above
            // (both probed 2.4.2).
            if (typeCode is NPTypeCode.Complex64 or NPTypeCode.Complex)
                throw new UFuncNoLoopError("absolute", 1, ((DType)inputType).Meta, ((DType)typeCode.Value).Meta);

            // dtype= runs the loop in that dtype: the input must reach it via
            // a same_kind cast (abs(f64, dtype=i32) raises, probed 2.4.2).
            if (typeCode.HasValue)
                ValidateUnaryInputCast(inputType, typeCode.Value, "absolute");

            // np.abs preserves input dtype (unlike trigonometric functions)
            // Only use explicit typeCode if provided, otherwise keep input type
            var resultType = typeCode ?? inputType;

            // Unsigned/bool/char abs is identity, so a plain dtype-preserving copy is exact —
            // but ONLY when no dtype change is requested. With a *narrowing* (or equal-width)
            // signed dtype= the cast happens BEFORE the loop: abs(uint8 200, dtype=int8)
            // casts 200→-56 then takes abs → 56, whereas a bare copy would keep -56 (probed
            // 2.4.2). Those cases — and any out=/where= — must run the cast-then-abs kernel
            // via ExecuteUnaryOp. (Widening signed/float dtype= is value-identical either
            // way, but routing it through the kernel keeps one code path.)
            if (inputType.IsUnsigned() && resultType == inputType && @out is null && where is null)
            {
                return IdentityLoopResult(nd, resultType, inputCast: false).PyArray_Return();   // in the ufunc's layout
            }

            return ExecuteUnaryOp(nd, UnaryOp.Abs, resultType, @out, where);
        }

        private static unsafe void AbsComplex64Loop(void** pointers, long* strides, long count, void* unused)
        {
            byte* source = (byte*)pointers[0];
            byte* destination = (byte*)pointers[1];
            // When the iterator cannot normalize the reversed input, NumPy uses scalar hypotf.
            bool useHypot = strides[0] < 0;
            for (long i = 0; i < count; i++)
            {
                Complex64 z = Unsafe.ReadUnaligned<Complex64>(source);
                float magnitude = useHypot ? NDHypotMath.HypotF(z.Real, z.Imaginary) : NDComplexMath.Abs64(z);
                Unsafe.WriteUnaligned(destination, magnitude);
                source += strides[0];
                destination += strides[1];
            }
        }

        private static unsafe void AbsComplex64WideLoop(void** pointers, long* strides, long count, void* unused)
        {
            byte* source = (byte*)pointers[0];
            byte* destination = (byte*)pointers[1];
            for (long i = 0; i < count; i++)
            {
                Unsafe.WriteUnaligned(destination, NDComplexMath.Abs(Unsafe.ReadUnaligned<Complex64>(source)));
                source += strides[0];
                destination += strides[1];
            }
        }
    }
}
