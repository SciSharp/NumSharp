using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise exponential using IL-generated kernels.
        /// </summary>
        public override unsafe NDArray Exp(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "exp", nd, null, @out, where);
            NPTypeCode loopType = ResolveUnaryFloatReturnType(nd, typeCode, "exp");
            if (loopType == NPTypeCode.Complex64)
                return ExecuteComplex64Unary("exp", nd, loopType, @out, where, ExpComplex64Chunk);
            return ExecuteTrackedUnary(nd, UnaryOp.Exp, loopType, @out, where);
        }

        private static unsafe void ExpComplex64Chunk(void** data, long* strides, long count, void* unused)
        {
            byte* source = (byte*)data[0], output = (byte*)data[1];
            for (long i = 0; i < count; i++)
            {
                Complex64 value = Unsafe.ReadUnaligned<Complex64>(source);
                Unsafe.WriteUnaligned(output, NDComplexMath.Exp64(value));
                source += strides[0];
                output += strides[1];
            }
        }
    }
}
