using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static unsafe NDInnerLoopFunc IndexedPowerKernel(NPTypeCode type) => type switch
        {
            NPTypeCode.SByte => static (p, _, _, state) => IndexedSignedPower<sbyte>(p, state, &NDIntegerPower.PowSByte),
            NPTypeCode.Int16 => static (p, _, _, state) => IndexedSignedPower<short>(p, state, &NDIntegerPower.PowInt16),
            NPTypeCode.Int32 => static (p, _, _, state) => IndexedSignedPower<int>(p, state, &NDIntegerPower.PowInt32),
            NPTypeCode.Int64 => static (p, _, _, state) => IndexedSignedPower<long>(p, state, &NDIntegerPower.PowInt64),
            NPTypeCode.Half => static (p, _, _, _) =>
                *(Half*)p[2] = DirectILKernelGenerator.PowerHalfNumPy(*(Half*)p[0], *(Half*)p[1]),
            NPTypeCode.Single => static (p, _, _, _) =>
                *(float*)p[2] = DirectILKernelGenerator.PowerStrideZero(*(float*)p[0], *(float*)p[1]),
            NPTypeCode.Double => static (p, _, _, _) =>
                *(double*)p[2] = DirectILKernelGenerator.PowerStrideZero(*(double*)p[0], *(double*)p[1]),
            NPTypeCode.Complex64 => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Power64(*(Complex64*)p[0], *(Complex64*)p[1]),
            _ => IndexedNumericKernel(BinaryOp.Power, type)
        };

        private static unsafe void IndexedSignedPower<T>(void** pointers, void* state, delegate*<T, T, T> power)
            where T : unmanaged, IBinaryInteger<T>
        {
            T value = *(T*)pointers[0], exponent = *(T*)pointers[1];
            if (T.IsNegative(exponent))
            {
                // NumPy's one-element legacy loop does not store this visit, but later
                // indices still run before the pending ValueError reaches the caller.
                *(bool*)state = true;
                *(T*)pointers[2] = value;
            }
            else
                *(T*)pointers[2] = power(value, exponent);
        }

    }
}
