using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        private static unsafe CastKernel TryGetComplex64CastKernel(NPTypeCode from, NPTypeCode to)
            => (from, to) switch
            {
                (NPTypeCode.Complex, NPTypeCode.Complex64) => NarrowComplex64,
                (NPTypeCode.Complex64, NPTypeCode.Complex) => WidenComplex64,
                (NPTypeCode.Single, NPTypeCode.Complex64) => InterleaveComplex64,
                (NPTypeCode.Complex64, NPTypeCode.Single) => ExtractComplex64Real,
                _ => null
            };

        private static unsafe void NarrowComplex64(void* src, void* dst, long count)
        {
            double* source = (double*)src;
            float* target = (float*)dst;
            long components = count * 2;
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                for (; i <= components - 8; i += 8)
                {
                    Vector256<double> lower = Vector256.Load(source + i);
                    Vector256<double> upper = Vector256.Load(source + i + 4);
                    Vector256.Store(Vector256.Narrow(lower, upper), target + i);
                }
            }
            for (; i < components; i++)
                target[i] = (float)source[i];
        }

        private static unsafe void WidenComplex64(void* src, void* dst, long count)
        {
            float* source = (float*)src;
            double* target = (double*)dst;
            long components = count * 2;
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                for (; i <= components - 8; i += 8)
                {
                    Vector256<float> values = Vector256.Load(source + i);
                    Vector256.Store(Vector256.WidenLower(values), target + i);
                    Vector256.Store(Vector256.WidenUpper(values), target + i + 4);
                }
            }
            for (; i < components; i++)
                target[i] = source[i];
        }

        private static unsafe void InterleaveComplex64(void* src, void* dst, long count)
        {
            float* source = (float*)src;
            float* target = (float*)dst;
            long i = 0;
            if (Sse.IsSupported)
            {
                for (; i <= count - 4; i += 4)
                {
                    Vector128<float> real = Vector128.Load(source + i);
                    Vector128.Store(Sse.UnpackLow(real, Vector128<float>.Zero), target + 2 * i);
                    Vector128.Store(Sse.UnpackHigh(real, Vector128<float>.Zero), target + 2 * i + 4);
                }
            }
            for (; i < count; i++)
            {
                target[2 * i] = source[i];
                target[2 * i + 1] = 0;
            }
        }

        private static unsafe void ExtractComplex64Real(void* src, void* dst, long count)
        {
            float* source = (float*)src;
            float* target = (float*)dst;
            long i = 0;
            if (Sse.IsSupported)
            {
                for (; i <= count - 4; i += 4)
                {
                    Vector128<float> lower = Vector128.Load(source + 2 * i);
                    Vector128<float> upper = Vector128.Load(source + 2 * i + 4);
                    Vector128.Store(Sse.Shuffle(lower, upper, 0x88), target + i);
                }
            }
            for (; i < count; i++)
                target[i] = source[2 * i];
        }
    }
}
