using System;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Kernels
{
    public static partial class ILKernelGenerator
    {
        internal static unsafe void ScanHalfSum(void** data, long* strides, long count, void* aux)
            => ScanHalfAxis(data, strides, count, (ScanAxisAux*)aux, multiply: false);

        internal static unsafe void ScanHalfProduct(void** data, long* strides, long count, void* aux)
            => ScanHalfAxis(data, strides, count, (ScanAxisAux*)aux, multiply: true);

        private static unsafe void ScanHalfAxis(void** data, long* strides, long count, ScanAxisAux* aux, bool multiply)
        {
            for (long c = 0; c < count; c++)
            {
                var src = (ushort*)((byte*)data[0] + c * strides[0]);
                var dst = (ushort*)((byte*)data[1] + c * strides[1]);
                ScanHalfLine(src, aux->InByteStride / 2, dst, aux->OutByteStride / 2, aux->AxisLen, multiply);
            }
        }

        /// <summary>
        /// One nonempty line of PyUFunc_Accumulate. Strides are in elements. The result may be the
        /// C-order copy of the input, in which case the scan runs in place.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe void ScanHalfLine(ushort* src, long step, ushort* dst, long outStep, long n, bool multiply)
        {
            // NumPy copies element zero verbatim, preserving negative zero and signalling NaNs.
            ushort first = *src;
            *dst = first;
            float acc = WidenHalfForScan(first);
            for (long i = 1; i < n; i++)
            {
                src += step;
                dst += outStep;
                ushort bits = *src;
                float x = WidenHalfForScan(bits);
                acc = StoreHalfPrefix(multiply ? acc * x : acc + x, bits, dst);
            }
        }

        /// <summary>
        /// Widen exactly without creating a float32 subnormal as an intermediate. A half
        /// subnormal is an integer multiple of 2^-24. For other inputs shift the fraction
        /// and map the exponent bias (15 to 127) or the all-ones exponent (31 to 255).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float WidenHalfForScan(ushort value)
        {
            uint mag = (uint)(value & 0x7fff);
            uint sign = (uint)(value & 0x8000) << 16;
            if (mag < 0x0400)
                return BitConverter.UInt32BitsToSingle(sign | BitConverter.SingleToUInt32Bits(mag * (1f / 16777216)));

            uint bias = mag < 0x7c00 ? (127u - 15u) << 23 : (255u - 31u) << 23;
            return BitConverter.UInt32BitsToSingle(sign | ((mag << 13) + bias));
        }

        /// <summary>
        /// Store a single float16 prefix and return exactly that value in float32. For normal
        /// results, rounding once produces both encodings without a half-to-float round trip.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe float StoreHalfPrefix(float value, ushort input, ushort* dst)
        {
            uint bits = BitConverter.SingleToUInt32Bits(value);
            uint mag = bits & 0x7fffffff;
            // 2^-14 through the overflow midpoint (65520, excluded). Discard 13 low bits,
            // rounding ties to the even retained bit, then rebase the exponent from 127 to 15.
            if (unchecked(mag - 0x38800000u) < 0x477ff000u - 0x38800000u)
            {
                uint rounded = (bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u;
                *dst = (ushort)(((rounded >> 16) & 0x8000u) | (((rounded & 0x7fffffffu) - 0x38000000u) >> 13));
                return BitConverter.UInt32BitsToSingle(rounded);
            }

            if (mag < 0x38800000u)
            {
                // As in SingleToHalfBits, float32 spacing at 0.5 is exactly 2^-24.
                // The addition rounds to that grid, including a carry to the first normal.
                float shifted = MathF.Abs(value) + 0.5f;
                uint fraction = BitConverter.SingleToUInt32Bits(shifted) - 0x3f000000u;
                *dst = (ushort)(((bits >> 16) & 0x8000u) | fraction);
                return MathF.CopySign(shifted - 0.5f, value);
            }

            // Finite overflow and infinity both become signed half infinity.
            if (mag <= 0x7f800000u)
            {
                *dst = (ushort)(((bits >> 16) & 0x8000u) | 0x7c00u);
                return MathF.CopySign(float.PositiveInfinity, value);
            }

            // HALF_add and HALF_multiply prefer the new operand's quieted NaN. Encode this
            // explicitly because the JIT may exchange the operands of either operation.
            ushort result = (input & 0x7fff) > 0x7c00
                ? (ushort)(input | 0x0200)
                : DirectILKernelGenerator.SingleToHalfBits(value);
            *dst = result;
            return WidenHalfForScan(result);
        }
    }
}
