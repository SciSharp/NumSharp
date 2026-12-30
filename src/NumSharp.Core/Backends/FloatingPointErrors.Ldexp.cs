using System;
using System.Numerics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        internal static FloatingPointStatus Ldexp<T>(T input, long exponent, T result)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (IsSignalingNaN(input))
                return FloatingPointStatus.Invalid;
            if (!T.IsFinite(input) || T.IsZero(input))
                return FloatingPointStatus.None;
            if (T.IsInfinity(result))
                return FloatingPointStatus.Overflow;
            if (T.IsZero(result))
                return FloatingPointStatus.Underflow;

            int exp = DirectILKernelGenerator.ClampExp(exponent);
            int minNormalExp = typeof(T) == typeof(Half) ? -14 : typeof(T) == typeof(float) ? -126 : -1022;
            if ((long)T.ILogB(input) + exp >= minNormalExp)
                return FloatingPointStatus.None;

            // The Windows CRT's double ldexp sets underflow even for an exact subnormal.
            // Half is narrowed from float; float and the other double hosts require lost bits.
            return typeof(T) == typeof(double) && OperatingSystem.IsWindows() || T.ScaleB(result, -exp) != input
                ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
        }

        internal static FloatingPointStatus LdexpOutputCast<T>(T value, NPTypeCode destination)
            where T : unmanaged, INumberBase<T>
        {
            double source = double.CreateTruncating(value);
            if (destination.IsInteger() || destination == NPTypeCode.Char)
            {
                int bits = destination == NPTypeCode.UInt32 ? 64 : Math.Max(32, destination.SizeOf() * 8);
                double bound = Math.ScaleB(1, bits - 1);
                double integral = Math.Truncate(source);
                return integral >= -bound && integral < (destination == NPTypeCode.UInt64 ? 2 * bound : bound)
                    ? FloatingPointStatus.None : FloatingPointStatus.Invalid;
            }
            double narrowed;
            int minNormal;
            if (destination == NPTypeCode.Half && typeof(T) != typeof(Half))
            {
                narrowed = (double)(Half)source;
                minNormal = -14;
            }
            else if (destination == NPTypeCode.Single && typeof(T) == typeof(double))
            {
                narrowed = (float)source;
                minNormal = -126;
            }
            else
                return FloatingPointStatus.None;
            if (!double.IsFinite(source))
                return FloatingPointStatus.None;
            if (double.IsInfinity(narrowed))
                return FloatingPointStatus.Overflow;
            return source != narrowed && Math.Abs(source) < Math.ScaleB(1, minNormal)
                ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
        }

        private static unsafe IndexedStatus IndexedLdexpStatus<T, TExponent>(DType target)
            where T : unmanaged, IFloatingPointIeee754<T>
            where TExponent : unmanaged, IBinaryInteger<TExponent>
        {
            if (target.kind is not ('i' or 'u'))
                return static operands => Ldexp(*(T*)operands[0], long.CreateTruncating(*(TExponent*)operands[1]), *(T*)operands[2]);
            return operands =>
            {
                T output = *(T*)operands[2];
                return Ldexp(*(T*)operands[0], long.CreateTruncating(*(TExponent*)operands[1]), output) |
                    LdexpOutputCast(output, target.typecode);
            };
        }
    }
}
