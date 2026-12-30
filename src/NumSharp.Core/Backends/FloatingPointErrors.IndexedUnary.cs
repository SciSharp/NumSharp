using System;
using System.Numerics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    internal static partial class FloatingPointErrors
    {
        private static unsafe IndexedStatus IndexedUnaryCheck(DType input, DType target, UnaryOp operation)
        {
            if (operation == UnaryOp.Reciprocal && input.kind is 'i' or 'u')
            {
                return input.itemsize switch
                {
                    1 => IndexedIntegralReciprocal<byte>,
                    2 => IndexedIntegralReciprocal<ushort>,
                    4 => IndexedIntegralReciprocal<uint>,
                    _ => IndexedIntegralReciprocal<ulong>,
                };
            }
            if (operation is UnaryOp.Positive or UnaryOp.BitwiseNot or UnaryOp.LogicalNot or
                UnaryOp.IsNan or UnaryOp.IsFinite or UnaryOp.IsInf or UnaryOp.SignBit or UnaryOp.Negate or UnaryOp.Abs or UnaryOp.Conjugate)
                return null;
            return input.typecode switch
            {
                NPTypeCode.Half => IndexedRealUnary<Half>(target, operation),
                NPTypeCode.Single => IndexedRealUnary<float>(target, operation),
                NPTypeCode.Double => IndexedRealUnary<double>(target, operation),
                NPTypeCode.Complex64 => p => IndexedComplexUnary(*(Complex64*)p[0], *(Complex64*)p[1], operation, single: true),
                NPTypeCode.Complex => p => IndexedComplexUnary(*(Complex*)p[0], *(Complex*)p[1], operation),
                _ => null,
            };
        }

        private static unsafe FloatingPointStatus IndexedIntegralReciprocal<T>(void** p)
            where T : unmanaged, IBinaryInteger<T>
            => *(T*)p[0] == T.Zero ? FloatingPointStatus.Divide | FloatingPointStatus.Invalid : FloatingPointStatus.None;

        private static unsafe IndexedStatus IndexedRealUnary<T>(DType target, UnaryOp operation)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            bool castsToInteger = target.kind is 'i' or 'u';
            int conversionBits = Math.Max(32, target.itemsize * 8);
            if (target.kind == 'u' && target.itemsize == sizeof(uint))
                conversionBits = 64;
            double lowerBound = -Math.ScaleB(1, conversionBits - 1);
            double upperBound = Math.ScaleB(1, target.typecode == NPTypeCode.UInt64 ? 64 : conversionBits - 1);
            return p =>
            {
                T input = *(T*)p[0], output = *(T*)p[1];
                FloatingPointStatus status = IndexedRealUnaryStatus(input, output, operation);
                if (castsToInteger)
                {
                    double truncated = Math.Truncate(double.CreateChecked(output));
                    if (!(truncated >= lowerBound && truncated < upperBound))
                        status |= FloatingPointStatus.Invalid;
                }
                return status;
            };
        }

        private static FloatingPointStatus IndexedRealUnaryStatus<T>(T input, T output, UnaryOp operation)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (operation == UnaryOp.Exp2 && T.IsFinite(input))
            {
                if (T.IsInfinity(output))
                    return FloatingPointStatus.Overflow;
                if (typeof(T) == typeof(Half))
                    return T.IsSubnormal(output) && T.Truncate(input) != input || output == T.Zero && input > T.CreateChecked(-150)
                        ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
                return T.IsSubnormal(output) && (typeof(T) == typeof(double) || T.Truncate(input) != input)
                    ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
            }
            if (operation == UnaryOp.Expm1 && T.IsFinite(input))
            {
                if (T.IsInfinity(output))
                    return FloatingPointStatus.Overflow;
                // expm1's negative tail computes exp(x) even after the visible result becomes -1.
                if (input < (typeof(T) == typeof(double) ? T.CreateChecked(-708) : T.CreateChecked(-87)) ||
                    T.IsSubnormal(output) && (typeof(T) != typeof(Half) || T.Abs(output) > T.Epsilon))
                    return FloatingPointStatus.Underflow;
                return FloatingPointStatus.None;
            }
            if ((operation is UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan) && T.IsInfinity(input))
                return FloatingPointStatus.Invalid;
            if (typeof(T) != typeof(Half) && (operation is UnaryOp.Sin or UnaryOp.Tan) && T.IsSubnormal(input))
                return FloatingPointStatus.Underflow;
            if (operation == UnaryOp.Spacing)
            {
                if (T.IsNaN(input) || typeof(T) == typeof(Half) && T.IsInfinity(input))
                    return FloatingPointStatus.Invalid;
                if (T.IsInfinity(output))
                    return FloatingPointStatus.Overflow;
                // The single- and double-precision nextafter step signals underflow when it stays subnormal.
                if (typeof(T) != typeof(Half) && T.Abs(input) < T.BitDecrement(NormalBoundary<T>.Min))
                    return FloatingPointStatus.Underflow;
                return FloatingPointStatus.None;
            }
            if (T.IsFinite(input))
            {
                if (T.IsInfinity(output) && operation is UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Deg2Rad or UnaryOp.Rad2Deg)
                    return FloatingPointStatus.Overflow;
                if (input != T.Zero)
                {
                    if (operation is UnaryOp.Deg2Rad or UnaryOp.Rad2Deg && T.Abs(output) < NormalBoundary<T>.Min)
                        return FloatingPointStatus.Underflow;
                    if (operation == UnaryOp.Asinh && typeof(T) != typeof(Half) && input * input < NormalBoundary<T>.Min)
                        return FloatingPointStatus.Underflow;
                }
            }
            return Unary(input, operation);
        }

        private static FloatingPointStatus IndexedComplexUnary(Complex input, Complex output, UnaryOp operation, bool single = false)
        {
            double real = input.Real, imaginary = input.Imaginary;
            bool zero = real == 0 && imaginary == 0;
            bool realInf = double.IsInfinity(real), imaginaryInf = double.IsInfinity(imaginary);
            bool realNaN = double.IsNaN(real), imaginaryNaN = double.IsNaN(imaginary);
            bool mixedInfNaN = realInf && imaginaryNaN || imaginaryInf && realNaN;
            if (operation == UnaryOp.Tanh && OperatingSystem.IsWindows() &&
                double.IsFinite(real) && double.IsFinite(imaginary) && Math.Abs(real) >= (single ? 11 : 22))
                return IndexedTanhTailStatus(real, imaginary, output.Imaginary, single);
            switch (operation)
            {
                case UnaryOp.Square:
                    return ComplexPowerStatus(input, new Complex(2, 0), output, single);
                case UnaryOp.Sqrt when IsSignalingNaN(real) || IsSignalingNaN(imaginary) ||
                    OperatingSystem.IsWindows() && (realNaN && !imaginaryInf || imaginaryNaN):
                case UnaryOp.Reciprocal when zero || realInf && imaginaryInf || mixedInfNaN ||
                    OperatingSystem.IsWindows() && (realNaN || imaginaryNaN):
                case UnaryOp.Sign when mixedInfNaN:
                case UnaryOp.ATan or UnaryOp.ASin or UnaryOp.Sqrt when realInf && imaginaryNaN:
                case UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.ACos when realNaN && imaginaryInf:
                case UnaryOp.Sin or UnaryOp.Cos when realInf:
                case UnaryOp.Sinh or UnaryOp.Cosh when imaginaryInf && !realNaN:
                case UnaryOp.Asinh or UnaryOp.Acosh when OperatingSystem.IsWindows() && (realNaN || imaginaryNaN && !realInf):
                case UnaryOp.Atanh when OperatingSystem.IsWindows() && (realNaN || imaginaryNaN && !realInf && real != 0):
                case UnaryOp.Exp or UnaryOp.Exp2 when imaginaryInf && !double.IsNegativeInfinity(real) && !realNaN:
                case UnaryOp.Expm1 when imaginaryInf || double.IsPositiveInfinity(real) && imaginary == 0:
                    return FloatingPointStatus.Invalid;
                case UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 when zero:
                case UnaryOp.Log1p when real == -1 && imaginary == 0:
                case UnaryOp.ATan when real == 0 && Math.Abs(imaginary) == 1:
                case UnaryOp.Atanh when Math.Abs(real) == 1 && imaginary == 0:
                    return FloatingPointStatus.Divide;
            }
            if (double.IsFinite(real) && double.IsFinite(imaginary) &&
                (double.IsInfinity(output.Real) || double.IsInfinity(output.Imaginary)))
                return FloatingPointStatus.Overflow;
            return FloatingPointStatus.None;
        }

        private static FloatingPointStatus IndexedTanhTailStatus(double real, double imaginary, double result, bool single)
        {
            if (result == 0)
            {
                bool overflow = single
                    ? float.IsInfinity(Utilities.NDComplexMath.TanhDenominator(MathF.Sinh((float)real), MathF.Tan((float)imaginary)))
                    : double.IsInfinity(Utilities.NDComplexMath.TanhDenominator(Math.Sinh(real), Math.Tan(imaginary)));
                if (overflow)
                    return FloatingPointStatus.Overflow;
            }
            double normal = single ? NormalBoundary<float>.Min : NormalBoundary<double>.Min;
            return imaginary != 0 && Math.Abs(result) < normal ? FloatingPointStatus.Underflow : FloatingPointStatus.None;
        }
    }
}
