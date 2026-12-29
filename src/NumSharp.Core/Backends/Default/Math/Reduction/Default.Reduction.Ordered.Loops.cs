using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScopedCovered]
        private unsafe NDArray ExecuteNumericFold(OrderedFold fold, string name, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts)
            => fold.Loop.typecode switch
            {
                NPTypeCode.SByte => ExecuteIntegerFold<sbyte>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Byte => ExecuteIntegerFold<byte>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Int16 => ExecuteIntegerFold<short>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.UInt16 or NPTypeCode.Char => ExecuteIntegerFold<ushort>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Int32 => ExecuteIntegerFold<int>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.UInt32 => ExecuteIntegerFold<uint>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Int64 => ExecuteIntegerFold<long>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.UInt64 => ExecuteIntegerFold<ulong>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Half => ExecuteRealFold<Half>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Single => ExecuteRealFold<float>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Double => ExecuteRealFold<double>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Decimal => ExecuteRealFold<decimal>(fold, name, iterator, mask, skip, starts),
                NPTypeCode.Complex64 => name switch
                {
                    "subtract" => ExecuteNumericRule<Complex64, SubtractComplex64Fold>(fold, iterator, mask, skip, starts, name),
                    "divide" => ExecuteNumericRule<Complex64, DivideComplex64Fold>(fold, iterator, mask, skip, starts, name),
                    _ => ExecuteNumericRule<Complex64, PowerComplex64Fold>(fold, iterator, mask, skip, starts, name)
                },
                NPTypeCode.Complex => name switch
                {
                    "subtract" => ExecuteNumericRule<Complex, SubtractFold<Complex>>(fold, iterator, mask, skip, starts, name),
                    "divide" => ExecuteNumericRule<Complex, DivideComplexFold>(fold, iterator, mask, skip, starts, name),
                    _ => ExecuteNumericRule<Complex, PowerComplexFold>(fold, iterator, mask, skip, starts, name)
                },
                NPTypeCode.TimeDelta64 or NPTypeCode.DateTime64 => name switch
                {
                    "subtract" => ExecuteTemporalSubtract(fold, iterator, mask, skip, starts),
                    "remainder" => ExecuteNumericRule<long, RemainderTemporalFold>(fold, iterator, mask, skip, starts, name),
                    _ when fold.Operand.typecode == NPTypeCode.Double =>
                        ExecuteNumericRule<long, DivideTemporalDoubleFold>(fold, iterator, mask, skip, starts, name),
                    _ => ExecuteNumericRule<long, DivideTemporalFold>(fold, iterator, mask, skip, starts, name)
                },
                _ => throw new InvalidOperationException($"No {name} fold for dtype {fold.Loop}.")
            };

        [NDScopedCovered]
        private unsafe NDArray ExecuteIntegerFold<T>(OrderedFold fold, string name, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts) where T : unmanaged, IBinaryInteger<T>
            => name switch
            {
                "subtract" => ExecuteNumericRule<T, SubtractFold<T>>(fold, iterator, mask, skip, starts, name),
                "floor_divide" => ExecuteNumericRule<T, FloorDivideIntegerFold<T>>(fold, iterator, mask, skip, starts, name),
                "power" => ExecuteIntegerPower<T>(fold, iterator, mask, skip, starts),
                "remainder" => ExecuteNumericRule<T, RemainderIntegerFold<T>>(fold, iterator, mask, skip, starts, name),
                "fmod" => ExecuteNumericRule<T, FmodIntegerFold<T>>(fold, iterator, mask, skip, starts, name),
                "left_shift" => ExecuteNumericRule<T, LeftShiftFold<T>>(fold, iterator, mask, skip, starts, name),
                "right_shift" => ExecuteNumericRule<T, RightShiftFold<T>>(fold, iterator, mask, skip, starts, name),
                "gcd" => ExecuteNumericRule<T, GcdFold<T>>(fold, iterator, mask, skip, starts, name),
                "lcm" => ExecuteNumericRule<T, LcmFold<T>>(fold, iterator, mask, skip, starts, name),
                _ => throw new InvalidOperationException($"No integer {name} fold.")
            };

        [NDScopedCovered]
        private unsafe NDArray ExecuteRealFold<T>(OrderedFold fold, string name, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts) where T : unmanaged, IFloatingPoint<T>
            => name switch
            {
                "subtract" => ExecuteNumericRule<T, SubtractRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "divide" => ExecuteNumericRule<T, DivideRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "floor_divide" => ExecuteNumericRule<T, FloorDivideRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "power" or "float_power" => ExecuteNumericRule<T, PowerRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "remainder" => ExecuteNumericRule<T, RemainderRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "fmod" => ExecuteNumericRule<T, FmodRealFold<T>>(fold, iterator, mask, skip, starts, name),
                "hypot" => ExecuteNumericRule<T, HypotFold<T>>(fold, iterator, mask, skip, starts, name),
                "arctan2" => ExecuteNumericRule<T, Atan2Fold<T>>(fold, iterator, mask, skip, starts, name),
                "logaddexp" => ExecuteNumericRule<T, LogAddExpFold<T>>(fold, iterator, mask, skip, starts, name),
                "logaddexp2" => ExecuteNumericRule<T, LogAddExp2Fold<T>>(fold, iterator, mask, skip, starts, name),
                "nextafter" => ExecuteNumericRule<T, NextAfterFold<T>>(fold, iterator, mask, skip, starts, name),
                "copysign" => ExecuteNumericRule<T, CopySignFold<T>>(fold, iterator, mask, skip, starts, name),
                "heaviside" => ExecuteNumericRule<T, HeavisideFold<T>>(fold, iterator, mask, skip, starts, name),
                _ => throw new InvalidOperationException($"No real {name} fold.")
            };

        private readonly struct SubtractFold<T> : ISequentialNanRule<T>
            where T : unmanaged, ISubtractionOperators<T, T, T>
        {
            public static T Fold(T acc, T next) => unchecked(acc - next);
        }

        private readonly struct SubtractRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next) => T.IsNaN(acc) ? acc + acc : acc - next;
        }

        private readonly struct DivideRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next) => T.IsNaN(acc) ? acc + acc : acc / next;
        }

        private readonly struct LeftShiftFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                ulong shift = ulong.CreateTruncating(next);
                return shift < (ulong)(Unsafe.SizeOf<T>() * 8) ? acc << (int)shift : T.Zero;
            }
        }

        private readonly struct RightShiftFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                ulong shift = ulong.CreateTruncating(next);
                int bits = Unsafe.SizeOf<T>() * 8;
                return shift < (ulong)bits ? acc >> (int)shift : T.IsNegative(acc) ? T.AllBitsSet : T.Zero;
            }
        }

        private readonly struct SubtractComplex64Fold : ISequentialNanRule<Complex64>
        {
            public static Complex64 Fold(Complex64 acc, Complex64 next) => NDComplexMath.Subtract64(acc, next);
        }

        private readonly struct DivideComplex64Fold : ISequentialNanRule<Complex64>
        {
            public static Complex64 Fold(Complex64 acc, Complex64 next) => NDComplexMath.Divide64(acc, next);
        }

        private readonly struct PowerComplex64Fold : ISequentialNanRule<Complex64>
        {
            public static Complex64 Fold(Complex64 acc, Complex64 next) => NDComplexMath.Power64(acc, next);
        }

        private readonly struct DivideComplexFold : ISequentialNanRule<Complex>
        {
            public static Complex Fold(Complex acc, Complex next) => DirectILKernelGenerator.ComplexDivideNumPy(acc, next);
        }

        private readonly struct PowerComplexFold : ISequentialNanRule<Complex>
        {
            public static Complex Fold(Complex acc, Complex next) => DirectILKernelGenerator.ComplexPowNumPy(acc, next);
        }

        private readonly struct FloorDivideIntegerFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDDivision.FloorDivSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDDivision.FloorDivByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDDivision.FloorDivInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDDivision.FloorDivUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDDivision.FloorDivInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDDivision.FloorDivUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDDivision.FloorDivInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDDivision.FloorDivUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct RemainderIntegerFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDDivision.RemSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDDivision.RemByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDDivision.RemInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDDivision.RemUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDDivision.RemInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDDivision.RemUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDDivision.RemInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDDivision.RemUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct FmodIntegerFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDDivision.FmodSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDDivision.FmodByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDDivision.FmodInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDDivision.FmodUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDDivision.FmodInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDDivision.FmodUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDDivision.FmodInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDDivision.FmodUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct GcdFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDGcdLcm.GcdSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDGcdLcm.GcdByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDGcdLcm.GcdInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDGcdLcm.GcdUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDGcdLcm.GcdInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDGcdLcm.GcdUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDGcdLcm.GcdInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDGcdLcm.GcdUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct LcmFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDGcdLcm.LcmSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDGcdLcm.LcmByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDGcdLcm.LcmInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDGcdLcm.LcmUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDGcdLcm.LcmInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDGcdLcm.LcmUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDGcdLcm.LcmInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDGcdLcm.LcmUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct PowerIntegerFold<T> : ISequentialNanRule<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static T Fold(T acc, T next)
            {
                if (T.IsNegative(next))
                    throw new ValueError(NegativeIntegerPower);
                return Power(acc, next);
            }

            internal static T Power(T acc, T next)
            {
                if (typeof(T) == typeof(sbyte))
                    return Unsafe.BitCast<sbyte, T>(NDIntegerPower.PowSByte(Unsafe.BitCast<T, sbyte>(acc), Unsafe.BitCast<T, sbyte>(next)));
                if (typeof(T) == typeof(byte))
                    return Unsafe.BitCast<byte, T>(NDIntegerPower.PowByte(Unsafe.BitCast<T, byte>(acc), Unsafe.BitCast<T, byte>(next)));
                if (typeof(T) == typeof(short))
                    return Unsafe.BitCast<short, T>(NDIntegerPower.PowInt16(Unsafe.BitCast<T, short>(acc), Unsafe.BitCast<T, short>(next)));
                if (typeof(T) == typeof(ushort))
                    return Unsafe.BitCast<ushort, T>(NDIntegerPower.PowUInt16(Unsafe.BitCast<T, ushort>(acc), Unsafe.BitCast<T, ushort>(next)));
                if (typeof(T) == typeof(int))
                    return Unsafe.BitCast<int, T>(NDIntegerPower.PowInt32(Unsafe.BitCast<T, int>(acc), Unsafe.BitCast<T, int>(next)));
                if (typeof(T) == typeof(uint))
                    return Unsafe.BitCast<uint, T>(NDIntegerPower.PowUInt32(Unsafe.BitCast<T, uint>(acc), Unsafe.BitCast<T, uint>(next)));
                if (typeof(T) == typeof(long))
                    return Unsafe.BitCast<long, T>(NDIntegerPower.PowInt64(Unsafe.BitCast<T, long>(acc), Unsafe.BitCast<T, long>(next)));
                if (typeof(T) == typeof(ulong))
                    return Unsafe.BitCast<ulong, T>(NDIntegerPower.PowUInt64(Unsafe.BitCast<T, ulong>(acc), Unsafe.BitCast<T, ulong>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct FloorDivideRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(
                        (Half)NDDivision.FloorDivSingle((float)Unsafe.BitCast<T, Half>(acc), (float)Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDDivision.FloorDivSingle(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDDivision.FloorDivDouble(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(decimal.Floor(Unsafe.BitCast<T, decimal>(acc) / Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct RemainderRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>((Half)NDDivision.RemSingle((float)Unsafe.BitCast<T, Half>(acc), (float)Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDDivision.RemSingle(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDDivision.RemDouble(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(
                        Unsafe.BitCast<T, decimal>(acc) % Unsafe.BitCast<T, decimal>(next) + (Unsafe.BitCast<T, decimal>(acc) % Unsafe.BitCast<T, decimal>(next) != 0 && (Unsafe.BitCast<T, decimal>(acc) < 0) != (Unsafe.BitCast<T, decimal>(next) < 0) ? Unsafe.BitCast<T, decimal>(next) : 0));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct FmodRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>((Half)NDDivision.FmodSingle((float)Unsafe.BitCast<T, Half>(acc), (float)Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDDivision.FmodSingle(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDDivision.FmodDouble(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDDivision.FmodDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct PowerRealFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>((Half)MathF.Pow((float)Unsafe.BitCast<T, Half>(acc), (float)Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(MathF.Pow(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(Math.Pow(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(
                        (decimal)Math.Pow((double)Unsafe.BitCast<T, decimal>(acc), (double)Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct Atan2Fold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>((Half)MathF.Atan2((float)Unsafe.BitCast<T, Half>(acc), (float)Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(MathF.Atan2(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(Math.Atan2(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(
                        (decimal)Math.Atan2((double)Unsafe.BitCast<T, decimal>(acc), (double)Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct HypotFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDHypotMath.HypotHalf(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDHypotMath.HypotF(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDHypotMath.Hypot(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDHypotMath.HypotDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct LogAddExpFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDLogAddExpMath.LogAddExpHalf(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDLogAddExpMath.LogAddExpF(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDLogAddExpMath.LogAddExp(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDLogAddExpMath.LogAddExpDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct LogAddExp2Fold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDLogAddExpMath.LogAddExp2Half(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDLogAddExpMath.LogAddExp2F(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDLogAddExpMath.LogAddExp2(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(
                        NDLogAddExpMath.LogAddExp2Decimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct NextAfterFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDLogAddExpMath.NextAfterHalf(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDLogAddExpMath.NextAfterF(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDLogAddExpMath.NextAfter(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDLogAddExpMath.NextAfterDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct CopySignFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDLogAddExpMath.CopySignHalf(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDLogAddExpMath.CopySignF(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDLogAddExpMath.CopySign(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDLogAddExpMath.CopySignDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }

        private readonly struct HeavisideFold<T> : ISequentialNanRule<T> where T : unmanaged, IFloatingPoint<T>
        {
            public static T Fold(T acc, T next)
            {
                if (typeof(T) == typeof(Half))
                    return Unsafe.BitCast<Half, T>(NDHeavisideMath.HeavisideHalf(Unsafe.BitCast<T, Half>(acc), Unsafe.BitCast<T, Half>(next)));
                if (typeof(T) == typeof(float))
                    return Unsafe.BitCast<float, T>(NDHeavisideMath.HeavisideF(Unsafe.BitCast<T, float>(acc), Unsafe.BitCast<T, float>(next)));
                if (typeof(T) == typeof(double))
                    return Unsafe.BitCast<double, T>(NDHeavisideMath.Heaviside(Unsafe.BitCast<T, double>(acc), Unsafe.BitCast<T, double>(next)));
                if (typeof(T) == typeof(decimal))
                    return Unsafe.BitCast<decimal, T>(NDHeavisideMath.HeavisideDecimal(Unsafe.BitCast<T, decimal>(acc), Unsafe.BitCast<T, decimal>(next)));
                throw new InvalidOperationException("Unsupported fold lane.");
            }
        }
    }
}
