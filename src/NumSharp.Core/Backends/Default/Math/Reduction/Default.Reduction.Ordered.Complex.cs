using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static Complex64 PowerComplex64(Complex64 value, Complex64 exponent)
        {
            float real = exponent.Real;
            float imaginary = exponent.Imaginary;
            if (real == 0 && imaginary == 0)
                return new Complex64(1, 0);
            if (value.Real == 0 && value.Imaginary == 0)
                return real > 0 ? default : new Complex64(BitConverter.Int32BitsToSingle(0x7fc00000),
                    BitConverter.Int32BitsToSingle(0x7fc00000));
            if (imaginary != 0 || !(real > -100 && real < 100) || (int)real != real)
                return (Complex64)DirectILKernelGenerator.ComplexPowNumPy(value, exponent);

            // NumPy's integer exponent branch multiplies in the input lane, including intermediate rounding.
            if (real == 1)
                return value;
            if (real == 2)
                return MultiplyPowerFactors(value, value);
            if (real == 3)
                return MultiplyPowerFactors(value, MultiplyPowerFactors(value, value));
            Complex64 result = new(1, 0);
            Complex64 power = value;
            for (int bits = Math.Abs((int)real); bits != 0;)
            {
                if ((bits & 1) != 0)
                    result = MultiplyPowerFactors(result, power);
                bits >>= 1;
                if (bits != 0)
                    power = MultiplyPowerFactors(power, power);
            }
            return real < 0 ? NDComplexMath.Divide64(new Complex64(1, 0), result) : result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Complex64 MultiplyPowerFactors(Complex64 left, Complex64 right)
            => new(left.Real * right.Real - left.Imaginary * right.Imaginary,
                left.Real * right.Imaginary + left.Imaginary * right.Real);
    }
}
