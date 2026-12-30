using System;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // The NumPy CFLOAT scalar loops round intermediate values in binary32.
        private static Complex64 ScaleComplex64(Complex64 z, float factor)
            => new Complex64(z.Real * factor, z.Imaginary * factor);

        private static Complex64 IndexedComplex64Sign(Complex64 z)
        {
            float magnitude = NDHypotMath.HypotF(z.Real, z.Imaginary);
            if (float.IsNaN(magnitude) || float.IsInfinity(z.Real) && float.IsInfinity(z.Imaginary))
            {
                float nan = BitConverter.Int32BitsToSingle(0x7fc00000);
                return new Complex64(nan, nan);
            }
            if (float.IsInfinity(magnitude))
                return float.IsInfinity(z.Real) ? new Complex64(MathF.CopySign(1f, z.Real), 0f)
                    : new Complex64(0f, MathF.CopySign(1f, z.Imaginary));
            return magnitude == 0f ? default : new Complex64(z.Real / magnitude, z.Imaginary / magnitude);
        }

        private static Complex64 IndexedComplex64Reciprocal(Complex64 z)
        {
            float re = z.Real, im = z.Imaginary;
            if (MathF.Abs(im) <= MathF.Abs(re))
            {
                float ratio = im / re;
                float denominator = re + im * ratio;
                return new Complex64(1f / denominator, -ratio / denominator);
            }

            float inverseRatio = re / im;
            float inverseDenominator = re * inverseRatio + im;
            return new Complex64(inverseRatio / inverseDenominator, -1f / inverseDenominator);
        }

        private static Complex64 IndexedComplex64Sqrt(Complex64 z)
        {
            const float threshold = float.MaxValue / 2.414213562373095f;
            float x = z.Real, y = z.Imaginary;
            if (float.IsNaN(x) && !float.IsInfinity(y))
                return new Complex64(x, float.IsNaN(y) ? y - y : float.NaN);
            if (!float.IsFinite(x) || !float.IsFinite(y))
                return (Complex64)NDComplexMath.Sqrt(z);
            if (x == 0f && y == 0f)
                return new Complex64(0f, y);
            bool scale = MathF.Abs(x) >= threshold || MathF.Abs(y) >= threshold;
            if (scale)
            {
                x *= 0.25f;
                y *= 0.25f;
            }
            float t = MathF.Sqrt((MathF.Abs(x) + NDHypotMath.HypotF(x, y)) * 0.5f);
            Complex64 result = x >= 0
                ? new Complex64(t, y / (2f * t))
                : new Complex64(MathF.Abs(y) / (2f * t), MathF.CopySign(t, y));
            // NumPy's npy_csqrtf rescales only the real component.
            return scale ? new Complex64(result.Real * 2f, result.Imaginary) : result;
        }

        private static Complex64 IndexedComplex64Log(Complex64 z)
        {
            const float log2 = 0.6931471805599453f;
            const float minimumNormal = 1.1754943508222875e-38f;
            float ax = MathF.Abs(z.Real), ay = MathF.Abs(z.Imaginary);
            if (!float.IsFinite(ax) || !float.IsFinite(ay))
                return (Complex64)NDComplexMath.Log(z);
            float real;
            if (ax > float.MaxValue / 4f || ay > float.MaxValue / 4f)
                real = MathF.Log(NDHypotMath.HypotF(ax / 2f, ay / 2f)) + log2;
            else if (ax < minimumNormal && ay < minimumNormal && (ax > 0 || ay > 0))
                real = MathF.Log(NDHypotMath.HypotF(MathF.ScaleB(ax, 24), MathF.ScaleB(ay, 24))) - 24 * log2;
            else
            {
                float length = NDHypotMath.HypotF(ax, ay);
                if (length >= 0.71 && length <= 1.73)
                {
                    float max = MathF.Max(ax, ay), min = MathF.Min(ax, ay);
                    real = NDLog1pExpm1Math.Log1pF((max - 1f) * (max + 1f) + min * min) / 2f;
                }
                else
                    real = MathF.Log(length);
            }
            return new Complex64(real, MathF.Atan2(z.Imaginary, z.Real));
        }

        private static Complex64 IndexedComplex64Log1p(Complex64 z)
        {
            float real = z.Real + 1f;
            return new Complex64(MathF.Log(NDHypotMath.HypotF(real, z.Imaginary)), MathF.Atan2(z.Imaginary, real));
        }

        private static Complex64 IndexedComplex64Expm1(Complex64 z)
        {
            float x = z.Real, y = z.Imaginary;
            float sinHalf = MathF.Sin(y / 2f);
            return new Complex64(NDLog1pExpm1Math.Expm1F(x) * MathF.Cos(y) - 2f * sinHalf * sinHalf,
                MathF.Exp(x) * MathF.Sin(y));
        }

        private static Complex64 IndexedComplex64SinCos(Complex64 z, bool cosine)
        {
            float x = z.Real, y = z.Imaginary;
            if (!float.IsFinite(x) || !(MathF.Abs(y) < 88.72284f))
                return (Complex64)(cosine ? NDComplexMath.Cos(z) : NDComplexMath.Sin(z));
            if (x == 0f)
                return cosine ? new Complex64(MathF.Cosh(y), -y * x) : new Complex64(x, MathF.Sinh(y));
            float cosh, sinh;
            if (MathF.Abs(y) < 9f)
            {
                cosh = MathF.Cosh(y);
                sinh = MathF.Sinh(y);
            }
            else
            {
                cosh = MathF.Exp(MathF.Abs(y)) * 0.5f;
                sinh = MathF.CopySign(cosh, y);
            }
            return cosine ? new Complex64(cosh * MathF.Cos(x), sinh * MathF.Sin(-x))
                : new Complex64(cosh * MathF.Sin(x), sinh * MathF.Cos(x));
        }

        private static Complex64 IndexedComplex64Tan(Complex64 z)
        {
            if (!float.IsFinite(z.Real) || !(MathF.Abs(z.Imaginary) < 11f))
                return (Complex64)NDComplexMath.Tan(z);
            Complex64 rotated = IndexedComplex64TanhFinite(-z.Imaginary, z.Real);
            return new Complex64(rotated.Imaginary, -rotated.Real);
        }

        private static Complex64 IndexedComplex64Hyperbolic(Complex64 z, bool cosine)
        {
            float x = z.Real, y = z.Imaginary;
            float absolute = MathF.Abs(x);
            bool windows = OperatingSystem.IsWindows();
            if (!float.IsFinite(absolute) || !float.IsFinite(y) || !windows && absolute >= 88.72284f)
                return (Complex64)(cosine ? NDComplexMath.Cosh(z) : NDComplexMath.Sinh(z));
            if (y == 0f && (!windows || absolute < 9f))
                return cosine ? new Complex64(MathF.Cosh(x), x * y) : new Complex64(MathF.Sinh(x), y);

            float cosh, sinh;
            if (absolute < 9f)
            {
                cosh = MathF.Cosh(x);
                sinh = MathF.Sinh(x);
            }
            else
            {
                cosh = MathF.Exp(absolute) * 0.5f;
                sinh = MathF.CopySign(cosh, x);
            }
            if (y == 0f)
                return cosine ? new Complex64(cosh, x * y) : new Complex64(sinh, y);
            return cosine ? new Complex64(cosh * MathF.Cos(y), sinh * MathF.Sin(y))
                : new Complex64(sinh * MathF.Cos(y), cosh * MathF.Sin(y));
        }

        private static Complex64 IndexedComplex64Tanh(Complex64 z)
        {
            float x = z.Real, y = z.Imaginary;
            if (!float.IsFinite(x) || !float.IsFinite(y))
                return (Complex64)NDComplexMath.Tanh(z);
            if (MathF.Abs(x) < 11f)
                return IndexedComplex64TanhFinite(x, y);

            if (OperatingSystem.IsWindows())
            {
                float tangent = MathF.Tan(y);
                return new Complex64(MathF.CopySign(1f, x), tangent / NDComplexMath.TanhDenominator(MathF.Sinh(x), tangent));
            }
            float exp = MathF.Exp(-MathF.Abs(x));
            return new Complex64(MathF.CopySign(1f, x), 4f * MathF.Sin(y) * MathF.Cos(y) * exp * exp);
        }

        private static Complex64 IndexedComplex64TanhFinite(float x, float y)
        {
            float tangent = MathF.Tan(y);
            float beta = 1f + tangent * tangent;
            float s = MathF.Sinh(x);
            float rho = MathF.Sqrt(1f + s * s);
            float denominator = 1f + beta * s * s;
            return new Complex64(beta * rho * s / denominator, tangent / denominator);
        }
    }
}
