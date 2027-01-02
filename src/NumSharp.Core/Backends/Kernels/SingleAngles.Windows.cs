using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class SingleAngles
{
    private static void InverseHyperbolic<T>(float* src, float* dst, long n) where T : struct, IOp
    {
        if (Wide) Run<T>(src, null, dst, n);
        else WindowsInverse.Apply<T>(src, dst, n);
    }

    // The Windows float routines round the argument of log1pf and
    // the addition of 1 separately. Widening to double loses both
    // roundings. Keep logf itself in the host library.
    private static class WindowsInverse
    {
        internal static readonly bool Supported =
            RuntimeInformation.RuntimeIdentifier == "win-x64" && Matches();

        private static bool Matches()
        {
            float* x = stackalloc float[8] { 0.46152827f, 0.13883333f, 0.029646989f, 0.113729626f,
                0.14217883f, 0.875f, 0.99999994f, 0.21875f };
            float* y = stackalloc float[8];
            Apply<Atanh>(x, y, 8);
            for (int i = 0; i < 8; i++)
                if (y[i] != MathF.Atanh(x[i])) return false;
            Apply<Asinh>(x, y, 8);
            for (int i = 0; i < 8; i++)
                if (y[i] != MathF.Asinh(x[i])) return false;
            for (int i = 0; i < 8; i++) x[i] = 1 + 8 * x[i];
            Apply<Acosh>(x, y, 8);
            for (int i = 0; i < 8; i++)
                if (y[i] != MathF.Acosh(x[i])) return false;
            return true;
        }

        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Apply<T>(float* src, float* dst, long n) where T : struct, IOp
        {
            const int tile = 64;
            float* u = stackalloc float[tile];
            float* correction = stackalloc float[tile];
            var one = Vector256.Create(1f);
            long i = 0;
            for (; i <= n - 8;)
            {
                int count = (int)Math.Min(n - i, tile) & ~7;
                int j = 0;
                for (; j < count; j += 8)
                {
                    var x = Vector256.Load(src + i + j);
                    var a = T.Mode == Angle.Acosh ? x : Vector256.Abs(x);
                    var range = T.Mode == Angle.Acosh
                        ? (a.AsInt32() - Vector256.Create(0x3f800000)).AsUInt32() : a.AsUInt32();
                    uint last = T.Mode == Angle.Acosh ? 0x02000000u :
                        T.Mode == Angle.Atanh ? 0x3f7fffffu : 0x41800000u;
                    if (Vector256.GreaterThanAny(range, Vector256.Create(last))) break;
                    Vector256<float> z;
                    if (T.Mode == Angle.Atanh)
                        z = (a + a) / (one - a);
                    else if (T.Mode == Angle.Acosh)
                        z = (a - one) + Vector256.Sqrt((a - one) * (a + one));
                    else
                    {
                        var square = a * a;
                        z = a + square / (one + Vector256.Sqrt(one + square));
                    }
                    var sum = one + z;
                    sum.Store(u + j);
                    (((sum - one) - z) / sum).Store(correction + j);
                }

                // log1pf(z) = logf(u) - ((u-1)-z)/u. This also gives
                // exactly z when u == 1. Separate the scalar calls so
                // they do not spill the live vector temporaries.
                for (int k = 0; k < j; k++) u[k] = MathF.Log(u[k]);
                for (int k = 0; k < j; k += 8)
                {
                    var result = Vector256.Load(u + k) - Vector256.Load(correction + k);
                    if (T.Mode == Angle.Atanh) result *= Vector256.Create(0.5f);
                    if (T.Mode != Angle.Acosh)
                        result |= Vector256.Load(src + i + k) & Vector256.Create(-0.0f);
                    result.Store(dst + i + k);
                }
                i += j;
                if (j < count)
                    for (int k = 0; k < 8; k++, i++)
                        dst[i] = Scalar<T>(src[i], 0f);
            }
            for (; i < n; i++) dst[i] = Scalar<T>(src[i], 0f);
        }
    }
}
