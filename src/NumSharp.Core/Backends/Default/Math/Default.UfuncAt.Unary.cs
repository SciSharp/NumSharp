using System;
using System.Collections.Concurrent;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static readonly ConcurrentDictionary<UnaryKernelKey, NDInnerLoopFunc> s_indexedUnaryKernels = new();

        private static unsafe (DType Input, DType Output, NDInnerLoopFunc Kernel) ResolveIndexedUnaryMethods(
            DType descriptor, UnaryOp operation, string name)
        {
            UnaryUfuncLoop loop = DefaultUnaryLoop(name, descriptor);
            DType input = loop.Input;
            DType output = loop.Output;
            if (input is null)
                throw operation is UnaryOp.Positive or UnaryOp.Sign || descriptor.Meta is VStringDTypeMeta
                    ? new UFuncNoLoopError(name, 1, descriptor.Meta, null)
                    : name == "isnat" ? IsNaTOnlyTemporal() : IndexedSafeLoopError(name);
            NPTypeCode source = input.typecode;
            NDInnerLoopFunc kernel = operation switch
            {
                UnaryOp.Positive => CopyIndexedUnary(input.itemsize),
                UnaryOp.Sign when source == NPTypeCode.TimeDelta64 => static (p, _, _, _) =>
                    *(double*)p[1] = *(long*)p[0] == long.MinValue ? double.NaN : Math.Sign(*(long*)p[0]),
                UnaryOp.Reciprocal when source.IsInteger() || source == NPTypeCode.Char => IndexedIntegerReciprocal(source),
                UnaryOp.Reciprocal when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Reciprocal(*(Complex64*)p[0]),
                UnaryOp.Sqrt when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Sqrt(*(Complex64*)p[0]),
                UnaryOp.Log when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Log(*(Complex64*)p[0]),
                UnaryOp.Log2 when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = ScaleComplex64(IndexedComplex64Log(*(Complex64*)p[0]), 1.4426950408889634f),
                UnaryOp.Log10 when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = ScaleComplex64(IndexedComplex64Log(*(Complex64*)p[0]), 0.4342944819032518f),
                UnaryOp.Log1p when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Log1p(*(Complex64*)p[0]),
                UnaryOp.Exp2 when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = NDComplexMath.Exp64(ScaleComplex64(*(Complex64*)p[0], 0.6931471805599453f)),
                UnaryOp.Expm1 when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Expm1(*(Complex64*)p[0]),
                UnaryOp.Sin when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64SinCos(*(Complex64*)p[0], cosine: false),
                UnaryOp.Cos when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64SinCos(*(Complex64*)p[0], cosine: true),
                UnaryOp.Tan when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Tan(*(Complex64*)p[0]),
                UnaryOp.Cosh when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Hyperbolic(*(Complex64*)p[0], cosine: true),
                UnaryOp.Sinh when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Hyperbolic(*(Complex64*)p[0], cosine: false),
                UnaryOp.Tanh when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Tanh(*(Complex64*)p[0]),
                UnaryOp.Cosh when source == NPTypeCode.Complex => static (p, _, _, _) =>
                    *(Complex*)p[1] = IndexedComplexHyperbolic(*(Complex*)p[0], cosine: true),
                UnaryOp.Sinh when source == NPTypeCode.Complex => static (p, _, _, _) =>
                    *(Complex*)p[1] = IndexedComplexHyperbolic(*(Complex*)p[0], cosine: false),
                UnaryOp.Tanh when source == NPTypeCode.Complex => static (p, _, _, _) =>
                    *(Complex*)p[1] = IndexedComplexTanh(*(Complex*)p[0]),
                UnaryOp.Sign when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(Complex64*)p[1] = IndexedComplex64Sign(*(Complex64*)p[0]),
                UnaryOp.LogicalNot when source == NPTypeCode.Complex64 => static (p, _, _, _) =>
                    *(bool*)p[1] = (*(Complex64*)p[0]).Real == 0f && (*(Complex64*)p[0]).Imaginary == 0f,
                UnaryOp.BitwiseNot when source == NPTypeCode.Boolean => static (p, _, _, _) => *(bool*)p[1] = *(byte*)p[0] == 0,
                UnaryOp.IsNan when input.Meta is VStringDTypeMeta => static (p, _, _, _) => *(byte*)p[1] = (byte)(((byte*)p[0])[15] >> 7),
                UnaryOp.IsFinite when IsTemporal(input) => static (p, _, _, _) => *(bool*)p[1] = *(long*)p[0] != long.MinValue,
                UnaryOp.IsNan when IsTemporal(input) => static (p, _, _, _) => *(bool*)p[1] = *(long*)p[0] == long.MinValue,
                UnaryOp.IsInf when IsTemporal(input) => static (p, _, _, _) => *(bool*)p[1] = false,
                UnaryOp.Floor or UnaryOp.Ceil or UnaryOp.Truncate when source.IsInteger() || source is NPTypeCode.Char or NPTypeCode.Boolean
                    => CopyIndexedUnary(input.itemsize),
                _ => s_indexedUnaryKernels.GetOrAdd(new UnaryKernelKey(source, output.typecode, operation, true),
                    static key =>
                    {
                        UnaryKernel inner = DirectILKernelGenerator.GetUnaryKernel(key);
                        return (p, _, _, _) => inner(p[0], p[1], null, null, 1, 1);
                    }),
            };
            return (input, output, kernel);
        }

        private static Complex IndexedComplexHyperbolic(Complex value, bool cosine)
        {
            double x = value.Real, y = value.Imaginary;
            if (!(OperatingSystem.IsWindows() && double.IsFinite(x) && double.IsFinite(y) && Math.Abs(x) >= 22))
                return cosine ? NDComplexMath.Cosh(value) : NDComplexMath.Sinh(value);

            // The Windows scalar complex loop overflows exp before halving it.
            double cosh = Math.Exp(Math.Abs(x)) * 0.5;
            double sinh = Math.CopySign(cosh, x);
            if (y == 0)
                return cosine ? new Complex(cosh, x * y) : new Complex(sinh, y);
            return cosine ? new Complex(cosh * Math.Cos(y), sinh * Math.Sin(y))
                : new Complex(sinh * Math.Cos(y), cosh * Math.Sin(y));
        }

        private static Complex IndexedComplexTanh(Complex value)
        {
            double x = value.Real, y = value.Imaginary;
            if (!(OperatingSystem.IsWindows() && double.IsFinite(x) && double.IsFinite(y) && Math.Abs(x) >= 22))
                return NDComplexMath.Tanh(value);

            // The real part has already rounded to unity. Keep the original loop's denominator
            // overflow boundary, which varies with the phase.
            double tangent = Math.Tan(y);
            return new Complex(Math.CopySign(1, x), tangent / NDComplexMath.TanhDenominator(Math.Sinh(x), tangent));
        }

        private static unsafe NDInnerLoopFunc CopyIndexedUnary(int size)
            => size switch
            {
                1 => static (p, _, _, _) => *(byte*)p[1] = *(byte*)p[0],
                2 => static (p, _, _, _) => *(ushort*)p[1] = *(ushort*)p[0],
                4 => static (p, _, _, _) => *(uint*)p[1] = *(uint*)p[0],
                8 => static (p, _, _, _) => *(ulong*)p[1] = *(ulong*)p[0],
                _ => static (p, _, _, _) => Buffer.MemoryCopy(p[0], p[1], 16, 16),
            };

        private static unsafe NDInnerLoopFunc IndexedIntegerReciprocal(NPTypeCode dtype)
            => dtype switch
            {
                NPTypeCode.SByte => IndexedReciprocal<sbyte>,
                NPTypeCode.Byte => IndexedReciprocal<byte>,
                NPTypeCode.Int16 => IndexedReciprocal<short>,
                NPTypeCode.UInt16 or NPTypeCode.Char => IndexedReciprocal<ushort>,
                NPTypeCode.Int32 => IndexedReciprocal<int>,
                NPTypeCode.UInt32 => IndexedReciprocal<uint>,
                NPTypeCode.Int64 => IndexedReciprocal<long>,
                _ => IndexedReciprocal<ulong>,
            };

        private static unsafe void IndexedReciprocal<T>(void** pointers, long* _, long count, void* auxiliary)
            where T : unmanaged, IBinaryInteger<T>
        {
            T value = *(T*)pointers[0];
            *(T*)pointers[1] = value == T.Zero ? ReciprocalOfZero<T>() : T.One / value;
        }

    }
}
