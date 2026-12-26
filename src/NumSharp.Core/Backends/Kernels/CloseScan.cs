using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends.Kernels
{
    /// <summary>NumPy numeric.py's isclose predicate, with either a mask or an all reduction.</summary>
    internal static unsafe partial class CloseScan
    {
        // NumPy's result[()] inherits the order of the final OR. A broadcast reference can
        // contribute a different order after abs(y) materializes it. Replay just the shape
        // decisions of numeric.py, including the trivial loop's singleton-axis strides.
        internal static Shape MaskShape(NDArray a, NDArray b)
        {
            Shape x = a.Shape, y = b.Shape;
            long[] dims = Shape.SameDimensions(x.dimensions, y.dimensions)
                ? x.dimensions : Shape.Broadcast(x, y).LeftShape.dimensions;
            if (dims.Length <= 1 || (x.IsContiguous && y.IsContiguous))
                return dims.Length == 0 ? Shape.NewScalar() : new Shape(dims, copy: false);

            // Integer y is first cast to float64 in K order. Decimal uses a float64 proxy.
            if (b.typecode.IsInteger() || b.typecode is NPTypeCode.Boolean or NPTypeCode.Char)
                y = NDIter.CopyAsShape(y, 'K');
            Shape Unary(Shape s) => Shape.UfuncOutputShape(s.dimensions, [s], true);
            Shape Binary(Shape l, Shape r) => Shape.UfuncOutputShape(dims, [l, r], true);
            var pair = Shape.UfuncOutputShape(dims, [x, y], a.typecode == b.typecode);
            var reference = Unary(y);
            var within = Binary(Unary(pair), Unary(reference));
            return Binary(Binary(within, reference), pair);
        }

        private static readonly NDIterPerOpFlags[] CloseInputs =
            [NDIterPerOpFlags.READONLY, NDIterPerOpFlags.READONLY];
        private static readonly NDIterPerOpFlags[] CloseWithMask =
            [NDIterPerOpFlags.READONLY, NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.NO_BROADCAST];

        [NDAnchored]
        internal static bool RunViews(NDArray a, NDArray b, double rtol, double atol, bool equalNan, NDArray mask = null)
        {
            bool complex = a.typecode == NPTypeCode.Complex || b.typecode == NPTypeCode.Complex;
            if (!complex && (a.WasPythonLiteral || a.WasPythonBool) && (b.WasPythonLiteral || b.WasPythonBool))
                return LiteralClose(a, b, rtol, atol, equalNan, mask);
            bool write = mask is not null;
            using var iter = NDIterRef.MultiNew(write ? 3 : 2, write ? [a, b, mask] : [a, b],
                NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_NO_CASTING,
                write ? CloseWithMask : CloseInputs);
            if (complex)
                return iter.ExecuteReducing(new ComplexLoop(a, b, rtol, atol, equalNan, write), true);
            return iter.ExecuteReducing(new RealLoop(a, b, rtol, atol, equalNan, write), true);
        }

        internal static bool SameLayout(NDArray a, NDArray b)
        {
            var x = a.Shape;
            var y = b.Shape;
            return x.size > 0 && x == y && ((x.IsContiguous && y.IsContiguous) ||
                                           (x.IsFContiguous && y.IsFContiguous));
        }

        /// <summary>
        /// Operands have a common dense order or one is a supported scalar. Write to a fresh mask
        /// in that order, or return false as soon as a lane fails when the mask is omitted.
        /// </summary>
        [NDAnchored]
        internal static bool Run(NDArray a, NDArray b, double rtol, double atol, bool equalNan,
                                 NDArray mask = null, bool exact = false)
        {
            byte* output = mask is null ? null : (byte*)mask.Address;
            if (a.typecode == NPTypeCode.Complex)
                return ScanComplex((Complex*)a.Address + a.Shape.offset, (Complex*)b.Address + b.Shape.offset,
                    a.size, rtol, atol, equalNan, output);
            if (a.typecode == NPTypeCode.Half)
                return DirectILKernelGenerator.HalfClose(
                    (ushort*)a.Address + a.Shape.offset, (ushort*)b.Address + b.Shape.offset,
                    a.ndim == 0, b.ndim == 0, output, Math.Max(a.size, b.size),
                    (Half)rtol, (Half)atol, equalNan, exact);
            if (a.typecode == NPTypeCode.Single)
                return Scan<float, float>(a, b, (float)rtol, (float)atol, equalNan, output, exact);
            if (a.typecode == NPTypeCode.Int32 && b.typecode == NPTypeCode.Int32)
                return Scan<int, double>(a, b, rtol, atol, equalNan, output, exact);

            if (a.typecode == NPTypeCode.Double && b.typecode == NPTypeCode.Double)
                return Scan<double, double>(a, b, rtol, atol, equalNan, output, exact);

            // These arrays already share the same dense traversal. The typed
            // scan can load and widen directly without setting up an iterator.
            if (!exact && WidenInline(a.typecode, b.typecode, a.size))
            {
                int sx = a.dtypesize, sy = b.dtypesize;
                return DoubleScan(a.typecode, b.typecode)((byte*)a.Address + a.Shape.offset * sx,
                    (byte*)b.Address + b.Shape.offset * sy, sx, sy, a.size, rtol, atol, equalNan, output);
            }

            // Retain bulk conversion for Decimal and outside the measured bands.
            using var x = a.typecode == NPTypeCode.Double ? null : a.astype(NPTypeCode.Double);
            using var y = b.typecode == NPTypeCode.Double ? null : b.astype(NPTypeCode.Double);
            return Scan<double, double>(x ?? a, y ?? b, rtol, atol, equalNan, output, exact);
        }

        // Keep the original dense loop independent of general stride and conversion dispatch.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> Load<TIn, T>(TIn* p, bool scalar)
            where TIn : unmanaged where T : unmanaged
        {
            if (typeof(TIn) == typeof(int))
                return Avx.ConvertToVector256Double(Vector128.Load((int*)p)).As<double, T>();
            return scalar ? Vector256.Create(*(T*)p) : Vector256.Load((T*)p);
        }

        [NDAnchored]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool Scan<TIn, T>(NDArray a, NDArray b, T rtol, T atol, bool equalNan,
                                         byte* output, bool exact)
            where TIn : unmanaged, INumberBase<TIn>
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            TIn* x = (TIn*)a.Address + a.Shape.offset;
            TIn* y = (TIn*)b.Address + b.Shape.offset;
            int sx = a.ndim == 0 ? 0 : 1, sy = b.ndim == 0 ? 0 : 1;
            long n = sx == 0 ? b.size : a.size;
            long i = 0;
            if (Vector256.IsHardwareAccelerated && BitConverter.IsLittleEndian &&
                (typeof(TIn) != typeof(int) || Avx.IsSupported))
            {
                int width = Vector256<T>.Count;
                var relative = Vector256.Create(rtol);
                var absolute = Vector256.Create(atol);
                var infinity = Vector256.Create(T.PositiveInfinity);
                for (; i <= n - width; i += width, x += sx * width, y += sy * width)
                {
                    var u = Load<TIn, T>(x, sx == 0);
                    var v = Load<TIn, T>(y, sy == 0);
                    var match = Vector256.Equals(u, v);
                    if (!exact)
                    {
                        // Only the reference must be finite. An infinite difference can be
                        // within an infinite tolerance. Round the multiply before the add.
                        var magnitude = Vector256.Abs(v);
                        var scaled = relative * magnitude;
                        var within = Vector256.LessThanOrEqual(Vector256.Abs(u - v), absolute + scaled);
                        match |= within & Vector256.LessThan(magnitude, infinity);
                    }
                    if (equalNan)
                        match |= ~(Vector256.Equals(u, u) | Vector256.Equals(v, v));

                    if (!StoreMatches(match, output, i)) return false;
                }
            }

            for (; i < n; i++, x += sx, y += sy)
            {
                T u = T.CreateChecked(*x);
                T v = T.CreateChecked(*y);
                bool match = u == v || (equalNan && T.IsNaN(u) && T.IsNaN(v)) ||
                             (!exact && T.IsFinite(v) && T.Abs(u - v) <= atol + rtol * T.Abs(v));
                if (output != null) output[i] = match ? (byte)1 : (byte)0;
                else if (!match) return false;
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> LoadStrided<TIn, T>(TIn* p, long stride)
            where TIn : unmanaged where T : unmanaged
        {
            if (typeof(TIn) == typeof(T) && stride == 1)
                return Vector256.Load((T*)p);
            return LoadDoubles(p, stride).As<double, T>();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T Read<TIn, T>(TIn* p)
            where TIn : unmanaged where T : unmanaged, INumberBase<T>
        {
            if (typeof(TIn) == typeof(T)) return *(T*)p;
            return T.CreateTruncating(ReadDouble(p));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool StoreMatches<T>(Vector256<T> match, byte* output, long i) where T : unmanaged
        {
            uint bits = Vector256.ExtractMostSignificantBits(match);
            if (output == null) return bits == (1u << Vector256<T>.Count) - 1;
            ulong bytes = DirectILKernelGenerator.SpreadBitsToBytes(bits);
            if (Vector256<T>.Count == 8) Unsafe.WriteUnaligned(output + i, bytes);
            else Unsafe.WriteUnaligned(output + i, (uint)bytes);
            return true;
        }

        // Subtraction runs in the common dtype T. NumPy's two tolerance operations
        // run in the reference dtype TRef, which can be narrower than T.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool ScanBlock<TX, TY, T, TRef>(TX* x, TY* y, long sx, long sy, long n,
                TRef rtol, TRef atol, bool equalNan, byte* output, bool exact = false)
            where TX : unmanaged where TY : unmanaged
            where T : unmanaged, IFloatingPointIeee754<T>
            where TRef : unmanaged, IFloatingPointIeee754<TRef>
        {
            long i = 0;
            if (Vector256.IsHardwareAccelerated && BitConverter.IsLittleEndian &&
                ((typeof(TX) == typeof(T) && typeof(TY) == typeof(T)) || Avx2.IsSupported) &&
                (typeof(TRef) == typeof(T) || Avx2.IsSupported))
            {
                int width = Vector256<T>.Count;
                var relative = Vector256.Create(T.CreateTruncating(rtol));
                var absolute = Vector256.Create(T.CreateTruncating(atol));
                var infinity = Vector256.Create(T.PositiveInfinity);
                var left = sx == 0 ? Vector256.Create(Read<TX, T>(x)) : default;
                var right = sy == 0 ? Vector256.Create(Read<TY, T>(y)) : default;
                for (; i <= n - width; i += width, x += sx * width, y += sy * width)
                {
                    var u = sx == 0 ? left : LoadStrided<TX, T>(x, sx);
                    var v = sy == 0 ? right : LoadStrided<TY, T>(y, sy);
                    var match = Vector256.Equals(u, v);
                    if (!exact)
                    {
                        // Only the reference must be finite. An infinite difference can be
                        // within an infinite tolerance. Round the multiply before the add.
                        var magnitude = Vector256.Abs(v);
                        var tolerance = typeof(TRef) == typeof(T)
                            ? absolute + relative * magnitude
                            : NarrowTolerance(magnitude, rtol, atol);
                        var within = Vector256.LessThanOrEqual(Vector256.Abs(u - v), tolerance);
                        match |= within & Vector256.LessThan(magnitude, infinity);
                    }
                    if (equalNan)
                        match |= ~(Vector256.Equals(u, u) | Vector256.Equals(v, v));

                    if (!StoreMatches(match, output, i)) return false;
                }
            }

            for (; i < n; i++, x += sx, y += sy)
            {
                T u = Read<TX, T>(x);
                T v = Read<TY, T>(y);
                bool match = u == v || (equalNan && T.IsNaN(u) && T.IsNaN(v)) ||
                             (!exact && T.IsFinite(v) && T.Abs(u - v) <=
                                T.CreateTruncating(atol + rtol * TRef.CreateTruncating(T.Abs(v))));
                if (output != null) output[i] = match ? (byte)1 : (byte)0;
                else if (!match) return false;
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> NarrowTolerance<T, TRef>(Vector256<T> magnitude, TRef rtol, TRef atol)
            where T : unmanaged, IFloatingPointIeee754<T>
            where TRef : unmanaged, IFloatingPointIeee754<TRef>
        {
            var v = typeof(T) == typeof(double)
                ? Avx.ConvertToVector128Single(magnitude.As<T, double>()).ToVector256()
                : magnitude.As<T, float>();
            var product = Vector256.Create(float.CreateTruncating(rtol)) * v;
            var absolute = Vector256.Create(float.CreateTruncating(atol));
            var result = typeof(TRef) != typeof(Half) ? absolute + product :
                atol == TRef.Zero ? RoundHalfTolerance(product) : RoundHalfTolerance(absolute + RoundHalfTolerance(product));
            return typeof(T) == typeof(double)
                ? Avx.ConvertToVector256Double(result.GetLower()).As<double, T>()
                : result.As<float, T>();
        }

        // A binary16 subnormal product is common at the default rtol. Widen via
        // normal float32 values throughout, avoiding denormal arithmetic.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> RoundHalfTolerance(Vector256<float> value)
        {
            var h = DirectILKernelGenerator.FloatToHalfBits(value);
            var m = h & Vector256.Create(0x7fff);
            var normal = (m << 13) + Vector256.Create(112 << 23);
            var sub = Vector256.ConvertToSingle(m) * Vector256.Create(1f / 16777216f);
            var bits = Vector256.ConditionalSelect(Vector256.LessThan(m, Vector256.Create(0x400)), sub.AsInt32(), normal);
            bits |= Vector256.GreaterThan(m, Vector256.Create(0x7bff)) & Vector256.Create(0x7f800000);
            return (bits | ((h & Vector256.Create(0x8000)) << 16)).AsSingle();
        }
    }
}
