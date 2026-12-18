using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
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

        private readonly partial struct ComplexLoop : INDReducingInnerLoop<bool>
        {
            private readonly NPTypeCode _x, _y;
            private readonly double _rtol, _atol;
            private readonly bool _equalNan, _write, _single, _scalars, _bothLiterals, _weakY;

            public ComplexLoop(NDArray a, NDArray b, double rtol, double atol, bool equalNan, bool write)
            {
                _x = a.typecode;
                _y = b.typecode;
                _write = write;
                _equalNan = equalNan;
                _scalars = a.ndim == 0 && b.ndim == 0;
                _bothLiterals = a.WasPythonLiteral && b.WasPythonLiteral;
                _weakY = b.WasPythonLiteral;
                // NEP 50: a Python complex beside a float16/32 array subtracts in complex64.
                _single = !_bothLiterals && ((a.WasPythonLiteral && _y is NPTypeCode.Half or NPTypeCode.Single)
                                         || (_weakY && _x is NPTypeCode.Half or NPTypeCode.Single));
                if (_weakY)
                {
                    // Python evaluates abs(y) and both tolerance operations before NumPy sees them.
                    Complex y = Read((byte*)b.Address + b.Shape.offset * b.dtypesize, _y);
                    double tolerance = atol + rtol * ScalarAbs(y, true);
                    _atol = _single ? (float)tolerance : tolerance;
                    _rtol = 0;
                }
                else
                {
                    // These scalar conversions precede the two ufuncs on abs(y).
                    _rtol = _y == NPTypeCode.Half ? (double)(Half)rtol : rtol;
                    _atol = _y == NPTypeCode.Half ? (double)(Half)atol : atol;
                }
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public bool Execute(void** data, long* strides, long count, ref bool all)
            {
                byte* x = (byte*)data[0], y = (byte*)data[1], dst = _write ? (byte*)data[2] : null;
                long sx = strides[0], sy = strides[1], sd = _write ? strides[2] : 1;
                if (_scalars)
                    return all = CompareRounded(x, y, dst, sx, sy, sd, count);
                if (_single || (!_weakY && _y is NPTypeCode.Half or NPTypeCode.Single))
                    return all = ScanNarrow(x, y, dst, sx, sy, sd, count);
                if (_x == NPTypeCode.Complex && _y == NPTypeCode.Complex && sx == sizeof(Complex) && sy == sizeof(Complex) && sd == 1)
                    return all = ScanComplex((Complex*)x, (Complex*)y, count, _rtol, _atol, _equalNan, dst);
                return all = ScanPacked(x, y, dst, sx, sy, sd, count);
            }

            // Only gather operands that cannot be read directly. Scratch space is independent
            // of the broadcast size. A unit-stride row goes straight to the dense kernel.
            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private bool ScanPacked(byte* x, byte* y, byte* dst, long sx, long sy, long sd, long count)
            {
                const int block = 128;
                Complex* left = stackalloc Complex[block];
                Complex* right = stackalloc Complex[block];
                byte* bytes = stackalloc byte[block];
                while (count > 0)
                {
                    int n = (int)Math.Min(block, count);
                    var a = Gather(x, sx, _x, left, n);
                    var b = Gather(y, sy, _y, right, n);
                    if (!ScanComplex(a, b, n, _rtol, _atol, _equalNan, sd == 1 ? dst : bytes))
                        return false;
                    if (sd != 1)
                        for (int i = 0; i < n; i++) dst[i * sd] = bytes[i];
                    x += n * sx;
                    y += n * sy;
                    if (_write) dst += n * sd;
                    count -= n;
                }
                return true;
            }

            private static Complex* Gather(byte* src, long step, NPTypeCode type, Complex* buf, int n)
            {
                if (type == NPTypeCode.Complex && step == sizeof(Complex)) return (Complex*)src;
                if (step == 0)
                    new Span<Complex>(buf, n).Fill(Read(src, type));
                else if (type == NPTypeCode.Complex)
                    for (int i = 0; i < n; i++, src += step) buf[i] = *(Complex*)src;
                else
                    for (int i = 0; i < n; i++, src += step) buf[i] = NDIterCasting.ReadAsDouble(src, type);
                return buf;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Complex Read(byte* p, NPTypeCode type) =>
                type == NPTypeCode.Complex ? *(Complex*)p : NDIterCasting.ReadAsDouble(p, type);

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private bool CompareRounded(byte* x, byte* y, byte* dst, long sx, long sy, long sd, long count)
            {
                for (long i = 0; i < count; i++, x += sx, y += sy)
                {
                    Complex a = Read(x, _x), b = Read(y, _y);
                    bool finite = Complex.IsFinite(b);
                    double tolerance = _weakY ? _atol : _y switch
                    {
                        NPTypeCode.Half => HalfTolerance((float)b.Real),
                        NPTypeCode.Single => (float)_atol + (float)_rtol * MathF.Abs((float)b.Real),
                        _ => _atol + _rtol * NDComplexMath.Abs(b),
                    };
                    if (_single)
                    {
                        a = new Complex((float)a.Real, (float)a.Imaginary);
                        b = new Complex((float)b.Real, (float)b.Imaginary);
                    }
                    Complex delta = a - b;
                    double distance = _single ? SingleAbs((float)delta.Real, (float)delta.Imaginary, _scalars)
                        : _scalars ? ScalarAbs(delta, _bothLiterals) : NDComplexMath.Abs(delta);
                    bool match = a == b || (finite && distance <= tolerance)
                        || (_equalNan && HasNaN(a) && HasNaN(b));
                    if (_write) dst[i * sd] = match ? (byte)1 : (byte)0;
                    else if (!match) return false;
                }
                return true;
            }

            private float HalfTolerance(float value)
            {
                Half scaled = (Half)((float)_rtol * MathF.Abs(value));
                return (float)(Half)((float)_atol + (float)scaled);
            }

            // abs of a scalar complex uses hypot. Python also reports finite overflow.
            private static double ScalarAbs(Complex z, bool python)
            {
                double magnitude = NDHypotMath.Hypot(z.Real, z.Imaginary);
                if (python && double.IsInfinity(magnitude) && Complex.IsFinite(z))
                    throw new OverflowError("absolute value too large");
                return magnitude;
            }

            // NumPy's simd_cabsolute_f32 for the complex64 difference, rounded at every step.
            private static float SingleAbs(float x, float y, bool scalar)
            {
                if (scalar) return (float)NDHypotMath.Hypot(x, y);
                if (float.IsInfinity(x) || float.IsInfinity(y)) return float.PositiveInfinity;
                float hi = MathF.Max(MathF.Abs(x), MathF.Abs(y));
                if (hi == 0) return 0;
                float ratio = MathF.Min(MathF.Abs(x), MathF.Abs(y)) / hi;
                return hi * MathF.Sqrt(MathF.FusedMultiplyAdd(ratio, ratio, 1f));
            }
        }
    }
}
