using System;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     DefaultEngine's <see cref="TensorEngine.Angle(NDArray, bool)"/>, NumPy's <c>np.angle</c> body:
        ///     <c>arctan2(z.imag, z.real)</c> for a complex input and <c>arctan2(0, z)</c> (a weak Python int 0) for a real
        ///     one, scaled by <c>180 / pi</c> in place when <paramref name="deg"/> is set. The facade applies the
        ///     <c>numpy.matrix</c> rule first and calls this for everything else.
        /// </summary>
        /// <param name="z">The input (any dtype; text is refused as NumPy's <c>arctan2</c> refuses it).</param>
        /// <param name="deg">Return degrees instead of radians.</param>
        /// <returns>The phase angle: float64 for complex128, else NumPy's tier of <c>arctan2(0, z)</c>
        ///     (<see cref="AngleRealTier"/>).</returns>
        /// <exception cref="TypeError">Text: <c>arctan2</c> has no string loop (the <c>StringDType</c> no-loop text naming
        ///     the weak <c>_PyLongDType</c>, the legacy resolver's text for <c>S</c> / <c>U</c>).</exception>
        /// <remarks>
        ///     <para>Moved from <c>np.angle</c> by the np-layer dtype plan's P0 pilot, statement for statement; the facade's
        ///     <c>np.arctan2</c> / <c>np.multiply</c> calls became the engine members they forward to (the operands here are
        ///     never matrices or chararrays: the facade decides the class first, and the lanes, casts and scalars below are
        ///     plain arrays). The plan's phase PE (E1) made it this override of a <c>TensorEngine</c> member; it was an
        ///     internal static of DefaultEngine.</para>
        ///     <para>Dense real inputs select +0, pi or NaN in the result tier directly. The general real path computes
        ///     <c>arctan2</c> in float64 and casts to that tier.</para>
        /// </remarks>
        [NDScoped] // the lanes, the float64 cast, the 0-d zero and the float64 angle before the tier cast are this call's own
        public override NDArray Angle(NDArray z, bool deg = false)
        {
            // NumPy's angle of a non-complex input is arctan2(0, z), which has no string loop: the Python int 0 is the
            // weak _PyLongDType in the StringDType refusal, the fixed-width classes take the legacy resolver's text.
            if (Strings.NDStringUfuncs.IsVString(z))
                throw Strings.NDStringUfuncs.VStringNoLoop("arctan2", new object[] { DTypeRegistry.PyLong, z.dtype.Meta });
            if (Strings.NDStringUfuncs.IsString(z))
                throw Strings.NDStringUfuncs.NotSupportedForInputTypes("arctan2");
            NDArray a;
            if (TryDenseAngle(z) is { } dense)
            {
                a = dense;
            }
            else if (z.typecode == NPTypeCode.Complex)
            {
                // NumPy: a = arctan2(z.imag, z.real). Both lanes are float64 VIEWS onto the Complex
                // storage (the FFT driver's strided complex->real read), so the product is float64 and
                // bit-identical to NumPy's arctan2 (verified against NumPy 2.4.2).
                var zimag = new NDArray(z.Storage.AliasComplexLane(imaginary: true));
                var zreal = new NDArray(z.Storage.AliasComplexLane(imaginary: false));
                a = zreal.TensorEngine.ATan2(zimag, zreal);
            }
            else
            {
                // NumPy: a = arctan2(0, z) with a WEAK Python int 0. Its only possible values are
                // {+0, pi, nan} (the sign of z decides), so computing arctan2 in float64 then casting to
                // NumPy's angle tier is bit-exact with NumPy computing directly at that tier (verified);
                // this also reuses the existing arctan2 kernel per NumPy's own composition.
                var x = AngleFloat64Operand(z);
                a = x.TensorEngine.ATan2(NewScalar(0.0), x);
                NPTypeCode tier = AngleRealTier(z.typecode);
                if (tier != NPTypeCode.Double)
                    a = a.astype(tier);
            }

            if (deg)
            {
                // NumPy: `a *= 180 / pi`, an in-place multiply at a's own dtype by the WEAK double
                // 180/pi. Materialize that weak scalar IN the resolved angle tier and force the same
                // loop dtype. The ordinary `NDArray * double` operator happens to preserve the tier
                // for non-scalar arrays, but promotes a 0-D Half/Single result to Double — exactly the
                // shape-dependent dtype bug the differential oracle caught.
                using var scale = NewScalar(180.0 / Math.PI, a.typecode);
                a = a.TensorEngine.Multiply(a, scale, a.typecode);
            }

            return a.PyArray_Return();
        }

        // arctan2(+0, x) depends only on the sign bit and NaN payload. Avoid
        // the intermediate double arrays when input and output can be walked
        // in the same physical order. Keep scalar and nontrivial layouts on
        // the ufunc path, including the iterator's singleton-axis strides.
        private unsafe NDArray? TryDenseAngle(NDArray z)
        {
            var shape = z.Shape;
            if (shape.size < 32 || shape.IsBroadcasted || (!shape.IsContiguous && !shape.IsFContiguous) ||
                (shape.dimensions.Length > 1 && Array.IndexOf(shape.dimensions, 1L) >= 0) ||
                GetType() != typeof(DefaultEngine) || !ReferenceEquals(this, TensorEngine.Default))
                return null;

            var input = z.typecode;
            var layout = CanonicalResultShape(shape, !shape.IsContiguous);
            bool zero = input is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.Char
                or NPTypeCode.UInt32 or NPTypeCode.UInt64;
            var result = NewArray(input == NPTypeCode.Complex ? NPTypeCode.Double : AngleRealTier(input), layout, fillZeros: zero);
            if (input == NPTypeCode.Complex)
            {
                // Load the two interleaved lanes directly. Use exactly the
                // float64 arctan2 loop, including the signed zero quadrants.
                var src = (System.Numerics.Complex*)z.Address + shape.offset;
                var dst = (double*)result.Address;
                for (long i = 0; i < shape.size; i++)
                    dst[i] = Math.Atan2(src[i].Imaginary, src[i].Real);
            }
            else if (!zero)
                Kernels.DirectILKernelGenerator.RealAngle(input, (byte*)z.Address + shape.offset * z.dtypesize, result.Address, shape.size);
            GC.KeepAlive(z);
            return result;
        }

        /// <summary>
        ///     The real input of <see cref="Angle"/> as the float64 operand its <c>arctan2(0, z)</c> runs on, laid out as
        ///     NumPy's ufunc would lay out <c>z</c> itself (parity QA-36): in NumPy the cast is arctan2's own buffering,
        ///     which never moves the output's layout, so the copy takes <see cref="TryKOrderPlan"/>'s layout of z — a
        ///     broadcast z gives C, where astype's K copy would rank its stride-0 axes and hand arctan2 a permuted operand.
        /// </summary>
        /// <param name="z">The real input (any non-complex, non-text dtype; any layout).</param>
        /// <returns><paramref name="z"/> itself when it already is float64, else a fresh float64 copy in that layout.</returns>
        /// <remarks>A fresh copy is reclaimed by <see cref="Angle"/>'s scope.</remarks>
        private static NDArray AngleFloat64Operand(NDArray z)
        {
            // Unsafe like astype: every real dtype converts to float64 (decimal rounds to the nearest double).
            return z.typecode == NPTypeCode.Double ? z : CastInUfuncLayout(z, NPTypeCode.Double);
        }

        /// <summary>
        ///     NumPy's per-dtype float tier for the REAL-input angle path, i.e. the dtype of
        ///     <c>arctan2(0, z)</c> where <c>0</c> is a weak Python int (probed against NumPy 2.4.2).
        ///     Note <c>bool</c> resolves to float64 (unlike the ordinary unary-math tier's float16).
        ///     Char (uint16-like) follows uint16 -&gt; float32; Decimal (no NumPy analog) -&gt; float64.
        ///     The fused expression engine's <c>UnaryNode</c> (np.angle's NDExpr node) resolves its real-input result
        ///     dtype through this same table, not a copy.
        /// </summary>
        /// <param name="tc">The input's type code (any real dtype).</param>
        /// <returns>float16 for int8 / uint8 / float16, float32 for int16 / uint16 / char / float32, float64 otherwise.</returns>
        internal static NPTypeCode AngleRealTier(NPTypeCode tc)
        {
            switch (tc)
            {
                case NPTypeCode.SByte:
                case NPTypeCode.Byte:
                case NPTypeCode.Half:
                    return NPTypeCode.Half;
                case NPTypeCode.Int16:
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                case NPTypeCode.Single:
                    return NPTypeCode.Single;
                default:
                    // Boolean, Int32/UInt32/Int64/UInt64, Double, Decimal.
                    return NPTypeCode.Double;
            }
        }
    }
}
