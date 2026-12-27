using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise arc tangent of y/x choosing the quadrant correctly.
        /// NumPy: arctan2(y, x) returns the angle in radians between the positive x-axis
        /// and the point (x, y), with correct quadrant determination.
        /// </summary>
        /// <param name="y">y-coordinates</param>
        /// <param name="x">x-coordinates. If y.shape != x.shape, they must be broadcastable.</param>
        /// <param name="typeCode">Output dtype (overrides type promotion). If null, uses NumPy rules.</param>
        /// <returns>Array of angles in radians, range [-pi, pi]</returns>
        public override NDArray ATan2(NDArray y, NDArray x, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "arctan2", y, x, @out, where);
            // NumPy validation order: where parse -> loop resolution -> out
            // cast -> shape (probed 2.4.2).
            ValidateWhereMask(where);

            // arctan2 is float-only ('ee->e','ff->f','dd->d','gg->g' -- no
            // int/bool loops): an integer/bool dtype= request raises the
            // no-loop error (probed verbatim).
            if (typeCode.HasValue && typeCode.Value < NPTypeCode.Single)
                throw new IncorrectTypeException(
                    "No loop matching the specified signature and casting was found for ufunc arctan2");

            // Text has no arctan2 loop (the legacy resolver's text, or the input-cast text under a float dtype=).
            Strings.NDStringUfuncs.ThrowIfBinary("arctan2", y, x, @out, typeCode, where);

            // Complex has NO arctan2 loop (float-only ufunc). This guard is LOAD-BEARING, not cosmetic:
            // without it a complex128 input falls through to ExecuteATan2Kernel, whose mixed-type kernel
            // has no complex path and writes out of bounds on the 16-byte lanes -> heap corruption /
            // fatal ExecutionEngineException (found by the ma differential fuzz). NumPy raises TypeError
            // "ufunc 'arctan2' not supported for the input types ..." (probed 2.4.2); mirror hypot's guard.
            if (y.GetTypeCode == NPTypeCode.Complex || x.GetTypeCode == NPTypeCode.Complex)
                throw new IncorrectTypeException(
                    "ufunc 'arctan2' not supported for the input types, and the inputs " +
                    "could not be safely coerced to any supported types according to the casting rule ''safe''");

            // NEP 50: a 0-d int64 / uint64 operand past 2^53 is a weak Python int that NumPy packs into a float32 loop
            // through the correctly rounded double (two roundings); the kernels' operand cast rounds once
            // (AdoptWeakIntOperand). The replacement is disposed at every exit.
            using var weakInt = AdoptWeakIntOperand(ref y, ref x, typeCode ?? PromoteATan2Binary(y, x));

            // ufunc out=/where= ride the shared binary Into-path:
            // EmitScalarOperation special-cases ATan2 (Math.Atan2 /
            // DecimalMath.ATan2) and the mixed-dtype body converts both
            // operands to the loop dtype first. This is arctan2's first
            // NDIter-backed execution; the plain path below keeps its
            // Direct MixedTypeKernel route.
            if (@out is not null || where is not null)
            {
                var loopType = typeCode ?? PromoteATan2Binary(y, x);
                var delivered = ExecuteBinaryUfuncInto(y, x, BinaryOp.ATan2,
                    y.GetTypeCode, x.GetTypeCode, loopType, @out, where);
                return @out is null ? delivered.PyArray_Return() : delivered;
            }

            // An empty operand: NumPy still broadcasts the operands (its error for shapes that do not broadcast) and
            // allocates the result in the loop dtype (np.arctan2(0, empty int8) is float16, of the broadcast shape). The
            // kernels need no call for zero elements. This returned a clone of the empty operand: its own dtype and
            // shape, and no broadcast check.
            if (y.size == 0 || x.size == 0)
                return EmptyBinaryResult(y, x, typeCode ?? PromoteATan2Binary(y, x));

            // Execute using IL kernel infrastructure
            // ATan2 is a binary operation: atan2(y, x). NumPy's ufunc output layout (parity QA-36): the route writes C,
            // so a permuted or F operand is computed in its K order and relabelled.
            // An input of another dtype than the loop's is cast, which keeps an N-D input off NumPy's trivial loop.
            var atanLoop = typeCode ?? PromoteATan2Binary(y, x);
            return KOrderBinary(y, x, (engine: this, typeCode), static (s, a, b) => s.engine.ExecuteATan2Op(a, b, s.typeCode),
                y.GetTypeCode != atanLoop, x.GetTypeCode != atanLoop);
        }

        /// <summary>
        /// Execute ATan2 using IL-generated kernels.
        /// Handles type promotion, broadcasting, and kernel dispatch.
        /// </summary>
        private unsafe NDArray ExecuteATan2Op(NDArray y, NDArray x, NPTypeCode? typeCode)
        {
            var yType = y.GetTypeCode;
            var xType = x.GetTypeCode;

            // Determine result type using NumPy 2.x arctan2 rules.
            // Each input maps to its smallest supporting float target:
            //   bool / int8 / uint8        -> float16
            //   int16 / uint16 / char      -> float32
            //   int32+ / int64+            -> float64
            //   float16 / float32 / float64-> same
            //   decimal (NumSharp ext.)    -> decimal
            // The result is the larger of the two promotion targets.
            NPTypeCode resultType = typeCode ?? PromoteATan2Binary(y, x);

            // Handle scalar x scalar case
            if (y.Shape.IsScalar && x.Shape.IsScalar)
            {
                // Two 0-d operands give NumPy's scalar (the ufunc's PyArray_Return; this route runs without out=).
                return ExecuteATan2ScalarScalar(y, x, yType, xType, resultType).PyArray_Return();
            }

            // Broadcast shapes
            var (yShape, xShape) = Broadcast(y.Shape, x.Shape);
            var resultShape = yShape.Clean();

            // Allocate result
            var result = NewArray(resultType, resultShape, false);

            // Classify execution path using strides
            ExecutionPath path;
            fixed (long* yStrides = yShape.strides)
            fixed (long* xStrides = xShape.strides)
            fixed (long* shape = resultShape.dimensions)
            {
                path = ClassifyATan2Path(yStrides, xStrides, shape, resultShape.NDim);
            }

            // The dense kernels already implement the host-specific
            // rounding and exceptional-lane repairs. Buffer only the
            // strided inputs of long runs into this fresh C-order result.
            if (path != ExecutionPath.SimdFull && yType == xType && yType == resultType &&
                result.size >= 512 && result.Shape.IsContiguous &&
                resultShape.dimensions[^1] >= (yType == NPTypeCode.Double ? DoubleAtan2.MinimumCount : 128) &&
                DirectILKernelGenerator.Enabled)
            {
                switch (yType)
                {
                    case NPTypeCode.Double when DoubleAtan2.Supported:
                        return Atan2Rows<double>(y, x, result, yShape, xShape, DoubleAtan2.Apply);
                    case NPTypeCode.Single when SingleAngles.SupportsAtan2:
                        return Atan2Rows<float>(y, x, result, yShape, xShape, SingleAngles.ApplyAtan2);
                    case NPTypeCode.Half when SingleAngles.SupportsAtan2:
                        return Atan2Rows<ushort>(y, x, result, yShape, xShape, SingleAngles.ApplyHalfAtan2);
                }
            }

            long prefix = 0;
            if (yType == xType && result.size >= 512 &&
                yType is >= NPTypeCode.Boolean and <= NPTypeCode.UInt64 &&
                resultType == PromoteATan2Single(yType))
            {
                if (path == ExecutionPath.SimdFull)
                    prefix = IntegerAtan2.WritePrefix(y, x, result);
                else if (result.ndim is 1 or 2 && result.size >= 4096 && DirectILKernelGenerator.Enabled)
                    prefix = IntegerAtan2.WriteViews(y, x, yShape, xShape, result);
                if (prefix == result.size)
                {
                    GC.KeepAlive(y);
                    GC.KeepAlive(x);
                    return result;
                }
            }

            // Get kernel key
            var key = new MixedTypeKernelKey(yType, xType, resultType, BinaryOp.ATan2, path);

            // Get or generate kernel
            var kernel = DirectILKernelGenerator.GetMixedTypeKernel(key);

            if (kernel != null)
            {
                if (prefix == 0)
                    ExecuteATan2Kernel(kernel, y, x, result, yShape, xShape);
                else
                {
                    // Both operands and the output are dense. Continue at the
                    // first miss, even when it falls in the middle of a row.
                    long remaining = result.size - prefix;
                    long unit = 1;
                    kernel((byte*)y.Address + (yShape.offset + prefix) * y.dtypesize,
                           (byte*)x.Address + (xShape.offset + prefix) * x.dtypesize,
                           (byte*)result.Address + prefix * result.dtypesize,
                           &unit, &unit, &remaining, 1, remaining);
                }
            }
            else
            {
                throw new NotSupportedException(
                    $"IL kernel not available for arctan2({yType}, {xType}) -> {resultType}. " +
                    "Please report this as a bug.");
            }

            return result;
        }

        /// <summary>
        ///     The result of a binary float-tier ufunc (<see cref="ATan2"/> and the <c>ExecuteFloatTierBinary</c> family:
        ///     logaddexp, logaddexp2, nextafter, copysign, hypot, heaviside) when an operand is EMPTY: NumPy still
        ///     broadcasts the operands and allocates the result in the loop dtype; no element is computed.
        /// </summary>
        /// <param name="a">The first operand.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="loopType">The resolved loop dtype, which is the result's dtype.</param>
        /// <returns>A fresh empty array of <paramref name="loopType"/> and the operands' broadcast shape.</returns>
        /// <exception cref="IncorrectShapeException">The shapes do not broadcast (NumPy's <c>operands could not be broadcast
        ///     together with shapes (0,3) (2,) </c>, raised by <see cref="Broadcast(Shape, Shape)"/>).</exception>
        /// <remarks>
        ///     The callers used to return a clone of the empty operand: its own dtype (an integer for an integer input,
        ///     where NumPy's loop is float16 / float32 / float64), its own shape (a (0, 1) operand against a (5,) one gave
        ///     (0, 1), NumPy (0, 5)) and no broadcast error.
        /// </remarks>
        private NDArray EmptyBinaryResult(NDArray a, NDArray b, NPTypeCode loopType)
        {
            var (shape, _) = Broadcast(a.Shape, b.Shape);
            return NewArray(loopType, shape.Clean(), false);
        }

        /// <summary>
        /// Maps a single input dtype to its NumPy arctan2 output target: the float loop table every float-tier binary ufunc
        /// (arctan2, hypot, copysign, heaviside, logaddexp, logaddexp2, nextafter) reads.
        /// NumPy 2.x rules: bool/i8/u8 → f16, i16/u16/char → f32, i32+/i64+ → f64,
        /// float types preserved, decimal preserved (NumSharp extension).
        /// </summary>
        /// <param name="t">One operand's dtype.</param>
        /// <returns>The float loop that operand reaches safely.</returns>
        /// <remarks>NumSharp's char is uint16 to every promotion table (the "uint16 masquerade"); it ranked with the 32/64-bit
        ///     integers here, so <c>np.hypot(char, float32)</c> and <c>np.arctan2(char, char)</c> were float64 where uint16's
        ///     NumPy answer is float32 (parity QA-17).</remarks>
        private static NPTypeCode PromoteATan2Single(NPTypeCode t) => t switch
        {
            NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Byte => NPTypeCode.Half,
            NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char => NPTypeCode.Single,
            NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64 => NPTypeCode.Double,
            NPTypeCode.Half => NPTypeCode.Half,
            NPTypeCode.Single => NPTypeCode.Single,
            NPTypeCode.Double => NPTypeCode.Double,
            NPTypeCode.Decimal => NPTypeCode.Decimal,
            _ => NPTypeCode.Double,
        };

        /// <summary>
        /// Binary promotion for arctan2: take the "larger" of the two single-input targets.
        /// Order: Decimal > Double > Single > Half.
        /// </summary>
        /// <summary>
        ///     The NEP50-aware form the ufunc entry points use: a C# literal (<see cref="NDArray.WasPythonLiteral"/>) is a
        ///     weak scalar — <c>np.arctan2(f32, 1)</c> is <c>f32 × marked int32-0-d</c> — so the common type is resolved by
        ///     <see cref="np._FindCommonType(NDArray, NDArray)"/> exactly as every other binary ufunc does and THEN
        ///     mapped to the float tier: <c>arctan2(f32, 1)</c> stays float32, <c>arctan2(i32, 1.5)</c> is float64.
        ///     The dtype-only overload below combines two STRONG dtypes and sent every int literal on a float32/float16
        ///     array to float64.
        /// </summary>
        /// <param name="y">The first operand.</param>
        /// <param name="x">The second operand.</param>
        /// <returns>The float loop dtype (decimal for a decimal operand, NumSharp's extension).</returns>
        /// <remarks>Two strong operands — arrays, strong 0-d arrays (an element read, <c>np.array(x)</c>), or two C# numbers of
        ///     which Python's own is neither or each (<see cref="NDArray.WeakOperands"/>) —
        ///     take NumPy's loop-list rule: the first float loop BOTH inputs cast to safely (<c>uint8 × int8</c> is the
        ///     <c>ee->e</c> float16 loop, where <c>result_type</c>'s int16 would give float32; the oracle's arctan2 cells
        ///     and the relayout tier's 0-d views pin it).</remarks>
        private static NPTypeCode PromoteATan2Binary(NDArray y, NDArray x)
        {
            // Only a lone weak literal adopts the strong operand's dtype-kind; any other pair keeps the loop-list rule.
            var (yw, xw) = NDArray.WeakOperands(y, x);
            if (yw == xw)
                return PromoteATan2Binary(y.GetTypeCode, x.GetTypeCode);
            return PromoteATan2Single(np._FindCommonType(y, x));
        }

        private static NPTypeCode PromoteATan2Binary(NPTypeCode y, NPTypeCode x)
        {
            var py = PromoteATan2Single(y);
            var px = PromoteATan2Single(x);
            if (py == px) return py;

            // Decimal dominates (NumSharp extension).
            if (py == NPTypeCode.Decimal || px == NPTypeCode.Decimal) return NPTypeCode.Decimal;

            // Otherwise: larger float wins (Double > Single > Half).
            static int Rank(NPTypeCode t) => t switch
            {
                NPTypeCode.Half => 1,
                NPTypeCode.Single => 2,
                NPTypeCode.Double => 3,
                _ => 3,
            };
            return Rank(py) >= Rank(px) ? py : px;
        }

        /// <summary>
        /// Execute scalar x scalar ATan2 operation: each operand reaches the loop dtype, then the loop's function runs —
        /// NumPy's HALF_arctan2 (<see cref="DirectILKernelGenerator.ATan2HalfNumPy"/>) for float16, the CRT's <c>atan2f</c>
        /// for float32 (parity QA-24: <see cref="MathF.Atan2(float, float)"/>, the call NumPy's float32 loop makes),
        /// <see cref="Math.Atan2(double, double)"/> for float64 and the decimal helper for decimal.
        /// </summary>
        /// <param name="y">The 0-d ordinate.</param>
        /// <param name="x">The 0-d abscissa.</param>
        /// <param name="yType">The ordinate's dtype.</param>
        /// <param name="xType">The abscissa's dtype.</param>
        /// <param name="resultType">The loop dtype.</param>
        /// <returns>The 0-d angle in <paramref name="resultType"/>.</returns>
        private NDArray ExecuteATan2ScalarScalar(
            NDArray y, NDArray x,
            NPTypeCode yType, NPTypeCode xType, NPTypeCode resultType)
        {
            // float16 / float32: NumPy's float32 function on the operands cast to the loop dtype. A float16 operand keeps
            // its own bits (a signalling NaN stays signalling into atan2f, as NumPy's widening keeps it); every other
            // source dtype promoted to these loops (bool, 8- and 16-bit integers) is exact in double first.
            if (resultType == NPTypeCode.Half)
                return NewScalar(DirectILKernelGenerator.ATan2HalfNumPy(ScalarAsHalf(y, yType), ScalarAsHalf(x, xType)));
            if (resultType == NPTypeCode.Single)
                return NewScalar(MathF.Atan2(ScalarAsSingle(y, yType), ScalarAsSingle(x, xType)));

            // Get values as double for Math.Atan2
            double yVal = ConvertToDouble(y, yType);
            double xVal = ConvertToDouble(x, xType);

            double result = Math.Atan2(yVal, xVal);

            // Convert to result type
            return resultType switch
            {
                NPTypeCode.Half => NewScalar((Half)result),
                NPTypeCode.Single => NewScalar((float)result),
                NPTypeCode.Double => NewScalar(result),
                NPTypeCode.Decimal => NewScalar(Utilities.DecimalMath.ATan2(
                    ConvertToDecimal(y, yType), ConvertToDecimal(x, xType))),
                _ => NewScalar(result)
            };
        }

        /// <summary>
        /// A 0-d operand cast to a float16 loop: a float16 element read as its own bits (no widen-and-narrow that could
        /// quiet a signalling NaN), any other promoted dtype through its exact double value.
        /// </summary>
        /// <param name="arr">The 0-d operand.</param>
        /// <param name="type">Its dtype (one NumPy promotes to the float16 loop).</param>
        /// <returns>The operand as the loop's float16.</returns>
        private static Half ScalarAsHalf(NDArray arr, NPTypeCode type)
            => type == NPTypeCode.Half ? arr.GetAtIndex<Half>(0) : (Half)ConvertToDouble(arr, type);

        /// <summary>
        /// A 0-d operand cast to a float32 loop: a float32 element as it is, a float16 one widened bit for bit (NumPy's
        /// <c>npy_half_to_float</c>), any other promoted dtype through its exact double value.
        /// </summary>
        /// <param name="arr">The 0-d operand.</param>
        /// <param name="type">Its dtype (one NumPy promotes to the float32 loop).</param>
        /// <returns>The operand as the loop's float32.</returns>
        private static float ScalarAsSingle(NDArray arr, NPTypeCode type) => type switch
        {
            NPTypeCode.Single => arr.GetAtIndex<float>(0),
            NPTypeCode.Half => DirectILKernelGenerator.HalfToFloatScalarExact(BitConverter.HalfToUInt16Bits(arr.GetAtIndex<Half>(0))),
            _ => (float)ConvertToDouble(arr, type),
        };

        /// <summary>
        /// Convert NDArray scalar to double.
        /// </summary>
        private static double ConvertToDouble(NDArray arr, NPTypeCode type)
        {
            return type switch
            {
                NPTypeCode.Boolean => arr.GetBoolean(Array.Empty<long>()) ? 1.0 : 0.0,
                NPTypeCode.Byte => arr.GetByte(Array.Empty<long>()),
                NPTypeCode.SByte => arr.GetSByte(Array.Empty<long>()),
                NPTypeCode.Int16 => arr.GetInt16(Array.Empty<long>()),
                NPTypeCode.UInt16 => arr.GetUInt16(Array.Empty<long>()),
                NPTypeCode.Int32 => arr.GetInt32(Array.Empty<long>()),
                NPTypeCode.UInt32 => arr.GetUInt32(Array.Empty<long>()),
                NPTypeCode.Int64 => arr.GetInt64(Array.Empty<long>()),
                // Rounded once like NumPy's cast: .NET 8's own (double)ulong rounds twice from 2^63 on.
                NPTypeCode.UInt64 => NumSharp.Utilities.Converts.ToDouble(arr.GetUInt64(Array.Empty<long>())),
                NPTypeCode.Char => arr.GetChar(Array.Empty<long>()),
                NPTypeCode.Half => (double)arr.GetHalf(Array.Empty<long>()),
                NPTypeCode.Single => arr.GetSingle(Array.Empty<long>()),
                NPTypeCode.Double => arr.GetDouble(Array.Empty<long>()),
                NPTypeCode.Decimal => (double)arr.GetDecimal(Array.Empty<long>()),
                // NumPy's arctan2 is real-valued; complex inputs are not supported.
                _ => throw new NotSupportedException($"Type {type} not supported")
            };
        }

        /// <summary>
        /// Convert NDArray scalar to decimal.
        /// </summary>
        private static decimal ConvertToDecimal(NDArray arr, NPTypeCode type)
        {
            return type switch
            {
                NPTypeCode.Boolean => arr.GetBoolean(Array.Empty<long>()) ? 1m : 0m,
                NPTypeCode.Byte => arr.GetByte(Array.Empty<long>()),
                NPTypeCode.SByte => arr.GetSByte(Array.Empty<long>()),
                NPTypeCode.Int16 => arr.GetInt16(Array.Empty<long>()),
                NPTypeCode.UInt16 => arr.GetUInt16(Array.Empty<long>()),
                NPTypeCode.Int32 => arr.GetInt32(Array.Empty<long>()),
                NPTypeCode.UInt32 => arr.GetUInt32(Array.Empty<long>()),
                NPTypeCode.Int64 => arr.GetInt64(Array.Empty<long>()),
                NPTypeCode.UInt64 => arr.GetUInt64(Array.Empty<long>()),
                NPTypeCode.Char => arr.GetChar(Array.Empty<long>()),
                NPTypeCode.Half => (decimal)(double)arr.GetHalf(Array.Empty<long>()),
                NPTypeCode.Single => (decimal)arr.GetSingle(Array.Empty<long>()),
                NPTypeCode.Double => (decimal)arr.GetDouble(Array.Empty<long>()),
                NPTypeCode.Decimal => arr.GetDecimal(Array.Empty<long>()),
                _ => throw new NotSupportedException($"Type {type} not supported")
            };
        }

        /// <summary>
        /// Classify execution path for ATan2 based on strides.
        /// </summary>
        private static unsafe ExecutionPath ClassifyATan2Path(
            long* yStrides, long* xStrides, long* shape, int ndim)
        {
            if (ndim == 0)
                return ExecutionPath.SimdFull;

            bool yContiguous = StrideDetector.IsContiguous(yStrides, shape, ndim);
            bool xContiguous = StrideDetector.IsContiguous(xStrides, shape, ndim);

            if (yContiguous && xContiguous)
                return ExecutionPath.SimdFull;

            // SimdScalarRight/Left require the non-scalar operand to be contiguous
            bool xScalar = StrideDetector.IsScalar(xStrides, ndim);
            if (xScalar && yContiguous)
                return ExecutionPath.SimdScalarRight;

            bool yScalar = StrideDetector.IsScalar(yStrides, ndim);
            if (yScalar && xContiguous)
                return ExecutionPath.SimdScalarLeft;

            // The chunk kernel's scalar inner loop accepts both signed strides, including
            // zero. Decompose the outer coordinates once per row, as in NumPy's BINARY_LOOP.
            // Both callers have already handled empty operands and allocate a dense result.
            return ExecutionPath.SimdChunk;
        }

        // The final axis is the inner loop. All outer axes already
        // carry broadcast strides. Keep the scratch bounded to 4 KiB.
        private static unsafe NDArray Atan2Rows<T>(NDArray y, NDArray x, NDArray result,
            Shape ys, Shape xs, MixedTypeKernel kernel) where T : unmanaged
        {
            const int tile = 256;
            T* by = stackalloc T[tile];
            T* bx = stackalloc T[tile];
            T* dst = (T*)result.Address;
            T* firstY = (T*)y.Address + ys.offset;
            T* firstX = (T*)x.Address + xs.offset;
            long width = ys.dimensions[^1], rows = result.size / width;
            long sy = ys.strides[^1], sx = xs.strides[^1];
            for (long row = 0; row < rows; row++)
            {
                var py = firstY;
                var px = firstX;
                long index = row;
                for (int d = ys.NDim - 2; d >= 0; d--)
                {
                    long pos = index % ys.dimensions[d];
                    index /= ys.dimensions[d];
                    py += pos * ys.strides[d];
                    px += pos * xs.strides[d];
                }
                for (long left = width; left > 0;)
                {
                    // Keep at least 128 lanes in the final block so it
                    // can still use the vector kernel.
                    long take = left > tile && left < tile + 128 ? 128 : Math.Min(left, tile);
                    var a = Gather(py, by, sy, take);
                    var b = Gather(px, bx, sx, take);
                    kernel(a, b, dst, null, null, null, 1, take);
                    py += take * sy;
                    px += take * sx;
                    dst += take;
                    left -= take;
                }
            }
            GC.KeepAlive(y);
            GC.KeepAlive(x);
            return result;

            static T* Gather(T* src, T* scratch, long stride, long count)
            {
                if (stride == 1) return src;
                if (stride == 0)
                    NumPyMinMaxReduce.FillRun(scratch, 1, *src, count);
                else
                    NumPyMinMaxReduce.CopyRun(scratch, 1, src, stride, count);
                return scratch;
            }
        }

        /// <summary>
        /// Execute the IL-generated ATan2 kernel.
        /// </summary>
        private static unsafe void ExecuteATan2Kernel(
            MixedTypeKernel kernel,
            NDArray y, NDArray x, NDArray result,
            Shape yShape, Shape xShape)
        {
            // Get element sizes for offset calculation
            int yElemSize = y.dtypesize;
            int xElemSize = x.dtypesize;

            // Calculate base addresses accounting for shape offsets (for sliced views)
            byte* yAddr = (byte*)y.Address + yShape.offset * yElemSize;
            byte* xAddr = (byte*)x.Address + xShape.offset * xElemSize;

            fixed (long* yStrides = yShape.strides)
            fixed (long* xStrides = xShape.strides)
            fixed (long* shape = result.Shape.dimensions)
            {
                kernel(
                    (void*)yAddr,
                    (void*)xAddr,
                    (void*)result.Address,
                    yStrides,
                    xStrides,
                    shape,
                    result.ndim,
                    result.size
                );
            }
        }
    }
}
