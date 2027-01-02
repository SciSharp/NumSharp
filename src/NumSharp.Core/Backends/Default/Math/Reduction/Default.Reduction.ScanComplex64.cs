using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDAnchored]
        private static unsafe bool TryWriteComplex64Scan<TRule>(NDArray input, int? axis, DType loop, NDArray output)
            where TRule : struct, ISequentialNanRule<Complex64>
        {
            if (loop != DType.Complex64 || output?.dtype != loop || input.ndim == 0 || !output.Storage.IsDataAligned)
                return false;

            Shape source = input.Shape;
            Shape destination = output.Shape;
            if (!destination.IsContiguous && !destination.IsFContiguous &&
                NDMemOverlap.SolveMayHaveInternalOverlap(output, maxWork: 1) != MemOverlap.No)
                return false;
            if (axis is null
                ? output.ndim != 1 || output.size != input.size
                : !SameDimensions(source, destination))
                return false;

            bool flatCopy = axis is null && input.ndim > 1 && !source.IsContiguous;
            bool copy = flatCopy || input.dtype != loop || !input.Storage.IsDataAligned;
            if (!copy && !NDMemOverlap.IsElementwiseAlias(input, output) &&
                NDMemOverlap.SolveMayShareMemory(output, input, maxWork: 1) != MemOverlap.No)
                return false;

            int normalized = axis.HasValue ? Shape.check_and_adjust_axis(input.ndim, axis.Value) : 0;
            NumSharpException.ThrowIfNotWriteable(destination, "output array");
            if (input.size == 0)
                return true;
            using NDArray converted = !copy ? null : flatCopy
                ? NDIter.CopyAs(NPTypeCode.Complex64, input, 'C')
                : CastInUfuncLayout(input, NPTypeCode.Complex64);
            NDArray operand = converted ?? input;
            if (axis is null || input.ndim == 1)
            {
                Complex64* src = (Complex64*)operand.Address + operand.Shape.offset;
                Complex64* dst = (Complex64*)output.Address + destination.offset;
                long stride = operand.ndim == 1 ? operand.Shape.strides[0] : 1;
                Complex64ScanLine<TRule>.Execute(src, dst, stride, destination.strides[0], input.size);
            }
            else
            {
                NDAxisIter.ExecuteSameType<Complex64, Complex64ScanLine<TRule>>(operand.Storage, output.Storage, normalized);
            }
            return true;
        }

        [NDAnchored]
        private unsafe NDArray ScanComplex64<TRule>(NDArray input, int? axis)
            where TRule : struct, ISequentialNanRule<Complex64>
        {
            Shape shape = input.Shape;
            if (axis is null || input.ndim == 1)
            {
                bool direct = input.dtype == DType.Complex64 && input.Storage.IsDataAligned &&
                    (input.ndim == 1 || shape.IsContiguous);
                // For a non-contiguous flatten or cast, fill the destination in C order,
                // then scan it in place. There is no second array-sized buffer.
                NDArray result = direct
                    ? NewArray(NPTypeCode.Complex64, Shape.Vector(input.size), false)
                    : NDIter.CopyAs(NPTypeCode.Complex64, input, 'C');
                try
                {
                    if (result.ndim != 1)
                        result.Storage.Reshape(Shape.Vector(input.size));
                    Complex64* output = (Complex64*)result.Address;
                    Complex64* source = direct ? (Complex64*)input.Address + shape.offset : output;
                    long stride = direct && input.ndim == 1 ? shape.strides[0] : 1;
                    Complex64ScanLine<TRule>.Execute(source, output, stride, 1, input.size);
                    return result;
                }
                catch
                {
                    result.Dispose();
                    throw;
                }
            }

            using NDArray converted = input.dtype == DType.Complex64 && input.Storage.IsDataAligned
                ? null : CastInUfuncLayout(input, NPTypeCode.Complex64);
            NDArray destination = NewArray(NPTypeCode.Complex64, AccumulateOutputLayout(shape), false);
            try
            {
                NDAxisIter.ExecuteSameType<Complex64, Complex64ScanLine<TRule>>(
                    (converted ?? input).Storage, destination.Storage, axis.Value);
                return destination;
            }
            catch
            {
                destination.Dispose();
                throw;
            }
        }

        private readonly struct Complex64ScanLine<TRule> : INDAxisSameTypeKernel<Complex64>
            where TRule : struct, ISequentialNanRule<Complex64>
        {
            public static unsafe void Execute(Complex64* src, Complex64* dst, long sourceStride, long destinationStride, long length)
            {
                // With two cells NumPy copies the first value and calls the binary loop
                // for just one output. Longer scans overlap on the running operand and
                // take the scalar loop, whose FMA and NaN operands differ.
                if (length != 2)
                {
                    SequentialScan<Complex64, TRule>.Execute(src, dst, sourceStride, destinationStride, length);
                    return;
                }

                *dst = *src;
                if (typeof(TRule) == typeof(Complex64AddScan))
                {
                    Complex64 next = src[sourceStride];
                    dst[destinationStride] = destinationStride == 1 && sourceStride is 0 or 1
                        ? NDComplexMath.Add64(*dst, next, preferRightNaN: true)
                        : NDComplexMath.Add64Scalar(*dst, next);
                    return;
                }

                void** operands = stackalloc void*[3] { dst, src + sourceStride, dst + destinationStride };
                long outputStep = destinationStride * sizeof(Complex64);
                long* strides = stackalloc long[3] { outputStep, sourceStride * sizeof(Complex64), outputStep };
                RunComplex64Chunk<Complex64Multiply>(operands, strides, 1, null);
            }
        }

        private readonly struct Complex64AddScan : ISequentialNanRule<Complex64>
        {
            public static Complex64 Fold(Complex64 running, Complex64 next)
                => NDComplexMath.Add64Scalar(running, next);
        }

        private readonly struct Complex64MultiplyScan : ISequentialNanRule<Complex64>
        {
            public static Complex64 Fold(Complex64 running, Complex64 next)
                => NDComplexMath.Multiply64Scalar(running, next);
        }
    }
}
