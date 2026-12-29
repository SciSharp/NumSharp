using System;
using System.Numerics;
using NumSharp.Fourier;

namespace NumSharp
{
    public static unsafe partial class PocketFFTDriver
    {
        private static bool TryBatch<TS, TIn, TOut>(IBatchedComplexPlan<TS> plan, NDArray source, NDArray destination,
            int axis, int length, long lanes, bool forward, TS factor)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged where TOut : unmanaged
        {
            int width = typeof(TS) == typeof(float) ? FftLaneWidth.Single : FftLaneWidth.Double;
            if (!UseBatched(width, lanes, ComplexBatchBytes(plan)) ||
                !CanScatterInBatch(destination) || !BatchRangeConverted<TS, TIn>(source, factor))
                return false;
            Shape input = source.Shape, output = destination.Shape;
            RunC2CBatched<TS, TIn, TOut>(plan, source, destination, axis, input.NDim, length, input.dimensions[axis],
                input.strides[axis], output.strides[axis], input.strides, output.strides, input.offset, output.offset,
                lanes, forward, factor);
            return true;
        }

        private static bool TryBatch<TS, TIn, TOut>(IBatchedRealPlan<TS> plan, NDArray source, NDArray destination,
            int axis, int length, long lanes, bool forward, TS factor)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged where TOut : unmanaged
        {
            int width = typeof(TS) == typeof(float) ? FftLaneWidth.Single : FftLaneWidth.Double;
            if (!UseBatched(width, lanes, RealBatchBytes(plan)) ||
                !CanScatterInBatch(destination) || !BatchRangeConverted<TS, TIn>(source, factor))
                return false;
            Shape input = source.Shape, output = destination.Shape;
            if (forward)
                RunR2CBatched<TS, TIn, TOut>(plan, source, destination, axis, input.NDim, length, input.dimensions[axis],
                    input.strides[axis], output.strides[axis], input.strides, output.strides, input.offset, output.offset,
                    lanes, factor);
            else
                RunC2RBatched<TS, TIn, TOut>(plan, source, destination, axis, input.NDim, length, input.dimensions[axis],
                    input.strides[axis], output.strides[axis], input.strides, output.strides, input.offset, output.offset,
                    lanes, factor);
            return true;
        }

        // An overlapping supplied view needs the scalar runner's line-major write order.
        private static bool CanScatterInBatch(NDArray destination)
            => destination.Shape.IsContiguous || destination.Shape.IsFContiguous || destination.Shape.IsDensePermutation();

        private static bool BatchRangeConverted<TS, TIn>(NDArray array, TS factor)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged
        {
            if (array.size == 0)
                return true;
            if (!(Math.Abs(double.CreateTruncating(factor)) <= 1e6))
                return false;
            Shape shape = array.Shape;
            TIn* start = (TIn*)array.Address + shape.offset;
            bool dense = shape.IsContiguous || shape.IsFContiguous;
            double limit = typeof(TS) == typeof(float) ? 1e12 : 1e240;
            if (dense && (typeof(TIn) == typeof(float) || typeof(TIn) == typeof(Complex64)))
            {
                long count = shape.size * (typeof(TIn) == typeof(Complex64) ? 2 : 1);
                float* cells = (float*)start;
                long i = 0;
                float bound = (float)Math.Min(limit, float.MaxValue);
                if (Vector.IsHardwareAccelerated)
                {
                    Vector<float> maximum = new(bound);
                    for (; i <= count - Vector<float>.Count; i += Vector<float>.Count)
                        if (!Vector.LessThanOrEqualAll(Vector.Abs(Vector.Load(cells + i)), maximum))
                            return false;
                }
                for (; i < count; i++)
                    if (!(MathF.Abs(cells[i]) <= bound))
                        return false;
                return true;
            }

            long width = dense ? shape.size : shape.dimensions[^1];
            long stride = dense ? 1 : shape.strides[^1];
            for (long row = 0; row < shape.size / width; row++)
            {
                TIn* cell = start;
                long index = row;
                for (int d = shape.NDim - 2; d >= 0; d--)
                {
                    cell += index % shape.dimensions[d] * shape.strides[d];
                    index /= shape.dimensions[d];
                }
                for (long j = 0; j < width; j++, cell += stride)
                {
                    Cmplx value = ReadComplex(cell);
                    if (!(Math.Abs(value.r) <= limit && Math.Abs(value.i) <= limit))
                        return false;
                }
            }
            return true;
        }

        // The batched plans work in the selected loop precision. Read narrow input
        // and write the requested width at the batch boundary, without a full-array cast.
        private static void GatherConvertedComplex<TS, TIn>(FftBatch<TS>.C* buffer, TIn* source, long* offsets,
            int active, int width, long copy, long length, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged
        {
            if (active < width || copy < length)
                new Span<FftBatch<TS>.C>(buffer, (int)length).Clear();
            TS* output = (TS*)buffer;
            for (long point = 0; point < copy; point++)
            {
                TS* real = output + 2 * point * width;
                for (int lane = 0; lane < active; lane++)
                {
                    Cmplx value = ReadComplex(source + offsets[lane] + point * stride);
                    real[lane] = TS.CreateTruncating(value.r);
                    real[width + lane] = TS.CreateTruncating(value.i);
                }
            }
        }

        private static void ScatterConvertedComplex<TS, TOut>(FftBatch<TS>.C* buffer, TOut* destination, long* offsets,
            int active, int width, long length, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TOut : unmanaged
        {
            TS* input = (TS*)buffer;
            for (long point = 0; point < length; point++)
            {
                TS* real = input + 2 * point * width;
                for (int lane = 0; lane < active; lane++)
                    StoreComplex(destination + offsets[lane] + point * stride,
                        double.CreateTruncating(real[lane]), double.CreateTruncating(real[width + lane]));
            }
        }

        private static void GatherConvertedReal<TS, TIn>(Vector<TS>* buffer, TIn* source, long* offsets,
            int active, int width, long copy, long length, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged
        {
            if (active < width || copy < length)
                new Span<Vector<TS>>(buffer, (int)length).Clear();
            TS* output = (TS*)buffer;
            for (long point = 0; point < copy; point++)
            {
                TS* row = output + point * width;
                for (int lane = 0; lane < active; lane++)
                    row[lane] = TS.CreateTruncating(ReadReal(source + offsets[lane] + point * stride));
            }
        }

        private static void ScatterConvertedReal<TS, TOut>(Vector<TS>* buffer, TOut* destination, long* offsets,
            int active, int width, long length, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TOut : unmanaged
        {
            TS* input = (TS*)buffer;
            for (long point = 0; point < length; point++)
            {
                TS* row = input + point * width;
                for (int lane = 0; lane < active; lane++)
                    StoreReal(destination + offsets[lane] + point * stride, double.CreateTruncating(row[lane]));
            }
        }

        private static void GatherConvertedHalfComplex<TS, TIn>(Vector<TS>* buffer, TIn* source, long* offsets,
            int active, int width, long inputLength, long length, long half, long copy, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TIn : unmanaged
        {
            new Span<Vector<TS>>(buffer, (int)length).Clear();
            if (inputLength == 0)
                return;
            TS* output = (TS*)buffer;
            for (int lane = 0; lane < active; lane++)
                output[lane] = TS.CreateTruncating(ReadComplex(source + offsets[lane]).r);
            for (long point = 1; point <= copy; point++)
            {
                TS* real = output + (2 * point - 1) * width;
                for (int lane = 0; lane < active; lane++)
                {
                    Cmplx value = ReadComplex(source + offsets[lane] + point * stride);
                    real[lane] = TS.CreateTruncating(value.r);
                    real[width + lane] = TS.CreateTruncating(value.i);
                }
            }
            if ((length & 1) == 0 && inputLength > half + 1)
            {
                TS* nyquist = output + (length - 1) * width;
                for (int lane = 0; lane < active; lane++)
                    nyquist[lane] = TS.CreateTruncating(ReadComplex(source + offsets[lane] + length / 2 * stride).r);
            }
        }

        private static void ScatterConvertedHalfComplex<TS, TOut>(Vector<TS>* buffer, TOut* destination,
            long* offsets, int active, int width, long length, long half, long stride)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS> where TOut : unmanaged
        {
            TS* input = (TS*)buffer;
            for (int lane = 0; lane < active; lane++)
                StoreComplex(destination + offsets[lane], double.CreateTruncating(input[lane]), 0d);
            for (long point = 1; point <= half; point++)
            {
                TS* real = input + (2 * point - 1) * width;
                for (int lane = 0; lane < active; lane++)
                    StoreComplex(destination + offsets[lane] + point * stride,
                        double.CreateTruncating(real[lane]), double.CreateTruncating(real[width + lane]));
            }
            if ((length & 1) == 0)
            {
                TS* nyquist = input + (length - 1) * width;
                for (int lane = 0; lane < active; lane++)
                    StoreComplex(destination + offsets[lane] + length / 2 * stride,
                        double.CreateTruncating(nyquist[lane]), 0d);
            }
        }
    }
}
