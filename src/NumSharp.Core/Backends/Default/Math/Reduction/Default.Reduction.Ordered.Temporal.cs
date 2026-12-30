using System;
using NumSharp.Backends.Temporal;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private const string DeltaSubtractionOverflow = "Overflow in timedelta64 - timedelta64 subtraction";

        [ThreadStatic] private static bool s_deltaSubtractOverflow;

        [NDScopedCovered]
        private unsafe NDArray ExecuteTemporalSubtract(OrderedFold fold, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts)
        {
            if (starts is not null)
                return RunReduceAt<long>(fold.Input, starts, fold.Axis, fold.Loop, fold.Output, null,
                    &TrySubtractTemporalRun, static () => new OverflowError(DeltaSubtractionOverflow));
            if (iterator is null)
            {
                if (fold.Axis < 0)
                    return ExecuteOrderedFold<long, SubtractTemporalFold>(fold, null, null, skip, null);
                RunTemporalScan<SubtractTemporalFold>(fold.Input, fold.Output, fold.Axis, orderMatters: false, deferOverflow: true);
                return fold.Output;
            }

            // A failing NumPy inner loop stops that run. The outer iterator can visit
            // subsequent runs before returning the Python OverflowError.
            bool previous = s_deltaSubtractOverflow;
            s_deltaSubtractOverflow = false;
            try
            {
                RunOrderedReduction(fold, iterator, mask, skip, new NumPyReduceIterator.Loop<long, long>(null, &SubtractTemporalRun));
                if (s_deltaSubtractOverflow)
                    throw new OverflowError(DeltaSubtractionOverflow);
                return fold.Output;
            }
            finally
            {
                s_deltaSubtractOverflow = previous;
            }
        }

        private static unsafe void SubtractTemporalRun(long* output, long outputStride, long* input, long inputStride, long count)
        {
            if (outputStride == 0)
            {
                s_deltaSubtractOverflow |= !TrySubtractTemporalRun(output, input, inputStride, count);
                return;
            }
            for (long i = 0; i < count; i++)
            {
                if (!TrySubtractTemporal(*output, *input, out long difference))
                {
                    s_deltaSubtractOverflow = true;
                    return;
                }
                *output = difference;
                output += outputStride;
                input += inputStride;
            }
        }

        private static unsafe bool TrySubtractTemporalRun(long* output, long* input, long stride, long count)
        {
            long accumulator = *output;
            for (long i = 0; i < count; i++)
            {
                if (!TrySubtractTemporal(accumulator, *input, out long difference))
                {
                    *output = accumulator;
                    return false;
                }
                accumulator = difference;
                input += stride;
            }
            *output = accumulator;
            return true;
        }

        private static bool TrySubtractTemporal(long left, long right, out long difference)
        {
            if (left == TemporalCalendar.NaT || right == TemporalCalendar.NaT)
            {
                difference = TemporalCalendar.NaT;
                return true;
            }
            difference = unchecked(left - right);
            return ((left ^ right) & (left ^ difference)) >= 0 && difference != TemporalCalendar.NaT;
        }

        private readonly struct SubtractTemporalFold : ISequentialNanRule<long>
        {
            public static long Fold(long left, long right)
                => TrySubtractTemporal(left, right, out long difference) ? difference : throw new OverflowError(DeltaSubtractionOverflow);
        }

        private readonly struct RemainderTemporalFold : ISequentialNanRule<long>
        {
            public static long Fold(long left, long right)
                => left == TemporalCalendar.NaT || right == TemporalCalendar.NaT || right == 0
                    ? TemporalCalendar.NaT : NDDivision.RemInt64(left, right);
        }

        private readonly struct DivideTemporalFold : ISequentialNanRule<long>
        {
            public static long Fold(long left, long right)
                => left == TemporalCalendar.NaT || right == 0 ? TemporalCalendar.NaT : left / right;
        }

        private readonly struct DivideTemporalDoubleFold : ISequentialNanRule<long>
        {
            public static long Fold(long left, long right)
            {
                if (left == TemporalCalendar.NaT)
                    return TemporalCalendar.NaT;
                double value = left / BitConverter.Int64BitsToDouble(right);
                return value >= long.MinValue && value < 0x8000_0000_0000_0000UL ? unchecked((long)value) : TemporalCalendar.NaT;
            }
        }
    }
}
