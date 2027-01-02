using System;
using System.Numerics;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private const string NegativeIntegerPower = "Integers to negative integer powers are not allowed.";

        [ThreadStatic] private static bool s_negativePower;

        [NDScopedCovered]
        private unsafe NDArray ExecuteIntegerPower<T>(OrderedFold fold, NumPyReduceIterator iterator, NDArray mask,
            long skip, NDArray starts) where T : unmanaged, IBinaryInteger<T>
        {
            if (starts is not null)
                return RunReduceAt<T>(fold.Input, starts, fold.Axis, fold.Loop, fold.Output, null,
                    &TryPowerRun<T>, static () => new ValueError(NegativeIntegerPower));
            if (iterator is null && fold.Axis < 0)
                return ExecuteOrderedFold<T, PowerIntegerFold<T>>(fold, null, null, skip, null);

            bool previous = s_negativePower;
            s_negativePower = false;
            try
            {
                if (iterator is null)
                    NDAxisIter.ExecuteSameType<T, IntegerPowerScan<T>>(fold.Input.Storage, fold.Output.Storage, fold.Axis);
                else
                    RunOrderedReduction(fold, iterator, mask, skip, new NumPyReduceIterator.Loop<T, T>(null, &IntegerPowerRun<T>));
                if (s_negativePower)
                    throw new ValueError(NegativeIntegerPower);
                return fold.Output;
            }
            finally
            {
                s_negativePower = previous;
            }
        }

        private static unsafe bool TryPowerRun<T>(T* output, T* source, long stride, long count)
            where T : unmanaged, IBinaryInteger<T>
        {
            T accumulator = *output;
            for (long i = 0; i < count; i++, source += stride)
            {
                T exponent = *source;
                if (T.IsNegative(exponent))
                {
                    *output = accumulator;
                    return false;
                }
                accumulator = PowerIntegerFold<T>.Power(accumulator, exponent);
            }
            *output = accumulator;
            return true;
        }

        private static unsafe void IntegerPowerRun<T>(T* output, long outputStride, T* source, long sourceStride, long count)
            where T : unmanaged, IBinaryInteger<T>
        {
            if (outputStride == 0)
            {
                s_negativePower |= !TryPowerRun(output, source, sourceStride, count);
                return;
            }
            for (long i = 0; i < count; i++, output += outputStride, source += sourceStride)
            {
                T exponent = *source;
                if (T.IsNegative(exponent))
                {
                    s_negativePower = true;
                    return;
                }
                *output = PowerIntegerFold<T>.Power(*output, exponent);
            }
        }

        private readonly unsafe struct IntegerPowerScan<T> : INDAxisSameTypeKernel<T> where T : unmanaged, IBinaryInteger<T>
        {
            public static void Execute(T* source, T* output, long sourceStride, long outputStride, long length)
            {
                T accumulator = *source;
                *output = accumulator;
                for (long i = 1; i < length; i++)
                {
                    source += sourceStride;
                    output += outputStride;
                    T exponent = *source;
                    if (T.IsNegative(exponent))
                    {
                        s_negativePower = true;
                        return;
                    }
                    accumulator = PowerIntegerFold<T>.Power(accumulator, exponent);
                    *output = accumulator;
                }
            }
        }
    }
}
