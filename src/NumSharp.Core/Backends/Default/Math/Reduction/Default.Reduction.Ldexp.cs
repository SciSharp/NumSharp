using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static FloatingPointStatus ExecuteLdexpReduction(OrderedFold fold, NumPyReduceIterator iterator, NDArray mask, long skip)
            => fold.Operand.typecode == NPTypeCode.Int32
                ? ExecuteLdexpReduction<int>(fold, iterator, mask, skip)
                : ExecuteLdexpReduction<long>(fold, iterator, mask, skip);

        private static FloatingPointStatus ExecuteLdexpReduction<TExponent>(OrderedFold fold, NumPyReduceIterator iterator,
            NDArray mask, long skip)
            where TExponent : unmanaged, IBinaryInteger<TExponent>
            => fold.Loop.typecode switch
            {
                NPTypeCode.Half => ExecuteLdexpReduction<Half, TExponent>(fold, iterator, mask, skip),
                NPTypeCode.Single => ExecuteLdexpReduction<float, TExponent>(fold, iterator, mask, skip),
                _ => ExecuteLdexpReduction<double, TExponent>(fold, iterator, mask, skip)
            };

        private static unsafe FloatingPointStatus ExecuteLdexpReduction<T, TExponent>(OrderedFold fold,
            NumPyReduceIterator iterator, NDArray mask, long skip)
            where T : unmanaged, IFloatingPointIeee754<T>
            where TExponent : unmanaged, IBinaryInteger<TExponent>
        {
            FloatingPointErrors.State errors = FloatingPointErrors.Active;
            FloatingPointStatus needed = errors?.Needed ?? FloatingPointStatus.None;
            if (needed == FloatingPointStatus.None)
            {
                NumPyReduceIterator.Loop<T, TExponent> loop = new(&LdexpReduce<T, TExponent, UncheckedLdexp>,
                    &LdexpBinary<T, TExponent, UncheckedLdexp>);
                RunOrderedReduction(fold, iterator, mask, skip, loop);
                return FloatingPointStatus.None;
            }

            LdexpStatus previous = CheckedLdexp.Current;
            FloatingPointStatus status;
            CheckedLdexp.Current = new LdexpStatus(fold.Output.typecode, needed);
            try
            {
                NumPyReduceIterator.Loop<T, TExponent> loop = new(&LdexpReduce<T, TExponent, CheckedLdexp>,
                    &LdexpBinary<T, TExponent, CheckedLdexp>);
                RunOrderedReduction(fold, iterator, mask, skip, loop, ScanLdexpOutputCast<T>);
                status = CheckedLdexp.Current.Status;
            }
            finally
            {
                CheckedLdexp.Current = previous;
            }
            return status & needed;
        }

        private static unsafe void ScanLdexpOutputCast<T>(byte* source, long stride, long count)
            where T : unmanaged, INumberBase<T>
        {
            ref LdexpStatus state = ref CheckedLdexp.Current;
            for (long i = 0; i < count && (state.Status & state.Needed) != state.Needed; i++)
                state.Status |= FloatingPointErrors.LdexpOutputCast(Unsafe.ReadUnaligned<T>(source + i * stride), state.Destination);
        }

        private static unsafe void ReportLdexpCast(NDArray input, NDArray output)
        {
            FloatingPointErrors.State errors = FloatingPointErrors.Active;
            FloatingPointStatus needed = errors?.Needed ?? FloatingPointStatus.None;
            NPTypeCode from = input.typecode, to = output.typecode;
            if (needed == FloatingPointStatus.None || from == to || output.size == 0 ||
                input.dtype.kind != 'f' && to != NPTypeCode.Half)
                return;

            NDInnerLoopFunc scan = from switch
            {
                NPTypeCode.Half => ReadLdexpCast<Half>,
                NPTypeCode.Single => ReadLdexpCast<float>,
                NPTypeCode.Double => ReadLdexpCast<double>,
                NPTypeCode.Int32 => ReadLdexpCast<int>,
                NPTypeCode.UInt32 => ReadLdexpCast<uint>,
                NPTypeCode.Int64 => ReadLdexpCast<long>,
                _ => null // The other exponent lanes fit in Half or cannot select an ldexp loop.
            };
            if (scan is null)
                return;

            using NDIterRef iterator = NDIterRef.AdvancedNew(1, [input],
                NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.ZEROSIZE_OK | NDIterGlobalFlags.BUFFERED,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_EQUIV_CASTING, [NDIterPerOpFlags.READONLY],
                opDescrs: [input.dtype.Meta.ensure_canonical(input.dtype)]);
            LdexpStatus previous = CheckedLdexp.Current;
            CheckedLdexp.Current = new LdexpStatus(output.typecode, needed);
            FloatingPointStatus status;
            try
            {
                iterator.ForEach(scan);
                status = CheckedLdexp.Current.Status;
            }
            finally
            {
                CheckedLdexp.Current = previous;
            }
            if ((status & needed) != FloatingPointStatus.None)
                errors.Report("cast", status);
        }

        private static unsafe void ReadLdexpCast<T>(void** p, long* strides, long count, void* aux)
            where T : unmanaged, INumberBase<T>
            => ScanLdexpOutputCast<T>((byte*)p[0], strides[0], count);

        private static unsafe T LdexpReduce<T, TExponent, TStatus>(T value, TExponent* exponent, long stride, long count)
            where T : unmanaged, IFloatingPointIeee754<T>
            where TExponent : unmanaged, IBinaryInteger<TExponent>
            where TStatus : struct, ILdexpStatus
        {
            for (long i = 0; i < count; i++)
                value = LdexpStep<T, TStatus>(value, long.CreateTruncating(exponent[i * stride]));
            return value;
        }

        private static unsafe void LdexpBinary<T, TExponent, TStatus>(T* output, long outputStride,
            TExponent* exponent, long inputStride, long count)
            where T : unmanaged, IFloatingPointIeee754<T>
            where TExponent : unmanaged, IBinaryInteger<TExponent>
            where TStatus : struct, ILdexpStatus
        {
            for (long i = 0; i < count; i++)
            {
                T* cell = output + i * outputStride;
                *cell = LdexpStep<T, TStatus>(*cell, long.CreateTruncating(exponent[i * inputStride]));
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T LdexpStep<T, TStatus>(T input, long exponent)
            where T : unmanaged, IFloatingPointIeee754<T> where TStatus : struct, ILdexpStatus
        {
            T result = T.ScaleB(input, DirectILKernelGenerator.ClampExp(exponent));
            TStatus.Record(input, exponent, result);
            return result;
        }

        private interface ILdexpStatus
        {
            static abstract void Record<T>(T input, long exponent, T result) where T : unmanaged, IFloatingPointIeee754<T>;
        }

        private readonly struct UncheckedLdexp : ILdexpStatus
        {
            public static void Record<T>(T input, long exponent, T result) where T : unmanaged, IFloatingPointIeee754<T> { }
        }

        private readonly struct CheckedLdexp : ILdexpStatus
        {
            // Set and restored only during synchronous reduction; user callbacks run afterward.
            [ThreadStatic] internal static LdexpStatus Current;

            public static void Record<T>(T input, long exponent, T result) where T : unmanaged, IFloatingPointIeee754<T>
            {
                ref LdexpStatus state = ref Current;
                if ((state.Status & state.Needed) != state.Needed)
                    state.Status |= FloatingPointErrors.Ldexp(input, exponent, result);
            }
        }
    }
}
