using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using NumSharp.Backends.Temporal;

namespace NumSharp.Backends.Iteration
{
    // Shares immutable dtype transfers between copies of a buffered iterator.
    internal sealed class NDIterTemporalContext
    {
        private readonly (TemporalCasting.UnitConversion Read, TemporalCasting.UnitConversion Write)[] _conversions;

        private NDIterTemporalContext(int operands)
            => _conversions = new (TemporalCasting.UnitConversion, TemporalCasting.UnitConversion)[operands];

        internal static unsafe void AttachIfNeeded(ref NDIterState state, NDArray[] operands, DType[] descriptors)
        {
            NDIterTemporalContext context = null;
            for (int i = 0; i < state.NOp; i++)
            {
                DType from = operands[i].dtype;
                DType to = descriptors[i];
                NDIterOpFlags flags = state.GetOpFlags(i);
                if ((flags & NDIterOpFlags.CAST) == 0 || from.Meta is not DatetimeDTypeMeta
                    || from.Meta != to.Meta || from.DatetimeMetadata == to.DatetimeMetadata)
                    continue;
                context ??= new NDIterTemporalContext(state.NOp);
                if ((flags & NDIterOpFlags.READ) != 0)
                    context._conversions[i].Read = new TemporalCasting.UnitConversion(from, to);
                if ((flags & NDIterOpFlags.WRITE) != 0)
                    context._conversions[i].Write = new TemporalCasting.UnitConversion(to, from);
            }

            if (context is not null)
                state.TemporalContext = GCHandle.ToIntPtr(GCHandle.Alloc(context));
        }

        internal static void Copy(ref NDIterState source, ref NDIterState target)
        {
            if (source.TemporalContext != IntPtr.Zero)
                target.TemporalContext = GCHandle.ToIntPtr(GCHandle.Alloc(GCHandle.FromIntPtr(source.TemporalContext).Target));
        }

        internal static void Detach(ref NDIterState state)
        {
            if (state.TemporalContext == IntPtr.Zero)
                return;
            GCHandle.FromIntPtr(state.TemporalContext).Free();
            state.TemporalContext = IntPtr.Zero;
        }

        internal static unsafe bool Transfer(ref NDIterState state, int op, byte* array, long arrayStep,
            byte* buffer, long bufferStep, long count, bool toBuffer, byte* mask, long maskStep)
        {
            if (state.TemporalContext == IntPtr.Zero)
                return false;
            NDIterTemporalContext context = (NDIterTemporalContext)GCHandle.FromIntPtr(state.TemporalContext).Target!;
            ref readonly TemporalCasting.UnitConversion conversion = ref (toBuffer
                ? ref context._conversions[op].Read : ref context._conversions[op].Write);
            if (conversion.IsIdentity)
                return false;

            byte* src = toBuffer ? array : buffer;
            byte* dst = toBuffer ? buffer : array;
            long sourceStep = toBuffer ? arrayStep : bufferStep;
            long destinationStep = toBuffer ? bufferStep : arrayStep;
            for (long i = 0; i < count; i++)
            {
                if (mask == null || mask[i * maskStep] != 0)
                {
                    long ticks = Unsafe.ReadUnaligned<long>(src + i * sourceStep);
                    Unsafe.WriteUnaligned(dst + i * destinationStep, conversion.Convert(ticks));
                }
            }
            return true;
        }
    }
}
