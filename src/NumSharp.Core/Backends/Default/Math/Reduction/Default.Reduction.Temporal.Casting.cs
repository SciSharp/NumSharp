using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Temporal;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static void ValidateTemporalReductionCast(DType source, DType destination)
        {
            // The legacy datetime-to-timedelta transfer takes the date's raw count,
            // even when its destination has generic units.
            if (source.DatetimeMetadata is { IsGeneric: false } && destination?.DatetimeMetadata is { IsGeneric: true }
                && (source.kind != 'M' || destination.kind != 'm'))
                throw new ValueError("Cannot convert from specific units to generic units in NumPy datetimes or timedeltas");
        }

        private readonly struct TemporalReductionCast
        {
            private readonly TemporalCasting.UnitConversion _units;
            private readonly NPTypeCode _source;
            private readonly NPTypeCode _destination;

            internal TemporalReductionCast(DType source, DType destination)
            {
                bool fromTime = IsTemporal(source);
                bool toTime = IsTemporal(destination);
                ValidateTemporalReductionCast(source, destination);
                _units = fromTime && toTime && source.Meta == destination.Meta &&
                    source.DatetimeMetadata != destination.DatetimeMetadata && !source.DatetimeMetadata.Value.IsGeneric
                    ? new TemporalCasting.UnitConversion(source, destination) : default;
                _source = fromTime ? NPTypeCode.Int64 : source.typecode;
                _destination = toTime ? NPTypeCode.Int64 : destination.typecode;
            }

            internal unsafe void Run(byte* src, long sstep, byte* dst, long dstep, long count)
            {
                if (_source == NPTypeCode.Int64 && _destination == NPTypeCode.Int64)
                {
                    for (long i = 0; i < count; i++)
                    {
                        long ticks = Unsafe.ReadUnaligned<long>(src);
                        Unsafe.WriteUnaligned(dst, _units.Convert(ticks));
                        src += sstep;
                        dst += dstep;
                    }
                    return;
                }

                // A temporal descriptor occupies a native signed 64-bit storage lane.
                for (long i = 0; i < count; i++)
                {
                    NDIterCasting.ConvertValue(src, dst, _source, _destination);
                    src += sstep;
                    dst += dstep;
                }
            }
        }
    }
}
