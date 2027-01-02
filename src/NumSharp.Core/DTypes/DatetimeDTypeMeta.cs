using System;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Numerics;
using System.Text;
using NumSharp.Backends.Temporal;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    /// <summary>
    ///     The DType classes of <c>datetime64</c> (<c>np.dtypes.DateTime64DType</c>, type number 21, kind/char
    ///     <c>'M'</c>) and <c>timedelta64</c> (<c>np.dtypes.TimeDelta64DType</c>, 22, <c>'m'</c>) — NumSharp's first
    ///     PARAMETRIC classes: the unit metadata (<see cref="DatetimeMetaData"/>) lives on the descriptor INSTANCE, so
    ///     <c>M8[ns]</c> and <c>M8[s]</c> are two descriptors of one class, and promotion runs
    ///     <see cref="common_instance"/> (the unit GCD) instead of returning a class default.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Each element occupies one signed 64-bit counter. The dtype owns the unit and multiplier.
    ///     </para>
    ///     <para>
    ///     The slots are NumPy's (<c>dtypemeta.c</c>): <c>default_descr</c> hands out a COPY of the generic-unit
    ///     descriptor (NumPy's <c>datetime_and_timedelta_default_descr</c> — which is why <c>np.dtype('M8').isbuiltin</c> is
    ///     0), <c>common_dtype</c> is <c>datetime_common_dtype</c> (datetime absorbs timedelta; then the builtin table,
    ///     which lets timedelta absorb bool and the integers narrower than uint64 and refuses everything else), and
    ///     <c>common_instance</c> is <c>datetime_type_promotion</c> (the metadata GCD, strict about the non-linear
    ///     years/months for timedelta operands and relaxed for datetime ones).
    ///     </para>
    /// </remarks>
    public sealed class DatetimeDTypeMeta : DTypeMeta
    {
        internal DatetimeDTypeMeta(bool isTimedelta)
            : base(isTimedelta ? "TimeDelta64DType" : "DateTime64DType", "numpy.dtypes",
                typeNum: isTimedelta ? 22 : 21, scalarType: isTimedelta ? typeof(TimeDelta64Value) : typeof(DateTime64Value), scalarName: isTimedelta ? "timedelta64" : "datetime64",
                isTimedelta ? NPTypeCode.TimeDelta64 : NPTypeCode.DateTime64, kind: isTimedelta ? 'm' : 'M', typeChar: isTimedelta ? 'm' : 'M', itemSize: 8, alignment: 8,
                DTypeFlags.NPY_DT_LEGACY | DTypeFlags.NPY_DT_PARAMETRIC)
        {
            IsTimedelta = isTimedelta;
        }

        /// <summary>True for <c>timedelta64</c> (a duration), false for <c>datetime64</c> (a moment).</summary>
        public bool IsTimedelta { get; }

        internal override unsafe void setitem(DType descr, object value, byte* item, IArraySlice buffer)
        {
            DatetimeMetaData units = descr.DatetimeMetadata.Value;
            long ticks = value switch
            {
                null => TemporalCalendar.NaT,
                DateTime64Value date => date.Ticks,
                TimeDelta64Value delta => delta.Ticks,
                string text => ParseTicks(text.AsSpan(), units),
                byte[] bytes => ParseTicks(Encoding.ASCII.GetString(bytes).AsSpan(), units),
                char letter => ParseTicks(new ReadOnlySpan<char>(in letter), units),
                bool flag => IntegerTicks(flag ? 1 : 0, units),
                sbyte integer => IntegerTicks(integer, units),
                byte integer => IntegerTicks(integer, units),
                short integer => IntegerTicks(integer, units),
                ushort integer => IntegerTicks(integer, units),
                int integer => IntegerTicks(integer, units),
                uint integer => IntegerTicks(integer, units),
                long integer => IntegerTicks(integer, units),
                ulong integer when integer <= long.MaxValue => IntegerTicks((long)integer, units),
                BigInteger integer when integer >= long.MinValue && integer <= long.MaxValue => IntegerTicks((long)integer, units),
                ulong or BigInteger => throw new OverflowError("int too big to convert"),
                _ => throw new ValueError(IsTimedelta ? "Could not convert object to NumPy timedelta" : "Could not convert object to NumPy datetime"),
            };
            Unsafe.WriteUnaligned(item, descr.isnative ? ticks : BinaryPrimitives.ReverseEndianness(ticks));
        }

        internal override unsafe object getitem(DType descr, byte* item, IArraySlice buffer)
        {
            long ticks = Unsafe.ReadUnaligned<long>(item);
            if (!descr.isnative)
                ticks = BinaryPrimitives.ReverseEndianness(ticks);
            return IsTimedelta ? (object)new TimeDelta64Value(ticks) : new DateTime64Value(ticks);
        }

        internal override unsafe void copyswapn(DType descr, byte* dst, long dstride, byte* src, long sstride, long n, bool swap)
            => DTypeRegistry.Int64.copyswapn(DType.Int64, dst, dstride, src, sstride, n, swap);

        internal override unsafe bool nonzero(DType descr, byte* item) => Unsafe.ReadUnaligned<long>(item) != 0;

        internal long ParseTicks(ReadOnlySpan<char> text, DatetimeMetaData units)
            => IsTimedelta ? TemporalText.ParseDuration(text) : TemporalText.ParseDate(text).ToTicks(units);

        private long IntegerTicks(long value, DatetimeMetaData units)
        {
            if (!IsTimedelta && units.IsGeneric)
                throw new ValueError("Converting an integer to a NumPy datetime requires a specified unit");
            return value;
        }

        /// <summary>NumPy's <c>create_datetime_dtype</c>: a native descriptor of this class carrying <paramref name="meta"/>.</summary>
        /// <param name="meta">The unit and multiplier the descriptor carries.</param>
        /// <returns>A fresh native descriptor (<c>isbuiltin == 0</c>, as every NumPy datetime descriptor).</returns>
        public DType Descr(DatetimeMetaData meta) => new DType(this, DType.NPY_NATIVE, meta);

        /// <summary>NumPy's <c>create_datetime_dtype_with_unit</c>: a native descriptor with unit <paramref name="unit"/> and multiplier 1.</summary>
        /// <param name="unit">The unit.</param>
        /// <returns>A fresh native descriptor.</returns>
        public DType Descr(NPY_DATETIMEUNIT unit) => Descr(new DatetimeMetaData(unit, 1));

        /// <summary>NumPy's <c>datetime_and_timedelta_default_descr</c>: a fresh generic-unit descriptor (NumPy copies the singleton, so <c>np.dtype('M8').isbuiltin</c> is 0).</summary>
        /// <returns>A fresh native generic-unit descriptor.</returns>
        public override DType default_descr() => Descr(DatetimeMetaData.Generic);

        /// <summary>
        ///     NumPy's <c>ensure_native_byteorder</c> (the datetime pair shares the legacy slot): the descriptor itself when
        ///     native, else a native copy keeping its unit and metadata.
        /// </summary>
        /// <param name="descr">A descriptor of THIS class.</param>
        /// <returns><paramref name="descr"/> when native, else a fresh copy with byte order <c>'='</c>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="descr"/> is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="descr"/> belongs to another class.</exception>
        public override DType ensure_canonical(DType descr)
        {
            if (descr == null)
                throw new ArgumentNullException(nameof(descr));
            if (!ReferenceEquals(descr.Meta, this))
                throw new ArgumentException($"{descr.ToString(true)} is not an instance of {this}", nameof(descr));
            return descr.isnative ? descr : descr.WithByteOrder(DType.NPY_NATIVE);
        }

        /// <summary>NumPy's <c>datetime_common_dtype</c>: datetime absorbs timedelta; otherwise the builtin rule.</summary>
        /// <param name="other">The other operand's class.</param>
        /// <returns>The common class, or null (NotImplemented) when the builtin rule defers to <paramref name="other"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
        public override DTypeMeta common_dtype(DTypeMeta other)
        {
            if (other == null)
                throw new ArgumentNullException(nameof(other));
            /*
             * Timedelta/datetime shouldn't actually promote at all.  That they
             * currently do means that we need additional hacks in the comparison
             * type resolver.  For comparisons we have to make sure we reject it
             * nicely in order to return an array of True/False values.
             */
            if (!IsTimedelta && other is DatetimeDTypeMeta o && o.IsTimedelta)
                return this;
            return DTypePromotion.DefaultBuiltinCommonDType(this, other);
        }

        /// <summary>
        ///     NumPy's <c>datetime_type_promotion</c>: the result is <c>datetime64</c> if either operand is one, else
        ///     <c>timedelta64</c>, with the metadata GCD — strict about years/months for a timedelta operand, relaxed for
        ///     a datetime one. (By the time this runs, <see cref="DTypePromotion.PromoteTypes"/> has already cast both
        ///     operands to THIS class — a timedelta cast to datetime keeps its unit but loses the strictness, which is why
        ///     <c>promote_types('m8[Y]', 'M8[D]')</c> is <c>M8[D]</c> while <c>promote_types('m8[Y]', 'm8[D]')</c> raises.)
        /// </summary>
        /// <param name="descr1">The first descriptor, a datetime64 or timedelta64 one.</param>
        /// <param name="descr2">The second descriptor, a datetime64 or timedelta64 one.</param>
        /// <returns>A fresh native descriptor carrying the unit GCD.</returns>
        /// <exception cref="ArgumentNullException">Either descriptor is null.</exception>
        /// <exception cref="TypeError">
        ///     Either descriptor is not a datetime64 / timedelta64 one, or the units have no common divisor (a timedelta
        ///     years/months unit against a time unit: NumPy's "Cannot get a common metadata divisor …" text).
        /// </exception>
        /// <exception cref="OverflowError">The common divisor overflows (NumPy's "Integer overflow getting a common metadata divisor …").</exception>
        public override DType common_instance(DType descr1, DType descr2)
        {
            if (descr1 == null) throw new ArgumentNullException(nameof(descr1));
            if (descr2 == null) throw new ArgumentNullException(nameof(descr2));
            if (descr1.Meta is not DatetimeDTypeMeta m1 || descr2.Meta is not DatetimeDTypeMeta m2)
                throw new TypeError($"cannot promote {descr1.ToString(true)} and {descr2.ToString(true)} as datetime metadata");

            bool isDatetime = !m1.IsTimedelta || !m2.IsTimedelta;
            var target = isDatetime ? DTypeRegistry.DateTime64 : DTypeRegistry.TimeDelta64;
            var gcd = DatetimeMetaData.GreatestCommonDivisor(descr1.DatetimeMetadata.Value, descr2.DatetimeMetadata.Value,
                strictWithNonlinearUnits1: m1.IsTimedelta, strictWithNonlinearUnits2: m2.IsTimedelta);
            return target.Descr(gcd);
        }
    }
}
