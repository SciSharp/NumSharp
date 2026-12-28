using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends;

namespace NumSharp.Utilities
{
    /// <summary>
    ///     Provides various methods related to <see cref="System.Convert"/>.
    /// </summary>
    public static partial class Converts
    {
        /// <summary>
        /// Creates a converter function that handles all types including Half, Complex, and SByte.
        /// Used as fallback when explicit type pair not found in FindConverter.
        /// Uses NumPy-compatible wrapping behavior for integer overflow (no exceptions).
        /// </summary>
        /// <typeparam name="TIn">The source type.</typeparam>
        /// <typeparam name="TOut">The target type.</typeparam>
        /// <returns>The converter.</returns>
        /// <remarks>
        ///     A <see cref="string"/> source (NumPy's Python <c>str</c>) converts through <see cref="ChangeType(object, NPTypeCode)"/>,
        ///     which parses it with NumPy's text rules: CPython's <c>int()</c> / <c>float()</c> / <c>complex()</c> grammar and
        ///     NumPy's packing check, so <c>"1.5"</c> into an integer raises <see cref="ValueError"/> and <c>"300"</c> into a
        ///     byte raises <see cref="OverflowException"/>. It must not reach <see cref="CreateIntegerConverter{TIn,TOut,TIntermediate}"/>,
        ///     whose <see cref="IConvertible.ToDouble"/> step would parse the text with the CURRENT culture and truncate it.
        ///     A <see cref="string"/> target is NumPy's <c>str()</c> of the value (<see cref="CreateDefaultConverter{TIn,TOut}"/>).
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        internal static Func<TIn, TOut> CreateFallbackConverter<TIn, TOut>()
        {
            var toutCode = InfoOf<TOut>.NPTypeCode;
            var tinCode = InfoOf<TIn>.NPTypeCode;

            if (tinCode == NPTypeCode.Complex64 || toutCode == NPTypeCode.Complex64)
                return value => (TOut)ChangeType(value, toutCode);

            // A Python str source: NumPy's text parse for every target (see remarks).
            if (tinCode == NPTypeCode.String)
                return @in => (TOut)ChangeType((object)@in, toutCode);

            // Special handling for Half output (doesn't implement IConvertible).
            // Route through Converts.ToDouble(object) which handles char and Half/Complex.
            if (toutCode == NPTypeCode.Half)
            {
                return @in => (TOut)(object)Converts.ToHalf((object)@in);
            }

            // Special handling for Complex output (doesn't implement IConvertible).
            if (toutCode == NPTypeCode.Complex)
            {
                return @in => (TOut)(object)Converts.ToComplex((object)@in);
            }

            // For integer output types, use Converts.ToXxx with unchecked wrapping (NumPy parity)
            // This handles SByte, Byte, Int16, UInt16, Int32, UInt32, Int64, UInt64, Char
            return toutCode switch
            {
                NPTypeCode.SByte => CreateIntegerConverter<TIn, TOut, sbyte>(tinCode, Converts.ToSByte, Converts.ToSByte, Converts.ToSByte),
                NPTypeCode.Byte => CreateIntegerConverter<TIn, TOut, byte>(tinCode, Converts.ToByte, Converts.ToByte, Converts.ToByte),
                NPTypeCode.Int16 => CreateIntegerConverter<TIn, TOut, short>(tinCode, Converts.ToInt16, Converts.ToInt16, Converts.ToInt16),
                NPTypeCode.UInt16 => CreateIntegerConverter<TIn, TOut, ushort>(tinCode, Converts.ToUInt16, Converts.ToUInt16, Converts.ToUInt16),
                NPTypeCode.Int32 => CreateIntegerConverter<TIn, TOut, int>(tinCode, Converts.ToInt32, Converts.ToInt32, Converts.ToInt32),
                NPTypeCode.UInt32 => CreateIntegerConverter<TIn, TOut, uint>(tinCode, Converts.ToUInt32, Converts.ToUInt32, Converts.ToUInt32),
                NPTypeCode.Int64 => CreateIntegerConverter<TIn, TOut, long>(tinCode, Converts.ToInt64, Converts.ToInt64, Converts.ToInt64),
                NPTypeCode.UInt64 => CreateIntegerConverter<TIn, TOut, ulong>(tinCode, Converts.ToUInt64, Converts.ToUInt64, Converts.ToUInt64),
                NPTypeCode.Char => CreateIntegerConverter<TIn, TOut, char>(tinCode, Converts.ToChar, Converts.ToChar, Converts.ToChar),
                _ => CreateDefaultConverter<TIn, TOut>()
            };
        }

        /// <summary>
        /// Creates a converter for integer types using Converts.ToXxx methods with unchecked wrapping.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static Func<TIn, TOut> CreateIntegerConverter<TIn, TOut, TIntermediate>(
            NPTypeCode tinCode,
            Func<long, TIntermediate> fromLong,
            Func<double, TIntermediate> fromDouble,
            Func<Half, TIntermediate> fromHalf)
        {
            return @in =>
            {
                TIntermediate result;
                if (@in is Half h)
                    result = fromHalf(h);
                else if (@in is Complex c)
                    result = fromDouble(c.Real);
                else if (@in is IConvertible ic)
                    // Use ToInt64 for integer sources, ToDouble for float sources
                    result = IsIntegerType(tinCode) ? fromLong(ic.ToInt64(null)) : fromDouble(ic.ToDouble(null));
                else
                    result = fromDouble(Convert.ToDouble(@in));
                return (TOut)(object)result!;
            };
        }

        /// <summary>
        /// Returns true if the type code represents an integer type.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool IsIntegerType(NPTypeCode code) => code switch
        {
            NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Int16 or NPTypeCode.UInt16 or
            NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64 or
            NPTypeCode.Char => true,
            _ => false
        };

        /// <summary>
        /// Creates a default converter for non-integer types (Single, Double, Decimal, Boolean).
        /// Routes through Converts.ChangeType which is NumPy-aware for NaN/Inf/overflow/char.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static Func<TIn, TOut> CreateDefaultConverter<TIn, TOut>()
        {
            var toutCode = InfoOf<TOut>.NPTypeCode;
            return @in => (TOut)Converts.ChangeType((object)@in, toutCode);
        }

        /// <summary>Returns an object of the specified type whose value is equivalent to the specified object.</summary>
        /// <param name="value">An object that implements the <see cref="T:System.IConvertible"></see> interface.</param>
        /// <param name="typeCode">The type of object to return.</param>
        /// <returns>An object whose underlying type is <paramref name="typeCode">typeCode</paramref> and whose value is equivalent to <paramref name="value">value</paramref>.
        /// -or-
        /// A null reference (Nothing in Visual Basic), if <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> is <see cref="System.TypeCode.Empty"></see>, <see cref="System.TypeCode.String"></see>, or <see cref="System.TypeCode.Object"></see>.</returns>
        /// <exception cref="T:System.InvalidCastException">This conversion is not supported.
        /// -or-
        /// <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> specifies a value type.
        /// -or-
        /// <paramref name="value">value</paramref> does not implement the <see cref="System.IConvertible"></see> interface.</exception>
        /// <exception cref="T:System.FormatException"><paramref name="value">value</paramref> is not in a format recognized by the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.OverflowException"><paramref name="value">value</paramref> represents a number that is out of the range of the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.ArgumentException"><paramref name="typeCode">typeCode</paramref> is invalid.</exception>
        [MethodImpl(Optimize)]
        public static TOut ChangeType<TOut>(Object value)
        {
            if (value == null)
                return default;
            if (value is Complex64 || InfoOf<TOut>.NPTypeCode == NPTypeCode.Complex64)
                return (TOut)ChangeType(value, InfoOf<TOut>.NPTypeCode);

            // NumPy-compatible conversion using Converts.ToXxx methods
            // These methods handle NaN/Inf, overflow/wrapping, and truncation correctly
            switch (InfoOf<TOut>.NPTypeCode)
            {
                case NPTypeCode.Boolean:
                    return (TOut)(object)ToBoolean_NumPy(value);
                case NPTypeCode.Char:
                    // Converts.ToChar(object): a number by the cast astype runs (a float / decimal / complex through an
                    // int32 intermediate, so 4294967295.0 -> 0 like NumPy's MSVC cast, not int64's 0xFFFF), a Python str
                    // parsed as a uint16 with NumPy's packing check ("70000" raises).
                    return (TOut)(object)Converts.ToChar(value);
                case NPTypeCode.Byte:
                    return (TOut)(object)ToByte_NumPy(value);
                case NPTypeCode.SByte:
                    return (TOut)(object)ToSByte_NumPy(value);
                case NPTypeCode.Int16:
                    return (TOut)(object)ToInt16_NumPy(value);
                case NPTypeCode.UInt16:
                    return (TOut)(object)ToUInt16_NumPy(value);
                case NPTypeCode.Int32:
                    return (TOut)(object)ToInt32_NumPy(value);
                case NPTypeCode.UInt32:
                    return (TOut)(object)ToUInt32_NumPy(value);
                case NPTypeCode.Int64:
                    return (TOut)(object)ToInt64_NumPy(value);
                case NPTypeCode.UInt64:
                    return (TOut)(object)ToUInt64_NumPy(value);
                case NPTypeCode.Single:
                    return (TOut)(object)ToSingle_NumPy(value);
                case NPTypeCode.Double:
                    return (TOut)(object)ToDouble_NumPy(value);
                case NPTypeCode.Decimal:
                    return (TOut)(object)ToDecimal_NumPy(value);
                case NPTypeCode.Half:
                    return (TOut)(object)ToHalf_NumPy(value);
                case NPTypeCode.Complex:
                    return (TOut)(object)ToComplex_NumPy(value);
                case NPTypeCode.String:
                    // A dtype value is written as NumPy's str() (np.float32(0.1) -> "0.1", 1e20 -> "1e+20", (1+2j)); any other
                    // object keeps its culture-invariant .NET text.
                    return (TOut)(object)ToStringTarget(value);
                case NPTypeCode.Empty:
                    throw new InvalidCastException("InvalidCast_Empty");
                default:
                    throw new ArgumentException("Arg_UnknownNPTypeCode");
            }
        }


        /// <summary>Returns an object of the specified type whose value is equivalent to the specified object.</summary>
        /// <param name="value">An object that implements the <see cref="T:System.IConvertible"></see> interface.</param>
        /// <param name="typeCode">The type of object to return.</param>
        /// <returns>An object whose underlying type is <paramref name="typeCode">typeCode</paramref> and whose value is equivalent to <paramref name="value">value</paramref>.
        /// -or-
        /// A null reference (Nothing in Visual Basic), if <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> is <see cref="System.TypeCode.Empty"></see>, <see cref="System.TypeCode.String"></see>, or <see cref="System.TypeCode.Object"></see>.</returns>
        /// <exception cref="T:System.InvalidCastException">This conversion is not supported.
        /// -or-
        /// <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> specifies a value type.
        /// -or-
        /// <paramref name="value">value</paramref> does not implement the <see cref="System.IConvertible"></see> interface.</exception>
        /// <exception cref="T:System.FormatException"><paramref name="value">value</paramref> is not in a format recognized by the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.OverflowException"><paramref name="value">value</paramref> represents a number that is out of the range of the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.ArgumentException"><paramref name="typeCode">typeCode</paramref> is invalid.</exception>
        [MethodImpl(Optimize)]
        public static Object ChangeType(Object value, NPTypeCode typeCode)
        {
            if (value == null && (typeCode == NPTypeCode.Empty || typeCode == NPTypeCode.String))
                return null;
            if (typeCode == NPTypeCode.Complex64)
                return ToComplex64(value);
            if (value is Complex64 complex)
            {
                if (typeCode == NPTypeCode.Single)
                    return complex.Real;
                value = (Complex)complex;
            }

            // NumPy-compatible conversion using Converts.ToXxx methods
            // These methods handle NaN/Inf, overflow/wrapping, and truncation correctly
            switch (typeCode)
            {
                case NPTypeCode.Boolean:
                    return ToBoolean_NumPy(value);
                case NPTypeCode.Char:
                    // Converts.ToChar(object): a number by the cast astype runs (a float / decimal / complex through an
                    // int32 intermediate, so 4294967295.0 -> 0 like NumPy's MSVC cast, not int64's 0xFFFF), a Python str
                    // parsed as a uint16 with NumPy's packing check ("70000" raises).
                    return Converts.ToChar(value);
                case NPTypeCode.Byte:
                    return ToByte_NumPy(value);
                case NPTypeCode.SByte:
                    return ToSByte_NumPy(value);
                case NPTypeCode.Int16:
                    return ToInt16_NumPy(value);
                case NPTypeCode.UInt16:
                    return ToUInt16_NumPy(value);
                case NPTypeCode.Int32:
                    return ToInt32_NumPy(value);
                case NPTypeCode.UInt32:
                    return ToUInt32_NumPy(value);
                case NPTypeCode.Int64:
                    return ToInt64_NumPy(value);
                case NPTypeCode.UInt64:
                    return ToUInt64_NumPy(value);
                case NPTypeCode.Single:
                    return ToSingle_NumPy(value);
                case NPTypeCode.Double:
                    return ToDouble_NumPy(value);
                case NPTypeCode.Decimal:
                    return ToDecimal_NumPy(value);
                case NPTypeCode.Half:
                    return ToHalf_NumPy(value);
                case NPTypeCode.Complex:
                    return ToComplex_NumPy(value);
                case NPTypeCode.String:
                    // A dtype value is written as NumPy's str(); any other object keeps its culture-invariant .NET text.
                    return ToStringTarget(value);
                case NPTypeCode.Empty:
                    throw new InvalidCastException("InvalidCast_Empty");
                default:
                    throw new ArgumentException("Arg_UnknownNPTypeCode");
            }
        }

        // NumPy-compatible conversion helper methods
        // These route to our Converts.ToXxx methods which handle NaN/Inf/overflow correctly

        // DateTime / TimeSpan are not NumPy dtypes, but conversions mirror NumPy datetime64 /
        // timedelta64 semantics: both expose int64 Ticks and route through the numeric Ticks
        // value. The fallback goes through Converts.ToXxx(object) which has explicit
        // DateTime/TimeSpan cases in the object dispatcher.
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool ToBoolean_NumPy(object value) => value switch
        {
            bool b => b,
            double d => Converts.ToBoolean(d),
            float f => Converts.ToBoolean(f),
            Half h => Converts.ToBoolean(h),
            Complex c => Converts.ToBoolean(c),
            decimal m => Converts.ToBoolean(m),
            long l => Converts.ToBoolean(l),
            ulong ul => Converts.ToBoolean(ul),
            int i => Converts.ToBoolean(i),
            uint ui => Converts.ToBoolean(ui),
            short s => Converts.ToBoolean(s),
            ushort us => Converts.ToBoolean(us),
            byte by => Converts.ToBoolean(by),
            sbyte sb => Converts.ToBoolean(sb),
            char c => Converts.ToBoolean(c),
            DateTime64 d64 => Converts.ToBoolean(d64),
            DateTime dt => Converts.ToBoolean(dt),
            TimeSpan ts => Converts.ToBoolean(ts),
            _ => Converts.ToBoolean(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static byte ToByte_NumPy(object value) => value switch
        {
            byte b => b,
            double d => Converts.ToByte(d),
            float f => Converts.ToByte(f),
            Half h => Converts.ToByte(h),
            Complex c => Converts.ToByte(c),
            decimal m => Converts.ToByte(m),
            long l => Converts.ToByte(l),
            ulong ul => Converts.ToByte(ul),
            int i => Converts.ToByte(i),
            uint ui => Converts.ToByte(ui),
            short s => Converts.ToByte(s),
            ushort us => Converts.ToByte(us),
            sbyte sb => Converts.ToByte(sb),
            char c => Converts.ToByte(c),
            bool b => Converts.ToByte(b),
            DateTime64 d64 => Converts.ToByte(d64),
            DateTime dt => Converts.ToByte(dt),
            TimeSpan ts => Converts.ToByte(ts),
            _ => Converts.ToByte(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static sbyte ToSByte_NumPy(object value) => value switch
        {
            sbyte sb => sb,
            double d => Converts.ToSByte(d),
            float f => Converts.ToSByte(f),
            Half h => Converts.ToSByte(h),
            Complex c => Converts.ToSByte(c),
            decimal m => Converts.ToSByte(m),
            long l => Converts.ToSByte(l),
            ulong ul => Converts.ToSByte(ul),
            int i => Converts.ToSByte(i),
            uint ui => Converts.ToSByte(ui),
            short s => Converts.ToSByte(s),
            ushort us => Converts.ToSByte(us),
            byte b => Converts.ToSByte(b),
            char c => Converts.ToSByte(c),
            bool b => Converts.ToSByte(b),
            DateTime64 d64 => Converts.ToSByte(d64),
            DateTime dt => Converts.ToSByte(dt),
            TimeSpan ts => Converts.ToSByte(ts),
            _ => Converts.ToSByte(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static short ToInt16_NumPy(object value) => value switch
        {
            short s => s,
            double d => Converts.ToInt16(d),
            float f => Converts.ToInt16(f),
            Half h => Converts.ToInt16(h),
            Complex c => Converts.ToInt16(c),
            decimal m => Converts.ToInt16(m),
            long l => Converts.ToInt16(l),
            ulong ul => Converts.ToInt16(ul),
            int i => Converts.ToInt16(i),
            uint ui => Converts.ToInt16(ui),
            ushort us => Converts.ToInt16(us),
            byte b => Converts.ToInt16(b),
            sbyte sb => Converts.ToInt16(sb),
            char c => Converts.ToInt16(c),
            bool b => Converts.ToInt16(b),
            DateTime64 d64 => Converts.ToInt16(d64),
            DateTime dt => Converts.ToInt16(dt),
            TimeSpan ts => Converts.ToInt16(ts),
            _ => Converts.ToInt16(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static ushort ToUInt16_NumPy(object value) => value switch
        {
            ushort us => us,
            double d => Converts.ToUInt16(d),
            float f => Converts.ToUInt16(f),
            Half h => Converts.ToUInt16(h),
            Complex c => Converts.ToUInt16(c),
            decimal m => Converts.ToUInt16(m),
            long l => Converts.ToUInt16(l),
            ulong ul => Converts.ToUInt16(ul),
            int i => Converts.ToUInt16(i),
            uint ui => Converts.ToUInt16(ui),
            short s => Converts.ToUInt16(s),
            byte b => Converts.ToUInt16(b),
            sbyte sb => Converts.ToUInt16(sb),
            char c => Converts.ToUInt16(c),
            bool b => Converts.ToUInt16(b),
            DateTime64 d64 => Converts.ToUInt16(d64),
            DateTime dt => Converts.ToUInt16(dt),
            TimeSpan ts => Converts.ToUInt16(ts),
            _ => Converts.ToUInt16(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static int ToInt32_NumPy(object value) => value switch
        {
            int i => i,
            double d => Converts.ToInt32(d),
            float f => Converts.ToInt32(f),
            Half h => Converts.ToInt32(h),
            Complex c => Converts.ToInt32(c),
            decimal m => Converts.ToInt32(m),
            long l => Converts.ToInt32(l),
            ulong ul => Converts.ToInt32(ul),
            uint ui => Converts.ToInt32(ui),
            short s => Converts.ToInt32(s),
            ushort us => Converts.ToInt32(us),
            byte b => Converts.ToInt32(b),
            sbyte sb => Converts.ToInt32(sb),
            char c => Converts.ToInt32(c),
            bool b => Converts.ToInt32(b),
            DateTime64 d64 => Converts.ToInt32(d64),
            DateTime dt => Converts.ToInt32(dt),
            TimeSpan ts => Converts.ToInt32(ts),
            _ => Converts.ToInt32(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static uint ToUInt32_NumPy(object value) => value switch
        {
            uint ui => ui,
            double d => Converts.ToUInt32(d),
            float f => Converts.ToUInt32(f),
            Half h => Converts.ToUInt32(h),
            Complex c => Converts.ToUInt32(c),
            decimal m => Converts.ToUInt32(m),
            long l => Converts.ToUInt32(l),
            ulong ul => Converts.ToUInt32(ul),
            int i => Converts.ToUInt32(i),
            short s => Converts.ToUInt32(s),
            ushort us => Converts.ToUInt32(us),
            byte b => Converts.ToUInt32(b),
            sbyte sb => Converts.ToUInt32(sb),
            char c => Converts.ToUInt32(c),
            bool b => Converts.ToUInt32(b),
            DateTime64 d64 => Converts.ToUInt32(d64),
            DateTime dt => Converts.ToUInt32(dt),
            TimeSpan ts => Converts.ToUInt32(ts),
            _ => Converts.ToUInt32(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static long ToInt64_NumPy(object value) => value switch
        {
            long l => l,
            double d => Converts.ToInt64(d),
            float f => Converts.ToInt64(f),
            Half h => Converts.ToInt64(h),
            Complex c => Converts.ToInt64(c),
            decimal m => Converts.ToInt64(m),
            ulong ul => Converts.ToInt64(ul),
            int i => Converts.ToInt64(i),
            uint ui => Converts.ToInt64(ui),
            short s => Converts.ToInt64(s),
            ushort us => Converts.ToInt64(us),
            byte b => Converts.ToInt64(b),
            sbyte sb => Converts.ToInt64(sb),
            char c => Converts.ToInt64(c),
            bool b => Converts.ToInt64(b),
            DateTime64 d64 => Converts.ToInt64(d64),
            DateTime dt => Converts.ToInt64(dt),
            TimeSpan ts => Converts.ToInt64(ts),
            _ => Converts.ToInt64(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static ulong ToUInt64_NumPy(object value) => value switch
        {
            ulong ul => ul,
            double d => Converts.ToUInt64(d),
            float f => Converts.ToUInt64(f),
            Half h => Converts.ToUInt64(h),
            Complex c => Converts.ToUInt64(c),
            decimal m => Converts.ToUInt64(m),
            long l => Converts.ToUInt64(l),
            int i => Converts.ToUInt64(i),
            uint ui => Converts.ToUInt64(ui),
            short s => Converts.ToUInt64(s),
            ushort us => Converts.ToUInt64(us),
            byte b => Converts.ToUInt64(b),
            sbyte sb => Converts.ToUInt64(sb),
            char c => Converts.ToUInt64(c),
            bool b => Converts.ToUInt64(b),
            DateTime64 d64 => Converts.ToUInt64(d64),
            DateTime dt => Converts.ToUInt64(dt),
            TimeSpan ts => Converts.ToUInt64(ts),
            _ => Converts.ToUInt64(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static float ToSingle_NumPy(object value) => value switch
        {
            float f => f,
            double d => Converts.ToSingle(d),
            Half h => Converts.ToSingle(h),
            Complex c => Converts.ToSingle(c),
            decimal m => Converts.ToSingle(m),
            long l => Converts.ToSingle(l),
            ulong ul => Converts.ToSingle(ul),
            int i => Converts.ToSingle(i),
            uint ui => Converts.ToSingle(ui),
            short s => Converts.ToSingle(s),
            ushort us => Converts.ToSingle(us),
            byte b => Converts.ToSingle(b),
            sbyte sb => Converts.ToSingle(sb),
            char c => Converts.ToSingle(c),
            bool b => Converts.ToSingle(b),
            DateTime64 d64 => Converts.ToSingle(d64),
            DateTime dt => Converts.ToSingle(dt),
            TimeSpan ts => Converts.ToSingle(ts),
            _ => Converts.ToSingle(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static double ToDouble_NumPy(object value) => value switch
        {
            double d => d,
            float f => Converts.ToDouble(f),
            Half h => Converts.ToDouble(h),
            Complex c => c.Real,  // NumPy: discard imaginary
            decimal m => Converts.ToDouble(m),
            long l => Converts.ToDouble(l),
            ulong ul => Converts.ToDouble(ul),
            int i => Converts.ToDouble(i),
            uint ui => Converts.ToDouble(ui),
            short s => Converts.ToDouble(s),
            ushort us => Converts.ToDouble(us),
            byte b => Converts.ToDouble(b),
            sbyte sb => Converts.ToDouble(sb),
            char c => Converts.ToDouble(c),
            bool b => Converts.ToDouble(b),
            DateTime64 d64 => Converts.ToDouble(d64),
            DateTime dt => Converts.ToDouble(dt),
            TimeSpan ts => Converts.ToDouble(ts),
            _ => Converts.ToDouble(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static decimal ToDecimal_NumPy(object value) => value switch
        {
            decimal m => m,
            double d => Converts.ToDecimal(d),
            float f => Converts.ToDecimal(f),
            Half h => Converts.ToDecimal(h),
            Complex c => Converts.ToDecimal(c),
            long l => Converts.ToDecimal(l),
            ulong ul => Converts.ToDecimal(ul),
            int i => Converts.ToDecimal(i),
            uint ui => Converts.ToDecimal(ui),
            short s => Converts.ToDecimal(s),
            ushort us => Converts.ToDecimal(us),
            byte b => Converts.ToDecimal(b),
            sbyte sb => Converts.ToDecimal(sb),
            char ch => Converts.ToDecimal(ch),
            bool bo => Converts.ToDecimal(bo),
            DateTime64 d64 => Converts.ToDecimal(d64),
            DateTime dt => Converts.ToDecimal(dt),
            TimeSpan ts => Converts.ToDecimal(ts),
            _ => Converts.ToDecimal(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static Half ToHalf_NumPy(object value) => value switch
        {
            Half h => h,
            double d => Converts.ToHalf(d),
            float f => Converts.ToHalf(f),
            Complex c => Converts.ToHalf(c),
            decimal m => Converts.ToHalf(m),
            long l => Converts.ToHalf(l),
            ulong ul => Converts.ToHalf(ul),
            int i => Converts.ToHalf(i),
            uint ui => Converts.ToHalf(ui),
            short s => Converts.ToHalf(s),
            ushort us => Converts.ToHalf(us),
            byte b => Converts.ToHalf(b),
            sbyte sb => Converts.ToHalf(sb),
            char ch => Converts.ToHalf(ch),
            bool bo => Converts.ToHalf(bo),
            DateTime64 d64 => Converts.ToHalf(d64),
            DateTime dt => Converts.ToHalf(dt),
            TimeSpan ts => Converts.ToHalf(ts),
            _ => Converts.ToHalf(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static Complex ToComplex_NumPy(object value) => value switch
        {
            Complex c => c,
            double d => new Complex(d, 0),
            float f => new Complex(f, 0),
            Half h => Converts.ToComplex(h),
            decimal m => new Complex((double)m, 0),
            long l => new Complex(l, 0),
            ulong ul => Converts.ToComplex(ul),
            int i => new Complex(i, 0),
            uint ui => new Complex(ui, 0),
            short s => new Complex(s, 0),
            ushort us => new Complex(us, 0),
            byte b => new Complex(b, 0),
            sbyte sb => new Complex(sb, 0),
            char c => new Complex(c, 0),
            bool b => new Complex(b ? 1 : 0, 0),
            DateTime64 d64 => Converts.ToComplex(d64),
            DateTime dt => Converts.ToComplex(dt),
            TimeSpan ts => Converts.ToComplex(ts),
            _ => Converts.ToComplex(value)
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static long ToLong_NumPy(object value) => value switch
        {
            long l => l,
            int i => i,
            short s => s,
            sbyte sb => sb,
            ulong ul => (long)ul,
            uint ui => ui,
            ushort us => us,
            byte b => b,
            char c => c,
            double d => Converts.ToInt64(d),
            float f => Converts.ToInt64(f),
            Half h => Converts.ToInt64(h),
            decimal m => Converts.ToInt64(m),
            bool b => b ? 1L : 0L,
            DateTime64 d64 => d64.Ticks,
            DateTime dt => dt.Ticks,
            TimeSpan ts => ts.Ticks,
            _ => Converts.ToInt64(value)
        };

        /// <summary>Returns an object of the specified type whose value is equivalent to the specified object.</summary>
        /// <param name="value">An object that implements the <see cref="T:System.IConvertible"></see> interface.</param>
        /// <param name="typeCode">The type of object to return.</param>
        /// <returns>An object whose underlying type is <paramref name="typeCode">typeCode</paramref> and whose value is equivalent to <paramref name="value">value</paramref>.
        /// -or-
        /// A null reference (Nothing in Visual Basic), if <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> is <see cref="System.TypeCode.Empty"></see>, <see cref="System.TypeCode.String"></see>, or <see cref="System.TypeCode.Object"></see>.</returns>
        /// <exception cref="T:System.InvalidCastException">This conversion is not supported.
        /// -or-
        /// <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> specifies a value type.
        /// -or-
        /// <paramref name="value">value</paramref> does not implement the <see cref="System.IConvertible"></see> interface.</exception>
        /// <exception cref="T:System.FormatException"><paramref name="value">value</paramref> is not in a format recognized by the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.OverflowException"><paramref name="value">value</paramref> represents a number that is out of the range of the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.ArgumentException"><paramref name="typeCode">typeCode</paramref> is invalid.</exception>
        [MethodImpl(Optimize)]
        public static Object ChangeType<T>(T value, NPTypeCode typeCode)
        {
            if (value == null && (typeCode == NPTypeCode.Empty || typeCode == NPTypeCode.String))
                return null;

            // This line is invalid for things like Enums that return a NPTypeCode
            // of Int32, but the object can't actually be cast to an Int32.
            //            if (v.GetNPTypeCode() == NPTypeCode) return value;

            // switch (typeCode)
            // {
	            // %foreach supported_dtypes, supported_dtypes_lowercase%
	            // case NPTypeCode.#1:
                    // switch (InfoOf<T>.NPTypeCode)
                    // {
                	    // %foreach supported_dtypes, supported_dtypes_lowercase%
	                    // case NPTypeCode.#101: return Converts.To#1(Unsafe.As<T, #102>(ref value));
	                    // %
                        // default: throw new NotSupportedException();
                    // }
	            // %
	            // default:
		            // throw new NotSupportedException();
            // }

            switch (typeCode)
            {
                case NPTypeCode.Boolean:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToBoolean(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToBoolean(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToBoolean(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToBoolean(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToBoolean(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToBoolean(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToBoolean(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToBoolean(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToBoolean(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToBoolean(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToBoolean(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToBoolean(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Byte:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToByte(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToByte(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToByte(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToByte(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToByte(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToByte(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToByte(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToByte(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToByte(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToByte(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToByte(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToByte(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Int16:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToInt16(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToInt16(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToInt16(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToInt16(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToInt16(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToInt16(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToInt16(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToInt16(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToInt16(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToInt16(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToInt16(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToInt16(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.UInt16:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToUInt16(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToUInt16(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToUInt16(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToUInt16(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToUInt16(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToUInt16(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToUInt16(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToUInt16(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToUInt16(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToUInt16(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToUInt16(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToUInt16(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Int32:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToInt32(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToInt32(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToInt32(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToInt32(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToInt32(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToInt32(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToInt32(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToInt32(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToInt32(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToInt32(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToInt32(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToInt32(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.UInt32:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToUInt32(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToUInt32(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToUInt32(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToUInt32(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToUInt32(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToUInt32(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToUInt32(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToUInt32(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToUInt32(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToUInt32(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToUInt32(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToUInt32(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Int64:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToInt64(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToInt64(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToInt64(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToInt64(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToInt64(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToInt64(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToInt64(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToInt64(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToInt64(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToInt64(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToInt64(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToInt64(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.UInt64:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToUInt64(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToUInt64(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToUInt64(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToUInt64(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToUInt64(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToUInt64(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToUInt64(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToUInt64(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToUInt64(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToUInt64(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToUInt64(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToUInt64(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Char:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToChar(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToChar(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToChar(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToChar(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToChar(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToChar(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToChar(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToChar(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToChar(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToChar(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToChar(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToChar(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Double:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToDouble(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToDouble(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToDouble(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToDouble(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToDouble(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToDouble(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToDouble(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToDouble(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToDouble(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToDouble(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToDouble(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToDouble(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Single:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToSingle(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToSingle(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToSingle(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToSingle(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToSingle(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToSingle(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToSingle(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToSingle(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToSingle(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToSingle(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToSingle(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToSingle(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Decimal:
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return Converts.ToDecimal(Unsafe.As<T, bool>(ref value));
                        case NPTypeCode.Byte:    return Converts.ToDecimal(Unsafe.As<T, byte>(ref value));
                        case NPTypeCode.Int16:   return Converts.ToDecimal(Unsafe.As<T, short>(ref value));
                        case NPTypeCode.UInt16:  return Converts.ToDecimal(Unsafe.As<T, ushort>(ref value));
                        case NPTypeCode.Int32:   return Converts.ToDecimal(Unsafe.As<T, int>(ref value));
                        case NPTypeCode.UInt32:  return Converts.ToDecimal(Unsafe.As<T, uint>(ref value));
                        case NPTypeCode.Int64:   return Converts.ToDecimal(Unsafe.As<T, long>(ref value));
                        case NPTypeCode.UInt64:  return Converts.ToDecimal(Unsafe.As<T, ulong>(ref value));
                        case NPTypeCode.Char:    return Converts.ToDecimal(Unsafe.As<T, char>(ref value));
                        case NPTypeCode.Double:  return Converts.ToDecimal(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToDecimal(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return Converts.ToDecimal(Unsafe.As<T, decimal>(ref value));
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                case NPTypeCode.Half:
                    // Half target type - C# Half has direct casts from all numeric types except decimal
                    switch (InfoOf<T>.NPTypeCode)
                    {
                        case NPTypeCode.Boolean: return (Half)(Unsafe.As<T, bool>(ref value) ? 1 : 0);
                        case NPTypeCode.Byte:    return (Half)Unsafe.As<T, byte>(ref value);
                        case NPTypeCode.SByte:   return (Half)Unsafe.As<T, sbyte>(ref value);
                        case NPTypeCode.Int16:   return (Half)Unsafe.As<T, short>(ref value);
                        case NPTypeCode.UInt16:  return (Half)Unsafe.As<T, ushort>(ref value);
                        case NPTypeCode.Int32:   return (Half)Unsafe.As<T, int>(ref value);
                        case NPTypeCode.UInt32:  return (Half)Unsafe.As<T, uint>(ref value);
                        case NPTypeCode.Int64:   return (Half)Unsafe.As<T, long>(ref value);
                        case NPTypeCode.UInt64:  return (Half)Unsafe.As<T, ulong>(ref value);
                        case NPTypeCode.Char:    return (Half)Unsafe.As<T, char>(ref value);
                        case NPTypeCode.Double:  return Converts.ToHalf(Unsafe.As<T, double>(ref value));
                        case NPTypeCode.Single:  return Converts.ToHalf(Unsafe.As<T, float>(ref value));
                        case NPTypeCode.Decimal: return (Half)Unsafe.As<T, decimal>(ref value);
                        default:
                            return ChangeType((object)value, typeCode);
                    }
                default:
                    return ChangeType((object)value, typeCode);
            }
        }


        /// <summary>Returns an object of the specified type whose value is equivalent to the specified object.</summary>
        /// <param name="value">An object that implements the <see cref="T:System.IConvertible"></see> interface.</param>
        /// <param name="typeCode">The type of object to return.</param>
        /// <returns>An object whose underlying type is <paramref name="typeCode">typeCode</paramref> and whose value is equivalent to <paramref name="value">value</paramref>.
        /// -or-
        /// A null reference (Nothing in Visual Basic), if <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> is <see cref="System.TypeCode.Empty"></see>, <see cref="System.TypeCode.String"></see>, or <see cref="System.TypeCode.Object"></see>.</returns>
        /// <exception cref="T:System.InvalidCastException">This conversion is not supported.
        /// -or-
        /// <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> specifies a value type.
        /// -or-
        /// <paramref name="value">value</paramref> does not implement the <see cref="System.IConvertible"></see> interface.</exception>
        /// <exception cref="T:System.FormatException"><paramref name="value">value</paramref> is not in a format recognized by the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.OverflowException"><paramref name="value">value</paramref> represents a number that is out of the range of the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.ArgumentException"><paramref name="typeCode">typeCode</paramref> is invalid.</exception>
        [MethodImpl(Optimize)]
        public static TOut ChangeType<TIn, TOut>(TIn value)
        {
            // This line is invalid for things like Enums that return a NPTypeCode
            // of Int32, but the object can't actually be cast to an Int32.
            //            if (v.GetNPTypeCode() == NPTypeCode) return value;

            // switch (InfoOf<TOut>.NPTypeCode)
            // {
	            // %foreach supported_dtypes, supported_dtypes_lowercase%
	            // case NPTypeCode.#1: {
                    // |#2 res;
                    // switch (InfoOf<TIn>.NPTypeCode)
                    // {
                	    // %foreach supported_dtypes, supported_dtypes_lowercase%
	                    // case NPTypeCode.#101: res = Converts.To#1(Unsafe.As<TIn, #102>(ref value)); return Unsafe.As<#2, TOut>(ref res);
	                    // %
                        // default: throw new NotSupportedException();
                    // }
                // }
	            // %
	            // default:
		            // throw new NotSupportedException();
            // }

            switch (InfoOf<TOut>.NPTypeCode)
            {
	            case NPTypeCode.Boolean: {
                    bool res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToBoolean(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToBoolean(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToBoolean(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToBoolean(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToBoolean(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToBoolean(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToBoolean(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToBoolean(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToBoolean(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToBoolean(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToBoolean(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<bool, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToBoolean(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<bool, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Byte: {
                    byte res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToByte(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToByte(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToByte(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToByte(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToByte(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToByte(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToByte(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToByte(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToByte(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToByte(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToByte(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<byte, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToByte(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<byte, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Int16: {
                    short res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToInt16(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToInt16(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToInt16(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToInt16(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToInt16(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToInt16(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToInt16(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToInt16(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToInt16(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToInt16(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToInt16(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<short, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToInt16(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<short, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.UInt16: {
                    ushort res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToUInt16(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToUInt16(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToUInt16(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToUInt16(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToUInt16(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToUInt16(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToUInt16(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToUInt16(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToUInt16(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToUInt16(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToUInt16(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToUInt16(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<ushort, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Int32: {
                    int res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToInt32(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToInt32(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToInt32(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToInt32(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToInt32(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToInt32(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToInt32(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToInt32(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToInt32(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToInt32(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToInt32(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<int, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToInt32(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<int, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.UInt32: {
                    uint res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToUInt32(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToUInt32(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToUInt32(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToUInt32(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToUInt32(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToUInt32(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToUInt32(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToUInt32(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToUInt32(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToUInt32(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToUInt32(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<uint, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToUInt32(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<uint, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Int64: {
                    long res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToInt64(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToInt64(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToInt64(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToInt64(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToInt64(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToInt64(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToInt64(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToInt64(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToInt64(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToInt64(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToInt64(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<long, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToInt64(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<long, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.UInt64: {
                    ulong res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToUInt64(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToUInt64(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToUInt64(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToUInt64(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToUInt64(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToUInt64(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToUInt64(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToUInt64(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToUInt64(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToUInt64(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToUInt64(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToUInt64(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<ulong, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Char: {
                    char res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToChar(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToChar(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToChar(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToChar(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToChar(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToChar(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToChar(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToChar(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToChar(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToChar(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToChar(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<char, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToChar(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<char, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Double: {
                    double res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToDouble(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToDouble(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToDouble(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToDouble(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToDouble(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToDouble(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToDouble(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToDouble(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToDouble(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToDouble(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToDouble(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<double, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToDouble(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<double, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Single: {
                    float res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToSingle(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToSingle(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToSingle(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToSingle(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToSingle(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToSingle(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToSingle(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToSingle(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToSingle(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToSingle(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToSingle(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<float, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToSingle(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<float, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            case NPTypeCode.Decimal: {
                    decimal res;
                    switch (InfoOf<TIn>.NPTypeCode)
                    {
	                    case NPTypeCode.Boolean: res = Converts.ToDecimal(Unsafe.As<TIn, bool>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Byte: res = Converts.ToDecimal(Unsafe.As<TIn, byte>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Int16: res = Converts.ToDecimal(Unsafe.As<TIn, short>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.UInt16: res = Converts.ToDecimal(Unsafe.As<TIn, ushort>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Int32: res = Converts.ToDecimal(Unsafe.As<TIn, int>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.UInt32: res = Converts.ToDecimal(Unsafe.As<TIn, uint>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Int64: res = Converts.ToDecimal(Unsafe.As<TIn, long>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.UInt64: res = Converts.ToDecimal(Unsafe.As<TIn, ulong>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Char: res = Converts.ToDecimal(Unsafe.As<TIn, char>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Double: res = Converts.ToDecimal(Unsafe.As<TIn, double>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Single: res = Converts.ToDecimal(Unsafe.As<TIn, float>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
	                    case NPTypeCode.Decimal: res = Converts.ToDecimal(Unsafe.As<TIn, decimal>(ref value)); return Unsafe.As<decimal, TOut>(ref res);
                        default: return ChangeType<TOut>((object)value);
                    }
                }
	            default:
		            return ChangeType<TOut>((object)value);
            }
        }

        /// <summary>Returns an object of the specified type whose value is equivalent to the specified object.</summary>
        /// <param name="value">An object that implements the <see cref="T:System.IConvertible"></see> interface.</param>
        /// <param name="typeCode">The type of object to return.</param>
        /// <returns>An object whose underlying type is <paramref name="typeCode">typeCode</paramref> and whose value is equivalent to <paramref name="value">value</paramref>.
        /// -or-
        /// A null reference (Nothing in Visual Basic), if <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> is <see cref="System.TypeCode.Empty"></see>, <see cref="System.TypeCode.String"></see>, or <see cref="System.TypeCode.Object"></see>.</returns>
        /// <exception cref="T:System.InvalidCastException">This conversion is not supported.
        /// -or-
        /// <paramref name="value">value</paramref> is null and <paramref name="typeCode">typeCode</paramref> specifies a value type.
        /// -or-
        /// <paramref name="value">value</paramref> does not implement the <see cref="System.IConvertible"></see> interface.</exception>
        /// <exception cref="T:System.FormatException"><paramref name="value">value</paramref> is not in a format recognized by the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.OverflowException"><paramref name="value">value</paramref> represents a number that is out of the range of the <paramref name="typeCode">typeCode</paramref> type.</exception>
        /// <exception cref="T:System.ArgumentException"><paramref name="typeCode">typeCode</paramref> is invalid.</exception>
        [MethodImpl(Optimize)]
        public static Object ChangeType(Object value, NPTypeCode typeCode, IFormatProvider provider)
        {
            // Delegate to the 2-arg version which uses NumPy-aware helpers.
            // IFormatProvider is only meaningful for a String target, and only for objects that are not dtype values:
            // a dtype value is written as NumPy's str(), which has no culture.
            if (typeCode == NPTypeCode.String)
            {
                if (value == null) return null;
                return NumPyStr(value) ?? (value is IConvertible ic ? ic.ToString(provider) : value.ToString());
            }
            return ChangeType(value, typeCode);
        }


        /// <summary>
        ///     Finds the conversion method from <see cref="Convert"/> based on <typeparamref name="TIn"/> and <typeparamref name="TOut"/>.
        /// </summary>
        /// <typeparam name="TIn">The type that is expected as input and to be converted from</typeparam>
        /// <typeparam name="TOut">The type we expect to convert to.</typeparam>
        public static Func<TIn, TOut> FindConverter<TIn, TOut>()
        {
// #region Compute
            // //#n is input, #10n is output
		    // switch (InfoOf<TIn>.NPTypeCode)
		    // {
			    // %foreach supported_dtypes,supported_dtypes_lowercase%
			    // case NPTypeCode.#1:
			    // {
				    // switch (InfoOf<TOut>.NPTypeCode)
		            // {
			            // %foreach supported_dtypes,supported_dtypes_lowercase%
			            // case NPTypeCode.#101:
			            // {
				            // Func<#2, #102> ret = Converts.55To#101;
                            // return (Func<TIn, TOut>) (object) ret;
			            // }
			            // %
			            // default:
                        // {
                            // var tout = typeof(TOut);
                            // return @in => (TOut)Convert.ChangeType(@in, tout);
                        // }
		            // }
			    // }
			    // %
			    // default:
                // {
                    // var tout = typeof(TOut);
                    // return @in => (TOut)Convert.ChangeType(@in, tout);
                // }
		    // }
// #endregion

#region Compute

            //#n is input, #10n is output
            switch (InfoOf<TIn>.NPTypeCode)
            {
                case NPTypeCode.Boolean:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<bool, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<bool, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<bool, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<bool, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<bool, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<bool, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<bool, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<bool, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<bool, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<bool, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<bool, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<bool, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<bool, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<bool, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<bool, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Byte:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<byte, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<byte, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<byte, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<byte, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<byte, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<byte, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<byte, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<byte, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<byte, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<byte, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<byte, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<byte, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<byte, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<byte, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<byte, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.SByte:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<sbyte, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<sbyte, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<sbyte, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<sbyte, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<sbyte, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<sbyte, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<sbyte, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<sbyte, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<sbyte, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<sbyte, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<sbyte, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<sbyte, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<sbyte, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<sbyte, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<sbyte, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Int16:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<short, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<short, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<short, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<short, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<short, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<short, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<short, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<short, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<short, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<short, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<short, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<short, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<short, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<short, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<short, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.UInt16:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<ushort, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<ushort, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<ushort, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<ushort, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<ushort, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<ushort, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<ushort, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<ushort, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<ushort, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<ushort, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<ushort, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<ushort, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<ushort, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<ushort, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<ushort, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Int32:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<int, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<int, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<int, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<int, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<int, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<int, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<int, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<int, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<int, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<int, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<int, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<int, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<int, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<int, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<int, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.UInt32:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<uint, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<uint, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<uint, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<uint, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<uint, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<uint, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<uint, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<uint, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<uint, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<uint, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<uint, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<uint, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<uint, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<uint, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<uint, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Int64:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<long, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<long, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<long, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<long, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<long, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<long, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<long, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<long, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<long, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<long, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<long, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<long, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<long, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<long, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<long, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.UInt64:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<ulong, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<ulong, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<ulong, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<ulong, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<ulong, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<ulong, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<ulong, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<ulong, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<ulong, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<ulong, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<ulong, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<ulong, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<ulong, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<ulong, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<ulong, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Char:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<char, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<char, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<char, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<char, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<char, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<char, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<char, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<char, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<char, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<char, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<char, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<char, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<char, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<char, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<char, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Half:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<Half, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<Half, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<Half, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<Half, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<Half, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<Half, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<Half, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<Half, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<Half, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<Half, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<Half, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<Half, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<Half, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<Half, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<Half, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Double:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<double, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<double, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<double, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<double, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<double, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<double, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<double, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<double, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<double, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<double, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<double, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<double, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<double, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<double, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<double, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Single:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<float, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<float, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<float, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<float, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<float, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<float, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<float, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<float, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<float, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<float, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<float, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<float, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<float, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<float, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<float, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Decimal:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<decimal, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<decimal, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<decimal, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<decimal, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<decimal, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<decimal, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<decimal, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<decimal, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<decimal, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<decimal, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<decimal, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<decimal, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<decimal, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<decimal, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<decimal, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                case NPTypeCode.Complex:
                    {
                        switch (InfoOf<TOut>.NPTypeCode)
                        {
                            case NPTypeCode.Boolean:
                                {
                                    Func<System.Numerics.Complex, bool> ret = Converts.ToBoolean;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Byte:
                                {
                                    Func<System.Numerics.Complex, byte> ret = Converts.ToByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.SByte:
                                {
                                    Func<System.Numerics.Complex, sbyte> ret = Converts.ToSByte;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int16:
                                {
                                    Func<System.Numerics.Complex, short> ret = Converts.ToInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt16:
                                {
                                    Func<System.Numerics.Complex, ushort> ret = Converts.ToUInt16;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int32:
                                {
                                    Func<System.Numerics.Complex, int> ret = Converts.ToInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt32:
                                {
                                    Func<System.Numerics.Complex, uint> ret = Converts.ToUInt32;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Int64:
                                {
                                    Func<System.Numerics.Complex, long> ret = Converts.ToInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.UInt64:
                                {
                                    Func<System.Numerics.Complex, ulong> ret = Converts.ToUInt64;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Char:
                                {
                                    Func<System.Numerics.Complex, char> ret = Converts.ToChar;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Half:
                                {
                                    Func<System.Numerics.Complex, Half> ret = Converts.ToHalf;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Double:
                                {
                                    Func<System.Numerics.Complex, double> ret = Converts.ToDouble;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Single:
                                {
                                    Func<System.Numerics.Complex, float> ret = Converts.ToSingle;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Decimal:
                                {
                                    Func<System.Numerics.Complex, decimal> ret = Converts.ToDecimal;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            case NPTypeCode.Complex:
                                {
                                    Func<System.Numerics.Complex, System.Numerics.Complex> ret = Converts.ToComplex;
                                    return (Func<TIn, TOut>)(object)ret;
                                }
                            default:
                                    return CreateFallbackConverter<TIn, TOut>();
                        }
                    }
                default:
                    return CreateFallbackConverter<TIn, TOut>();
            }

#endregion

        }

#region ToScalar

// #region Compute

		// %foreach supported_dtypes,supported_dtypes_lowercase%
		// [MethodImpl(Inline)]
        // public static #2 To#1(NDArray nd)
        // {
            // if (nd.size != 1)
                // throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            // return nd.typecode == NPTypeCode.#1 ? nd.GetAtIndex<#2>(0) : Converts.To#1(nd.GetAtIndex(0));
        // }
		// %
			    
// #endregion

#region Compute

        [MethodImpl(Inline)]
        public static bool ToBoolean(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Boolean ? nd.GetAtIndex<bool>(0) : Converts.ToBoolean(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static byte ToByte(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Byte ? nd.GetAtIndex<byte>(0) : Converts.ToByte(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static short ToInt16(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Int16 ? nd.GetAtIndex<short>(0) : Converts.ToInt16(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static ushort ToUInt16(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.UInt16 ? nd.GetAtIndex<ushort>(0) : Converts.ToUInt16(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static int ToInt32(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Int32 ? nd.GetAtIndex<int>(0) : Converts.ToInt32(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static uint ToUInt32(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.UInt32 ? nd.GetAtIndex<uint>(0) : Converts.ToUInt32(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static long ToInt64(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Int64 ? nd.GetAtIndex<long>(0) : Converts.ToInt64(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static ulong ToUInt64(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.UInt64 ? nd.GetAtIndex<ulong>(0) : Converts.ToUInt64(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static char ToChar(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Char ? nd.GetAtIndex<char>(0) : Converts.ToChar(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static double ToDouble(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Double ? nd.GetAtIndex<double>(0) : Converts.ToDouble(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static float ToSingle(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Single ? nd.GetAtIndex<float>(0) : Converts.ToSingle(nd.GetAtIndex(0));
        }

        [MethodImpl(Inline)]
        public static decimal ToDecimal(NDArray nd)
        {
            if (nd.size != 1)
                throw new IncorrectSizeException("Unable to convert NDArray to scalar because size is not 1.");

            return nd.typecode == NPTypeCode.Decimal ? nd.GetAtIndex<decimal>(0) : Converts.ToDecimal(nd.GetAtIndex(0));
        }

#endregion


#endregion
    }
}
