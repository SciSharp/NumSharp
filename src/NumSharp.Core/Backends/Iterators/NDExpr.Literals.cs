using System;
using System.Collections.Generic;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

// =============================================================================
// NDExpr.Literals.cs — a number written into an expression is an input of its evaluation
// =============================================================================
//
// A literal used to be compiled into the kernel, so `x * rate` typed the expression, emitted IL and ran the JIT again for every
// new rate: 1 to 4 ms where the call itself takes 2 us, and some 50 KB that stayed for each. A step size, a threshold, a bias
// correction, a time: numbers in formulas change.
//
// Now they travel like the arrays, and like the objects a delegate needs (NDExpr.Callees.cs). Binding numbers the distinct
// literals of an expression in the order they are met. The program and the kernel know a literal's number and how it is typed;
// each evaluation brings the values (NDExprSupply), and the kernel finds them behind the 0-d operands in the parameter block
// (NDExpr.Params.cs), converted to the dtype each one took where it stands. So one program and one kernel serve every value.
//
// WHAT A VALUE STILL DECIDES when an expression is compiled is part of what the expression is (ConstNode.HashNode):
//   • 0, 1, -1, 2, 0.5, a bool and a NaN are the formula, not a coefficient of it: `1 - x`, `x != 0`, `x ** 2` have forms of
//     their own. They stay constants of the kernel. So does an exponent that a float32 power would round to one of them.
//   • An integer that divides or shifts stays one too (BinaryNode.IsOfTheFormula): dividing by a constant is a multiplication
//     to the JIT, 2 to 6 times faster than a division, and a shift has 64 counts at most.
//   • The integer dtypes a Python int fits (RangeClass) decide between a value and an OverflowError, and how a comparison is
//     made.
//   • Which literals are equal: `x * 0.3 + y * 0.3` has one number, and its two products may be one node.
//
// While it is typed and compiled a numbered literal holds a stand-in, one value for its whole class (Representative). A compile
// that read the value by mistake would then be wrong at the first evaluation, and not only at the second.
//
// A raw kernel of the custom-op API (NDExpr.Compile, NDExpr.CompileNumPy) has no evaluation that could bring anything: there a
// literal is never numbered, and stays the constant it was.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The value of a C# number, of any of the 15 types: what a literal holds and an evaluation brings.
    /// </summary>
    /// <remarks>
    ///     Two are equal when they are the same bits of the same type: 2 and 2.0, 0.0 and -0.0, or 1.0m and 1.00m are not,
    ///     because kernels tell them apart.
    ///     <para>
    ///     An expression that is built anew for every call makes, compares and copies these every time, a few nanoseconds each,
    ///     so the ways every literal takes are inlined.
    ///     </para>
    /// </remarks>
    internal readonly struct NDExprNumber : IEquatable<NDExprNumber>
    {
        /// <summary>How the literal is typed.</summary>
        internal readonly NDExprLiteralKind Kind;

        /// <summary>
        ///     Which integer dtypes hold an integer literal, and whether it is the limit of one: the same small number for all
        ///     values between two limits, 0 for a literal that is no integer. Everything a compile decides by the size of a Python
        ///     int is the same for two literals of one class: whether it fits the dtype it has to take, whether a comparison is made
        ///     exactly, whether np.clip drops it as a bound.
        /// </summary>
        internal readonly byte RangeClass;

        /// <summary>The dtype of the C# type it was written with; int64 for an <c>int</c>, Python's own integer.</summary>
        internal readonly NPTypeCode Own;

        private readonly ulong _low;    // an integer, a double's bits, a complex number's real part, a decimal's first 64 bits
        private readonly ulong _high;   // a complex number's imaginary part, a decimal's last 64 bits

        /// <summary>Stores the bits.</summary>
        /// <param name="kind">How the literal is typed.</param>
        /// <param name="own">The dtype of its C# type.</param>
        /// <param name="low">The value, or its first half.</param>
        /// <param name="high">The second half of a complex number or a decimal.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private NDExprNumber(NDExprLiteralKind kind, NPTypeCode own, ulong low, ulong high = 0)
        {
            Kind = kind;
            Own = own;
            _low = low;
            _high = high;
            RangeClass = kind is NDExprLiteralKind.Int or NDExprLiteralKind.UInt64 ? RangeClassOf(kind, low) : (byte)0;
        }

        /// <summary>A bool.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(bool v) => new(NDExprLiteralKind.Bool, NPTypeCode.Boolean, v ? 1UL : 0UL);

        /// <summary>An integer that fits int64.</summary>
        /// <param name="v">The value.</param>
        /// <param name="own">The dtype of the C# type it was written with.</param>
        /// <returns>The number.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static NDExprNumber Of(long v, NPTypeCode own) => new(NDExprLiteralKind.Int, own, (ulong)v);

        /// <summary>A C# <c>ulong</c>: one kind of Python int with the others, unless int64 cannot hold it.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(ulong v)
            => new(v <= long.MaxValue ? NDExprLiteralKind.Int : NDExprLiteralKind.UInt64, NPTypeCode.UInt64, v);

        /// <summary>A <c>float</c> or a <c>double</c>.</summary>
        /// <param name="v">The value.</param>
        /// <param name="own">float32 or float64.</param>
        /// <returns>The number.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static NDExprNumber Of(double v, NPTypeCode own) => new(NDExprLiteralKind.Float, own, BitConverter.DoubleToUInt64Bits(v));

        /// <summary>A float16, which a double holds exactly.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(Half v) => new(NDExprLiteralKind.Half, NPTypeCode.Half, BitConverter.DoubleToUInt64Bits((double)v));

        /// <summary>A char.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(char v) => new(NDExprLiteralKind.Char, NPTypeCode.Char, v);

        /// <summary>A complex number.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(Complex v)
            => new(NDExprLiteralKind.Complex, NPTypeCode.Complex, BitConverter.DoubleToUInt64Bits(v.Real), BitConverter.DoubleToUInt64Bits(v.Imaginary));

        /// <summary>A decimal, its scale included: 1.0m and 1.00m print differently.</summary>
        /// <param name="v">The value.</param>
        /// <returns>The number.</returns>
        internal static NDExprNumber Of(decimal v)
        {
            Span<int> bits = stackalloc int[4];
            decimal.GetBits(v, bits);
            return new(NDExprLiteralKind.Decimal, NPTypeCode.Decimal, (uint)bits[0] | (ulong)(uint)bits[1] << 32, (uint)bits[2] | (ulong)(uint)bits[3] << 32);
        }

        /// <inheritdoc/>
        public bool Equals(NDExprNumber other) => Same(this, other);

        /// <summary><see cref="Equals(NDExprNumber)"/> without copying either.</summary>
        /// <param name="a">One number.</param>
        /// <param name="b">The other.</param>
        /// <returns>True when kernels could not tell them apart.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool Same(in NDExprNumber a, in NDExprNumber b) => a._low == b._low && a._high == b._high && a.Kind == b.Kind && a.Own == b.Own;

        /// <inheritdoc/>
        public override bool Equals(object obj) => obj is NDExprNumber other && Equals(other);

        /// <inheritdoc/>
        public override int GetHashCode() => HashCode.Combine(_low, _high, (int)Kind, (int)Own);

        /// <summary>Folds the value into a structural hash.</summary>
        /// <param name="h">The hasher.</param>
        internal void HashInto(ref NDExprStructureHasher h)
        {
            h.Add(_low);
            if (Kind is NDExprLiteralKind.Complex or NDExprLiteralKind.Decimal)
                h.Add(_high);
        }

        /// <summary>
        ///     The value as the text of a kernel's cache key. The kernel holds the value in its IL, so two that the IL can tell
        ///     apart must not have one text: a float is written as its bits. .NET's own text will not do. It writes every NaN
        ///     alike, 2^-25 and the double below it as the same 16 digits on .NET 10, and <c>Complex(1.5, 2)</c> like
        ///     <c>Complex(1, 5.2)</c> under a culture with a decimal comma.
        /// </summary>
        /// <returns>16 hexadecimal digits, 32 for a complex number or a decimal; plain digits for an integer.</returns>
        internal string ToKey() => Kind switch
        {
            NDExprLiteralKind.Complex or NDExprLiteralKind.Decimal => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{_low:X16}{_high:X16}"),
            NDExprLiteralKind.Float or NDExprLiteralKind.Half => _low.ToString("X16", System.Globalization.CultureInfo.InvariantCulture),
            NDExprLiteralKind.UInt64 => _low.ToString(System.Globalization.CultureInfo.InvariantCulture),
            _ => ((long)_low).ToString(System.Globalization.CultureInfo.InvariantCulture),
        };

        // ---- the value in the widest carrier of each family ----------------------------------------------------------------------

        /// <summary>The value as an integer, a float truncated toward zero, like NumPy's int cast of an adopted float.</summary>
        /// <returns>The integer; a value past int64 as the bits of its uint64.</returns>
        /// <exception cref="OverflowException">A decimal lies outside int64.</exception>
        internal long AsInt64() => Kind switch
        {
            NDExprLiteralKind.Float or NDExprLiteralKind.Half or NDExprLiteralKind.Complex => (long)BitConverter.UInt64BitsToDouble(_low),
            NDExprLiteralKind.Decimal => (long)DecimalOfTheBits(),
            _ => (long)_low,
        };

        /// <summary>The value as a float64; a complex number's real part.</summary>
        /// <returns>The nearest float64.</returns>
        internal double AsDouble() => Kind switch
        {
            NDExprLiteralKind.Bool or NDExprLiteralKind.Int or NDExprLiteralKind.Char => (long)_low,
            // Rounded once like NumPy's cast: .NET 8's own (double)ulong rounds twice from 2^63 on.
            NDExprLiteralKind.UInt64 => Converts.ToDouble(_low),
            NDExprLiteralKind.Decimal => (double)DecimalOfTheBits(),
            _ => BitConverter.UInt64BitsToDouble(_low),
        };

        /// <summary>The value as a decimal; a complex number's real part.</summary>
        /// <returns>The decimal, exact for every integer; a <c>float</c> goes through its double, as in the statements: 0.1f is
        ///     0.100000001490116.</returns>
        /// <exception cref="OverflowException">A float is NaN, infinite or outside decimal's range.</exception>
        internal decimal AsDecimal() => Kind switch
        {
            NDExprLiteralKind.Bool or NDExprLiteralKind.Int or NDExprLiteralKind.Char => (long)_low,
            NDExprLiteralKind.UInt64 => _low,
            NDExprLiteralKind.Decimal => DecimalOfTheBits(),
            _ => (decimal)BitConverter.UInt64BitsToDouble(_low),
        };

        /// <summary>The value as a complex number.</summary>
        /// <returns>The complex number; a real value's imaginary part is 0.</returns>
        internal Complex AsComplex() => Kind == NDExprLiteralKind.Complex
            ? new Complex(BitConverter.UInt64BitsToDouble(_low), BitConverter.UInt64BitsToDouble(_high))
            : new Complex(AsDouble(), 0.0);

        /// <summary>The value as a condition.</summary>
        /// <returns>NumPy's <c>bool(x)</c>: whether it is not zero, a NaN included.</returns>
        internal bool AsBoolean() => Kind == NDExprLiteralKind.Complex ? AsComplex() != Complex.Zero : AsDouble() != 0.0;

        /// <summary>Puts a decimal's bits together again.</summary>
        /// <returns>The decimal with its scale.</returns>
        private decimal DecimalOfTheBits()
        {
            ReadOnlySpan<int> bits = stackalloc int[] { (int)(uint)_low, (int)(uint)(_low >> 32), (int)(uint)_high, (int)(uint)(_high >> 32) };
            return new decimal(bits);
        }

        // ---- what a compile asks of the value -------------------------------------------------------------------------------------

        /// <summary>Whether it is a NaN, or a complex number with a NaN part.</summary>
        internal bool HoldsNaN => Kind == NDExprLiteralKind.Complex
            ? double.IsNaN(AsComplex().Real) || double.IsNaN(AsComplex().Imaginary)
            : Kind is NDExprLiteralKind.Float or NDExprLiteralKind.Half && double.IsNaN(AsDouble());

        /// <summary>
        ///     Whether the value is part of what a formula is, and so of its kernel, instead of a coefficient that the next call
        ///     may change: the small numbers that have forms of their own (<c>x != 0</c>, <c>x * 1</c>), and a NaN, which decides
        ///     which of two NaNs an operation has to keep.
        /// </summary>
        internal bool IsOfTheFormula
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Kind switch
            {
                NDExprLiteralKind.Int => (long)_low is >= -1 and <= 2,
                NDExprLiteralKind.Float or NDExprLiteralKind.Half => IsShortOrNaN(BitConverter.UInt64BitsToDouble(_low)),
                NDExprLiteralKind.Bool => true,
                NDExprLiteralKind.Complex => HoldsNaN,
                _ => false,
            };
        }

        /// <summary>Whether a power by the value has a short form in some float loop. The float32 one looks at the exponent after
        ///     rounding it: 0.50000001 is a square root there.</summary>
        internal bool IsShortExponent => IsShortOrNaN((float)AsDouble());

        /// <summary>The exponents with a short form, which are also the numbers that formulas are written with, and NaN.</summary>
        /// <param name="v">A value.</param>
        /// <returns>True for 0, -0, 1, -1, 2, 0.5 and any NaN.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsShortOrNaN(double v)
        {
            double size = Math.Abs(v);
            // (false for every other finite number after one comparison: nothing past 2 is short)
            return !(size > 2) && (size is 0 or 1 || v is 2 or 0.5 || double.IsNaN(v));
        }

        /// <summary>The largest value of each integer dtype, ascending.</summary>
        private static ReadOnlySpan<long> Largest
            => new long[] { sbyte.MaxValue, byte.MaxValue, short.MaxValue, ushort.MaxValue, int.MaxValue, uint.MaxValue, long.MaxValue };

        /// <summary>The smallest value of each signed one, descending; the others' is 0.</summary>
        private static ReadOnlySpan<long> Smallest => new long[] { sbyte.MinValue, short.MinValue, int.MinValue, long.MinValue };

        /// <summary>Computes <see cref="RangeClass"/>: two numbers per dtype, for a value inside its limit and for the limit
        ///     itself.</summary>
        /// <param name="kind">An integer kind.</param>
        /// <param name="low">The value's bits.</param>
        /// <returns>The class.</returns>
        private static byte RangeClassOf(NDExprLiteralKind kind, ulong low)
        {
            if (kind == NDExprLiteralKind.UInt64)
                return low == ulong.MaxValue ? (byte)1 : (byte)0;
            long v = (long)low;
            int k = 0;
            if (v >= 0)
            {
                while (v > Largest[k])
                    k++;
                return (byte)(1 + 2 * k + (v == Largest[k] ? 1 : 0));
            }

            while (v < Smallest[k])
                k++;
            return (byte)(1 + 2 * (Largest.Length + k) + (v == Smallest[k] ? 1 : 0));
        }

        /// <summary>
        ///     One value for all that an expression is compiled alike for: the same kind, C# type and <see cref="RangeClass"/>. A
        ///     bound expression holds it in place of the value its first evaluation happened to have (the file header).
        /// </summary>
        /// <returns>A number that is no part of a formula, equal for two numbers whenever their kernels may be one.</returns>
        internal NDExprNumber Representative() => Kind switch
        {
            NDExprLiteralKind.Int => RangeClass switch
            {
                1 => Like(100), 3 => Like(200), 5 => Like(1000), 7 => Like(40_000), 9 => Like(100_000), 11 => Like(3_000_000_000), 13 => Like(10_000_000_000),
                15 => Like(-100), 17 => Like(-1000), 19 => Like(-100_000), 21 => Like(-10_000_000_000),
                _ => this,   // a limit is alone in its class
            },
            NDExprLiteralKind.UInt64 => RangeClass == 1 ? this : new(Kind, Own, 1UL << 63 | 12345),
            NDExprLiteralKind.Float or NDExprLiteralKind.Half => new(Kind, Own, BitConverter.DoubleToUInt64Bits(3.75)),
            NDExprLiteralKind.Complex => Of(new Complex(3.75, 2.25)),
            NDExprLiteralKind.Decimal => Of(3.75m),
            NDExprLiteralKind.Char => Of('k'),
            _ => this,
        };

        /// <summary>Another integer of this one's C# type.</summary>
        /// <param name="v">The integer.</param>
        /// <returns>The number.</returns>
        private NDExprNumber Like(long v) => new(Kind, Own, (ulong)v);

        // ---- conversions ------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     The Python scalar as an element of another dtype after a cast: np.asarray's int64, float64 or complex128 array of
        ///     it, converted like any array. An operand of a ufunc is not cast but packed into the ufunc's dtype
        ///     (<see cref="ConstNode.AdoptWeakType"/>), and differs: there 300 does not fit an int8, and an int past 2^53 is rounded
        ///     twice on its way to a float32.
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns>A number that <paramref name="dtype"/> holds exactly, or this one where the two are the same.</returns>
        internal NDExprNumber CastTo(NPTypeCode dtype)
        {
            // A decimal cannot hold every float: the arrays' cast makes 0 of the others.
            if (Kind == NDExprLiteralKind.Float && dtype == NPTypeCode.Decimal)
                return Of(Converts.ToDecimal(AsDouble()));
            if (Kind is not (NDExprLiteralKind.Int or NDExprLiteralKind.UInt64))
                return this;
            long bits = (long)_low;
            // Rounded once like NumPy's cast: .NET 8's own (float)ulong goes through a float64 and rounds twice.
            float single = Kind == NDExprLiteralKind.UInt64 ? Converts.ToSingle(_low) : bits;
            return dtype switch
            {
                NPTypeCode.SByte => Of((long)unchecked((sbyte)bits), NPTypeCode.Int64),
                NPTypeCode.Byte => Of((long)unchecked((byte)bits), NPTypeCode.Int64),
                NPTypeCode.Int16 => Of((long)unchecked((short)bits), NPTypeCode.Int64),
                NPTypeCode.UInt16 or NPTypeCode.Char => Of((long)unchecked((ushort)bits), NPTypeCode.Int64),
                NPTypeCode.Int32 => Of((long)unchecked((int)bits), NPTypeCode.Int64),
                NPTypeCode.UInt32 => Of((long)unchecked((uint)bits), NPTypeCode.Int64),
                NPTypeCode.Int64 => Of(bits, NPTypeCode.Int64),
                NPTypeCode.UInt64 => Of(unchecked((ulong)bits)),
                NPTypeCode.Single => Of(single, NPTypeCode.Single),
                // NumPy converts an integer to float16 through float32.
                NPTypeCode.Half => Of((double)(Half)single, NPTypeCode.Double),
                _ => this,
            };
        }

        /// <summary>
        ///     Writes the value where a kernel's prologue loads it from, in the dtype the literal took: what
        ///     <see cref="EmitLoad"/> puts on the stack for a constant, bit for bit.
        /// </summary>
        /// <param name="slot">The literal's place in the parameter block.</param>
        /// <param name="to">16 bytes.</param>
        /// <exception cref="OverflowException">A float that has to become a decimal is NaN, infinite or outside its range.</exception>
        /// <exception cref="NotSupportedException">The dtype is no number.</exception>
        internal unsafe void Write(in NDExprLiteralSlot slot, byte* to)
        {
            // Nearly every literal: a float beside float64, or an int beside one of the wide integers.
            if (slot.Cast == NPTypeCode.Empty && (slot.Type == NPTypeCode.Double && Kind == NDExprLiteralKind.Float || slot.Type == NPTypeCode.Int64 && Kind == NDExprLiteralKind.Int))
            {
                *(ulong*)to = _low;
                return;
            }

            if (slot.Cast != NPTypeCode.Empty)
            {
                CastTo(slot.Cast).Write(slot with { Cast = NPTypeCode.Empty }, to);
                return;
            }

            switch (slot.Type)
            {
                case NPTypeCode.Boolean: *(bool*)to = AsBoolean(); return;
                case NPTypeCode.Byte: *to = unchecked((byte)AsInt64()); return;
                case NPTypeCode.SByte: *(sbyte*)to = unchecked((sbyte)AsInt64()); return;
                case NPTypeCode.Int16: *(short*)to = unchecked((short)AsInt64()); return;
                case NPTypeCode.UInt16:
                case NPTypeCode.Char: *(ushort*)to = unchecked((ushort)AsInt64()); return;
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32: *(int*)to = unchecked((int)AsInt64()); return;
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64: *(long*)to = AsInt64(); return;
                case NPTypeCode.Half: *(Half*)to = (Half)AsDouble(); return;
                case NPTypeCode.Single: *(float*)to = (float)AsDouble(); return;
                case NPTypeCode.Double: *(double*)to = AsDouble(); return;
                case NPTypeCode.Decimal: *(decimal*)to = AsDecimal(); return;
                case NPTypeCode.Complex64:
                    *(Complex64*)to = (Complex64)AsComplex();
                    return;
                case NPTypeCode.Complex:
                {
                    var z = AsComplex();
                    *(Complex*)to = slot.Single ? new Complex((float)z.Real, (float)z.Imaginary) : z;
                    return;
                }
                default: throw new NotSupportedException($"a literal cannot be a {slot.Type}.");
            }
        }

        /// <summary>Pushes the value as a constant of a dtype, which it has adopted or was resolved to.</summary>
        /// <param name="il">The IL stream.</param>
        /// <param name="target">The dtype.</param>
        /// <exception cref="NotSupportedException">The dtype is no number.</exception>
        /// <exception cref="OverflowException">A float that has to become a decimal is NaN, infinite or outside its range.</exception>
        internal void EmitLoad(ILGenerator il, NPTypeCode target)
        {
            switch (target)
            {
                case NPTypeCode.Single:
                    il.Emit(OpCodes.Ldc_R4, (float)AsDouble());
                    return;
                case NPTypeCode.Double:
                    il.Emit(OpCodes.Ldc_R8, AsDouble());
                    return;
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                    il.Emit(OpCodes.Ldc_I8, AsInt64());
                    return;
                case NPTypeCode.Boolean:
                    // A bool's numeric value is exactly 0 or 1 (NumPy: bool(x) of a nonzero literal is True).
                    il.Emit(AsBoolean() ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                    return;
                // The IL stack holds sub-64-bit integers as int32 bit patterns — a uint32 above
                // int.MaxValue is its two's-complement image, exactly what Ldc_I4 wants. A narrower one has to be
                // in its dtype's range: what reads it from the stack (a comparison) takes all 32 bits. NumPy's typing
                // lets no other literal through; Compile's single dtype does.
                case NPTypeCode.Byte:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((byte)AsInt64()));
                    return;
                case NPTypeCode.SByte:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((sbyte)AsInt64()));
                    return;
                case NPTypeCode.Int16:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((short)AsInt64()));
                    return;
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                    il.Emit(OpCodes.Ldc_I4, (int)unchecked((ushort)AsInt64()));
                    return;
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                    il.Emit(OpCodes.Ldc_I4, unchecked((int)AsInt64()));
                    return;
                case NPTypeCode.Half:
                    // No Ldc for Half — load double then convert (Half consts arise from NEP50 weak
                    // adoption: f2_array + 2.5 stays f2; a strong Half literal stores its exact double).
                    il.Emit(OpCodes.Ldc_R8, AsDouble());
                    DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, NPTypeCode.Half);
                    return;
                case NPTypeCode.Decimal:
                {
                    // decimal(int lo, int mid, int hi, bool isNegative, byte scale) — exact for every
                    // literal kind (an integer literal is a scale-0 decimal, a decimal literal is itself).
                    int[] bits = decimal.GetBits(AsDecimal());
                    il.Emit(OpCodes.Ldc_I4, bits[0]);
                    il.Emit(OpCodes.Ldc_I4, bits[1]);
                    il.Emit(OpCodes.Ldc_I4, bits[2]);
                    il.Emit((bits[3] & unchecked((int)0x80000000)) != 0 ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0);
                    il.Emit(OpCodes.Ldc_I4, (bits[3] >> 16) & 0xFF);
                    il.Emit(OpCodes.Newobj, DecimalOfParts);
                    return;
                }
                case NPTypeCode.Complex64:
                    Complex64 narrow = (Complex64)AsComplex();
                    il.Emit(OpCodes.Ldc_R4, narrow.Real);
                    il.Emit(OpCodes.Ldc_R4, narrow.Imaginary);
                    il.Emit(OpCodes.Newobj, typeof(Complex64).GetConstructor(new[] { typeof(float), typeof(float) }));
                    return;
                case NPTypeCode.Complex:
                    il.Emit(OpCodes.Ldc_R8, AsComplex().Real);
                    il.Emit(OpCodes.Ldc_R8, AsComplex().Imaginary);
                    il.Emit(OpCodes.Newobj, ComplexOfParts);
                    return;
                default:
                    throw new NotSupportedException($"ConstNode cannot emit for output dtype {target}.");
            }
        }

        /// <summary>
        ///     Pushes a complex literal as NumPy's complex64 value: a <see cref="Complex"/> whose parts are rounded to float32
        ///     (overflow to infinity), as <c>CFLOAT_setitem</c> packs a Python complex. Used where the literal meets a float16 /
        ///     float32 operand in a comparison (<see cref="ComparisonNode"/>).
        /// </summary>
        /// <param name="il">The IL stream.</param>
        internal void EmitLoadComplex64(ILGenerator il)
        {
            il.Emit(OpCodes.Ldc_R8, (double)(float)AsComplex().Real);
            il.Emit(OpCodes.Ldc_R8, (double)(float)AsComplex().Imaginary);
            il.Emit(OpCodes.Newobj, ComplexOfParts);
        }

        /// <summary>
        ///     Pushes the value as a complex number whose parts, where they are 1, 0, -0 or -1, the JIT does not know the value of
        ///     (<see cref="DirectILKernelGenerator.EmitHiddenLiteral"/>): an operand of complex arithmetic.
        /// </summary>
        /// <param name="il">The IL stream.</param>
        internal void EmitLoadComplexHidden(ILGenerator il)
        {
            var z = AsComplex();
            foreach (double part in new[] { z.Real, z.Imaginary })
            {
                if (part is 0 or 1 or -1)
                    DirectILKernelGenerator.EmitHiddenLiteral(il, NPTypeCode.Double, part);
                else
                    il.Emit(OpCodes.Ldc_R8, part);
            }

            il.Emit(OpCodes.Newobj, ComplexOfParts);
        }

        /// <summary><c>new Complex(real, imaginary)</c>.</summary>
        private static readonly ConstructorInfo ComplexOfParts = typeof(Complex).GetConstructor(new[] { typeof(double), typeof(double) })
            ?? throw new MissingMethodException(typeof(Complex).FullName, ".ctor(double,double)");

        /// <summary><c>new decimal(lo, mid, hi, isNegative, scale)</c>.</summary>
        private static readonly ConstructorInfo DecimalOfParts
            = typeof(decimal).GetConstructor(new[] { typeof(int), typeof(int), typeof(int), typeof(bool), typeof(byte) })
              ?? throw new MissingMethodException(typeof(decimal).FullName, ".ctor(int,int,int,bool,byte)");

#pragma warning disable NDW012 // not a leak: MarkAsCSharpLiteral hands back the 0-d it was given (marked), which is returned to the caller that owns it
        /// <summary>
        ///     The 0-d operand NumPy's ufunc would see: a Python <c>bool</c> / <c>int</c> / <c>float</c> / <c>complex</c> (marked
        ///     weak), or the NumPy scalar a <c>Half</c> / <c>char</c> stands for, or a strong decimal — the marks
        ///     <see cref="NDArray.MarkAsCSharpLiteral{TArray}"/> gives a C# literal, so a refusal names the class NumPy names
        ///     (<c>_PyLongDType</c> for a Python int).
        /// </summary>
        /// <returns>A new 0-d array the caller owns.</returns>
        internal NDArray ToOperandArray() => Kind switch
        {
            NDExprLiteralKind.Bool => NDArray.MarkAsCSharpLiteral(NDArray.Scalar(_low != 0)),
            NDExprLiteralKind.Int => NDArray.MarkAsCSharpLiteral(Own switch
            {
                NPTypeCode.SByte => NDArray.Scalar((sbyte)(long)_low),
                NPTypeCode.Byte => NDArray.Scalar((byte)_low),
                NPTypeCode.Int16 => NDArray.Scalar((short)(long)_low),
                NPTypeCode.UInt16 => NDArray.Scalar((ushort)_low),
                NPTypeCode.UInt32 => NDArray.Scalar((uint)_low),
                NPTypeCode.UInt64 => NDArray.Scalar(_low),
                _ => NDArray.Scalar((long)_low),
            }),
            NDExprLiteralKind.UInt64 => NDArray.MarkAsCSharpLiteral(NDArray.Scalar(_low)),
            NDExprLiteralKind.Float => NDArray.MarkAsCSharpLiteral(Own == NPTypeCode.Single ? NDArray.Scalar((float)AsDouble()) : NDArray.Scalar(AsDouble())),
            NDExprLiteralKind.Complex => NDArray.MarkAsCSharpLiteral(NDArray.Scalar(AsComplex())),
            NDExprLiteralKind.Half => NDArray.MarkAsCSharpLiteral(NDArray.Scalar((Half)AsDouble())),
            NDExprLiteralKind.Decimal => NDArray.MarkAsCSharpLiteral(NDArray.Scalar(DecimalOfTheBits())),
            _ => NDArray.MarkAsCSharpLiteral(NDArray.Scalar((char)_low)),
        };
#pragma warning restore NDW012
    }

    public sealed partial class ConstNode
    {
        /// <summary>The value of a literal that is compiled in, as memory holds it at a dtype.</summary>
        /// <param name="type">The dtype it took.</param>
        /// <returns>Its bytes, zeros behind them.</returns>
        /// <exception cref="OverflowException">A float has to become a decimal and does not fit one.</exception>
        /// <exception cref="NotSupportedException">The dtype is no number.</exception>
        internal unsafe (ulong Low, ulong High) BytesAt(NPTypeCode type)
        {
            ulong* bytes = stackalloc ulong[2];
            bytes[0] = bytes[1] = 0;
            _value.Write(SlotAt(type), (byte*)bytes);
            return (bytes[0], bytes[1]);
        }
    }

    /// <summary>
    ///     A literal's place in a kernel's parameter block, after the 0-d operands: one for each dtype that a number has in the
    ///     expression.
    /// </summary>
    /// <param name="Number">Which of the evaluation's numbers.</param>
    /// <param name="Type">The dtype it took.</param>
    /// <param name="Cast">The dtype np.select casts it to first, else <see cref="NPTypeCode.Empty"/>.</param>
    /// <param name="Single">Whether it is a complex number rounded to complex64 (<see cref="NDExprNumber.EmitLoadComplex64"/>).</param>
    internal readonly record struct NDExprLiteralSlot(int Number, NPTypeCode Type, NPTypeCode Cast, bool Single);

    /// <summary>
    ///     The numbers one kernel gets from its evaluation: their places in the parameter block, and the locals its prologue loads
    ///     them into.
    /// </summary>
    /// <remarks>A kernel is several methods, one per memory pattern. Each runs the prologue and has locals of its own, which replace
    ///     the ones of the method emitted before it.</remarks>
    internal sealed class NDExprLiteralLocals
    {
        private readonly NDExprLiteralSlot[] _slots;
        private readonly int _first;
        private readonly LocalBuilder[] _scalars;
        private readonly LocalBuilder[] _vectors;

        /// <summary>Prepares the locals of some places.</summary>
        /// <param name="slots">The places, in the order of the block.</param>
        /// <param name="first">How many slots of the block come before them: the 0-d operands.</param>
        internal NDExprLiteralLocals(NDExprLiteralSlot[] slots, int first)
        {
            _slots = slots;
            _first = first;
            _scalars = new LocalBuilder[slots.Length];
            _vectors = new LocalBuilder[slots.Length];
        }

        /// <summary>The places that the numbers of an expression need.</summary>
        /// <param name="types">The typing pass's table: every node of the expression with its dtype.</param>
        /// <returns>The places, in an order that depends on nothing but the expression; empty for one without numbers that an
        ///     evaluation brings.</returns>
        internal static NDExprLiteralSlot[] SlotsOf(IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            List<NDExprLiteralSlot> slots = null;
            // A complex literal beside a float16 or float32 operand is compared at complex64, and at no other dtype: each literal
            // has one reader.
            HashSet<NDExpr> atComplex64 = null;
            foreach (var node in types.Keys)
                if (node is ComparisonNode comparison && comparison.LiteralAtComplex64(types) is { IsNumbered: true } literal)
                {
                    (atComplex64 ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(literal);
                    Add(literal.SlotAt(NPTypeCode.Complex, single: true));
                }

            foreach (var (node, type) in types)
                if (node is ConstNode { IsNumbered: true } literal && atComplex64?.Contains(literal) != true)
                    Add(literal.SlotAt(type));
            if (slots is null)
                return Array.Empty<NDExprLiteralSlot>();
            slots.Sort(static (a, b) => (a.Number, (int)a.Type, (int)a.Cast, a.Single).CompareTo((b.Number, (int)b.Type, (int)b.Cast, b.Single)));
            return slots.ToArray();

            void Add(NDExprLiteralSlot slot)
            {
                slots ??= new List<NDExprLiteralSlot>();
                if (!slots.Contains(slot))
                    slots.Add(slot);
            }
        }

        /// <summary>Emits the loading of the numbers, at a kernel's entry.</summary>
        /// <param name="il">The kernel's IL stream; left empty.</param>
        /// <param name="inVectors">The places whose vectors the loop's body reads; empty for a loop without a vector body. The
        ///     others are read by formulas that the prologue computes (NDExpr.Numbers.cs), and may have no vector.</param>
        /// <param name="lane">The vector body's lane dtype.</param>
        /// <param name="mixedWidth">Whether it is a mixed-width one.</param>
        /// <param name="sameWidth">Whether it is a same-width one.</param>
        internal void EmitPrologue(ILGenerator il, NDExprLiteralSlot[] inVectors, NPTypeCode lane, bool mixedWidth, bool sameWidth)
        {
            for (int s = 0; s < _slots.Length; s++)
            {
                var type = _slots[s].Type;
                NDExprParamPlan.EmitLoadAt(il, (_first + s) * NDExprParamPlan.SlotBytes, type);
                _scalars[s] = il.DeclareLocal(DirectILKernelGenerator.GetClrType(type));
                il.Emit(OpCodes.Stloc, _scalars[s]);
                _vectors[s] = Array.IndexOf(inVectors, _slots[s]) >= 0 ? NDExprParamPlan.EmitVectorOf(il, _scalars[s], type, lane, mixedWidth, sameWidth) : null;
            }
        }

        /// <summary>Emits a number's value, or its vector.</summary>
        /// <param name="il">The kernel's IL stream; the value is left on it.</param>
        /// <param name="slot">The number's place.</param>
        /// <param name="vector">Whether a vector body asks.</param>
        /// <exception cref="InvalidOperationException">The place is not one of this kernel's: a defect of the compile.</exception>
        internal void Emit(ILGenerator il, in NDExprLiteralSlot slot, bool vector)
        {
            int s = Array.IndexOf(_slots, slot);
            var local = s < 0 ? null : vector ? _vectors[s] : _scalars[s];
            il.Emit(OpCodes.Ldloc, local ?? throw new InvalidOperationException($"the kernel has no {(vector ? "vector" : "value")} of {slot}."));
        }
    }
}
