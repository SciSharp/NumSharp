using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Typing.cs — NumPy result_type pass over expression trees (Wave 6.1)
// =============================================================================
//
// Resolves every node of an NDExpr tree to the dtype NumPy 2.x would give the
// equivalent ufunc call, so a fused kernel computes EACH NODE at its own dtype
// and converts at node edges — bit-matching the unfused NumPy sequence
// (e.g. (i4*i4)+f8 wraps the multiply in int32 BEFORE promoting to float64).
//
// Rules below are pinned to NumPy 2.4.2 probes (see NDEvaluateTests):
//   • strong-strong promotion: NEP50. bool < ints < floats < complex; mixed
//     int/float promotes the int to its tier float (i8→f16, i16→f32, i32+→f64)
//     and takes the larger float — so int32+float32 → float64.
//   • weak python-scalar semantics for constants: an int literal adopts the
//     other operand's dtype (i4+2→i4, u1+2→u1, bool+2→i64, OverflowError when
//     it doesn't fit); a float literal forces float but adopts float width
//     (f2+2.5→f2, i4+2.5→f8).
//   • true_divide: int/bool common → float64 (even i8/i8).
//   • power: plain promotion, except bool,bool → int8. A negative integer
//     exponent is refused by the kernel, element by element, as NumPy's loop
//     does; one that does not fit the dtype is a literal's OverflowError.
//   • arctan2: promotion, then int/bool common → its tier float (i1→f16).
//   • unary math (sqrt/exp/log/trig/…): tier-float promotion
//     (bool/i8/u8→f16, i16/u16→f32, i32+→f64, floats preserved).
//   • comparisons / logical_not / isnan-family → bool.
//   • where: result_type of the branches; the condition is nonzero-tested at
//     its own dtype.
//
// The pass writes node→dtype into a reference-keyed side table consumed by
// the emission methods in NDExpr.cs (ctx.TypeOf). Legacy Compile() passes no
// table, and every node falls back to the single output dtype — emission is
// unchanged for existing Tier-3C users.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// Weak-scalar kind of a typing result (NEP50: python int/float literals
    /// adopt the dtype of the array they meet instead of forcing promotion).
    /// </summary>
    internal enum NDExprWeak : byte
    {
        None = 0,
        // Ordered as NEP50's Python-scalar category ladder (bool < int < float < complex): when two
        // literals meet with no array, the higher category decides the default dtype.
        Bool = 1,
        Int = 2,
        Float = 3,
        Complex = 4,
    }

    /// <summary>
    /// Result of typing one node: either a strong dtype (already recorded in
    /// the node-type table) or a weak scalar awaiting adoption by its parent.
    /// </summary>
    internal readonly struct NDExprTypeInfo
    {
        /// <summary>A strong node's dtype, or the NEP50 DEFAULT dtype a weak literal takes when no array adopts it.</summary>
        public readonly NPTypeCode Code;

        /// <summary>The kind of a weak literal, else <see cref="NDExprWeak.None"/>.</summary>
        public readonly NDExprWeak Weak;

        /// <summary>
        /// The dtype the operand has where nothing beside it gives it another: <see cref="Code"/> for a strong node, and for a
        /// weak literal that of the C# type it was written with, as in the statement (<c>np.sqrt(0.5f)</c> is a float32). Python's
        /// int and float are C#'s <c>int</c> and <c>double</c>, for which it is the NEP50 default.
        /// </summary>
        public readonly NPTypeCode Own;

        /// <summary>Whether this is a number as it was written, a literal of whatever C# type. Between two of them no array decides the
        /// loop of a ufunc, and their types do (<see cref="DTypePromotion.CommonNumberType"/>).</summary>
        internal readonly bool IsNumber;

        /// <summary>A typing result.</summary>
        /// <param name="code">The dtype, or a weak literal's default.</param>
        /// <param name="weak">The kind of a weak literal, or none.</param>
        /// <param name="own">The dtype of a literal's C# type.</param>
        /// <param name="isNumber">Whether it is a literal.</param>
        private NDExprTypeInfo(NPTypeCode code, NDExprWeak weak, NPTypeCode own, bool isNumber)
        {
            Code = code;
            Weak = weak;
            Own = own;
            IsNumber = isNumber;
        }

        /// <summary>Whether this is a literal that adopts another operand's dtype.</summary>
        public bool IsWeak => Weak != NDExprWeak.None;

        /// <summary>NEP50 default when a weak scalar meets no array: bool→bool, int→int64 (uint64 past long.MaxValue), float→float64, complex→complex128.
        /// It is what np.select and np.where make of a literal; a ufunc takes <see cref="Own"/>.</summary>
        public NPTypeCode DefaultCode => Code;

        /// <summary>Whether this is a Python int past int64, which no int64 loop takes.</summary>
        internal bool IsPastInt64 => Weak == NDExprWeak.Int && Code == NPTypeCode.UInt64;

        /// <summary>A node with a dtype of its own.</summary>
        /// <param name="code">The dtype.</param>
        /// <returns>The typing result.</returns>
        public static NDExprTypeInfo Strong(NPTypeCode code) => new(code, NDExprWeak.None, code, isNumber: false);

        /// <summary>A literal of a C# type that Python has no number for, beside an array too: <see cref="Half"/>, <c>char</c>, <c>decimal</c>.</summary>
        /// <param name="own">The dtype of its C# type.</param>
        /// <returns>The typing result, strong.</returns>
        internal static NDExprTypeInfo StrongNumber(NPTypeCode own) => new(own, NDExprWeak.None, own, isNumber: true);

        /// <summary>A weak literal.</summary>
        /// <param name="kind">Its kind.</param>
        /// <param name="own">The dtype of its C# type.</param>
        /// <param name="pastInt64">Whether it is an integer that only uint64 holds, which is what decides the dtype it has alone.</param>
        /// <returns>The typing result.</returns>
        internal static NDExprTypeInfo Literal(NDExprWeak kind, NPTypeCode own, bool pastInt64 = false)
            => new(pastInt64 ? NPTypeCode.UInt64 : NDExprTypeRules.DefaultOf(kind), kind, own, isNumber: true);

        /// <summary>The weak scalar a C# number stands for as an operand: Python's int, float or complex.</summary>
        /// <param name="clr">The number's own dtype: an integer one, float32, float64 or complex128
        /// (<see cref="NDArray.WasPythonLiteral"/> marks no other).</param>
        /// <returns>Its typing result.</returns>
        internal static NDExprTypeInfo OfLiteral(NPTypeCode clr) => Literal(clr switch
        {
            NPTypeCode.Single or NPTypeCode.Double => NDExprWeak.Float,
            NPTypeCode.Complex => NDExprWeak.Complex,
            _ => NDExprWeak.Int,
        }, clr);
    }

    /// <summary>
    /// NumPy 2.x (NEP50) dtype-promotion rules used by the expression typing
    /// pass. Self-contained over all 15 NPTypeCodes (Decimal/Complex follow
    /// NumSharp's conventions: Complex absorbs everything, Decimal absorbs
    /// every non-complex).
    /// </summary>
    internal static partial class NDExprTypeRules
    {
        internal static bool IsIntegerKind(NPTypeCode t)
            => t == NPTypeCode.Byte || t == NPTypeCode.SByte ||
               t == NPTypeCode.Int16 || t == NPTypeCode.UInt16 || t == NPTypeCode.Char ||
               t == NPTypeCode.Int32 || t == NPTypeCode.UInt32 ||
               t == NPTypeCode.Int64 || t == NPTypeCode.UInt64;

        internal static bool IsFloatKind(NPTypeCode t)
            => t == NPTypeCode.Half || t == NPTypeCode.Single || t == NPTypeCode.Double;

        internal static bool IsSignedInteger(NPTypeCode t)
            => t == NPTypeCode.SByte || t == NPTypeCode.Int16 ||
               t == NPTypeCode.Int32 || t == NPTypeCode.Int64;

        private static int SizeOf(NPTypeCode t) => DirectILKernelGenerator.GetTypeSize(t);

        /// <summary>
        /// The narrowest float whose range covers the integer dtype — NumPy's
        /// tier used both for unary float-promoting ufuncs and for mixed
        /// int/float binary promotion: bool/i8/u8 → f16, i16/u16 → f32,
        /// i32/u32/i64/u64 → f64.
        /// </summary>
        internal static NPTypeCode FloatTier(NPTypeCode intLike) => intLike switch
        {
            NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte => NPTypeCode.Half,
            NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char => NPTypeCode.Single,
            _ => NPTypeCode.Double,
        };

        /// <summary>
        /// NEP50 array-array promotion over the 15 NumSharp dtypes.
        /// </summary>
        /// <param name="a">The first dtype.</param>
        /// <param name="b">The second dtype.</param>
        /// <returns>The promoted dtype — the array-array table's answer (<c>np._nptypemap_arr_arr</c>).</returns>
        /// <remarks>
        ///     NumSharp's char dtype promotes as a uint16 (NumPy has no char), but where the uint16 answer IS the char's own
        ///     width — char beside bool or uint8 — the table keeps char, so the result is char, not uint16 (char + uint16 is
        ///     uint16). This returned uint16 for those two pairs before, so <c>np.select</c> / <c>np.choose</c> /
        ///     <c>np.r_</c> / <c>np.evaluate</c> typed a char-and-bool operation uint16 where <c>np.where</c> and the ufuncs
        ///     (the table) type it char.
        /// </remarks>
        internal static NPTypeCode PromoteStrong(NPTypeCode a, NPTypeCode b)
        {
            NPTypeCode r = PromoteStrongNumeric(a, b);
            // The uint16 a char operand was read as, beside a narrower unsigned / bool operand: the char itself.
            if (r == NPTypeCode.UInt16 && (a == NPTypeCode.Char || b == NPTypeCode.Char)
                && a != NPTypeCode.UInt16 && b != NPTypeCode.UInt16)
                return NPTypeCode.Char;
            return r;
        }

        /// <summary>
        ///     NEP 50 strong promotion over ANY NUMBER of NumSharp dtypes, independent of their order: NumPy's
        ///     <c>PyArray_ResultType</c> over arrays (<c>PyArray_PromoteDTypeSequence</c>), which the functions that convert
        ///     several operands to one common dtype run once over all of them (<c>np.choose</c>'s
        ///     <c>PyArray_ConvertToCommonType</c>). A left fold of <see cref="PromoteStrong"/> is NOT this: NEP 50's
        ///     promotion is not associative, so <c>[int16, uint16, float16]</c> folds to float64 (int16 + uint16 = int32,
        ///     then int32 + float16 = float64) where NumPy's sequence answers float32, and the fold's answer depends on the
        ///     operands' order.
        /// </summary>
        /// <param name="types">The strong operands' dtypes, at least one; read in order only to be counted.</param>
        /// <returns>The common dtype: for two dtypes exactly <see cref="PromoteStrong"/>'s answer (probed over every pair
        ///     of the 15), for more NumPy's sequence answer.</returns>
        /// <exception cref="ArgumentException"><paramref name="types"/> is empty.</exception>
        /// <exception cref="NotSupportedException">A type is the string lane (the numeric promotion refuses text; callers
        ///     resolve a text result by descriptor instead).</exception>
        /// <remarks>
        ///     NumSharp's two dtypes without a NumPy counterpart keep <see cref="PromoteStrong"/>'s rules, which the sequence
        ///     cannot know: complex128 wins over everything and decimal over everything else; a char operand is read as
        ///     uint16 (the masquerade NumSharp's promotion tables use) and a uint16 answer that is the char's own width
        ///     (no uint16 operand present) is the char again. Passing a char straight to the registry would let its
        ///     user-defined type number make it the sequence's "main" dtype and answer float64 for
        ///     <c>[int8, float16, char]</c>, where uint16's NumPy answer is float32.
        /// </remarks>
        internal static NPTypeCode PromoteStrongSequence(IReadOnlyList<NPTypeCode> types)
        {
            if (types is null || types.Count == 0)
                throw new ArgumentException("at least one dtype is required", nameof(types));
            if (types.Count == 1)
                return types[0];

            bool anyComplex = false, anyDecimal = false, anyChar = false, anyUInt16 = false;
            var asNumPy = new NPTypeCode[types.Count];
            for (int i = 0; i < types.Count; i++)
            {
                NPTypeCode t = types[i];
                anyComplex |= t == NPTypeCode.Complex;
                anyDecimal |= t == NPTypeCode.Decimal;
                anyChar |= t == NPTypeCode.Char;
                anyUInt16 |= t == NPTypeCode.UInt16;
                // The masquerade: the sequence promotes NumPy's dtypes, and char is uint16 to NumSharp's tables.
                asNumPy[i] = t == NPTypeCode.Char ? NPTypeCode.UInt16 : t;
            }

            // NumSharp-only dtypes first, in PromoteStrongNumeric's order (complex, then decimal), so a pair keeps the
            // pairwise table's answer and a longer list cannot rank them differently.
            if (anyComplex)
                return NPTypeCode.Complex;
            if (anyDecimal)
                return NPTypeCode.Decimal;

            // NumPy's order-independent reduction over NumPy's own dtypes (PyArray_PromoteDTypeSequence over the DType
            // classes; every operand is an array, so every operand is strong). The dtype layer is called directly: an
            // engine file does not call up into np.* (the R2 layering ratchet), and np._FindCommonType_Array runs this
            // same sequence. A builtin pair's common class IS the frozen array-array table, so a pair keeps it. Probed
            // against NumPy 2.4.2 over all 2,197 triples of its 13 dtypes: equal on every one.
            var metas = new DTypeMeta[asNumPy.Length];
            for (int i = 0; i < metas.Length; i++)
                metas[i] = DTypeRegistry.FromTypeCode(asNumPy[i]);
            NPTypeCode r = DTypePromotion.PromoteDTypeSequence(metas).TypeCode;
            // The char's own width again, as PromoteStrong maps it back for a pair.
            if (r == NPTypeCode.UInt16 && anyChar && !anyUInt16)
                return NPTypeCode.Char;
            return r;
        }

        /// <summary>
        /// The NEP50 array-array promotion with NumSharp's char read as uint16 (<see cref="PromoteStrong"/> maps a uint16
        /// result that is the char's own width back to char).
        /// </summary>
        /// <param name="a">The first dtype.</param>
        /// <param name="b">The second dtype.</param>
        /// <returns>The promoted dtype, a char operand counted as uint16.</returns>
        private static NPTypeCode PromoteStrongNumeric(NPTypeCode a, NPTypeCode b)
        {
            if (a == b)
                return a;

            if (a == NPTypeCode.Complex || b == NPTypeCode.Complex)
                return NPTypeCode.Complex;
            if (a == NPTypeCode.Decimal || b == NPTypeCode.Decimal)
                return NPTypeCode.Decimal;

            // Char rides as uint16 for promotion purposes (NumSharp-only dtype).
            if (a == NPTypeCode.Char) a = NPTypeCode.UInt16;
            if (b == NPTypeCode.Char) b = NPTypeCode.UInt16;
            if (a == b)
                return a;

            if (a == NPTypeCode.Complex64 || b == NPTypeCode.Complex64)
                return DTypePromotion.PromoteTypes(a, b);

            // bool is the weakest kind: promotes to the other operand.
            if (a == NPTypeCode.Boolean) return b;
            if (b == NPTypeCode.Boolean) return a;

            bool af = IsFloatKind(a), bf = IsFloatKind(b);
            if (af && bf)
                return SizeOf(a) >= SizeOf(b) ? a : b;

            if (af || bf)
            {
                // Mixed int/float: the int promotes to its tier float, then the
                // larger float wins — int32+float32 → float64 (NEP50).
                NPTypeCode f = af ? a : b;
                NPTypeCode tier = FloatTier(af ? b : a);
                return SizeOf(tier) >= SizeOf(f) ? tier : f;
            }

            // int + int
            bool asg = IsSignedInteger(a), bsg = IsSignedInteger(b);
            int sa = SizeOf(a), sb = SizeOf(b);
            if (asg == bsg)
                return sa >= sb ? a : b;

            // Mixed signedness: the signed type wins if strictly larger,
            // otherwise the next signed size up (uint64+signed → float64).
            NPTypeCode signed;
            int ssize, usize;
            if (asg)
            {
                signed = a;
                ssize = sa;
                usize = sb;
            }
            else
            {
                signed = b;
                ssize = sb;
                usize = sa;
            }

            if (ssize > usize)
                return signed;
            return usize switch
            {
                1 => NPTypeCode.Int16,
                2 => NPTypeCode.Int32,
                4 => NPTypeCode.Int64,
                _ => NPTypeCode.Double,
            };
        }

        /// <summary>
        /// Promotion of two typing results, applying NEP50 weak-scalar rules
        /// when either side is a literal: weak int adopts the strong dtype
        /// (bool → int64); weak float forces float kind but adopts float width
        /// (ints/bool → float64, f2 stays f2). Two weak operands resolve to the
        /// NEP50 defaults (np.where(c, 2, 3) → i64).
        /// </summary>
        /// <param name="l">The first operand.</param>
        /// <param name="r">The second operand.</param>
        /// <returns>The common dtype.</returns>
        internal static NPTypeCode PromoteMixed(in NDExprTypeInfo l, in NDExprTypeInfo r)
        {
            if (!l.IsWeak && !r.IsWeak)
                return PromoteStrong(l.Code, r.Code);

            // Two Python literals: the higher NEP50 category wins at its default dtype.
            if (l.IsWeak && r.IsWeak)
                return DefaultOf(l.Weak >= r.Weak ? l.Weak : r.Weak);

            var weak = l.IsWeak ? l : r;
            var strong = l.IsWeak ? r.Code : l.Code;

            switch (weak.Weak)
            {
                case NDExprWeak.Bool:
                    // A Python bool adopts every dtype (probed: bool+True→bool, i1+True→i1, f4+True→f4).
                    return strong;
                case NDExprWeak.Int:
                    return strong == NPTypeCode.Boolean ? NPTypeCode.Int64 : strong;
                case NDExprWeak.Float:
                    if (IsFloatKind(strong) || strong is NPTypeCode.Decimal or NPTypeCode.Complex or NPTypeCode.Complex64)
                        return strong;
                    return NPTypeCode.Double; // bool / any integer + float literal → f64
                default:
                    return strong == NPTypeCode.Complex64 ? strong : NPTypeCode.Complex;
            }
        }

        /// <summary>
        /// The dtype a two-operand ufunc promotes its operands to. It is <see cref="PromoteMixed(in NDExprTypeInfo, in NDExprTypeInfo)"/>,
        /// np.result_type, but for a literal beside an operand of a lower kind, which has no dtype for it to adopt: there the
        /// ufuncs keep the width of its C# type, <c>bool * (short)2</c> int16 and <c>int8 * 2f</c> float32, where np.where, np.clip
        /// and np.select go to Python's int64 and float64.
        /// </summary>
        /// <param name="l">The first operand.</param>
        /// <param name="r">The second operand.</param>
        /// <returns>The common dtype.</returns>
        /// <remarks>
        /// Read from the table the ufuncs read (<see cref="np._FindCommonArrayScalarType(NPTypeCode, NPTypeCode)"/>), so an
        /// expression and its statements cannot come apart. NumPy has no such literals: <c>int</c> and <c>double</c>, its int and
        /// float, are typed alike by both rules.
        /// <para>
        /// Two literals are NumPy scalars, or Python's numbers for <c>int</c>, <c>long</c>, <c>double</c> and Complex
        /// (<see cref="DTypePromotion.CommonNumberType"/>): <c>1.5f * 2</c> is a float32, which then leaves a float32 array one.
        /// </para>
        /// </remarks>
        internal static NPTypeCode PromoteUfunc(in NDExprTypeInfo l, in NDExprTypeInfo r)
        {
            if (l.IsNumber && r.IsNumber)
                return DTypePromotion.CommonNumberType(l.Own, r.Own);
            if (!l.IsWeak && !r.IsWeak)
                return PromoteStrong(l.Code, r.Code);
            var weak = l.IsWeak ? l : r;
            var strong = l.IsWeak ? r.Code : l.Code;
            return np._FindCommonArrayScalarType(strong, weak.Own);
        }

        internal static NPTypeCode NarrowWeakComplex(in NDExprTypeInfo left, in NDExprTypeInfo right,
            NPTypeCode common, bool numbersArePythonScalars = false)
        {
            if (common != NPTypeCode.Complex)
                return common;

            NDExprTypeInfo weak = left.Own == NPTypeCode.Complex ? left : right;
            NDExprTypeInfo other = left.Own == NPTypeCode.Complex ? right : left;
            if (!weak.IsWeak || weak.Own != NPTypeCode.Complex)
                return common;

            return other.Own == NPTypeCode.Half || other.Own == NPTypeCode.Single && !numbersArePythonScalars
                ? NPTypeCode.Complex64 : common;
        }

        /// <summary>Whether an operand takes its dtype from the other one alone, as <see cref="NDArray.WeakOperands"/> tells it of the
        /// statement's operands: a literal beside an array, or one of Python's own numbers beside a number of another type.</summary>
        /// <param name="operand">The operand.</param>
        /// <param name="other">The operand beside it.</param>
        /// <returns>False for two of Python's numbers, which meet at its default dtype.</returns>
        internal static bool IsWeakBeside(in NDExprTypeInfo operand, in NDExprTypeInfo other)
            => operand.IsWeak && (!other.IsNumber || NDArray.IsPythonsOwn(operand.Own) && !NDArray.IsPythonsOwn(other.Own));

        /// <summary>
        /// The one range check of a literal that the loop's dtype does not show. NumPy meets a bool array and a Python int in the
        /// int64 loop, in a comparison too, so an int past it is refused, although the loop here is the uint64 one of a C#
        /// <c>ulong</c>.
        /// </summary>
        /// <param name="l">The first operand of a two-operand ufunc.</param>
        /// <param name="r">The second operand.</param>
        /// <param name="loop">The ufunc's loop; a float loop rounds any int.</param>
        /// <exception cref="OverflowError">The int does not fit (<c>Python int too large to convert to C long</c>), as beside an
        /// array (<see cref="DefaultEngine.CheckWeakPyIntOperand"/>).</exception>
        internal static void CheckIntBesideBool(in NDExprTypeInfo l, in NDExprTypeInfo r, NPTypeCode loop)
        {
            if (IsIntegerKind(loop) && (l.IsPastInt64 && r is { IsWeak: false, Code: NPTypeCode.Boolean } || r.IsPastInt64 && l is { IsWeak: false, Code: NPTypeCode.Boolean }))
                CheckPyIntPacksIntoLoop(ulong.MaxValue, NPTypeCode.Boolean);
        }

        /// <summary>
        /// The dtype of a call whose operands are all Python scalars: the default of the highest kind among them.
        /// </summary>
        /// <param name="kind">That kind.</param>
        /// <returns>bool, int64, float64 or complex128. It is int64 for ints of any size: uint64 is what a value past int64 is
        /// ALONE (<c>np.sqrt(2**64 - 1)</c> reads a uint64), but <c>np.result_type(5, 2**64 - 1)</c> is int64, and a ufunc then
        /// cannot pack the value: <c>np.add(5, 2**64 - 1)</c> is an OverflowError.</returns>
        internal static NPTypeCode DefaultOf(NDExprWeak kind) => kind switch
        {
            NDExprWeak.Bool => NPTypeCode.Boolean,
            NDExprWeak.Int => NPTypeCode.Int64,
            NDExprWeak.Float => NPTypeCode.Double,
            _ => NPTypeCode.Complex,
        };

        /// <summary>
        /// The dtype two operands are COMPARED at. NumPy's comparison ufuncs promote like every
        /// other binary ufunc with one deliberate exception, the <c>qQ</c>/<c>Qq</c> loops
        /// (generate_umath.py): an int64 against a uint64 compares EXACTLY, where plain promotion
        /// would route both through float64 and call 2^63+1 equal to 2^63-1 past 2^53. Decimal
        /// holds every int64 and uint64 exactly, so comparing at Decimal reproduces those loops with
        /// no new comparator — and the pair never vectorizes anyway. Shared with the engine's
        /// comparison kernels (<see cref="Kernels.ComparisonKernelKey"/>).
        /// </summary>
        internal static NPTypeCode ComparisonType(NPTypeCode l, NPTypeCode r)
        {
            if ((l == NPTypeCode.Int64 && r == NPTypeCode.UInt64) || (l == NPTypeCode.UInt64 && r == NPTypeCode.Int64))
                return NPTypeCode.Decimal;
            return PromoteStrong(l, r);
        }

        /// <summary>
        /// Whether an integer literal fits <paramref name="dtype"/> without the OverflowError NEP50
        /// raises on adoption (<see cref="CheckIntLiteralFits"/>). Comparisons use it to compare an
        /// out-of-range literal exactly instead of raising (probed: <c>uint64 &gt; -1</c> is True,
        /// <c>int8 &gt; 300</c> is False, where <c>int8 + 300</c> raises).
        /// </summary>
        internal static bool IntLiteralFits(long value, NPTypeCode dtype)
        {
            (long min, ulong max) = IntBounds(dtype);
            return value >= min && (value < 0 || (ulong)value <= max);
        }

        /// <summary>
        /// The inclusive value range of an integer (or bool) dtype — NumPy's <c>np.iinfo(dtype)</c> as a
        /// (min, max) pair, with Char riding uint16's range (NumSharp-only dtype). A non-integer dtype
        /// returns the full long/ulong span, so a range test against it always passes: float, complex and
        /// decimal adoptions never overflow-check here.
        /// </summary>
        /// <param name="dtype">The dtype whose range is wanted.</param>
        /// <returns>The smallest and largest value the dtype holds; uint64's max does not fit a long, hence the ulong.</returns>
        internal static (long min, ulong max) IntBounds(NPTypeCode dtype) => dtype switch
        {
            NPTypeCode.Boolean => (0L, 1UL),
            NPTypeCode.Byte => (0L, (ulong)byte.MaxValue),
            NPTypeCode.SByte => ((long)sbyte.MinValue, (ulong)sbyte.MaxValue),
            NPTypeCode.Int16 => ((long)short.MinValue, (ulong)short.MaxValue),
            NPTypeCode.UInt16 => (0L, (ulong)ushort.MaxValue),
            NPTypeCode.Char => (0L, (ulong)char.MaxValue),
            NPTypeCode.Int32 => ((long)int.MinValue, (ulong)int.MaxValue),
            NPTypeCode.UInt32 => (0L, (ulong)uint.MaxValue),
            NPTypeCode.Int64 => (long.MinValue, (ulong)long.MaxValue),
            NPTypeCode.UInt64 => (0L, ulong.MaxValue),
            _ => (long.MinValue, ulong.MaxValue), // float adoptions never overflow-check
        };

        /// <summary>
        /// Output dtype of a float-producing unary ufunc (sqrt/exp/log/trig/…):
        /// the tier float for int/bool inputs, the input dtype for floats,
        /// Decimal/Complex preserved (NumSharp extension).
        /// </summary>
        internal static NPTypeCode UnaryFloatResult(NPTypeCode input)
        {
            if (input is NPTypeCode.Decimal or NPTypeCode.Complex or NPTypeCode.Complex64 || IsFloatKind(input))
                return input;
            return FloatTier(input);
        }

        /// <summary>
        /// NEP50 value check when an integer literal adopts an integer dtype —
        /// NumPy raises OverflowError ("Python integer 300 out of bounds for
        /// uint8") instead of wrapping.
        /// </summary>
        internal static void CheckIntLiteralFits(long value, NPTypeCode adopted)
        {
            if (!IntLiteralFits(value, adopted))
                throw new OverflowError(
                    string.Create(CultureInfo.InvariantCulture, $"Python integer {value} out of bounds for {adopted.AsNumpyDtypeName()}"));
        }

        /// <summary>
        /// The check a ufunc runs when it packs a weak Python-int ARRAY operand into its loop dtype:
        /// NumPy's <c>@TYPE@_safe_pyint_setitem</c> (numpy/_core/src/multiarray/arraytypes.c.src), under
        /// the LP64 data model whose texts NumSharp pins. It raises instead of wrapping, and it runs before
        /// any element is read, so an empty array raises too. <see cref="CheckIntLiteralFits"/> covers only
        /// values that fit a long; this one also covers values past long.MaxValue (a C# ulong literal).
        /// </summary>
        /// <param name="value">The Python int's value. 128 bits hold every C# integer literal, int64 and uint64 alike.</param>
        /// <param name="loop">The ufunc's resolved loop dtype, which the value must be packed into.</param>
        /// <exception cref="OverflowError">
        /// The value does not fit an integer <paramref name="loop"/>: NumPy's <c>OverflowError</c>
        /// "Python integer {value} out of bounds for {dtype}". When the value is past long.MaxValue the
        /// text is CPython's "Python int too large to convert to C long" instead, because NumPy first
        /// converts the value to a C long for every integer loop except uint32 and uint64 (both convert
        /// through C unsigned long). A bool loop packs nothing, but its weak int still goes through int64
        /// and fails with the same CPython text past long.MaxValue.
        /// </exception>
        /// <remarks>
        /// The platform split, probed on NumPy 2.4.2: C long is 64-bit on Linux and macOS (LP64) but 32-bit
        /// on Windows (LLP64). So on Windows every 8/16/32-bit loop already fails the C long conversion
        /// past ±2^31 ("Python int too large to convert to C long"), and int64/uint64 report "int too big to
        /// convert". For a C# value inside ±2^31 both platforms say "Python integer ... out of bounds", so the
        /// oracle corpus, which is generated on Windows, keeps to that range. The LP64 texts are pinned by unit tests.
        /// <para>
        /// Float, complex and decimal loops never raise here. A Python int converts to float with
        /// rounding: 100000 into float16 is +inf, with only a RuntimeWarning in NumPy.
        /// </para>
        /// </remarks>
        internal static void CheckPyIntPacksIntoLoop(Int128 value, NPTypeCode loop)
        {
            if (loop == NPTypeCode.Boolean)
            {
                // A Python int never adapts to a bool loop (the dtype= cast check reports it as int64),
                // but NumPy still converts it to int64 first, which only a value past long.MaxValue fails.
                if (value > long.MaxValue)
                    throw new OverflowError("Python int too large to convert to C long");
                return;
            }

            if (!IsIntegerKind(loop))
                return;

            (long min, ulong max) = IntBounds(loop);
            if (value >= min && value <= max)
                return;

            // NumPy converts through PyLong_AsLong for every integer loop except uint32 and uint64, and a
            // C# value can only miss the 64-bit C long on the high side (ulong past long.MaxValue).
            if (value > long.MaxValue && loop != NPTypeCode.UInt32 && loop != NPTypeCode.UInt64)
                throw new OverflowError("Python int too large to convert to C long");

            throw new OverflowError(
                string.Create(CultureInfo.InvariantCulture, $"Python integer {value} out of bounds for {loop.AsNumpyDtypeName()}"));
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        /// Resolve this node's NumPy result_type given the operand dtypes.
        /// Strong results are recorded into <paramref name="nodeTypes"/>;
        /// weak literals return without recording and are adopted by their
        /// parent via <see cref="AdoptWeakType"/>.
        /// </summary>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <returns>The node's dtype, or a weak literal's kind.</returns>
        /// <remarks>A node that several others read is typed for the first of them: an operation's dtype comes from what it reads,
        /// never from who reads it. Only a literal's depends on its reader, and in a bound tree each literal has one
        /// (<see cref="NDExprBindContext.ForReader"/>).</remarks>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal NDExprTypeInfo InferType(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            if (!IsLeaf && nodeTypes.TryGetValue(this, out var known))
                return NDExprTypeInfo.Strong(known);
            NDExprStack.Descend();
            return InferNode(inputTypes, nodeTypes);
        }

        /// <summary>One node's part of <see cref="InferType"/>: types the operands, applies the ufunc's rule and records the
        /// result.</summary>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <returns>The node's dtype, or a weak literal's kind.</returns>
        internal virtual NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
            => Definition.InferType(inputTypes, nodeTypes);

        /// <summary>
        /// Assign the dtype a weak literal adopts (NEP50). Only meaningful for
        /// <see cref="ConstNode"/>; any other node typing weak is a pass bug.
        /// </summary>
        internal virtual void AdoptWeakType(NPTypeCode adopted, Dictionary<NDExpr, NPTypeCode> nodeTypes)
            => throw new InvalidOperationException(
                $"{GetType().Name} cannot be weak-typed — typing pass bug.");

        /// <summary>
        /// Record a child's resolved dtype, adopting it at
        /// <paramref name="adoption"/> when the child is a weak literal.
        /// Returns the dtype the child will leave on the stack.
        /// </summary>
        private protected static NPTypeCode ResolveChild(
            NDExpr child, in NDExprTypeInfo info, NPTypeCode adoption,
            Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            if (!info.IsWeak)
                return info.Code;
            child.AdoptWeakType(adoption, nodeTypes);
            return adoption;
        }

        /// <summary>
        /// Run the NumPy typing pass and return the tree's resolved result
        /// dtype plus the per-node dtype table (consumed by typed emission).
        /// </summary>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <param name="isZeroD">Per input, whether it is a 0-d array, for the wording of a refusal alone; null when that is not
        /// known.</param>
        /// <returns>The root's dtype; a tree of literals alone takes NEP50's defaults.</returns>
        /// <exception cref="InvalidCastException">An np.select has a literal that does not cast to its dtype
        /// (<see cref="SelectNode.RefuseCasts"/>).</exception>
        internal NPTypeCode ResolveNumPyTypes(
            NPTypeCode[] inputTypes, out Dictionary<NDExpr, NPTypeCode> nodeTypes, bool[] isZeroD = null)
        {
            try
            {
                return ResolveTypes(inputTypes, isZeroD, out nodeTypes);
            }
            catch (InsufficientExecutionStackException)
            {
                Dictionary<NDExpr, NPTypeCode> types = null!;
                var resolved = NDExprStack.OnLargeStack(() => ResolveTypes(inputTypes, isZeroD, out types));
                nodeTypes = types;
                return resolved;
            }
        }

        /// <summary>The typing pass of <see cref="ResolveNumPyTypes"/>.</summary>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isZeroD">Per input, whether it is a 0-d array; null when that is not known.</param>
        /// <param name="nodeTypes">Receives every node's dtype.</param>
        /// <returns>The root's dtype.</returns>
        /// <exception cref="InvalidCastException">An np.select has a literal that does not cast to its dtype.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NPTypeCode ResolveTypes(NPTypeCode[] inputTypes, bool[] isZeroD, out Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            nodeTypes = new Dictionary<NDExpr, NPTypeCode>(ReferenceEqualityComparer.Instance);
            var rootInfo = InferType(inputTypes, nodeTypes);
            if (Holds(NDExprContent.Expands))
                SelectNode.RefuseCasts(this, nodeTypes, isZeroD);
            if (rootInfo.IsWeak)
            {
                // A literal and nothing else: the number as an array.
                AdoptWeakType(rootInfo.Own, nodeTypes);
                return rootInfo.Own;
            }

            return rootInfo.Code;
        }

        /// <summary>
        /// Compile the tree with NumPy 2.x result_type semantics: every node
        /// computes at its own NEP50-resolved dtype, conversions happen at
        /// node edges, and the kernel reads each operand at its NATIVE dtype
        /// (no iterator-side casting needed). <paramref name="resolvedType"/>
        /// receives the tree's result dtype — the output operand's dtype.
        /// SIMD engages iff the whole tree resolves to one SIMD-capable dtype.
        /// </summary>
        /// <param name="inputTypes">The dtype behind each <see cref="Input"/> leaf.</param>
        /// <param name="resolvedType">Receives the tree's NumPy result dtype.</param>
        /// <param name="cacheKey">An explicit kernel cache key, or null to derive one from the tree.</param>
        /// <returns>The compiled (cached) fused inner loop.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputTypes"/> is null.</exception>
        /// <exception cref="ArgumentException">An input type is not a storage dtype.</exception>
        /// <exception cref="InvalidOperationException">The tree embeds arrays, or reads an input past the list.</exception>
        public NDInnerLoopFunc CompileNumPy(
            NPTypeCode[] inputTypes, out NPTypeCode resolvedType, string? cacheKey = null)
        {
            if (inputTypes is null) throw new ArgumentNullException(nameof(inputTypes));
            if (Holds(NDExprContent.Extension))
                return ExpandExtensions().CompileNumPy(inputTypes, out resolvedType, cacheKey);
            inputTypes = CheckedInputTypes(inputTypes);
            try
            {
                return BindAndCompile(out resolvedType);
            }
            catch (InsufficientExecutionStackException)
            {
                NPTypeCode type = default;
                var kernel = NDExprStack.OnLargeStack(() => BindAndCompile(out type));
                resolvedType = type;
                return kernel;
            }

            NDInnerLoopFunc BindAndCompile(out NPTypeCode type)
            {
                // Binding a positional tree changes nothing but its literals: one that two nodes read becomes two, each typed
                // by its own reader; and it numbers the objects the tree calls, which the loop then brings itself. A tree with
                // arrays is left as it is, for the typing pass to refuse.
                var context = new NDExprBindContext();
                var tree = Holds(NDExprContent.Array) ? this : BindArrays(context);
                return NDExprCalleeLoop.Over(tree.CompileNumPy(inputTypes, null, out type, out _, cacheKey), context.Callees);
            }
        }

        /// <summary>
        /// <see cref="CompileNumPy(NPTypeCode[], out NPTypeCode, string)"/> with a parameter mask:
        /// an input flagged in <paramref name="isParam"/> is a 0-d array np.evaluate hoists into the
        /// kernel's aux block (see NDExpr.Params.cs) — the kernel streams only the unflagged inputs
        /// through the iterator and loads the parameters once in its prologue. The typing pass sees
        /// every input alike (a parameter is the strong 0-d scalar it always was); only the emitted
        /// loads and the kernel's operand list differ, which the cache key records.
        /// </summary>
        /// <param name="inputTypes">Every input's dtype, parameters included, in input order.</param>
        /// <param name="isParam">Per input, whether it is a hoisted parameter; null for none.</param>
        /// <param name="resolvedType">Receives the tree's NumPy result dtype.</param>
        /// <param name="literals">Receives the places of the tree's numbered literals: the kernel reads their values from the aux
        /// block, in this order, behind the parameters (NDExpr.Literals.cs). Empty for a tree that no evaluation bound.</param>
        /// <param name="cacheKey">An explicit kernel cache key, or null to derive one from the tree.</param>
        /// <param name="divide">Whether a tree too large for one kernel becomes several (<see cref="NDExprParts"/>); false for
        /// the parts themselves.</param>
        /// <param name="inVectors">Whether the functions stay in the vectors of a kernel where the engine has wider registers: what this
        /// tree is a part of would lose more by them than it gains.</param>
        /// <returns>The compiled (cached) fused inner loop over the iterator operands.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputTypes"/> is null.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal NDInnerLoopFunc CompileNumPy(NPTypeCode[] inputTypes, bool[]? isParam, out NPTypeCode resolvedType,
            out NDExprLiteralSlot[] literals, string? cacheKey = null, bool divide = true, bool inVectors = false)
        {
            if (inputTypes is null) throw new ArgumentNullException(nameof(inputTypes));

            var resolved = ResolveNumPyTypes(inputTypes, out var nodeTypes, isParam);
            resolvedType = resolved;
            if (Holds(NDExprContent.Expands))
            {
                var made = new List<(NDExpr, FunctionNode, NPTypeCode)>();
                var expanded = SelectNode.Expand(this, nodeTypes, made: made);
                expanded.ResolveNumPyTypes(inputTypes, out var again, isParam);
                SelectNode.CheckExpansions(made, again);
                return expanded.CompileNumPy(inputTypes, isParam, out _, out literals, cacheKey, divide, inVectors);
            }

            // Of the whole tree, before the formulas are taken out of it: the prologue that computes them reads their literals.
            literals = NDExprLiteralLocals.SlotsOf(nodeTypes);
            int hoisted = isParam is null ? 0 : Array.FindAll(isParam, static p => p).Length;

            // Distinct cache namespace from legacy Compile — same signature, different emission
            // contract. A kernel compiled for a test is its own entry, and so is each parameter mask.
            // (The mixed-width and same-width choices need no key component: each is a pure function
            // of the tree structure + input dtypes — both already in the key — and the host.)
            string key = (cacheKey ?? DeriveCacheKey(inputTypes, resolved)) + (Kernels switch { NDExprKernels.Planned => "|np", NDExprKernels.ByElement => "|np|s", _ => "|np|d" })
                                                                            + NDExprParamPlan.Create(inputTypes, isParam).KeySuffix;

            // A formula of numbers is computed before the loop, which reads it like a 0-d operand (NDExpr.Numbers.cs).
            var numbers = NDExprNumbers.Of(this, inputTypes, isParam, nodeTypes);
            if (numbers is null)
                return CompileLoop(inputTypes, isParam, nodeTypes, resolved, key, divide, ForceScalar, null, literals, hoisted, inVectors);
            numbers.Tree.ResolveNumPyTypes(numbers.Types, out nodeTypes, numbers.IsParam);
            return numbers.Tree.CompileLoop(numbers.Types, numbers.IsParam, nodeTypes, resolved, key, divide, ForceScalar, numbers, literals, hoisted, inVectors);
        }

        /// <summary>The rest of <see cref="CompileNumPy(NPTypeCode[], bool[], out NPTypeCode, out NDExprLiteralSlot[], string, bool)"/>:
        /// the loop over an expression whose formulas of numbers are inputs.</summary>
        /// <param name="inputTypes">Every input's dtype, parameters and formulas included.</param>
        /// <param name="isParam">Per input, whether it is a number: a hoisted parameter or a formula; null for none.</param>
        /// <param name="nodeTypes">The typing pass's table of this tree.</param>
        /// <param name="resolved">The tree's NumPy result dtype.</param>
        /// <param name="key">The kernel's cache key.</param>
        /// <param name="divide">Whether a tree that one kernel does not suit becomes several.</param>
        /// <param name="byElement">Whether to compute one element after another, whatever better way there is.</param>
        /// <param name="numbers">The formulas, or null.</param>
        /// <param name="literals">The numbered literals of the tree and of its formulas.</param>
        /// <param name="hoisted">How many slots of the aux block come before theirs: the hoisted 0-d operands.</param>
        /// <param name="inVectors">Whether the functions stay in the vectors of the kernel where the engine has wider ones: in inner loops
        /// too short for the engine to gain anything, and as a part of what would lose by them.</param>
        /// <returns>The compiled (cached) fused inner loop over the iterator operands.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDInnerLoopFunc CompileLoop(NPTypeCode[] inputTypes, bool[]? isParam, Dictionary<NDExpr, NPTypeCode> nodeTypes,
            NPTypeCode resolved, string key, bool divide, bool byElement, NDExprNumbers? numbers, NDExprLiteralSlot[] literals, int hoisted, bool inVectors = false)
        {
            // Where the engine has wider registers than the kernels, its functions pay when they save this tree more than all else in it loses by
            // them. The parts of the tree follow what is decided here.
            bool hasWider = NDExprRoutes.HasWiderFunction(nodeTypes), takesWider = hasWider && !inVectors && (Kernels == NDExprKernels.Divided || NDExprCosts.GainInWiderRegisters(nodeTypes));

            // Several expressions: each compiled as it would be alone, and run block by block.
            if (this is TupleNode tuple)
                return DirectILKernelGenerator.CachedFusedLoop(key, NDExprParts.CompileTuple(tuple, inputTypes, isParam, nodeTypes,
                    hasWider && !takesWider ? static (part, types, isParam) => new(part.CompileNumPy(types, isParam, out _, out var its, inVectors: true), its)
                        : static (part, types, isParam) => new(part.CompileNumPy(types, isParam, out _, out var its), its), numbers, literals, hoisted));

            var plan = NDExprParamPlan.Create(inputTypes, isParam);
            int nOps = plan.OperandCount;

            // The body of a scan: each element needs the one before it, so there are no vectors and no blocks
            // (NDExpr.Recurrences.cs).
            int carried = -1;
            foreach (var node in nodeTypes.Keys)
                if (node is InputNode { IsCarried: true } before)
                    carried = plan.Slots is null ? before.Index : plan.Slots[before.Index];
            byElement |= carried >= 0;
            divide &= carried < 0;

            // The v2 vector plan: one compute lane dtype W (the unique non-bool INPUT dtype — a
            // parameter counts, its vector must be Vector<W> too — or Boolean when every input is
            // bool), every node typed W or Boolean (a Boolean node rides as a lane mask), every node
            // with a vector emit at W. A NON-uniform tree may instead take the P5.2 MIXED-WIDTH
            // plan (lane = root dtype, half-lane operands/nodes ride partial Vector128s, edges
            // widen exactly) — mixedWidth then reshapes the operand locals, the parameter
            // broadcasts and the shell's loads below; or the P5.3 SAME-WIDTH plan (every non-bool
            // dtype of one size, each node at its own dtype, masks reinterpreted between them) —
            // sameWidth then types each non-bool operand and parameter at its own dtype, full width.
            // See NDExpr.Vector.cs.
            NPTypeCode lane = NPTypeCode.Empty;
            bool mixedWidth = false;
            bool sameWidth = false;
            // isParam lets the plan tell a hoisted bool parameter (portable constant mask) from a
            // streamed bool operand (host-dependent x86 byte→lane expansion).
            bool wantSimd = !byElement && NDExprVectorPlan.TryPlan(this, inputTypes, nodeTypes, out lane, out mixedWidth, out sameWidth, isParam);

            int work = 0;
            bool looksAtSteps = false;
            foreach (var node in nodeTypes.Keys)
            {
                work += node.IsLeaf ? 0 : wantSimd ? node.VectorWork(nodeTypes) : 1;
                looksAtSteps |= node.StepOperands(nodeTypes) != 0;
            }

            // A tree that one vector kernel holds is divided at those functions, and is that kernel for short inner loops, and as a part of what
            // loses by them: another one than its own under the same signature.
            string own = key;
            if (hasWider && (inVectors || !divide))
                key += "|v";
            Func<NDInnerLoopFunc>? undivided = wantSimd
                ? !takesWider || mixedWidth || sameWidth ? null
                    : () => CompileLoop(inputTypes, isParam, nodeTypes, resolved, own, divide: true, byElement: false, numbers, literals, hoisted, inVectors: true)
                : byElement ? null : () => CompileLoop(inputTypes, isParam, nodeTypes, resolved, own + "|e", divide: true, byElement: true, numbers, literals, hoisted);
            if (divide && NDExprParts.TryCompile(this, inputTypes, isParam, nodeTypes, wantSimd, work,
                    static (part, types, isParam) => new(part.CompileNumPy(types, isParam, out _, out var its, divide: false), its),
                    numbers, literals, hoisted, undivided, takesWider) is { } loop)
                return DirectILKernelGenerator.CachedFusedLoop(key, loop);

            // The nodes that several others read, each kept in a local once computed (NDExpr.SharedNodes.cs); null for the
            // usual tree, which has none. The two bodies hold different types, so each has its own locals.
            var shared = NDExprSharedNodes.Of(this, nodeTypes);
            var scalarShared = NDExprSharedLocals.For(shared);
            var vectorShared = wantSimd ? NDExprSharedLocals.For(shared) : null;
            // Which exponents and bounds read no array: they get NumPy's other loop (NDExpr.Steps.cs).
            var still = looksAtSteps ? NDExprStillValues.Of(this, isParam) : null;
            var callees = Holds(NDExprContent.Callee) ? NDExprCalleeLocals.Of(nodeTypes.Keys) : null;
            var given = literals.Length == 0 ? null : new NDExprLiteralLocals(literals, hoisted);
            // The vectors are for what this loop reads; a formula's literals may have a dtype that no vector of its lane has.
            var vectorLiterals = given is null || !wantSimd ? Array.Empty<NDExprLiteralSlot>()
                : numbers is null ? literals
                : NDExprLiteralLocals.SlotsOf(nodeTypes);

            // Parameter locals are declared by the prologue (emitted first, at kernel entry) and read
            // by the bodies through the context — the arrays are shared by closure.
            LocalBuilder[]? paramScalar = plan.ParamCount > 0 ? new LocalBuilder[plan.ParamCount] : null;
            LocalBuilder[]? paramVector = plan.ParamCount > 0 && wantSimd ? new LocalBuilder[plan.ParamCount] : null;
            var laneType = lane;
            bool mixedPrologue = mixedWidth;
            bool sameWidthPrologue = sameWidth;
            // Which parameters the tree reads: every node the typing pass met is in nodeTypes, so its Input leaves are
            // the read inputs. A program over a call's whole input list (an Average's values / weights trees) can carry
            // a parameter it never reads, whose vector the plan never vetted (NDExprParamPlan.EmitPrologue).
            bool[]? paramRead = null;
            if (paramVector is not null)
            {
                paramRead = new bool[plan.ParamCount];
                foreach (var node in nodeTypes.Keys)
                    if (node is InputNode leaf && plan.ParamIndex![leaf.Index] is var j && j >= 0)
                        paramRead[j] = true;
            }
            Action<ILGenerator>? prologue = plan.ParamCount == 0 && given is null
                ? callees is null ? null : callees.EmitPrologue
                : il =>
                {
                    // The literals first: the formulas among the parameters are computed from them.
                    given?.EmitPrologue(il, vectorLiterals, laneType, mixedPrologue, sameWidthPrologue);
                    if (plan.ParamCount != 0)
                        plan.EmitPrologue(il, paramScalar!, paramVector, laneType, auxByteOffset: 0, mixedPrologue, sameWidthPrologue, paramRead, numbers, given);
                    callees?.EmitPrologue(il);
                };

            // Whether the operations have to keep NumPy's NaN, or the loop need only look for one in the result (NDExpr.NaNs.cs).
            var nans = NaNsOf(nodeTypes, resolved);

            // The loop loads an iterator operand when a body asks for it: an element's value, or its vector (in uniform mode the
            // lane's vector, a bool operand a mask of it; in mixed-width mode each operand's own container; in same-width mode
            // its own dtype at full width).
            DirectILKernelGenerator.FusedBody scalarBody = (il, operand) =>
            {
                scalarShared?.BeginBody(il);
                var ctx = new NDExprCompileContext(inputTypes, resolved, Array.Empty<LocalBuilder>(), vectorMode: false, nodeTypes,
                    NPTypeCode.Empty, plan.Slots, plan.ParamIndex, paramScalar)
                    { Shared = scalarShared, Operand = operand, Still = still, Callees = callees, Literals = given, AnyNaN = nans == NDExprNaNs.Hidden };
                ctx.EmitScalar(il, this);
            };

            DirectILKernelGenerator.FusedBody VectorBody(bool anyNaN) => (il, operand) =>
            {
                vectorShared?.BeginBody(il);
                var ctx = new NDExprCompileContext(inputTypes, resolved, Array.Empty<LocalBuilder>(), vectorMode: true, nodeTypes,
                    laneType, plan.Slots, plan.ParamIndex, paramVector, mixedWidth)
                    { Shared = vectorShared, Operand = operand, Still = still, Literals = given, AnyNaN = anyNaN };
                ctx.EmitVector(il, this);
            };
            DirectILKernelGenerator.FusedBody? vectorBody = wantSimd ? VectorBody(nans == NDExprNaNs.Hidden) : null;

            var operandTypes = new NPTypeCode[nOps + 1];
            Array.Copy(plan.OperandTypes, operandTypes, nOps);
            operandTypes[nOps] = resolved;

            return DirectILKernelGenerator.CompileFusedInnerLoop(new DirectILKernelGenerator.FusedLoopSource
            {
                OperandTypes = operandTypes,
                ReadOnce = plan.ReadOnce(this, nodeTypes.Keys),
                Carried = carried,
                Lane = wantSimd ? lane : resolved,
                ScalarBody = scalarBody,
                VectorBody = vectorBody,
                WatchedBody = wantSimd && nans == NDExprNaNs.Watched ? VectorBody(anyNaN: true) : null,
                AvxBody = wantSimd && nans == NDExprNaNs.Watched ? AvxArithmetic(nodeTypes, lane, plan, paramScalar, given) : null,
                Prologue = prologue,
                MixedWidth = mixedWidth,
                SameWidth = sameWidth,
                Operations = work,
                Key = key,
            });
        }
    }

    public sealed partial class InputNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            if (_index >= inputTypes.Length)
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"Input({_index}) out of range; typing provided {inputTypes.Length} inputs."));
            nodeTypes[this] = inputTypes[_index];
            return NDExprTypeInfo.Strong(inputTypes[_index]);
        }
    }

    public sealed partial class ConstNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            switch (Kind)
            {
                case NDExprLiteralKind.Bool: return NDExprTypeInfo.Literal(NDExprWeak.Bool, Own);
                case NDExprLiteralKind.Int: return NDExprTypeInfo.Literal(NDExprWeak.Int, Own);
                case NDExprLiteralKind.UInt64: return NDExprTypeInfo.Literal(NDExprWeak.Int, Own, pastInt64: true);
                case NDExprLiteralKind.Float: return NDExprTypeInfo.Literal(NDExprWeak.Float, Own);
                case NDExprLiteralKind.Complex: return NDExprTypeInfo.Literal(NDExprWeak.Complex, Own);
                default:
                    // Half / decimal / char: a NumPy-scalar-like STRONG literal — records itself like
                    // any strong node and takes part in promotion as a 0-d array of its dtype.
                    nodeTypes[this] = Own;
                    return NDExprTypeInfo.StrongNumber(Own);
            }
        }

        /// <inheritdoc/>
        /// <exception cref="OverflowError">A Python int does not fit the integer dtype. Whether it does is the same for every
        /// value of its class (<see cref="NDExprNumber.RangeClass"/>); the text names the value.</exception>
        internal override void AdoptWeakType(NPTypeCode adopted, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            bool intTarget = NDExprTypeRules.IsIntegerKind(adopted) || adopted == NPTypeCode.Boolean;
            if (Kind == NDExprLiteralKind.Int && intTarget && !NDExprTypeRules.IntLiteralFits(IntegerValue, adopted))
                NDExprTypeRules.CheckIntLiteralFits(Shown.AsInt64(), adopted);
            else if (Kind == NDExprLiteralKind.UInt64)
                NDExprTypeRules.CheckPyIntPacksIntoLoop((ulong)Shown.AsInt64(), adopted);
            nodeTypes[this] = adopted;
        }

        /// <summary>
        /// For a comparison: the weak integer literal does not fit <paramref name="dtype"/>, so
        /// NumPy compares exactly instead of raising (see <see cref="NDExprTypeRules.IntLiteralFits"/>).
        /// </summary>
        internal bool IsOutOfRangeIntegerFor(NPTypeCode dtype)
        {
            if (!(NDExprTypeRules.IsIntegerKind(dtype) || dtype == NPTypeCode.Boolean))
                return false;
            return Kind switch
            {
                NDExprLiteralKind.Int => !NDExprTypeRules.IntLiteralFits(IntegerValue, dtype),
                NDExprLiteralKind.UInt64 => dtype != NPTypeCode.UInt64,
                _ => false,
            };
        }
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var lt = _left.InferType(inputTypes, nodeTypes);
            var rt = _right.InferType(inputTypes, nodeTypes);
            NPTypeCode common = NDExprTypeRules.PromoteUfunc(lt, rt);
            if (_op is BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply or BinaryOp.Divide)
                common = NDExprTypeRules.NarrowWeakComplex(lt, rt, common, numbersArePythonScalars: lt.IsNumber && rt.IsNumber);
            bool intish = common == NPTypeCode.Boolean || NDExprTypeRules.IsIntegerKind(common);

            NPTypeCode result = _op switch
            {
                // true_divide: integer/bool inputs always produce float64
                // (NumPy's TrueDivision resolver — even int8/int8 → f64).
                BinaryOp.Divide when intish => NPTypeCode.Double,

                // power/remainder/floor_divide/fmod have no bool loop; bool inputs
                // fall to the int8 loop (probed: power(?,?)→i8, remainder(?,?)→i8,
                // floor_divide(?,?)→i8, fmod(?,?)→i8).
                BinaryOp.Power or BinaryOp.Mod or BinaryOp.FloorDivide or BinaryOp.Fmod
                    when common == NPTypeCode.Boolean => NPTypeCode.SByte,

                // Float-only ufuncs whose loop is picked PER INPUT (the widest tier float, the same
                // resolver arctan2 uses): int/bool promote to their tier float (i1→f16, i2→f32,
                // i4+→f64) — unlike divide's flat f64. arctan2(int8, uint8) is float16, though
                // int8+uint8 is int16. copysign/nextafter/logaddexp/logaddexp2/hypot/heaviside share
                // arctan2's ee/ff/dd loop set exactly (probed 2.4.2).
                (BinaryOp.ATan2 or BinaryOp.CopySign or BinaryOp.NextAfter or BinaryOp.LogAddExp
                    or BinaryOp.LogAddExp2 or BinaryOp.Hypot or BinaryOp.Heaviside) when intish
                    => WidestFloatTier(NDExprTypeRules.IsWeakBeside(lt, rt) ? common : lt.Own, NDExprTypeRules.IsWeakBeside(rt, lt) ? common : rt.Own),

                // The same float-only family (and fmod) has NO complex loop: NumPy raises the
                // coercion TypeError (recorded verbatim in the evaluate oracle's error tier).
                // floor_divide and remainder have none either (probed
                // 2.5.4: c16 // c16, c16 % 2); typing let them through to the emitter, whose own
                // NotSupportedException ("Operation FloorDivide not supported for Complex") was the only report.
                (BinaryOp.ATan2 or BinaryOp.CopySign or BinaryOp.NextAfter or BinaryOp.LogAddExp or BinaryOp.LogAddExp2
                    or BinaryOp.Hypot or BinaryOp.Heaviside or BinaryOp.Fmod
                    or BinaryOp.FloorDivide or BinaryOp.Mod)
                    when common == NPTypeCode.Complex => throw NoLoopNotSupported(_op),

                // Bit shifts: integer loops only — a bool pair falls to the int8 loop, an integer
                // pair keeps its promoted integer dtype, and float/complex/decimal (plus uint64+signed,
                // which promotes to float64) have no loop.
                BinaryOp.LeftShift or BinaryOp.RightShift => ShiftResult(_op, common),

                // gcd/lcm: integer loops ONLY. A bool pair (common == Boolean) has no loop — unlike the
                // shifts — but bool+integer is valid (bool promotes to the integer). The no-loop message
                // is the signature-specific "did not contain a loop" form carrying the INPUT dtype tuple.
                BinaryOp.Gcd or BinaryOp.Lcm => GcdLcmResult(_op, common, lt, rt),

                BinaryOp.Subtract when common == NPTypeCode.Boolean
                    => throw new TypeError(
                        "numpy boolean subtract, the `-` operator, is not supported, " +
                        "use the bitwise_xor, the `^` operator, or the logical_xor function instead."),

                // NumPy's coercion refusal is a plain TypeError, as np.bitwise_and raises it (probed 2.5.4).
                BinaryOp.BitwiseAnd or BinaryOp.BitwiseOr or BinaryOp.BitwiseXor
                    when !intish && common != NPTypeCode.Boolean
                    => throw new TypeError(
                        $"ufunc '{BitwiseName(_op)}' not supported for the input types, and the inputs " +
                        "could not be safely coerced to any supported types according to the casting rule ''safe''"),

                _ => common,
            };

            NDExprTypeRules.CheckIntBesideBool(lt, rt, result);
            ResolveChild(_left, lt, result, nodeTypes);
            ResolveChild(_right, rt, result, nodeTypes);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        private static string BitwiseName(BinaryOp op) => op switch
        {
            BinaryOp.BitwiseAnd => "bitwise_and",
            BinaryOp.BitwiseOr => "bitwise_or",
            _ => "bitwise_xor",
        };

        private static NPTypeCode WidestFloatTier(NPTypeCode l, NPTypeCode r)
        {
            var tl = NDExprTypeRules.FloatTier(l);
            var tr = NDExprTypeRules.FloatTier(r);
            return DirectILKernelGenerator.GetTypeSize(tl) >= DirectILKernelGenerator.GetTypeSize(tr) ? tl : tr;
        }

        /// <summary>
        /// Result dtype of a bit shift (left_shift / right_shift). A bool pair falls to the int8 loop
        /// (NumPy: left_shift(?,?) → int8); an integer common keeps its promoted dtype; anything else —
        /// float, complex, decimal, and the uint64+signed pair (which <see cref="NDExprTypeRules.PromoteStrong"/>
        /// sends to float64) — has NO shift loop and throws the coercion TypeError NumPy raises.
        /// </summary>
        /// <param name="op">The shift op (for the ufunc name in the no-loop message).</param>
        /// <param name="common">The operands' promoted dtype.</param>
        /// <returns>int8 for a bool pair, else the integer <paramref name="common"/>.</returns>
        /// <exception cref="TypeError"><paramref name="common"/> is not an integer dtype (no loop): NumPy's coercion text.</exception>
        private static NPTypeCode ShiftResult(BinaryOp op, NPTypeCode common)
        {
            if (common == NPTypeCode.Boolean) return NPTypeCode.SByte;
            if (NDExprTypeRules.IsIntegerKind(common)) return common;
            throw NoLoopNotSupported(op);
        }

        /// <summary>
        /// Result dtype of gcd / lcm. Valid only when the operands promote to a REAL integer dtype
        /// (<see cref="NDExprTypeRules.IsIntegerKind"/> excludes Boolean, so a bool/bool pair is a
        /// no-loop even though a bool+integer pair is fine — the bool promotes to the integer). Every
        /// other common — Boolean, float, complex, decimal, and the uint64+signed pair (float64) — has
        /// no loop and throws the signature-specific "did not contain a loop" TypeError that names the
        /// two INPUT dtypes (NumPy reports the operands, not the promoted common).
        /// </summary>
        /// <param name="op">The op (gcd / lcm) for the ufunc name in the no-loop message.</param>
        /// <param name="common">The operands' promoted dtype.</param>
        /// <param name="lt">Left operand's typing result (its dtype names the message tuple).</param>
        /// <param name="rt">Right operand's typing result.</param>
        /// <returns>The integer <paramref name="common"/>.</returns>
        /// <exception cref="UFuncNoLoopError"><paramref name="common"/> is not a real integer dtype (no loop): NumPy's "did not contain a loop" text.</exception>
        private static NPTypeCode GcdLcmResult(BinaryOp op, NPTypeCode common, in NDExprTypeInfo lt, in NDExprTypeInfo rt)
        {
            if (NDExprTypeRules.IsIntegerKind(common)) return common;
            throw NoLoopDidNotContain(op, lt, rt);
        }

        /// <summary>The coercion-form no-loop refusal NumPy's legacy type resolver raises for shift/fmod/copysign-family
        /// cells (verbatim; NumPy's class is a plain <see cref="TypeError"/>, not a <see cref="UFuncTypeError"/>).</summary>
        /// <param name="op">The binary operation.</param>
        /// <returns>The exception (not thrown).</returns>
        private static TypeError NoLoopNotSupported(BinaryOp op)
            => new($"ufunc '{UfuncName(op)}' not supported for the input types, and the inputs could not " +
                   "be safely coerced to any supported types according to the casting rule ''safe''");

        /// <summary>The signature-specific no-loop refusal NumPy raises for gcd/lcm (its
        /// <see cref="UFuncNoLoopError"/>), carrying the two INPUT dtype classes (e.g. <c>(Float32DType, _PyFloatDType)
        /// -> None</c>).</summary>
        /// <param name="op">The binary operation.</param>
        /// <param name="l">The left input.</param>
        /// <param name="r">The right input.</param>
        /// <returns>The exception (not thrown).</returns>
        private static UFuncNoLoopError NoLoopDidNotContain(BinaryOp op, in NDExprTypeInfo l, in NDExprTypeInfo r)
        {
            // Two of Python's numbers are both named as such, though neither takes its dtype from the other.
            static DTypeMeta ClassOf(in NDExprTypeInfo operand, in NDExprTypeInfo other)
                => DefaultEngine.OperandClass(operand.Own, operand.IsWeak && (!other.IsNumber || NDArray.IsPythonsOwn(operand.Own)));
            return new(UfuncName(op), 2, ClassOf(l, r), ClassOf(r, l), null);
        }

        /// <summary>NumPy's ufunc name for the Phase-4 binary ops (used only in the no-loop error texts).</summary>
        /// <param name="op">The binary operation.</param>
        /// <returns>NumPy's ufunc name (<c>floor_divide</c>, <c>remainder</c>, <c>left_shift</c>, …).</returns>
        private static string UfuncName(BinaryOp op) => op switch
        {
            BinaryOp.FloorDivide => "floor_divide",
            BinaryOp.Mod => "remainder",
            BinaryOp.Fmod => "fmod",
            BinaryOp.ATan2 => "arctan2",
            BinaryOp.CopySign => "copysign",
            BinaryOp.NextAfter => "nextafter",
            BinaryOp.LogAddExp => "logaddexp",
            BinaryOp.LogAddExp2 => "logaddexp2",
            BinaryOp.Hypot => "hypot",
            BinaryOp.Heaviside => "heaviside",
            BinaryOp.Gcd => "gcd",
            BinaryOp.Lcm => "lcm",
            BinaryOp.LeftShift => "left_shift",
            BinaryOp.RightShift => "right_shift",
            _ => op.ToString().ToLowerInvariant(),
        };

    }

    public sealed partial class UnaryNode
    {
        private static bool IsFloatPromoting(UnaryOp op) => op switch
        {
            UnaryOp.Sqrt or UnaryOp.Cbrt or
            UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1 or
            UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.Log1p or
            UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan or
            UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh or
            UnaryOp.ASin or UnaryOp.ACos or UnaryOp.ATan or
            UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh or
            UnaryOp.Deg2Rad or UnaryOp.Rad2Deg or
            // np.rint is float-tier (unlike np.round, which preserves the input dtype) — its result
            // dtype is exactly UnaryFloatResult (bool/i1/u1→f16, i2/u2→f32, i4+→f64; float/complex/decimal
            // preserved, probed 2.4.2), so it rides this branch. Its KERNEL is still Round (aliased at emit).
            UnaryOp.Rint => true,
            _ => false,
        };

        /// <summary>NumPy's name of a ufunc of one operand that has float loops and no complex one, whose dtype rule is
        /// otherwise the general one.</summary>
        /// <param name="op">The operation.</param>
        /// <returns>The name; null for every other operation.</returns>
        private static string RealOnlyName(UnaryOp op) => op switch
        {
            UnaryOp.Floor => "floor",
            UnaryOp.Ceil => "ceil",
            UnaryOp.Truncate => "trunc",
            UnaryOp.Cbrt => "cbrt",
            UnaryOp.Deg2Rad => "deg2rad",
            UnaryOp.Rad2Deg => "rad2deg",
            _ => null,
        };

        /// <inheritdoc/>
        /// <exception cref="TypeError">NumPy has no loop for the operand's dtype.</exception>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var ct = _child.InferType(inputTypes, nodeTypes);
            var childType = ct.Own;

            bool complex = childType is NPTypeCode.Complex or NPTypeCode.Complex64;
            NPTypeCode result;
            if (_op == UnaryOp.Abs && complex)
            {
                result = childType == NPTypeCode.Complex64 ? NPTypeCode.Single : NPTypeCode.Double;
            }
            else if (_op == UnaryOp.Fabs || _op == UnaryOp.Spacing)
            {
                // np.fabs / np.spacing — FLOAT-only ufuncs (ee/ff/dd loops + NumSharp's decimal
                // extension): int/bool promote to their tier float (i1→f16, i2→f32, i4+→f64), floats
                // and decimal are preserved, and COMPLEX has NO loop (NumPy raises the coercion
                // TypeError, recorded verbatim in the evaluate oracle's error tier). They cannot ride
                // IsFloatPromoting below, which PRESERVES complex (sqrt(complex) → complex).
                // Every no-loop refusal below is NumPy's plain TypeError (probed 2.5.4), as the library's own np.*
                // function raises it; the fused nodes raised NotSupportedException.
                if (complex)
                    throw new TypeError(
                        $"ufunc '{(_op == UnaryOp.Fabs ? "fabs" : "spacing")}' not supported for the input types, " +
                        "and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
                result = NDExprTypeRules.UnaryFloatResult(childType);
            }
            else if (_op == UnaryOp.SignBit)
            {
                // np.signbit — bool result at every REAL dtype (signed-int two's-complement MSB;
                // unsigned/bool/char always False; float raw sign bit). COMPLEX has NO loop.
                if (complex)
                    throw new TypeError(
                        "ufunc 'signbit' not supported for the input types, and the inputs could not be safely " +
                        "coerced to any supported types according to the casting rule ''safe''");
                result = NPTypeCode.Boolean;
            }
            else if (_op == UnaryOp.IsPosInf || _op == UnaryOp.IsNegInf)
            {
                // np.isposinf / np.isneginf are FUNCTIONS (not ufuncs): bool result at every real dtype
                // (integers all-False), and a COMPLEX input raises the AMBIGUITY TypeError — a DIFFERENT
                // message from the ufunc no-loop family (auto-skipped by the oracle; unit-test-pinned).
                if (complex)
                    throw new TypeError(
                        $"This operation is not supported for {childType.AsNumpyDtypeName()} values because it would be ambiguous.");
                result = NPTypeCode.Boolean;
            }
            else if (_op == UnaryOp.BitwiseCount)
            {
                // np.bitwise_count — INTEGER/BOOL/CHAR only → uint8; float/float16/complex/decimal have
                // NO loop. Uses the LOCAL IsIntegerKind (which, unlike NDExprTypeRules.IsIntegerKind,
                // includes bool and char — exactly the dtypes NumPy's bitwise_count accepts).
                if (!IsIntegerKind(childType))
                    throw new TypeError(
                        "ufunc 'bitwise_count' not supported for the input types, and the inputs could not be " +
                        "safely coerced to any supported types according to the casting rule ''safe''");
                result = NPTypeCode.Byte;
            }
            else if (complex && RealOnlyName(_op) is { } ufunc)
            {
                // Typing let a complex child through to the emitter, whose NotSupportedException ("Unary operation
                // Floor not supported for Complex") was the only report; NumPy raises its coercion TypeError, and so
                // does the library's np.floor.
                throw new TypeError(
                    $"ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely coerced " +
                    "to any supported types according to the casting rule ''safe''");
            }
            else if (_op == UnaryOp.Real || _op == UnaryOp.Imag)
            {
                // np.real / np.imag — the complex→real component extractors (NOT ufuncs). A complex128
                // child extracts a float64 lane; every REAL dtype is PRESERVED (real→identity,
                // imag→zeros, both keep the input dtype — probed 2.4.2). They are NOT float-promoting
                // (an int child stays int), which is why they cannot ride IsFloatPromoting below.
                result = childType switch
                {
                    NPTypeCode.Complex64 => NPTypeCode.Single,
                    NPTypeCode.Complex => NPTypeCode.Double,
                    _ => childType,
                };
            }
            else if (_op == UnaryOp.Angle)
            {
                // np.angle — complex128 → float64 (arctan2(imag, real)); a REAL input takes NumPy's
                // per-dtype float tier of arctan2(0, x) (bool/int32+/f64→f64, int8/uint8/f16→f16,
                // int16/uint16/char/f32→f32), reusing np.angle's OWN table (DefaultEngine.AngleRealTier) so the fused node and the
                // library function resolve the dtype identically. Char rides uint16→float32; Decimal→f64.
                result = childType switch
                {
                    NPTypeCode.Complex64 => NPTypeCode.Single,
                    NPTypeCode.Complex => NPTypeCode.Double,
                    _ => DefaultEngine.AngleRealTier(childType),
                };
            }
            else if (IsFloatPromoting(_op))
            {
                result = NDExprTypeRules.UnaryFloatResult(childType);
            }
            else if (IsPredicateResult(_op) || _op == UnaryOp.LogicalNot)
            {
                result = NPTypeCode.Boolean;
            }
            else if (_op == UnaryOp.BitwiseNot &&
                     !NDExprTypeRules.IsIntegerKind(childType) && childType != NPTypeCode.Boolean)
            {
                // NumPy: invert has no float/complex loop (a plain TypeError, as np.invert raises it).
                throw new TypeError(
                    "ufunc 'invert' not supported for the input types, and the inputs could not " +
                    "be safely coerced to any supported types according to the casting rule ''safe''");
            }
            else if (childType == NPTypeCode.Boolean)
            {
                // NumPy's bool quirks for dtype-preserving ufuncs:
                result = _op switch
                {
                    UnaryOp.Negate => throw new TypeError(
                        "The numpy boolean negative, the `-` operator, is not supported, " +
                        "use the `~` operator or the logical_not function instead."),
                    UnaryOp.Sign => throw new UFuncNoLoopError("sign", 1, DType.Boolean.Meta, null),
                    // np.positive has NO bool loop (probed 2.4.2) and there is no dtype= escape in the
                    // fused tier, so a bool child is a hard error — the same shape as sign's rejection.
                    UnaryOp.Positive => throw new UFuncNoLoopError("positive", 1, DType.Boolean.Meta, null),
                    // np.conjugate PROMOTES bool → int8 (probed 2.4.2), it does not stay bool.
                    UnaryOp.Conjugate => NPTypeCode.SByte,
                    UnaryOp.Square or UnaryOp.Reciprocal => NPTypeCode.SByte,
                    // np.round is a function, not a ufunc: on bool it takes the float16 tier
                    // (probed 2.4.2: np.round(bool_arr).dtype == float16) while the floor/ceil/
                    // trunc ufuncs keep their identity '?->?' loops.
                    UnaryOp.Round => NPTypeCode.Half,
                    _ => NPTypeCode.Boolean, // abs/floor/ceil/trunc/invert preserve bool
                };
            }
            else
            {
                result = childType; // dtype-preserving (abs/negative/sign/square/…)
            }

            ResolveChild(_child, ct, childType, nodeTypes);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            // astype: the result IS the target, independent of the child. A WEAK child resolves to its
            // OWN dtype (int→int64, double→float64, …) and is THEN converted — matching
            // np.array(5).astype('f4') == 5.0f (the 5 is an int64 array first, not adopted to float),
            // so we adopt the child's own dtype, NOT the target.
            var ct = _child.InferType(inputTypes, nodeTypes);
            var childType = ct.Own;
            ResolveChild(_child, ct, childType, nodeTypes);
            nodeTypes[this] = _target;
            return NDExprTypeInfo.Strong(_target);
        }
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var ct = _child.InferType(inputTypes, nodeTypes);
            var childType = ct.Own;

            // np.round(bool, decimals != 0) RAISES: the mul→rint→div path produces a float64 that cannot
            // cast back to bool (same_kind). NumPy's UFuncTypeError names the FIRST op (multiply for
            // positive decimals, divide for negative). Reproduced verbatim (probed 2.4.2). Bool with
            // decimals == 0 never reaches here — the factory routes it to the UnaryOp.Round node (→ f16).
            if (childType == NPTypeCode.Boolean)
                throw new UFuncOutputCastingError(_decimals > 0 ? "multiply" : "divide", 1, "same_kind", DType.Double,
                    DType.Boolean, 2);

            // Otherwise np.round PRESERVES the input dtype (float/complex/integer/char/decimal), a literal's
            // own among them.
            ResolveChild(_child, ct, childType, nodeTypes);
            nodeTypes[this] = childType;
            return NDExprTypeInfo.Strong(childType);
        }
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var lt = _left.InferType(inputTypes, nodeTypes);
            var rt = _right.InferType(inputTypes, nodeTypes);
            var common = lt.IsNumber && rt.IsNumber ? DTypePromotion.CommonNumberType(lt.Own, rt.Own) : NDExprTypeRules.PromoteMixed(lt, rt);

            // NumPy 2.x compares an OUT-OF-RANGE Python int exactly instead of raising the
            // OverflowError arithmetic gives (probed: uint64 > -1 is True, int8 > 300 is False,
            // int8 + 300 raises; 2**64 - 1 > -1 is True, two literals at int64). Only beside an integer
            // array: a bool one compares in the int64 loop, which an int past it does not fit. Adopt the literal
            // at Decimal — exact for every integer dtype and every Python int a C# literal can
            // spell — so ComparisonType promotes the whole compare to Decimal.
            NDExprTypeRules.CheckIntBesideBool(lt, rt, NPTypeCode.Int64);
            if (lt.IsWeak && _left is ConstNode l && l.IsOutOfRangeIntegerFor(common)
                || rt.IsWeak && _right is ConstNode r && r.IsOutOfRangeIntegerFor(common))
                common = NPTypeCode.Decimal;

            ResolveChild(_left, lt, common, nodeTypes);
            ResolveChild(_right, rt, common, nodeTypes);
            nodeTypes[this] = NPTypeCode.Boolean;
            return NDExprTypeInfo.Strong(NPTypeCode.Boolean);
        }
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var lt = _left.InferType(inputTypes, nodeTypes);
            var rt = _right.InferType(inputTypes, nodeTypes);
            var common = NDExprTypeRules.PromoteUfunc(lt, rt);

            NDExprTypeRules.CheckIntBesideBool(lt, rt, common);
            ResolveChild(_left, lt, common, nodeTypes);
            ResolveChild(_right, rt, common, nodeTypes);
            nodeTypes[this] = common;
            return NDExprTypeInfo.Strong(common);
        }
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var condT = _cond.InferType(inputTypes, nodeTypes);
            ResolveChild(_cond, condT, condT.Own, nodeTypes);

            var at = _a.InferType(inputTypes, nodeTypes);
            var bt = _b.InferType(inputTypes, nodeTypes);
            NPTypeCode common = _dtype == NPTypeCode.Empty
                ? NDExprTypeRules.NarrowWeakComplex(at, bt, NDExprTypeRules.PromoteMixed(at, bt), at.IsNumber && bt.IsNumber)
                : _dtype;

            ResolveChild(_a, at, common, nodeTypes);
            ResolveChild(_b, bt, common, nodeTypes);
            nodeTypes[this] = common;
            return NDExprTypeInfo.Strong(common);
        }
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            // Each operand is nonzero-tested at its OWN dtype (like Where's condition — no promotion
            // between the two): resolve each child at its own dtype, a weak literal too.
            // The result is ALWAYS Boolean regardless of the operand dtypes (np.logical_* semantics).
            var lt = _left.InferType(inputTypes, nodeTypes);
            ResolveChild(_left, lt, lt.Own, nodeTypes);
            var rt = _right.InferType(inputTypes, nodeTypes);
            ResolveChild(_right, rt, rt.Own, nodeTypes);
            nodeTypes[this] = NPTypeCode.Boolean;
            return NDExprTypeInfo.Strong(NPTypeCode.Boolean);
        }
    }

    public sealed partial class CallNode
    {
        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            for (int i = 0; i < _args.Length; i++)
            {
                var at = _args[i].InferType(inputTypes, nodeTypes);
                // Weak literals adopt the parameter dtype directly; strong
                // args keep their own dtype (emission converts at the edge).
                ResolveChild(_args[i], at, _signature.Parameters[i], nodeTypes);
            }

            nodeTypes[this] = _signature.Result;
            return NDExprTypeInfo.Strong(_signature.Result);
        }
    }
}
