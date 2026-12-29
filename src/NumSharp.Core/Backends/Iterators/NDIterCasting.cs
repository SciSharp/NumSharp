using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Utilities;

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// Type casting utilities for NDIter.
    /// Validates casting rules and performs type conversions.
    /// </summary>
    public static unsafe class NDIterCasting
    {
        /// <summary>
        /// Check if casting from srcType to dstType is allowed under the given casting rule.
        /// </summary>
        public static bool CanCast(NPTypeCode srcType, NPTypeCode dstType, NPY_CASTING casting)
        {
            if (srcType == dstType)
                return true;

            switch (casting)
            {
                case NPY_CASTING.NPY_NO_CASTING:
                    // Only same type allowed
                    return false;

                case NPY_CASTING.NPY_EQUIV_CASTING:
                    // Only byte order changes (not applicable in .NET)
                    return false;

                case NPY_CASTING.NPY_SAFE_CASTING:
                    return IsSafeCast(srcType, dstType);

                case NPY_CASTING.NPY_SAME_KIND_CASTING:
                    return IsSameKindCast(srcType, dstType);

                case NPY_CASTING.NPY_UNSAFE_CASTING:
                    // Any cast allowed
                    return true;

                default:
                    return false;
            }
        }

        /// <summary>
        /// Check if casting is "safe" (no loss of precision).
        /// Safe casts: smaller int -> larger int, any int -> float64, float32 -> float64,
        /// any non-complex numeric -> complex, half -> single/double.
        /// </summary>
        private static bool IsSafeCast(NPTypeCode srcType, NPTypeCode dstType)
        {
            // Same type is always safe
            if (srcType == dstType)
                return true;

            // Complex absorbs everything except: complex -> non-complex is never safe.
            if (IsComplex(srcType) && !IsComplex(dstType))
                return false;
            if (dstType == NPTypeCode.Complex64)
                return IsSafeCast(srcType, NPTypeCode.Single);
            if (IsComplex(dstType))
            {
                // Every real type casts safely into complex128. NumPy treats real→complex128
                // as safe across the board — can_cast(int64, complex128, 'safe') is True —
                // consistent with its treatment of int64→float64 itself as safe. The precision
                // loss above 2^53 mirrors int64→float64 exactly and is accepted by NumPy.
                return true;
            }

            int srcSize = InfoOf.GetSize(srcType);
            int dstSize = InfoOf.GetSize(dstType);

            // Get type categories
            bool srcIsFloat = IsFloatingPoint(srcType);
            bool dstIsFloat = IsFloatingPoint(dstType);
            bool srcIsSigned = IsSignedInteger(srcType);
            bool dstIsSigned = IsSignedInteger(dstType);
            bool srcIsUnsigned = IsUnsignedInteger(srcType);
            bool dstIsUnsigned = IsUnsignedInteger(dstType);

            // Float to int is never safe
            if (srcIsFloat && !dstIsFloat)
                return false;

            // Half (float16) widens safely to Single (float32) and Double (float64).
            if (srcType == NPTypeCode.Half)
                return dstType == NPTypeCode.Single || dstType == NPTypeCode.Double || dstType == NPTypeCode.Decimal;

            // Casting INTO Half (float16): its 11-bit mantissa exactly represents integers
            // only up to ±2048, so just bool and the 8-bit ints widen safely (NumPy:
            // can_cast(uint8, float16, 'safe') is True). int16/uint16 and wider, plus any
            // float→Half narrowing, lose precision and are not safe.
            if (dstType == NPTypeCode.Half)
                return srcType == NPTypeCode.Boolean
                    || srcType == NPTypeCode.Byte
                    || srcType == NPTypeCode.SByte;

            // Larger to smaller is never safe
            if (srcSize > dstSize && !dstIsFloat)
                return false;

            // Float32 to float64 is safe
            if (srcType == NPTypeCode.Single && dstType == NPTypeCode.Double)
                return true;

            // Float64 to float32 is NOT safe (loss of precision)
            if (srcType == NPTypeCode.Double && dstType == NPTypeCode.Single)
                return false;

            // Int to float64 is safe (all ints fit in float64)
            if ((srcIsSigned || srcIsUnsigned) && dstType == NPTypeCode.Double)
                return true;

            // Int to float32 is safe for small ints
            if ((srcIsSigned || srcIsUnsigned) && dstType == NPTypeCode.Single && srcSize <= 2)
                return true;

            // Signed to unsigned is never safe (negatives can't be represented).
            if (srcIsSigned && dstIsUnsigned)
                return false;

            // Unsigned to signed is safe only when the signed type is strictly wider, so the
            // entire unsigned range fits: uint8→int16/int32/int64, uint16→int32/int64,
            // uint32→int64. (NumPy: can_cast(uint8, int16, 'safe') is True.)
            if (srcIsUnsigned && dstIsSigned)
                return srcSize < dstSize;

            // Same signedness, smaller to larger is safe
            if ((srcIsSigned && dstIsSigned) || (srcIsUnsigned && dstIsUnsigned))
                return srcSize <= dstSize;

            // For boolean
            if (srcType == NPTypeCode.Boolean)
                return true;  // Bool can safely convert to any numeric

            return false;
        }

        /// <summary>
        /// Check if casting is "same_kind" — NumPy's NPY_SAME_KIND_CASTING. This is a
        /// strict superset of <see cref="IsSafeCast"/> plus the looser within-kind casts,
        /// matching numpy <c>can_cast(.., 'same_kind')</c> exactly across the type matrix:
        /// <list type="bullet">
        ///   <item>every safe cast (int→float64, bool→numeric, float32→float64, …);</item>
        ///   <item>float → float, including narrowing (float64→float32, →float16);</item>
        ///   <item>int → int for every signedness pair EXCEPT signed → unsigned
        ///         (unsigned→signed and same-sign narrowing are allowed, e.g. int64→int32,
        ///         uint16→int8; but int32→uint32 is not);</item>
        ///   <item>int → float, even when lossy (int64→float32);</item>
        ///   <item>real (int or float) → complex.</item>
        /// </list>
        /// Notably NOT same_kind: float → int, int/float → bool, signed → unsigned,
        /// complex → real (all match numpy's '.' entries).
        /// </summary>
        private static bool IsSameKindCast(NPTypeCode srcType, NPTypeCode dstType)
        {
            if (srcType == dstType)
                return true;

            // same_kind is a superset of safe — fixes int→float (e.g. int32→float64),
            // which is safe yet cross-kind and was previously rejected.
            if (IsSafeCast(srcType, dstType))
                return true;
            if (IsComplex(srcType) && IsComplex(dstType))
                return true;

            bool srcFloat = IsFloatingPoint(srcType);
            bool dstFloat = IsFloatingPoint(dstType);
            bool srcSigned = IsSignedInteger(srcType);
            bool srcInt = srcSigned || IsUnsignedInteger(srcType);
            bool dstInt = IsSignedInteger(dstType) || IsUnsignedInteger(dstType);

            // float → float (narrowing within the floating kind, e.g. float64→float32).
            if (srcFloat && dstFloat)
                return true;

            // int → int: every signedness pair EXCEPT signed → unsigned.
            if (srcInt && dstInt)
                return !(srcSigned && IsUnsignedInteger(dstType));

            // int → float, even when lossy (e.g. int64 → float32).
            if (srcInt && dstFloat)
                return true;

            // real (int or float) → complex is same_kind (numpy classes every real→complex
            // as at least same_kind; the safe ones are already short-circuited above, so
            // this adds the int64/uint64→complex pair the conservative safe rule withholds).
            if ((srcInt || srcFloat) && IsComplex(dstType))
                return true;

            return false;
        }

        private static bool IsFloatingPoint(NPTypeCode type)
        {
            return type == NPTypeCode.Half || type == NPTypeCode.Single ||
                   type == NPTypeCode.Double || type == NPTypeCode.Decimal;
        }

        private static bool IsSignedInteger(NPTypeCode type)
        {
            return type == NPTypeCode.SByte || type == NPTypeCode.Int16 ||
                   type == NPTypeCode.Int32 || type == NPTypeCode.Int64;
        }

        private static bool IsUnsignedInteger(NPTypeCode type)
        {
            return type == NPTypeCode.Byte || type == NPTypeCode.UInt16 ||
                   type == NPTypeCode.UInt32 || type == NPTypeCode.UInt64 || type == NPTypeCode.Char;
        }

        private static bool IsComplex(NPTypeCode type) => type is NPTypeCode.Complex64 or NPTypeCode.Complex;

        /// <summary>
        /// Validate all operand casts in an iterator state.
        /// Throws InvalidCastException if any cast is not allowed.
        /// Also packs combined transfer flags into the top 8 bits of state.ItFlags
        /// per NumPy nditer_constr.c:3542.
        /// </summary>
        public static void ValidateCasts(ref NDIterState state, NPY_CASTING casting)
        {
            NDArrayMethodFlags combinedFlags = NDArrayMethodFlags.None;
            bool anyCast = false;

            for (int op = 0; op < state.NOp; op++)
            {
                var srcType = state.GetOpSrcDType(op);
                var dstType = state.GetOpDType(op);

                if (srcType != dstType)
                {
                    if (!CanCast(srcType, dstType, casting))
                    {
                        throw new InvalidCastException(
                            string.Create(CultureInfo.InvariantCulture, $"Iterator operand {op} dtype could not be cast from {srcType.AsNumpyDtypeName()} " +
                            $"to {dstType.AsNumpyDtypeName()} according to the rule '{GetCastingName(casting)}'"));
                    }

                    anyCast = true;
                    combinedFlags |= ComputeCastTransferFlags(srcType, dstType);
                }
                else
                {
                    // Same-type copies also have transfer characteristics
                    combinedFlags |= NDArrayMethodFlags.SUPPORTS_UNALIGNED |
                                     NDArrayMethodFlags.NO_FLOATINGPOINT_ERRORS |
                                     NDArrayMethodFlags.IS_REORDERABLE;
                }
            }

            // Pack into top 8 bits of ItFlags (NumPy parity: nditer_constr.c:3542)
            if (anyCast || state.NOp > 0)
            {
                uint packed = ((uint)combinedFlags & 0xFFu) << NDIterConstants.TRANSFERFLAGS_SHIFT;
                state.ItFlags = (state.ItFlags & ~NDIterConstants.TRANSFERFLAGS_MASK) | packed;
            }
        }

        /// <summary>
        ///     Packs the combined transfer flags into the top 8 bits of <see cref="NDIterState.ItFlags"/> WITHOUT validating
        ///     the casts — the descriptor construction path, which runs NumPy's own descriptor-level cast checks
        ///     (<c>npyiter_check_casting</c>) and must not meet <see cref="ValidateCasts"/>' type-code check, which knows no
        ///     string width or class.
        /// </summary>
        /// <param name="state">The iterator state (its operands' dtypes already set).</param>
        /// <remarks>
        ///     Every transfer NumSharp runs — a cast, a same-type copy, a string copy — reports the same characteristics
        ///     (<see cref="ComputeCastTransferFlags"/>: unaligned-safe, no floating-point errors, reorderable; never
        ///     <c>REQUIRES_PYAPI</c>), so the packed value equals what <see cref="ValidateCasts"/> would pack.
        /// </remarks>
        public static void PackTransferFlags(ref NDIterState state)
        {
            if (state.NOp <= 0)
                return;
            var combinedFlags = NDArrayMethodFlags.SUPPORTS_UNALIGNED |
                                NDArrayMethodFlags.NO_FLOATINGPOINT_ERRORS |
                                NDArrayMethodFlags.IS_REORDERABLE;
            uint packed = ((uint)combinedFlags & 0xFFu) << NDIterConstants.TRANSFERFLAGS_SHIFT;
            state.ItFlags = (state.ItFlags & ~NDIterConstants.TRANSFERFLAGS_MASK) | packed;
        }

        /// <summary>
        /// Compute the NDArrayMethodFlags that characterize a single cast transfer.
        /// In .NET:
        /// - REQUIRES_PYAPI is never set (no Python).
        /// - SUPPORTS_UNALIGNED is always set (raw byte-pointer loops).
        /// - NO_FLOATINGPOINT_ERRORS is always set (.NET casts truncate silently).
        /// - IS_REORDERABLE is set for numeric↔numeric casts (element-wise, commutative).
        /// </summary>
        private static NDArrayMethodFlags ComputeCastTransferFlags(NPTypeCode srcType, NPTypeCode dstType)
        {
            var flags = NDArrayMethodFlags.SUPPORTS_UNALIGNED |
                        NDArrayMethodFlags.NO_FLOATINGPOINT_ERRORS |
                        NDArrayMethodFlags.IS_REORDERABLE;
            return flags;
        }

        private static string GetCastingName(NPY_CASTING casting)
        {
            return casting switch
            {
                NPY_CASTING.NPY_NO_CASTING => "no",
                NPY_CASTING.NPY_EQUIV_CASTING => "equiv",
                NPY_CASTING.NPY_SAFE_CASTING => "safe",
                NPY_CASTING.NPY_SAME_KIND_CASTING => "same_kind",
                NPY_CASTING.NPY_UNSAFE_CASTING => "unsafe",
                _ => "unknown"
            };
        }

        /// <summary>
        /// Find common dtype for all operands (for COMMON_DTYPE flag).
        /// Returns the dtype that all operands can be safely promoted to.
        /// </summary>
        /// <param name="operands">The operands (the first <paramref name="nop"/> are read; none may be null).</param>
        /// <param name="nop">The operand count.</param>
        /// <returns>NumPy's <c>np.result_type</c> of the operands' dtypes (float64 for no operand).</returns>
        /// <exception cref="NotSupportedException">An operand is a string array (the numeric promotion refuses text).</exception>
        /// <remarks>
        ///     NumPy's <c>npyiter_get_common_dtype</c> is <c>PyArray_ResultType</c> over the operands, which does not depend
        ///     on their order (<c>int8, uint8, float16</c> is float16 in every order); the operands are arrays, so all of them
        ///     are strong (NEP 50). This folded <see cref="PromoteTypes"/> left to right before, whose own rules differed from
        ///     NumPy's (int32 + float32 gave float32, bool + int8 gave int16).
        /// </remarks>
        public static NPTypeCode FindCommonDtype(NDArray[] operands, int nop)
        {
            if (nop == 0)
                return NPTypeCode.Double;

            var codes = new NPTypeCode[nop];
            for (int i = 0; i < nop; i++)
                codes[i] = operands[i].typecode;
            return np._FindCommonType_Array(codes);
        }

        /// <summary>
        /// Promote two types to a common type. Internal so iterator construction
        /// can resolve the common dtype of VIRTUAL operands across null slots
        /// (FindCommonDtype assumes a dense non-null operand array).
        /// </summary>
        /// <param name="a">The first type.</param>
        /// <param name="b">The second type.</param>
        /// <returns>NumPy's <c>np.promote_types(a, b)</c>: the array-array promotion table
        ///     (<c>np._nptypemap_arr_arr</c>, gated against NumPy by the <c>dtype_text</c> oracle tier).</returns>
        /// <exception cref="NotSupportedException">One type is the string lane and the other is not.</exception>
        /// <remarks>
        ///     This carried its own rules before, which differed from NumPy's on 30 of the 225 pairs of NumSharp's dtypes:
        ///     a float beside a wider integer kept the float (int32 + float32 gave float32, int16 + float16 gave float16;
        ///     NumPy: float64 and float32), bool + int8 gave int16 (NumPy: int8), and char + uint16 gave char (the table:
        ///     uint16). A set of three or more types goes through <see cref="FindCommonDtype"/> (order-independent), never a
        ///     fold of this.
        /// </remarks>
        internal static NPTypeCode PromoteTypes(NPTypeCode a, NPTypeCode b)
        {
            if (a == b)
                return a;
            return np._FindCommonArrayType(a, b);
        }

        // =========================================================================
        // Type Conversion Functions
        // =========================================================================

        /// <summary>
        /// Convert a single value from srcType to dstType.
        /// </summary>
        /// <param name="src">Address of one element of <paramref name="srcType"/>.</param>
        /// <param name="dst">Address of one element of <paramref name="dstType"/> to write.</param>
        /// <param name="srcType">The source element type.</param>
        /// <param name="dstType">The destination element type.</param>
        /// <exception cref="NotSupportedException">Either type is not one of the 15 storage dtypes.</exception>
        /// <remarks>
        /// Complex needs special handling on either end because a double intermediate
        /// would drop the imaginary component. Real -> Complex sets imaginary=0; Complex
        /// -> Real takes the real part (matching NumPy's ComplexWarning truncation).
        /// <para>
        /// float16 &lt;-&gt; float32 converts DIRECTLY, never through a double: NumPy converts
        /// float16 bit by bit (npy_halfbits_to_floatbits / npy_floatbits_to_halfbits), so a
        /// signalling NaN stays signalling, and the float32 &lt;-&gt; float64 hop in between would set
        /// the quiet bit. float16 &lt;-&gt; float64 goes through the double, which the NaN-exact
        /// <see cref="Converts.ToDouble(Half)"/> / <see cref="Converts.ToHalf(double)"/> make exact.
        /// </para>
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static void ConvertValue(void* src, void* dst, NPTypeCode srcType, NPTypeCode dstType)
        {
            // Fast path: same type
            if (srcType == dstType)
            {
                int size = InfoOf.GetSize(srcType);
                Buffer.MemoryCopy(src, dst, size, size);
                return;
            }

            if (srcType == NPTypeCode.Complex64 || dstType == NPTypeCode.Complex64)
            {
                ConvertComplex64(src, dst, srcType, dstType);
                return;
            }

            // Complex pathways — go through a Complex intermediate to preserve both
            // real and imaginary components when both endpoints are Complex, and to
            // drop imaginary cleanly on Complex -> real cast (NumPy ComplexWarning).
            if (srcType == NPTypeCode.Complex)
            {
                Complex c = *(Complex*)src;
                if (dstType == NPTypeCode.Complex)
                {
                    *(Complex*)dst = c;
                    return;
                }
                // Complex -> bool is truthy when EITHER part is non-zero (NumPy: bool(z) == (z != 0)).
                // Every other Complex -> real/int target takes the real part (NumPy ComplexWarning).
                if (dstType == NPTypeCode.Boolean)
                {
                    *(bool*)dst = c.Real != 0.0 || c.Imaginary != 0.0;
                    return;
                }
                WriteFromDouble(dst, c.Real, dstType);
                return;
            }
            if (dstType == NPTypeCode.Complex)
            {
                double real = ReadAsDouble(src, srcType);
                *(Complex*)dst = new Complex(real, 0.0);
                return;
            }

            // Read the source through a LOSSLESS intermediate. The previous code read every
            // source as double, which (a) dropped the low bits of Int64/UInt64 and (b) wrote
            // integer destinations with C# saturating float->int / int->int casts. Both diverge
            // from NumPy, which uses MODULAR WRAPPING for integer narrowing and C truncation
            // (int.MinValue sentinel on NaN/overflow) for float->int. Routing through the
            // Converts.* table — proven bit-exact with NumPy across the full 15x15 cast matrix —
            // restores parity.
            switch (srcType)
            {
                case NPTypeCode.Half:
                    // float16 -> float32 directly (see remarks): the double route would quiet a signalling NaN in
                    // the float64 -> float32 narrowing. Every other target is exact through the double.
                    if (dstType == NPTypeCode.Single)
                    {
                        *(float*)dst = Converts.ToSingle(*(Half*)src);
                        return;
                    }
                    WriteFromDouble(dst, ReadAsDouble(src, srcType), dstType);
                    return;
                case NPTypeCode.Single:
                    // float32 -> float16 directly (see remarks): the float32 -> float64 widening would quiet a
                    // signalling NaN, and NumPy's npy_floatbits_to_halfbits keeps the float32 payload's top bits.
                    if (dstType == NPTypeCode.Half)
                    {
                        *(Half*)dst = Converts.ToHalf(*(float*)src);
                        return;
                    }
                    WriteFromDouble(dst, ReadAsDouble(src, srcType), dstType);
                    return;
                case NPTypeCode.Double:
                    WriteFromDouble(dst, ReadAsDouble(src, srcType), dstType);
                    return;
                case NPTypeCode.UInt64:
                    WriteFromUInt64(dst, *(ulong*)src, dstType);
                    return;
                case NPTypeCode.Decimal:
                    WriteFromDecimal(dst, *(decimal*)src, dstType);
                    return;
                default:
                    // Boolean/Byte/SByte/Int16/UInt16/Int32/UInt32/Int64/Char all fit in long.
                    WriteFromInt64(dst, ReadAsInt64(src, srcType), dstType);
                    return;
            }
        }

        private static void ConvertComplex64(void* src, void* dst, NPTypeCode srcType, NPTypeCode dstType)
        {
            if (srcType == NPTypeCode.Complex64)
            {
                Complex64 value = Unsafe.ReadUnaligned<Complex64>(src);
                if (dstType == NPTypeCode.Complex)
                    Unsafe.WriteUnaligned(dst, (Complex)value);
                else if (dstType == NPTypeCode.Boolean)
                    *(byte*)dst = (byte)(value.Real != 0f || value.Imaginary != 0f ? 1 : 0);
                else
                {
                    float real = value.Real;
                    ConvertValue(&real, dst, NPTypeCode.Single, dstType);
                }
            }
            else if (srcType == NPTypeCode.Complex)
                Unsafe.WriteUnaligned(dst, (Complex64)Unsafe.ReadUnaligned<Complex>(src));
            else
            {
                float real;
                ConvertValue(src, &real, srcType, NPTypeCode.Single);
                Unsafe.WriteUnaligned(dst, new Complex64(real, 0));
            }
        }

        /// <summary>Read an integer-category source (everything except UInt64/Decimal/floats/Complex) losslessly as long.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static long ReadAsInt64(void* ptr, NPTypeCode type)
            => type switch
            {
                NPTypeCode.Boolean => *(bool*)ptr ? 1L : 0L,
                NPTypeCode.Byte => *(byte*)ptr,
                NPTypeCode.SByte => *(sbyte*)ptr,
                NPTypeCode.Int16 => *(short*)ptr,
                NPTypeCode.UInt16 => *(ushort*)ptr,
                NPTypeCode.Int32 => *(int*)ptr,
                NPTypeCode.UInt32 => *(uint*)ptr,
                NPTypeCode.Int64 => *(long*)ptr,
                NPTypeCode.Char => *(char*)ptr,
                _ => throw new NotSupportedException($"ReadAsInt64: unsupported source {type}")
            };

        /// <summary>
        /// Read any numeric type (except Complex) as double.
        /// Complex must be handled by the caller — going through double would silently
        /// drop the imaginary component.
        /// </summary>
        /// <param name="ptr">Address of one element of <paramref name="type"/>.</param>
        /// <param name="type">The element type.</param>
        /// <returns>
        /// The element as float64 — exact except for Int64/UInt64/Decimal magnitudes beyond 2^53, which round ONCE
        /// to nearest-even (UInt64 via <see cref="Converts.ToDouble(ulong)"/>, since .NET 8's own conversion rounds
        /// twice from 2^63 on); a float16 NaN keeps its payload and signalling state (<see cref="Converts.ToDouble(Half)"/>).
        /// </returns>
        /// <exception cref="NotSupportedException"><paramref name="type"/> is Complex or not a storage dtype.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        internal static double ReadAsDouble(void* ptr, NPTypeCode type)
        {
            return type switch
            {
                NPTypeCode.Boolean => *(bool*)ptr ? 1.0 : 0.0,
                NPTypeCode.Byte => *(byte*)ptr,
                NPTypeCode.SByte => *(sbyte*)ptr,
                NPTypeCode.Int16 => *(short*)ptr,
                NPTypeCode.UInt16 => *(ushort*)ptr,
                NPTypeCode.Int32 => *(int*)ptr,
                NPTypeCode.UInt32 => *(uint*)ptr,
                NPTypeCode.Int64 => *(long*)ptr,
                NPTypeCode.UInt64 => Converts.ToDouble(*(ulong*)ptr),
                NPTypeCode.Half => Converts.ToDouble(*(Half*)ptr),
                NPTypeCode.Single => *(float*)ptr,
                NPTypeCode.Double => *(double*)ptr,
                NPTypeCode.Decimal => (double)*(decimal*)ptr,
                NPTypeCode.Char => *(char*)ptr,
                _ => throw new NotSupportedException($"Unsupported type: {type}")
            };
        }

        /// <summary>Integer source (fits in long): integer-&gt;integer wraps (NumPy modular); integer-&gt;float/decimal is a plain conversion.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void WriteFromInt64(void* ptr, long v, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Boolean: *(bool*)ptr = v != 0; break;
                case NPTypeCode.Byte: *(byte*)ptr = unchecked((byte)v); break;
                case NPTypeCode.SByte: *(sbyte*)ptr = unchecked((sbyte)v); break;
                case NPTypeCode.Int16: *(short*)ptr = unchecked((short)v); break;
                case NPTypeCode.UInt16: *(ushort*)ptr = unchecked((ushort)v); break;
                case NPTypeCode.Int32: *(int*)ptr = unchecked((int)v); break;
                case NPTypeCode.UInt32: *(uint*)ptr = unchecked((uint)v); break;
                case NPTypeCode.Int64: *(long*)ptr = v; break;
                case NPTypeCode.UInt64: *(ulong*)ptr = unchecked((ulong)v); break;
                case NPTypeCode.Char: *(char*)ptr = unchecked((char)v); break;
                case NPTypeCode.Half: *(Half*)ptr = (Half)(double)v; break;
                case NPTypeCode.Single: *(float*)ptr = v; break;
                case NPTypeCode.Double: *(double*)ptr = v; break;
                case NPTypeCode.Decimal: *(decimal*)ptr = v; break;
                default: throw new NotSupportedException($"Unsupported type: {type}");
            }
        }

        /// <summary>UInt64 source: same wrapping rules, but the value can exceed long range.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void WriteFromUInt64(void* ptr, ulong v, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Boolean: *(bool*)ptr = v != 0; break;
                case NPTypeCode.Byte: *(byte*)ptr = unchecked((byte)v); break;
                case NPTypeCode.SByte: *(sbyte*)ptr = unchecked((sbyte)v); break;
                case NPTypeCode.Int16: *(short*)ptr = unchecked((short)v); break;
                case NPTypeCode.UInt16: *(ushort*)ptr = unchecked((ushort)v); break;
                case NPTypeCode.Int32: *(int*)ptr = unchecked((int)v); break;
                case NPTypeCode.UInt32: *(uint*)ptr = unchecked((uint)v); break;
                case NPTypeCode.Int64: *(long*)ptr = unchecked((long)v); break;
                case NPTypeCode.UInt64: *(ulong*)ptr = v; break;
                case NPTypeCode.Char: *(char*)ptr = unchecked((char)v); break;
                case NPTypeCode.Half: *(Half*)ptr = (Half)(double)v; break;
                // Round ONCE like NumPy's C cast (.NET 8's own ulong -> float/double conversions round twice).
                case NPTypeCode.Single: *(float*)ptr = Converts.ToSingle(v); break;
                case NPTypeCode.Double: *(double*)ptr = Converts.ToDouble(v); break;
                case NPTypeCode.Decimal: *(decimal*)ptr = v; break;
                default: throw new NotSupportedException($"Unsupported type: {type}");
            }
        }

        /// <summary>
        /// Float source (and Complex-&gt;real): NumPy float-&gt;int truncates toward zero with an
        /// int.MinValue/overflow sentinel — delegated to Converts.* for exact parity; float-&gt;float
        /// is plain rounding.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void WriteFromDouble(void* ptr, double value, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Boolean: *(bool*)ptr = value != 0; break;
                case NPTypeCode.Byte: *(byte*)ptr = Converts.ToByte(value); break;
                case NPTypeCode.SByte: *(sbyte*)ptr = Converts.ToSByte(value); break;
                case NPTypeCode.Int16: *(short*)ptr = Converts.ToInt16(value); break;
                case NPTypeCode.UInt16: *(ushort*)ptr = Converts.ToUInt16(value); break;
                case NPTypeCode.Int32: *(int*)ptr = Converts.ToInt32(value); break;
                case NPTypeCode.UInt32: *(uint*)ptr = Converts.ToUInt32(value); break;
                case NPTypeCode.Int64: *(long*)ptr = Converts.ToInt64(value); break;
                case NPTypeCode.UInt64: *(ulong*)ptr = Converts.ToUInt64(value); break;
                case NPTypeCode.Char: *(char*)ptr = Converts.ToChar(value); break;
                case NPTypeCode.Half: *(Half*)ptr = Converts.ToHalf(value); break;
                case NPTypeCode.Single: *(float*)ptr = (float)value; break;
                case NPTypeCode.Double: *(double*)ptr = value; break;
                case NPTypeCode.Decimal: *(decimal*)ptr = Converts.ToDecimal(value); break;
                default: throw new NotSupportedException($"Unsupported type: {type}");
            }
        }

        /// <summary>Decimal source: integer destinations truncate via Converts (NumPy parity); float/decimal are plain.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static void WriteFromDecimal(void* ptr, decimal value, NPTypeCode type)
        {
            switch (type)
            {
                case NPTypeCode.Boolean: *(bool*)ptr = value != 0; break;
                case NPTypeCode.Byte: *(byte*)ptr = Converts.ToByte(value); break;
                case NPTypeCode.SByte: *(sbyte*)ptr = Converts.ToSByte(value); break;
                case NPTypeCode.Int16: *(short*)ptr = Converts.ToInt16(value); break;
                case NPTypeCode.UInt16: *(ushort*)ptr = Converts.ToUInt16(value); break;
                case NPTypeCode.Int32: *(int*)ptr = Converts.ToInt32(value); break;
                case NPTypeCode.UInt32: *(uint*)ptr = Converts.ToUInt32(value); break;
                case NPTypeCode.Int64: *(long*)ptr = Converts.ToInt64(value); break;
                case NPTypeCode.UInt64: *(ulong*)ptr = Converts.ToUInt64(value); break;
                case NPTypeCode.Char: *(char*)ptr = Converts.ToChar(value); break;
                case NPTypeCode.Half: *(Half*)ptr = (Half)(double)value; break;
                case NPTypeCode.Single: *(float*)ptr = (float)value; break;
                case NPTypeCode.Double: *(double*)ptr = (double)value; break;
                case NPTypeCode.Decimal: *(decimal*)ptr = value; break;
                default: throw new NotSupportedException($"Unsupported type: {type}");
            }
        }

        /// <summary>
        /// Copy array data with type conversion.
        /// </summary>
        public static void CopyWithCast(
            void* src, long srcStride, NPTypeCode srcType,
            void* dst, long dstStride, NPTypeCode dstType,
            long count)
        {
            int srcElemSize = InfoOf.GetSize(srcType);
            int dstElemSize = InfoOf.GetSize(dstType);

            byte* srcPtr = (byte*)src;
            byte* dstPtr = (byte*)dst;

            for (long i = 0; i < count; i++)
            {
                ConvertValue(srcPtr, dstPtr, srcType, dstType);
                srcPtr += srcStride * srcElemSize;
                dstPtr += dstStride * dstElemSize;
            }
        }

        /// <summary>
        /// Copy strided data to contiguous buffer with type conversion.
        /// </summary>
        public static void CopyStridedToContiguousWithCast(
            void* src, long* strides, NPTypeCode srcType,
            void* dst, NPTypeCode dstType,
            long* shape, int ndim, long count)
        {
            int srcElemSize = InfoOf.GetSize(srcType);
            int dstElemSize = InfoOf.GetSize(dstType);

            byte* srcBase = (byte*)src;
            byte* dstPtr = (byte*)dst;

            var coords = stackalloc long[ndim];
            for (int d = 0; d < ndim; d++)
                coords[d] = 0;

            for (long i = 0; i < count; i++)
            {
                // Calculate source offset
                long srcOffset = 0;
                for (int d = 0; d < ndim; d++)
                    srcOffset += coords[d] * strides[d];

                ConvertValue(srcBase + srcOffset * srcElemSize, dstPtr, srcType, dstType);
                dstPtr += dstElemSize;

                // Advance coordinates
                for (int d = ndim - 1; d >= 0; d--)
                {
                    coords[d]++;
                    if (coords[d] < shape[d])
                        break;
                    coords[d] = 0;
                }
            }
        }

        /// <summary>
        /// Copy contiguous buffer to strided data with type conversion.
        /// </summary>
        public static void CopyContiguousToStridedWithCast(
            void* src, NPTypeCode srcType,
            void* dst, long* strides, NPTypeCode dstType,
            long* shape, int ndim, long count)
        {
            int srcElemSize = InfoOf.GetSize(srcType);
            int dstElemSize = InfoOf.GetSize(dstType);

            byte* srcPtr = (byte*)src;
            byte* dstBase = (byte*)dst;

            var coords = stackalloc long[ndim];
            for (int d = 0; d < ndim; d++)
                coords[d] = 0;

            for (long i = 0; i < count; i++)
            {
                // Calculate destination offset
                long dstOffset = 0;
                for (int d = 0; d < ndim; d++)
                    dstOffset += coords[d] * strides[d];

                ConvertValue(srcPtr, dstBase + dstOffset * dstElemSize, srcType, dstType);
                srcPtr += srcElemSize;

                // Advance coordinates
                for (int d = ndim - 1; d >= 0; d--)
                {
                    coords[d]++;
                    if (coords[d] < shape[d])
                        break;
                    coords[d] = 0;
                }
            }
        }

        /// <summary>
        /// Copy strided source to strided destination with type conversion.
        /// Handles broadcast on the source via stride=0 dimensions and arbitrary
        /// destination strides. Strides are in element counts (not bytes); element
        /// size multiplication happens internally via <see cref="InfoOf.GetSize"/>.
        ///
        /// The per-element conversion runs through an IL-emitted inner-loop kernel
        /// (<see cref="NumSharp.Backends.Kernels.DirectILKernelGenerator.TryGetInnerCastKernel(NPTypeCode, NPTypeCode)"/>) that issues a
        /// DIRECT <c>call Converts.To{Dst}</c> — the JIT inlines it, so it runs at
        /// hand-written direct-call speed (probed: ~1.1-4.8× faster than the Func
        /// delegate it replaces, the lighter the conversion the bigger the win). The
        /// addressing is the same incremental-coord outer walk; only the inner body is
        /// IL. Bit-exact: <c>Converts.To{Dst}</c> is the table FindConverter bound to.
        /// All 225 dtype pairs are covered (Complex/Decimal included); the scalar
        /// <see cref="ConvertValue"/> path remains a fallback if IL generation is off.
        /// </summary>
        public static void CopyStridedToStridedWithCast(
            void* src, long* srcStrides, NPTypeCode srcType,
            void* dst, long* dstStrides, NPTypeCode dstType,
            long* shape, int ndim, long count)
        {
            if (count == 0)
                return;

            var inner = NumSharp.Backends.Kernels.DirectILKernelGenerator.TryGetInnerCastKernel(srcType, dstType);
            if (inner == null)
            {
                // IL disabled / unexpected resolution failure — exact, slower scalar path.
                CastStridedScalar(src, srcStrides, srcType, dst, dstStrides, dstType, shape, ndim, count);
                return;
            }

            int srcElemSize = InfoOf.GetSize(srcType);
            int dstElemSize = InfoOf.GetSize(dstType);
            byte* srcBase = (byte*)src;
            byte* dstBase = (byte*)dst;

            // Scalar / 0-d: a single element.
            if (ndim == 0)
            {
                inner(srcBase, 0, dstBase, 0, 1);
                return;
            }

            // The IL kernel walks the innermost axis (advancing by the per-element BYTE
            // stride); the outer axes advance by incremental stride-add + carry, and we
            // hand the kernel each inner run's start + byte stride. No per-element type
            // dispatch and no per-element coordinate reconstruction.
            int last = ndim - 1;
            long innerCount = shape[last];
            long srcInnerB = srcStrides[last] * srcElemSize; // inner byte step (may be 0/neg)
            long dstInnerB = dstStrides[last] * dstElemSize;

            long outerCount = count / innerCount; // == product(shape[0..last-1])
            long* coords = stackalloc long[ndim];
            for (int d = 0; d < ndim; d++)
                coords[d] = 0;

            long srcRunOff = 0, dstRunOff = 0; // element offsets of the current inner-run start
            for (long r = 0; r < outerCount; r++)
            {
                inner(srcBase + srcRunOff * srcElemSize, srcInnerB,
                      dstBase + dstRunOff * dstElemSize, dstInnerB, innerCount);

                for (int d = last - 1; d >= 0; d--)
                {
                    srcRunOff += srcStrides[d];
                    dstRunOff += dstStrides[d];
                    if (++coords[d] < shape[d])
                        break;
                    coords[d] = 0;
                    srcRunOff -= srcStrides[d] * shape[d];
                    dstRunOff -= dstStrides[d] * shape[d];
                }
            }
        }

        /// <summary>
        /// Scalar strided cast via <see cref="ConvertValue"/> — incremental-coord + tight-inner-run
        /// addressing (no per-element Σ coords·strides recompute), conversion kept verbatim. Safety
        /// fallback used only when the IL inner-cast kernel is unavailable (IL generation disabled).
        /// </summary>
        private static void CastStridedScalar(
            void* src, long* srcStrides, NPTypeCode srcType,
            void* dst, long* dstStrides, NPTypeCode dstType,
            long* shape, int ndim, long count)
        {
            int srcElemSize = InfoOf.GetSize(srcType);
            int dstElemSize = InfoOf.GetSize(dstType);

            byte* srcBase = (byte*)src;
            byte* dstBase = (byte*)dst;

            if (ndim == 0)
            {
                ConvertValue(srcBase, dstBase, srcType, dstType);
                return;
            }

            int last = ndim - 1;
            long inner = shape[last];
            long srcInnerB = srcStrides[last] * srcElemSize; // inner byte step (may be 0/neg)
            long dstInnerB = dstStrides[last] * dstElemSize;

            long outerCount = count / inner; // == product(shape[0..last-1])
            long* coords = stackalloc long[ndim];
            for (int d = 0; d < ndim; d++)
                coords[d] = 0;

            long srcRunOff = 0, dstRunOff = 0;
            for (long r = 0; r < outerCount; r++)
            {
                byte* sp = srcBase + srcRunOff * srcElemSize;
                byte* dp = dstBase + dstRunOff * dstElemSize;
                for (long i = 0; i < inner; i++)
                {
                    ConvertValue(sp, dp, srcType, dstType);
                    sp += srcInnerB;
                    dp += dstInnerB;
                }

                for (int d = last - 1; d >= 0; d--)
                {
                    srcRunOff += srcStrides[d];
                    dstRunOff += dstStrides[d];
                    if (++coords[d] < shape[d])
                        break;
                    coords[d] = 0;
                    srcRunOff -= srcStrides[d] * shape[d];
                    dstRunOff -= dstStrides[d] * shape[d];
                }
            }
        }
    }
}
