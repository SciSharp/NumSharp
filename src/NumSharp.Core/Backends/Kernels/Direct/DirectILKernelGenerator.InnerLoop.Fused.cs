using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;

// =============================================================================
// DirectILKernelGenerator.InnerLoop.Fused.cs — vector lanes, masks and loads of the np.evaluate (NDExpr) inner loop
// =============================================================================
//
// The Tier-3B shell in InnerLoop.cs vectorizes only when EVERY operand shares one SIMD
// dtype — the right contract for a single ufunc, and the reason a fused tree with a
// comparison, a where, a mask or a bool operand used to fall to the scalar path whole.
//
// This is the "vector v2" contract of docs/plans/ndexpr-evaluate.md Phase 1; the loops themselves, one method per memory
// pattern, are DirectILKernelGenerator.FusedLoop.cs:
//
//   * ONE compute lane dtype W per kernel (the unique non-bool operand dtype; Boolean when
//     every operand is bool — "byte mode").
//   * an operand of dtype W is loaded as Vector<W>; a BOOL operand (W != Boolean) is loaded
//     as a Vector<W> LANE MASK (all-ones / zero per lane) through the np.where kernels'
//     EmitInlineMaskCreation; a bool OUTPUT is a lane mask packed to one byte per lane.
//     For a 2/4/8-byte W that expansion is an x86 sign-extend (SSE4.1 / AVX2 / AVX-512BW), so on a host
//     without it (every ARM64 host) a tree with a bool INPUT takes the scalar shell —
//     FusedBoolInputMasksAvailable. The output pack is portable and stays vectorized.
//   * the vector body sees N vectors of the SAME CLR type (Vector<lane(W)>) and leaves one.
//
// The scalar body contract is the Tier-3B one (bool as an int32 0/1 scalar), so the tail
// and the strided loop are the SAME code the scalar-only kernel runs — the vector path can only
// differ from it by a kernel bug, which the metamorphic sweep (NDEvaluateVectorTests) and
// the evaluate.jsonl tier are there to catch.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        /// <summary>
        /// Whether a bool operand can ride as a lane mask: expanded by <see cref="EmitInlineMaskCreation"/> on the way in, packed to
        /// bytes by <see cref="EmitStoreMaskAsBool"/> on the way out. True on every host with vectors; until 2026-12 a 512-bit host ran
        /// formulas with a bool operand or result element by element, five times slower than a 256-bit one.
        /// </summary>
        internal static bool FusedBoolLanesAvailable => VectorBits is 128 or 256 or 512;

        /// <summary>
        /// Whether a BOOL INPUT operand can be expanded into a lane mask of
        /// <paramref name="laneType"/> on this host. This is stricter than
        /// <see cref="FusedBoolLanesAvailable"/>, which only checks the vector width.
        /// </summary>
        /// <param name="laneType">The kernel's compute lane dtype W (never Boolean — byte mode needs no expansion).</param>
        /// <returns>
        /// True when the width is one the shell handles AND <see cref="InlineMaskCreationSupported"/>
        /// holds for W's element size. It is false for 2/4/8-byte lanes on a host without the x86
        /// sign-extend (every ARM64 host), where such a tree must take the scalar shell.
        /// </returns>
        /// <remarks>
        /// Only INPUTS need this. A bool OUTPUT is packed with portable <c>Vector{N}</c>
        /// narrow / most-significant-bit extraction (BMI2 PDEP only when present), so a tree whose
        /// only bool is its result (<c>a &gt; b</c>) stays vectorized everywhere.
        /// </remarks>
        internal static bool FusedBoolInputMasksAvailable(NPTypeCode laneType)
            => FusedBoolLanesAvailable && InlineMaskCreationSupported(VectorBits, GetTypeSize(laneType));

        /// <summary>
        /// Half nodes carry the raw bits in unsigned 16-bit lanes. Each node
        /// rounds its own result, even in a chain of fused operations.
        /// </summary>
        internal static bool FusedHalfArithAvailable => VectorBits != 0;

        internal static void EmitFusedHalfArithmetic(ILGenerator il, BinaryOp op)
        {
            // Split only at emission time. The memory loop and all neighbouring
            // nodes continue to use full vectors, including on a 512-bit host.
            int groupBits = Avx2.IsSupported && Sse41.IsSupported ? 256 : 128;
            void Emit(int bits)
            {
                if (bits <= groupBits)
                {
                    il.Emit(OpCodes.Ldc_I4, (int)op);
                    il.EmitCall(OpCodes.Call, GetHelper(bits == 128 ? nameof(HalfArithVec128) : nameof(HalfArithVec256)), null);
                    return;
                }

                var type = typeof(ushort);
                var a = il.DeclareLocal(VectorMethodCache.V(bits, type));
                var b = il.DeclareLocal(a.LocalType);
                il.Emit(OpCodes.Stloc, b);
                il.Emit(OpCodes.Stloc, a);
                for (int half = 0; half < 2; half++)
                {
                    var get = half == 0 ? VectorMethodCache.GetLower(bits, type) : VectorMethodCache.GetUpper(bits, type);
                    il.Emit(OpCodes.Ldloc, a);
                    il.EmitCall(OpCodes.Call, get, null);
                    il.Emit(OpCodes.Ldloc, b);
                    il.EmitCall(OpCodes.Call, get, null);
                    Emit(bits / 2);
                }
                il.EmitCall(OpCodes.Call, VectorMethodCache.CreateFromHalves(bits, type), null);
            }

            Emit(VectorBits);
        }

        /// <summary>
        /// The widest dtype sets the number of logical lanes. Every narrower
        /// operand has half its element size and widens exactly at the consumer.
        /// </summary>
        internal static bool FusedMixedWidthAvailable => VectorBits != 0;

        // A 128-bit body only needs eight bytes of a half-width input. Keep it
        // in the low half of a vector so narrow subexpressions can still use
        // the usual vector operators. Only the active lanes may be read.
        internal static int MixedContainerBits(NPTypeCode type, NPTypeCode lane)
            => Math.Max(128, VectorBits * GetTypeSize(type) / GetTypeSize(lane));

        /// <summary>
        /// Whether the fused shell can run a vector body for these operands at lane dtype
        /// <paramref name="laneType"/>. Mirrors the NDExpr plan gate; re-checked here so a
        /// mismatched caller gets the scalar shell rather than malformed IL. With
        /// <paramref name="mixedWidth"/> the operands need not share the lane dtype — each must be
        /// SIMD-capable and have either the lane's element size or half that size.
        /// The mixed-width plan excludes Boolean operands.
        /// </summary>
        /// <param name="operandTypes">The iterator operands' dtypes, <c>[inputs..., output]</c> — the LAST entry is the output.</param>
        /// <param name="laneType">The vector body's compute lane dtype W (Boolean = byte mode; the root dtype in mixed-width mode).</param>
        /// <param name="mixedWidth">
        /// True for a P5.2 mixed-width kernel: operands may differ from W (each SIMD-capable, sized
        /// like W or exactly half, never Boolean) and the uniform-lane rules below do not apply.
        /// </param>
        /// <param name="sameWidth">
        /// True for a P5.3 same-width kernel: a non-bool operand may be any SIMD dtype of W's SIZE
        /// (it streams at its own dtype, a full-width vector), bool operands are lane masks as in the
        /// uniform mode, and the output is W or Boolean (the plan's W is the root dtype).
        /// </param>
        /// <returns>
        /// Uniform mode: true when every operand is W or Boolean, W is SIMD-capable, and each bool
        /// operand can be handled on this host — a bool INPUT needs
        /// <see cref="FusedBoolInputMasksAvailable"/>, a bool OUTPUT needs only
        /// <see cref="FusedBoolLanesAvailable"/>. Mixed mode: true when
        /// <see cref="FusedMixedWidthAvailable"/> holds and every operand obeys the container rule.
        /// Same-width mode: the uniform rules with "W" read as "a SIMD dtype of W's size" for the
        /// inputs, and an output of W or Boolean.
        /// </returns>
        private static bool FusedSimdViable(NPTypeCode[] operandTypes, NPTypeCode laneType, bool mixedWidth = false, bool sameWidth = false)
        {
            if (sameWidth)
            {
                // The same bool gates as the uniform mode; only the non-bool INPUT check widens from
                // "is W" to "has W's size" — every such operand then loads one full-width vector of
                // its own dtype. The output must be W itself (the store writes a Vector<W>) or bool.
                if (VectorBits == 0 || !CanUseSimd(laneType))
                    return false;
                int laneSize = GetTypeSize(laneType);
                int outIndex = operandTypes.Length - 1;
                bool anyBoolOperand = false, boolInputOperand = false;
                for (int op = 0; op < operandTypes.Length; op++)
                {
                    var t = operandTypes[op];
                    if (t == NPTypeCode.Boolean)
                    {
                        anyBoolOperand = true;
                        if (op != outIndex)
                            boolInputOperand = true;
                        continue;
                    }
                    if (op == outIndex ? t != laneType : (!CanUseSimd(t) || GetTypeSize(t) != laneSize))
                        return false;
                }

                if (!anyBoolOperand)
                    return true;
                if (!FusedBoolLanesAvailable)
                    return false;
                return !boolInputOperand || FusedBoolInputMasksAvailable(laneType);
            }

            if (mixedWidth)
            {
                // The input payload is a full or half register. The narrowest
                // case reads exactly eight bytes into a 128-bit register.
                if (!FusedMixedWidthAvailable || !CanUseSimd(laneType))
                    return false;
                int laneSize = GetTypeSize(laneType);
                foreach (var t in operandTypes)
                {
                    if (!CanUseSimd(t))
                        return false;
                    int size = GetTypeSize(t);
                    if (size != laneSize && size * 2 != laneSize)
                        return false;
                }

                return true;
            }

            if (VectorBits == 0)
                return false;
            if (laneType == NPTypeCode.Boolean)
            {
                foreach (var t in operandTypes)
                    if (t != NPTypeCode.Boolean)
                        return false;
                return true;
            }

            // A Half tree is f16 arithmetic alone (the plan has no vector body for a comparison, a where or a function
            // there), so its result is Half; a bool input is 1 and 0 to it, a mask of 16-bit lanes.
            if (laneType == NPTypeCode.Half)
            {
                if (!FusedHalfArithAvailable || operandTypes[^1] != NPTypeCode.Half)
                    return false;
                foreach (var t in operandTypes)
                    if (t != NPTypeCode.Half && (t != NPTypeCode.Boolean || !FusedBoolInputMasksAvailable(laneType)))
                        return false;
                return true;
            }

            if (!CanUseSimd(laneType))
                return false;
            bool anyBool = false;
            bool boolInput = false;
            int outputIndex = operandTypes.Length - 1;
            for (int op = 0; op < operandTypes.Length; op++)
            {
                var t = operandTypes[op];
                if (t == NPTypeCode.Boolean)
                {
                    anyBool = true;
                    // An input bool is loaded through the byte→lane expansion, which on this host
                    // may need an x86 ISA the output pack does not (see FusedBoolInputMasksAvailable).
                    if (op != outputIndex)
                        boolInput = true;
                }
                else if (t != laneType) return false;
            }

            if (!anyBool)
                return true;
            if (!FusedBoolLanesAvailable)
                return false;
            return !boolInput || FusedBoolInputMasksAvailable(laneType);
        }

        /// <summary>
        /// The inner loops of expressions, by <see cref="FusedLoopSource.Key"/>. Apart from <see cref="_innerLoopCache"/>, whose
        /// kernels are one per ufunc and dtypes, because formulas have no end: at 25 to 50 KB a kernel this cache must let go of
        /// them. It is cleared with the programs' (<see cref="NDExprProgramCache"/>), whose kernels nobody can reach then, and by
        /// itself when raw kernels have filled it, which no program holds.
        /// </summary>
        /// <remarks>A kernel lives on for whoever has it: a program, a handle, a caller of the custom-op API. The same formula
        /// compiled again is another kernel, equal to it.</remarks>
        internal static readonly ConcurrentDictionary<string, NDInnerLoopFunc> _fusedLoopCache = new();

        /// <summary>
        /// The inner loop of a fused expression, from the cache or prepared now (<see cref="FusedLoop"/>).
        /// </summary>
        /// <param name="source">What the loop is made from; <see cref="FusedLoopSource.Key"/> names everything the emitted IL
        /// depends on.</param>
        /// <returns>The inner loop, over the iterator's operands and then the output.</returns>
        /// <exception cref="ArgumentException">Fewer than one input plus the output.</exception>
        internal static unsafe NDInnerLoopFunc CompileFusedInnerLoop(FusedLoopSource source)
        {
            if (source.OperandTypes.Length < 2)
                throw new ArgumentException("Need at least 1 input + 1 output operand.", "operandTypes");
            return _fusedLoopCache.TryGetValue(source.Key, out var known) ? known : CachedFusedLoop(source.Key, new FusedLoop(source).Run);
        }

        /// <summary>The inner loop of an expression known under a key, which is <paramref name="loop"/> unless there is one
        /// already.</summary>
        /// <param name="key">What the loop was made from, as <see cref="FusedLoopSource.Key"/>.</param>
        /// <param name="loop">An inner loop.</param>
        /// <returns>The one every later caller with this key gets, until the cache is cleared.</returns>
        internal static NDInnerLoopFunc CachedFusedLoop(string key, NDInnerLoopFunc loop)
        {
            // A program has one kernel, seldom more (the parts of a large expression, a reduction's child).
            if (_fusedLoopCache.Count >= 2 * NDExprProgramCache.Capacity)
                _fusedLoopCache.Clear();
            return _fusedLoopCache.GetOrAdd(key, loop);
        }

        /// <summary>
        /// Whether a same-width kernel's operand of <paramref name="opType"/> streams at its OWN dtype rather than as
        /// the lane's vector: a non-bool dtype other than W (a bool operand is a W lane mask, a W operand is W).
        /// </summary>
        /// <param name="sameWidth">Whether the kernel is a P5.3 same-width kernel (false: never).</param>
        /// <param name="opType">The operand's dtype.</param>
        /// <param name="laneType">The lane dtype W.</param>
        /// <returns>True when the operand's vector is <c>Vector&lt;opType&gt;</c> at full width.</returns>
        private static bool IsSameWidthOperand(bool sameWidth, NPTypeCode opType, NPTypeCode laneType)
            => sameWidth && opType != laneType && opType != NPTypeCode.Boolean;

        /// <summary>Stack: [] → [Vector&lt;lane&gt;] — the broadcast of one operand's single element
        /// (in mixed-width mode, the operand's OWN container with the root's lane count;
        /// in same-width mode a non-lane operand's own dtype at full width).</summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="opType">The operand's dtype.</param>
        /// <param name="laneType">The lane dtype W.</param>
        /// <param name="ptr">The operand's data pointer local (its one element).</param>
        /// <param name="mixedWidth">P5.2 mixed-width mode.</param>
        /// <param name="sameWidth">P5.3 same-width mode.</param>
        private static void EmitFusedBroadcastScalar(ILGenerator il, NPTypeCode opType, NPTypeCode laneType, LocalBuilder ptr, bool mixedWidth = false, bool sameWidth = false)
        {
            // Mixed-width: broadcast at the operand's own dtype and container; the tree's edge
            // conversions (NDExprVec.EmitWidenEdge) widen it where it meets a wider node, exactly
            // as they do for a streamed operand — one code path for both, so broadcast cannot
            // diverge from contiguous.
            if (mixedWidth && opType != laneType)
            {
                il.Emit(OpCodes.Ldloc, ptr);
                EmitLoadIndirect(il, opType);
                EmitVectorCreateAt(il, opType, MixedContainerBits(opType, laneType));
                return;
            }

            // Same-width: the operand's own dtype at full width — the representation its streamed
            // loads have, so a broadcast operand and a contiguous one feed the body identically.
            if (IsSameWidthOperand(sameWidth, opType, laneType))
            {
                il.Emit(OpCodes.Ldloc, ptr);
                EmitLoadIndirect(il, opType);
                EmitVectorCreate(il, opType);
                return;
            }

            // Broadcast the raw 16-bit pattern of a Half operand.
            if (opType == NPTypeCode.Half && laneType == NPTypeCode.Half)
            {
                il.Emit(OpCodes.Ldloc, ptr);
                il.Emit(OpCodes.Ldind_U2);
                EmitVectorCreate(il, NPTypeCode.Half);
                return;
            }

            if (laneType == NPTypeCode.Boolean || opType == laneType)
            {
                il.Emit(OpCodes.Ldloc, ptr);
                EmitLoadIndirect(il, opType);
                EmitVectorCreate(il, laneType);
                return;
            }

            // bool operand in W-mode: *ptr != 0 ? AllBitsSet : Zero (the mask of a broadcast bool)
            var clr = GetSimdLaneType(laneType);
            var lblTrue = il.DefineLabel();
            var lblDone = il.DefineLabel();
            il.Emit(OpCodes.Ldloc, ptr);
            il.Emit(OpCodes.Ldind_U1);
            il.Emit(OpCodes.Brtrue, lblTrue);
            il.EmitCall(OpCodes.Call, VectorMethodCache.Zero(VectorBits, clr), null);
            il.Emit(OpCodes.Br, lblDone);
            il.MarkLabel(lblTrue);
            il.EmitCall(OpCodes.Call, VectorMethodCache.AllBitsSet(VectorBits, clr), null);
            il.MarkLabel(lblDone);
        }

        /// <summary>
        /// Stack: [] → [Vector&lt;lane&gt;] — operand <c>op</c>'s vector at element (i + offset): a
        /// contiguous load (a bool operand expands to a lane mask). In
        /// mixed-width mode a non-lane operand loads its OWN partial container instead (addressed by
        /// its own element size — the shared element counter times a per-operand byte scale); in
        /// same-width mode a non-lane, non-bool operand loads one full vector of its own dtype.
        /// </summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="opType">The operand's dtype.</param>
        /// <param name="laneType">The lane dtype W.</param>
        /// <param name="ptr">The operand's data pointer local.</param>
        /// <param name="locI">The element counter.</param>
        /// <param name="offset">The element offset of this group within the unrolled block.</param>
        /// <param name="mixedWidth">P5.2 mixed-width mode.</param>
        /// <param name="sameWidth">P5.3 same-width mode.</param>
        private static void EmitFusedLoad(
            ILGenerator il, NPTypeCode opType, NPTypeCode laneType,
            LocalBuilder ptr, LocalBuilder locI, long offset,
            bool mixedWidth = false, bool sameWidth = false)
        {
            if (mixedWidth && opType != laneType)
            {
                // A half-width operand contributes the same number of elements.
                EmitAddrIPlusOffset(il, ptr, locI, offset, GetTypeSize(opType));
                int payload = VectorBits * GetTypeSize(opType) / GetTypeSize(laneType);
                if (payload == 64)
                {
                    il.Emit(OpCodes.Unaligned, (byte)1);
                    il.Emit(OpCodes.Ldind_I8);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.CreateScalar(128, typeof(ulong)), null);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(128, typeof(ulong), GetClrType(opType)), null);
                }
                else
                    EmitVectorLoadAt(il, payload, GetClrType(opType));
            }
            else if (IsSameWidthOperand(sameWidth, opType, laneType))
            {
                // Same size as W, so the element counter addresses it exactly like a W operand and one
                // full vector holds the group's lanes; it is typed at its own dtype for the body.
                EmitAddrIPlusOffset(il, ptr, locI, offset, GetTypeSize(opType));
                EmitVectorLoad(il, opType);
            }
            else if (laneType == NPTypeCode.Boolean || opType == laneType)
            {
                EmitAddrIPlusOffset(il, ptr, locI, offset, laneType == NPTypeCode.Boolean ? 1 : GetTypeSize(laneType));
                EmitVectorLoad(il, laneType);
            }
            else
            {
                // bool operand in W-mode: N condition bytes → Vector<W> lane mask
                EmitAddrIPlusOffset(il, ptr, locI, offset, 1);
                EmitBoolBytesToLaneMask(il, laneType);
            }
        }

        /// <summary>Stack: [Vector&lt;lane&gt;] → [] — store the group's result at element (i + offset).</summary>
        private static void EmitFusedStore(
            ILGenerator il, NPTypeCode outType, NPTypeCode laneType,
            LocalBuilder ptr, LocalBuilder locI, long offset)
        {
            if (laneType == NPTypeCode.Boolean || outType == laneType)
            {
                EmitAddrIPlusOffset(il, ptr, locI, offset, laneType == NPTypeCode.Boolean ? 1 : GetTypeSize(laneType));
                EmitVectorStore(il, laneType);     // [vec, ptr]
                return;
            }

            // bool output in W-mode: pack the lane mask to one 0/1 byte per lane
            EmitAddrIPlusOffset(il, ptr, locI, offset, 1);
            EmitStoreMaskAsBool(il, laneType);
        }

        /// <summary>
        /// Stack: [byte*] → [Vector&lt;W&gt; mask] — <c>lanes(W)</c> condition bytes expanded to an
        /// all-ones / zero lane mask of W's width (the np.where kernels' expansion), reinterpreted
        /// as W's CLR lane type so it composes with W-typed vectors in ConditionalSelect / And.
        /// </summary>
        private static void EmitBoolBytesToLaneMask(ILGenerator il, NPTypeCode laneType)
        {
            int size = GetTypeSize(laneType);
            EmitInlineMaskCreation(il, VectorBits, size);
            Type produced = size switch
            {
                1 => typeof(byte),
                2 => typeof(ushort),
                4 => typeof(uint),
                8 => typeof(ulong),
                _ => throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture, $"lane size {size} has no bool mask expansion")),
            };
            var clr = GetSimdLaneType(laneType);
            if (produced != clr)
                il.EmitCall(OpCodes.Call, VectorMethodCache.As(VectorBits, produced, clr), null);
        }

        /// <summary>
        /// Per byte value, its eight bits as eight 0/1 bytes, bit 0 first: what turns the sign bits of a mask's lanes into bools.
        /// Lives as long as the process, because kernels hold its address.
        /// </summary>
        /// <remarks>
        /// A load of 2 KB of which a kernel touches at most half, instead of BMI2's PDEP: as fast where PDEP takes a cycle, and
        /// not the fifty it takes on AMD before Zen 3, which would be most of a comparison's time.
        /// </remarks>
        private static readonly unsafe ulong* s_bitsAsBools = BitsAsBools();

        /// <summary>Fills <see cref="s_bitsAsBools"/>.</summary>
        /// <returns>The table: 256 entries of 8 bytes on a cache line.</returns>
        /// <exception cref="OutOfMemoryException">The operating system has no 2 KB left.</exception>
        private static unsafe ulong* BitsAsBools()
        {
            var table = (ulong*)NativeMemory.AlignedAlloc(256 * sizeof(ulong), 64);
            for (int bits = 0; bits < 256; bits++)
            {
                ulong bools = 0;
                for (int k = 0; k < 8; k++)
                    bools |= (ulong)(bits >> k & 1) << (8 * k);
                table[bits] = bools;
            }

            return table;
        }

        /// <summary>
        /// Stack: [mask(Vector&lt;W&gt;), byte* dst] → [] — one 0/1 byte per lane.
        /// </summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="laneType">The lane dtype W; every lane of the mask is all-ones or zero.</param>
        private static unsafe void EmitStoreMaskAsBool(ILGenerator il, NPTypeCode laneType)
        {
            var clr = GetClrType(laneType);
            int size = GetTypeSize(laneType);
            int lanes = GetVectorCount(laneType);
            var locDst = il.DeclareLocal(typeof(byte*));
            il.Emit(OpCodes.Stloc, locDst);                                  // [mask]

            if (size == 1)
            {
                if (clr != typeof(byte))
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(VectorBits, clr, typeof(byte)), null);
                il.EmitCall(OpCodes.Call, VectorMethodCache.One(VectorBits, typeof(byte)), null);
                il.EmitCall(OpCodes.Call, VectorMethodCache.Generic(VectorBits, "BitwiseAnd", typeof(byte), paramCount: 2), null);
                il.Emit(OpCodes.Ldloc, locDst);
                EmitVectorStore(il, NPTypeCode.Byte);                        // [v, ptr] → []
                return;
            }

            if (size == 2)
            {
                // Exactly half a register of bytes. Keep the single SSE2 pack
                // for AVX2, and use ordered narrowing at the other widths.
                int packedBits = Math.Max(128, VectorBits / 2);
                bool saturate = VectorBits == 256 && Sse2.IsSupported;
                var word = saturate ? typeof(short) : typeof(ushort);
                if (clr != word)
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(VectorBits, clr, word), null);
                if (VectorBits == 128)
                    il.Emit(OpCodes.Dup);
                else
                {
                    var mask = il.DeclareLocal(VectorMethodCache.V(VectorBits, word));
                    il.Emit(OpCodes.Stloc, mask);
                    il.Emit(OpCodes.Ldloc, mask);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.GetLower(VectorBits, word), null);
                    il.Emit(OpCodes.Ldloc, mask);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.GetUpper(VectorBits, word), null);
                }
                if (saturate)
                {
                    il.EmitCall(OpCodes.Call, s_packWords, null);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(128, typeof(sbyte), typeof(byte)), null);
                }
                else
                    il.EmitCall(OpCodes.Call, VectorMethodCache.Narrow(packedBits, word), null);
                il.EmitCall(OpCodes.Call, VectorMethodCache.One(packedBits, typeof(byte)), null);
                il.EmitCall(OpCodes.Call, VectorMethodCache.Generic(packedBits, "BitwiseAnd", typeof(byte), paramCount: 2), null);
                if (VectorBits == 128)
                {
                    var bytes = il.DeclareLocal(typeof(ulong));
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(128, typeof(byte), typeof(ulong)), null);
                    il.Emit(OpCodes.Ldc_I4_0);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.GetElement(128, typeof(ulong)), null);
                    il.Emit(OpCodes.Stloc, bytes);
                    il.Emit(OpCodes.Ldloc, locDst);
                    il.Emit(OpCodes.Ldloc, bytes);
                    il.Emit(OpCodes.Stind_I8);
                }
                else
                {
                    il.Emit(OpCodes.Ldloc, locDst);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.Store(packedBits, typeof(byte)), null);
                }
                return;
            }

            il.EmitCall(OpCodes.Call, VectorMethodCache.ExtractMostSignificantBits(VectorBits, clr), null);
            il.Emit(OpCodes.Conv_U4);
            var locBits = il.DeclareLocal(typeof(uint));
            il.Emit(OpCodes.Stloc, locBits);
            if (lanes > 8)
            {
                // Sixteen or thirty-two lanes of a 512-bit vector: each eight of their sign bits choose eight bytes.
                for (int first = 0; first < lanes; first += 8)
                {
                    il.Emit(OpCodes.Ldloc, locDst);
                    il.Emit(OpCodes.Ldc_I4, first);
                    il.Emit(OpCodes.Add);
                    il.Emit(OpCodes.Ldc_I8, (long)s_bitsAsBools);
                    il.Emit(OpCodes.Conv_I);
                    il.Emit(OpCodes.Ldloc, locBits);
                    il.Emit(OpCodes.Ldc_I4, first);
                    il.Emit(OpCodes.Shr_Un);
                    il.Emit(OpCodes.Ldc_I4, 255);
                    il.Emit(OpCodes.And);
                    il.Emit(OpCodes.Conv_U);
                    il.Emit(OpCodes.Ldc_I4_3);
                    il.Emit(OpCodes.Shl);
                    il.Emit(OpCodes.Add);
                    il.Emit(OpCodes.Ldind_I8);
                    il.Emit(OpCodes.Stind_I8);
                }

                return;
            }

            // Two to eight lanes: their sign bits choose the bytes.
            il.Emit(OpCodes.Ldloc, locDst);
            il.Emit(OpCodes.Ldc_I8, (long)s_bitsAsBools);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Ldloc, locBits);
            il.Emit(OpCodes.Conv_U);
            il.Emit(OpCodes.Ldc_I4_3);
            il.Emit(OpCodes.Shl);
            il.Emit(OpCodes.Add);
            switch (lanes)
            {
                case 8:
                    il.Emit(OpCodes.Ldind_I8);
                    il.Emit(OpCodes.Stind_I8);
                    return;
                case 4:
                    il.Emit(OpCodes.Ldind_I4);
                    il.Emit(OpCodes.Stind_I4);
                    return;
                default:
                    il.Emit(OpCodes.Ldind_I2);
                    il.Emit(OpCodes.Stind_I2);
                    return;
            }
        }

        /// <summary>SSE2's packing of sixteen words into sixteen bytes with signed saturation; a 256-bit host always has
        /// it.</summary>
        private static readonly MethodInfo s_packWords =
            typeof(Sse2).GetMethod(nameof(Sse2.PackSignedSaturate), new[] { typeof(Vector128<short>), typeof(Vector128<short>) })
            ?? throw new MissingMethodException(typeof(Sse2).FullName, nameof(Sse2.PackSignedSaturate));

        /// <summary>
        /// Stack: [x] → [-x] for a float32 or float64 element or vector: its sign bit flipped in the integer view, a negation the
        /// JIT does not recognize as one.
        /// </summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="type">Single or Double.</param>
        /// <param name="bits">The vector's width, or 0 for an element.</param>
        /// <remarks>
        /// RyuJIT folds a negation into its neighbour: <c>-x + c</c> becomes <c>c - x</c>, <c>c - -x</c> becomes <c>c + x</c>,
        /// <c>-x * c</c> and <c>-(x / c)</c> become <c>x * -c</c> and <c>x / -c</c>. Every number comes out the same, but a NaN
        /// no longer passes the negation, and NumPy's <c>np.negative</c> flips a NaN's sign. .NET 10 also sees through an
        /// exclusive or with <c>-0.0</c>. A kernel of a single operation has no neighbour and keeps the plain form.
        /// </remarks>
        internal static void EmitFusedNegate(ILGenerator il, NPTypeCode type, int bits)
        {
            var real = GetClrType(type);
            var integer = type == NPTypeCode.Single ? typeof(int) : typeof(long);
            int width = bits == 0 ? 128 : bits;
            if (bits == 0)
                il.EmitCall(OpCodes.Call, VectorMethodCache.CreateScalar(128, real), null);
            il.EmitCall(OpCodes.Call, VectorMethodCache.As(width, real, integer), null);
            if (type == NPTypeCode.Single)
                il.Emit(OpCodes.Ldc_I4, int.MinValue);
            else
                il.Emit(OpCodes.Ldc_I8, long.MinValue);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(width, integer), null);
            il.EmitCall(OpCodes.Call, VectorMethodCache.BinaryX86(width, "Xor", integer)
                                      ?? VectorMethodCache.Generic(width, "Xor", integer, paramCount: 2), null);
            il.EmitCall(OpCodes.Call, VectorMethodCache.As(width, integer, real), null);
            if (bits != 0)
                return;
            il.Emit(OpCodes.Ldc_I4_0);
            il.EmitCall(OpCodes.Call, VectorMethodCache.GetElement(128, real), null);
        }

        /// <summary>The numbers that a kernel reads from memory because the JIT must not know them: 1, 0, -0 and -1 as float64 and then as
        /// float32 (<see cref="EmitHiddenLiteral"/>), and -1 to 2 as int64 (<see cref="EmitHiddenInteger"/>). Lives as long as the
        /// process, because kernels hold its address.</summary>
        private static readonly unsafe double* s_hiddenLiterals = HiddenLiterals();

        /// <summary>Where the float32 numbers and the integers start in <see cref="s_hiddenLiterals"/>, counted in float64 numbers.</summary>
        private const int HiddenSingles = 4, HiddenIntegers = 6;

        /// <summary>Fills <see cref="s_hiddenLiterals"/>.</summary>
        /// <returns>The table.</returns>
        /// <exception cref="OutOfMemoryException">The operating system has no memory left.</exception>
        private static unsafe double* HiddenLiterals()
        {
            var table = (double*)NativeMemory.AlignedAlloc(10 * sizeof(double), 64);
            var singles = (float*)(table + HiddenSingles);
            var integers = (long*)(table + HiddenIntegers);
            table[0] = singles[0] = 1;
            table[1] = singles[1] = 0;
            table[2] = singles[2] = -0.0f;
            table[3] = singles[3] = -1;
            for (int k = 0; k < 4; k++)
                integers[k] = k - 1;
            return table;
        }

        /// <summary>
        /// Stack: [] → [value]: a literal 1, 0, -0 or -1 the JIT does not know the value of. Known, it drops the operations they
        /// change no number in (<c>x * 1</c>, <c>x / 1</c>, <c>x - 0</c>, <c>x + -0.0</c>), and with them the one thing the
        /// instruction does: a signaling NaN comes out quiet. Of <c>x * -1</c> the one of .NET 11 makes <c>-x</c>, which turns the sign
        /// of a NaN and the multiplication does not.
        /// </summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="type">Single or Double.</param>
        /// <param name="value">1, 0, -0.0 or -1.</param>
        internal static unsafe void EmitHiddenLiteral(ILGenerator il, NPTypeCode type, double value)
        {
            int k = value == 1 ? 0 : value == -1 ? 3 : double.IsNegative(value) ? 2 : 1;
            bool single = type == NPTypeCode.Single;
            il.Emit(OpCodes.Ldc_I8, single ? (long)((float*)(s_hiddenLiterals + HiddenSingles) + k) : (long)(s_hiddenLiterals + k));
            il.Emit(OpCodes.Conv_I);
            il.Emit(single ? OpCodes.Ldind_R4 : OpCodes.Ldind_R8);
        }

        /// <summary>
        /// Stack: [] → [value]: an integer the JIT does not know, for another one to be compared with.
        /// </summary>
        /// <param name="il">The kernel's IL generator.</param>
        /// <param name="type">An integer dtype, whose form on the stack the number takes.</param>
        /// <param name="value">-1 to 2.</param>
        /// <exception cref="ArgumentOutOfRangeException">Another value.</exception>
        /// <remarks>
        /// <para>For kernels with branches. The JIT of .NET 7 to 11 (not of .NET 6) takes a bitwise complement in front of
        /// <c>!= 0</c> for a logical one: in <c>where(~sign(p), where(p, p, 1), 0)</c> over uint32 it concludes from the first condition,
        /// which always holds, that <c>p &gt; 0</c> does not, and answers 1 for every <c>p</c>. In C#:</para>
        /// <code>int positive = p &gt; 0 ? 1 : 0;  return ~positive != 0 ? p != 0 ? p : 1 : 0;   // 1 for p = 45</code>
        /// <para>The complement has many spellings (an xor with -1; <c>-x - 1</c> since .NET 11; a function of the caller that the JIT
        /// inlines), the test has one: against a zero, or against a number the JIT makes one of (an unsigned <c>x &gt;= 1</c>). From a
        /// number it does not know it concludes nothing. The comparison reads it from memory, which costs what a constant does.</para>
        /// <para>The bug is <see href="https://github.com/dotnet/runtime/issues/133557">dotnet/runtime#133557</see>: a rule of the phase
        /// "redundant branch opts" (<c>Compiler::optRelopImpliesRelop</c>) reads <c>~x != 0</c> as "not x".
        /// <see href="https://github.com/dotnet/runtime/pull/133700">dotnet/runtime#133700</see> removed the rule, in .NET 12 only: on
        /// 2026-12-24 neither .NET 10 nor .NET 11 had a backport. This workaround can go when NumSharp supports no runtime that has the
        /// rule: load the number as a constant here, and run <c>NDEvaluateRouteTests.ComplementsOfComparisons_DecideBranches</c> on each
        /// of them.</para>
        /// </remarks>
        internal static unsafe void EmitHiddenInteger(ILGenerator il, NPTypeCode type, long value)
        {
            if (value is < -1 or > 2)
                throw new ArgumentOutOfRangeException(nameof(value), "the table of hidden integers holds -1 to 2.");
            il.Emit(OpCodes.Ldc_I8, (long)((long*)(s_hiddenLiterals + HiddenIntegers) + value + 1));
            il.Emit(OpCodes.Conv_I);
            il.Emit(type is NPTypeCode.Int64 or NPTypeCode.UInt64 ? OpCodes.Ldind_I8 : OpCodes.Ldind_I4);
        }

        /// <summary>
        /// Stack: [lhs, rhs] (Vector&lt;T&gt;) → [mask] — the comparison kernel's vector compare:
        /// all-ones / zero lanes at T (NaN lanes compare false; NotEqual is ~Equals, so NaN != NaN
        /// is true like NumPy), 0/1 bytes when T is Boolean (truth-normalized byte compare).
        /// </summary>
        internal static void EmitVectorCompareMask(ILGenerator il, ComparisonOp op, NPTypeCode type)
            => EmitVectorComparison(il, op, type);
    }
}
