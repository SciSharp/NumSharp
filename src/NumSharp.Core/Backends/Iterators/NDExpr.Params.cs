using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Params.cs — 0-d inputs as kernel PARAMETERS (ndexpr-evaluate.md 3.3, "literal-as-parameter")
// =============================================================================
//
// A scalar in a fused tree can be spelled two ways, and both used to cost something on every call:
//   • a LITERAL (`a * 2.5`) was baked into the kernel's IL and its cache key, so a loop that changed
//     the value (`a * t`, a window's `M - 1`) JITted a fresh kernel per value (~0.2–1 ms each) and
//     leaked one kernel-cache entry per value. It is an input of the evaluation now, and lies in this
//     block behind the 0-d operands (NDExpr.Literals.cs);
//   • a 0-d ARRAY (`a * NDArray.Scalar(t)`) shares one kernel across values, but rode the iterator
//     as a stride-0 operand: ~250 ns of NDIter setup per call plus 8–10 % PER ELEMENT on both the
//     SIMD path (the fused shell's per-load broadcast branch) and the scalar path (the strided
//     fallback's per-element stride multiply) — measured on `a*b+k` and on a cos-window tree.
//
// Here a 0-d input becomes a kernel PARAMETER instead: np.evaluate copies its single element into
// the kernel's aux block (Ldarg_3) once per call, and the kernel's prologue loads it into a local —
// the scalar value for the scalar body, its broadcast Vector<W> (or lane mask, for a bool) for the
// vector body — so an InputNode reading it costs exactly what a literal costs per element, the
// iterator never sees it, and one kernel serves every value. Typing is untouched: the parameter is
// still the STRONG 0-d array it always was (np.float64(k) promotion), and the value is read BEFORE
// the pass runs, so a parameter aliasing the output (a 0-d view into `out`) reads its original value
// like NumPy's COPY_IF_OVERLAP would give it.
//
// The mask "which inputs are parameters" is a shape property decided per resolution (ndim == 0),
// part of the program's identity (hash + structural verification + the kernel cache key) and
// re-validated on the per-root fast path, because a 0-d array can be resized in place. When EVERY
// input is 0-d nothing is hoisted (the result is 0-d and the iterator handles it as before).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// The operand/parameter split of one input signature: which inputs stream through the iterator
    /// (and at which operand slot), which are hoisted parameters (and at which aux slot), and the
    /// prologue that loads the parameters. Immutable; built once per program compile.
    /// </summary>
    internal sealed class NDExprParamPlan
    {
        /// <summary>
        /// Bytes per parameter slot in the aux block: the widest dtype (decimal / Complex) is 16 bytes,
        /// and a fixed slot keeps every load naturally aligned without per-dtype offset arithmetic.
        /// </summary>
        internal const int SlotBytes = 16;

        /// <summary><c>BitConverter.HalfToUInt16Bits</c> — reinterprets a f16 parameter's <see cref="Half"/>
        /// struct to its raw bits for the Vector256&lt;ushort&gt; lane a Half tree broadcasts (see <see cref="EmitPrologue"/>).</summary>
        private static readonly System.Reflection.MethodInfo s_halfToUInt16Bits =
            typeof(BitConverter).GetMethod(nameof(BitConverter.HalfToUInt16Bits), new[] { typeof(Half) })
            ?? throw new MissingMethodException(typeof(BitConverter).FullName, "HalfToUInt16Bits(Half)");

        /// <summary>Input index → iterator operand slot, or -1 for a parameter (null = identity, no parameters).</summary>
        public readonly int[]? Slots;

        /// <summary>Input index → parameter index, or -1 for an operand (null = no parameters).</summary>
        public readonly int[]? ParamIndex;

        /// <summary>The iterator operands' dtypes in operand order (== the inputs when there are no parameters).</summary>
        public readonly NPTypeCode[] OperandTypes;

        /// <summary>The parameters' dtypes in parameter order (empty when there are none).</summary>
        public readonly NPTypeCode[] ParamTypes;

        /// <summary>Appended to the kernel cache key: the parameter mask changes the emitted IL.</summary>
        public readonly string KeySuffix;

        public int OperandCount => OperandTypes.Length;
        public int ParamCount => ParamTypes.Length;

        private NDExprParamPlan(int[]? slots, int[]? paramIndex, NPTypeCode[] operandTypes, NPTypeCode[] paramTypes, string keySuffix)
        {
            Slots = slots;
            ParamIndex = paramIndex;
            OperandTypes = operandTypes;
            ParamTypes = paramTypes;
            KeySuffix = keySuffix;
        }

        /// <summary>
        /// Split <paramref name="inputTypes"/> by <paramref name="isParam"/> (null / all-false = no
        /// parameters: every input is an operand at its own index, the legacy contract).
        /// </summary>
        /// <param name="inputTypes">Every input's dtype in input order.</param>
        /// <param name="isParam">Per input, whether it is hoisted as a parameter; null for none.</param>
        /// <returns>The plan.</returns>
        /// <exception cref="ArgumentException">
        /// The mask length differs from the input count, or every input is a parameter (a kernel needs
        /// at least one iterator operand — the host keeps all-0-d calls on the iterator).
        /// </exception>
        public static NDExprParamPlan Create(NPTypeCode[] inputTypes, bool[]? isParam)
        {
            if (isParam is null || Array.IndexOf(isParam, true) < 0)
                return new NDExprParamPlan(null, null, inputTypes, Array.Empty<NPTypeCode>(), string.Empty);
            if (isParam.Length != inputTypes.Length)
                throw new ArgumentException("parameter mask length must equal the input count.", nameof(isParam));

            int n = inputTypes.Length;
            var slots = new int[n];
            var paramIndex = new int[n];
            int nOps = 0, nParams = 0;
            for (int i = 0; i < n; i++)
            {
                if (isParam[i]) { paramIndex[i] = nParams++; slots[i] = -1; }
                else { slots[i] = nOps++; paramIndex[i] = -1; }
            }

            if (nOps == 0)
                throw new ArgumentException("every input is a parameter — a kernel needs at least one iterator operand.", nameof(isParam));

            var operandTypes = new NPTypeCode[nOps];
            var paramTypes = new NPTypeCode[nParams];
            for (int i = 0; i < n; i++)
            {
                if (isParam[i]) paramTypes[paramIndex[i]] = inputTypes[i];
                else operandTypes[slots[i]] = inputTypes[i];
            }

            var sb = new StringBuilder("|p", 4 + n);
            for (int i = 0; i < n; i++)
                sb.Append(isParam[i] ? '1' : '0');
            return new NDExprParamPlan(slots, paramIndex, operandTypes, paramTypes, sb.ToString());
        }

        /// <summary>Which iterator operands a tree reads at one place only: the loop loads those where they are read and keeps
        /// the others in locals (<see cref="DirectILKernelGenerator.FusedLoopSource.ReadOnce"/>).</summary>
        /// <param name="root">The tree.</param>
        /// <param name="nodes">Every node of it, once.</param>
        /// <returns>One flag per operand; true also for an operand the tree does not read, which then is never loaded.</returns>
        internal bool[] ReadOnce(NDExpr root, IEnumerable<NDExpr> nodes)
        {
            var places = new int[OperandCount];
            Count(root);
            foreach (var node in nodes)
                for (int k = 0; k < node.OperandCount; k++)
                    Count(node.OperandAt(k));
            return Array.ConvertAll(places, n => n <= 1);

            void Count(NDExpr read)
            {
                if (read is not InputNode leaf)
                    return;
                int slot = Slots is null ? leaf.Index : Slots[leaf.Index];
                if (slot >= 0)
                    places[slot]++;
            }
        }

        /// <summary>
        /// Emit the prologue that loads every parameter from the aux block (<c>Ldarg_3</c>, slot
        /// <paramref name="auxByteOffset"/> + 16·j) into a fresh scalar local, and — when
        /// <paramref name="vectorLocals"/> is given — its broadcast vector at lane
        /// <paramref name="lane"/> into a fresh vector local. Leaves the stack empty.
        /// </summary>
        /// <param name="il">The kernel's IL generator (at entry, stack empty).</param>
        /// <param name="scalarLocals">Receives one local per parameter (the scalar value).</param>
        /// <param name="vectorLocals">Receives one local per parameter (the broadcast vector / lane mask), or null when the kernel has no vector body.</param>
        /// <param name="lane">The vector body's lane dtype W (byte mode = Boolean); ignored without vector locals.</param>
        /// <param name="auxByteOffset">Byte offset of parameter slot 0 inside the aux block.</param>
        /// <param name="mixedWidth">P5.2 mixed-width mode: a non-lane parameter broadcasts at its OWN
        /// dtype's partial container (<c>Vector128</c> for a half-lane dtype) instead of the lane's —
        /// the consuming node's edge widens it, exactly as for a streamed operand.</param>
        /// <param name="sameWidth">P5.3 same-width mode: a non-bool parameter other than the lane broadcasts at its
        /// OWN dtype at full width (its size is the lane's), the representation its streamed twin has; a bool
        /// parameter is still a constant W mask.</param>
        /// <param name="paramRead">Per parameter, whether the tree reads it; null when all are read. An unread parameter
        /// gets no vector local (its scalar is still loaded): see the remarks.</param>
        /// <param name="numbers">The formulas among the parameters, which the prologue computes from those before them
        /// (NDExpr.Numbers.cs); null when every parameter is in the aux block.</param>
        /// <param name="literals">The numbers of the tree's literals, already loaded, which the formulas read too; or null.</param>
        /// <exception cref="InvalidOperationException">A parameter dtype the vector plan should have rejected reached the vector prologue.</exception>
        /// <remarks>
        /// The vector plan checks the dtypes of the tree's NODES, so it vouches only for parameters the tree reads. A
        /// program over a call's whole input list can carry one it does not read — the values and weights trees of
        /// <c>NDExpr.Average</c> are two programs over the same inputs — and that parameter's container could be one no
        /// vector has: <c>Average(int16, k * int16)</c> with a 0-d uint64 <c>k</c> asked the int16 lane of the values
        /// program for a 1024-bit uint64 vector ("SIMD width 1024 not supported").
        /// </remarks>
        public void EmitPrologue(ILGenerator il, LocalBuilder[] scalarLocals, LocalBuilder[]? vectorLocals, NPTypeCode lane, int auxByteOffset, bool mixedWidth = false, bool sameWidth = false, bool[]? paramRead = null, NDExprNumbers? numbers = null, NDExprLiteralLocals? literals = null)
        {
            for (int j = 0; j < ParamTypes.Length; j++)
            {
                var t = ParamTypes[j];
                scalarLocals[j] = il.DeclareLocal(DirectILKernelGenerator.GetClrType(t));
                int input = Array.IndexOf(ParamIndex!, j);
                if (numbers?.FormulaOf(input) is not null)
                    numbers.EmitFormula(il, input, this, scalarLocals, literals);
                else
                    EmitLoadAt(il, auxByteOffset + SlotBytes * j, t);
                il.Emit(OpCodes.Stloc, scalarLocals[j]);

                // Nothing reads an unread parameter's vector, and the plan never checked its container (see remarks).
                if (vectorLocals is not null && (paramRead is null || paramRead[j]))
                    vectorLocals[j] = EmitVectorOf(il, scalarLocals[j], t, lane, mixedWidth, sameWidth);
            }
        }

        /// <summary>Emits the loading of a value from the parameter block (<c>Ldarg_3</c>).</summary>
        /// <param name="il">The kernel's IL generator; the value is left on its stack.</param>
        /// <param name="offset">Where it is, in bytes from the block's beginning.</param>
        /// <param name="t">Its dtype.</param>
        internal static void EmitLoadAt(ILGenerator il, int offset, NPTypeCode t)
        {
            il.Emit(OpCodes.Ldarg_3);
            if (offset > 0)
            {
                il.Emit(OpCodes.Ldc_I4, offset);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
            }

            DirectILKernelGenerator.EmitLoadIndirect(il, t);
        }

        /// <summary>
        /// Emits the vector of one number, a 0-d operand's value or a literal's, in the representation that a streamed operand of
        /// its dtype has in the same kernel.
        /// </summary>
        /// <param name="il">The kernel's IL generator (at entry; left with the stack it had).</param>
        /// <param name="value">The local that holds the number.</param>
        /// <param name="t">Its dtype.</param>
        /// <param name="lane">The vector body's lane dtype W (byte mode = Boolean).</param>
        /// <param name="mixedWidth">Whether the body is a mixed-width one.</param>
        /// <param name="sameWidth">Whether it is a same-width one.</param>
        /// <returns>A new local that holds the vector.</returns>
        /// <exception cref="InvalidOperationException">The vector plan should have rejected this dtype.</exception>
        internal static LocalBuilder EmitVectorOf(ILGenerator il, LocalBuilder value, NPTypeCode t, NPTypeCode lane, bool mixedWidth, bool sameWidth)
        {
            LocalBuilder vector;

            // Mixed-width: the parameter's vector is its OWN dtype's container (the input-node
            // local contract), so the tree's edges widen it exactly like a streamed operand —
            // one representation for both, which is what keeps 0-d-vs-array metamorphic pairs
            // bit-identical. (No bool/Half parameters here: the mixed plan excludes both.)
            if (mixedWidth && t != lane)
            {
                int bits = DirectILKernelGenerator.VectorBits * DirectILKernelGenerator.GetTypeSize(t)
                           / DirectILKernelGenerator.GetTypeSize(lane);
                vector = il.DeclareLocal(VectorMethodCache.V(bits, DirectILKernelGenerator.GetClrType(t)));
                il.Emit(OpCodes.Ldloc, value);
                DirectILKernelGenerator.EmitVectorCreateAt(il, t, bits);
                il.Emit(OpCodes.Stloc, vector);
                return vector;
            }

            // Same-width: a parameter of another dtype of the lane's size is a full-width vector of
            // its own dtype — what the shell gives a streamed operand of that dtype, so a 0-d and a
            // streamed operand reach the body in one representation (the metamorphic pairs agree).
            if (sameWidth && t != lane && t != NPTypeCode.Boolean)
            {
                vector = il.DeclareLocal(VectorMethodCache.V(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetClrType(t)));
                il.Emit(OpCodes.Ldloc, value);
                DirectILKernelGenerator.EmitVectorCreate(il, t);
                il.Emit(OpCodes.Stloc, vector);
                return vector;
            }

            // The vector body sees every input as ONE CLR vector type, Vector<lane(W)>: a W-typed
            // parameter broadcasts its value; a bool parameter in W-mode is a constant lane mask
            // (all-ones / zero), the same representation the shell gives a broadcast bool operand.
            vector = il.DeclareLocal(VectorMethodCache.V(DirectILKernelGenerator.VectorBits, DirectILKernelGenerator.GetSimdLaneType(lane)));
            if (lane == NPTypeCode.Half && t == NPTypeCode.Half)
            {
                // A Half tree's lane is Vector256<ushort> of raw f16 bits; the scalar local is a
                // Half STRUCT, so reinterpret it to its ushort pattern before broadcasting.
                il.Emit(OpCodes.Ldloc, value);
                il.EmitCall(OpCodes.Call, s_halfToUInt16Bits, null);
                DirectILKernelGenerator.EmitVectorCreate(il, NPTypeCode.Half);
            }
            else if (lane == NPTypeCode.Boolean || t == lane)
            {
                il.Emit(OpCodes.Ldloc, value);
                DirectILKernelGenerator.EmitVectorCreate(il, lane);
            }
            else if (t == NPTypeCode.Boolean)
            {
                var lblTrue = il.DefineLabel();
                var lblDone = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, value);
                il.Emit(OpCodes.Brtrue, lblTrue);
                NDExprVec.EmitZero(il, lane);
                il.Emit(OpCodes.Br, lblDone);
                il.MarkLabel(lblTrue);
                NDExprVec.EmitAllBitsSet(il, lane);
                il.MarkLabel(lblDone);
            }
            else
            {
                throw new InvalidOperationException(
                    $"a number of the kernel is {t} but the vector lane is {lane} — the vector plan admits only lane-typed or bool inputs.");
            }

            il.Emit(OpCodes.Stloc, vector);
            return vector;
        }
    }
}
