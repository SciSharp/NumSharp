using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using NumSharp.Backends.Iteration;

// =============================================================================
// DirectILKernelGenerator.FusedLoop.cs — the np.evaluate (NDExpr) inner loop: one method per memory pattern
// =============================================================================
//
// A fused kernel runs one tree over whatever memory a call has: every operand contiguous, some inputs repeating one element
// (a row's value over its columns, a broadcast scalar) or running backwards (a[::-1]), or steps. Each pattern needs a loop of
// its own, and each loop holds the tree several times: the unrolled groups, the remainder, the scalar tail.
//
// Until 2026-12-22 ONE DynamicMethod held all five loops and picked one per call. RyuJIT keeps at most 1,024 variables of a
// method in registers (JitMaxLocalsToTrack), and past that every vector is stored and loaded again around each operation: on
// .NET 10 a sum of 7 arrays or a formula of 14 nodes was past it and ran 4 to 9 times slower per element than a smaller one.
// The frame grew with the SQUARE of the operands, 1.35 MB for 80 arrays, so that 90 overflowed the stack and ended the
// process. Three causes, three rules here:
//
//   • ONE LOOP PER METHOD, compiled when a call first needs its pattern. Most kernels only ever see one, so this also
//     divides the time to the first result: a*b + c from 2.1 ms to 0.3, a sum of 64 arrays from 55 ms to 1.2.
//   • WHICH INPUTS REPEAT, AND WHICH RUN BACKWARDS, IS PART OF THE PATTERN. The broadcast loop chose between the vector it
//     had loaded and the one it had repeated with a branch per operand per group. All operands loaded so far were waiting on
//     the evaluation stack, and the JIT spills the whole stack where branches meet: the square. A method per set of
//     repeating inputs has no branch.
//   • AN OPERAND IS LOADED WHERE THE TREE READS IT, so none waits on the stack or in a register for its turn.
//
// Larger trees than one method holds are divided before they come here (NDExpr.Blocks.cs).
//
// The scalar and the vector body compute the same bits; the vector lanes, masks and loads are described in
// DirectILKernelGenerator.InnerLoop.Fused.cs, whose emitters this file drives.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        /// <summary>
        /// Emits a fused tree's value for one element or one vector, and leaves it alone on the evaluation stack.
        /// </summary>
        /// <param name="il">The method being emitted.</param>
        /// <param name="operand">Emits the value of input <c>k</c>: to be called at every place where the tree reads it, so that
        /// an input is loaded where it is needed instead of waiting in a register (<see cref="FusedLoopSource.ReadOnce"/>).
        /// </param>
        internal delegate void FusedBody(ILGenerator il, Action<int> operand);

        /// <summary>Emits one node at a time across the vectors of a batch, each with its own loader and result.</summary>
        internal delegate void FusedBatch(ILGenerator il, Action<int>[] loads, LocalBuilder[] results);

        /// <summary>The number of independent AVX vectors and the arithmetic over them.</summary>
        internal sealed record AvxBatch(int Vectors, FusedBatch Emit);

        /// <summary>
        /// What a fused inner loop is made from. Everything the emitted IL depends on is in <see cref="Key"/>.
        /// </summary>
        internal sealed class FusedLoopSource
        {
            /// <summary>The iterator operands' dtypes, the inputs then the output.</summary>
            internal NPTypeCode[] OperandTypes { get; init; }

            /// <summary>The vector body's lane dtype W; ignored without a vector body.</summary>
            internal NPTypeCode Lane { get; init; }

            /// <summary>Per input, whether the tree reads it at one place only. It is then loaded there; any other input goes into
            /// a local first. A wrong answer costs a second load, never a wrong value.</summary>
            internal bool[] ReadOnce { get; init; }

            /// <summary>
            /// The input that is the result for the element before (the body of a scan, NDExpr.Recurrences.cs), or -1. Every method
            /// reads it from memory once, before its first element, and then keeps each result in a register. Going through
            /// memory instead, an element would wait 4 to 5 cycles longer for the one before it.
            /// </summary>
            /// <remarks>It has the output's dtype, and such a source has no vector body.</remarks>
            internal int Carried { get; init; } = -1;

            /// <summary>The tree for one element.</summary>
            internal FusedBody ScalarBody { get; init; }

            /// <summary>The tree for one vector, or null for a tree that only computes element by element.</summary>
            internal FusedBody VectorBody { get; init; }

            /// <summary>The same tree with whichever NaN the instructions happen to keep where two meet, or null when that saves nothing. The
            /// loop over runs computes with it and looks at each vector of a result, which has the output's dtype, before it is stored; one with
            /// a NaN is left to <see cref="VectorBody"/>. Any other element must come out the same from both.</summary>
            internal FusedBody WatchedBody { get; init; }

            /// <summary>A 256-bit watched body for homogeneous arithmetic over contiguous AVX inputs.</summary>
            internal AvxBatch AvxBody { get; init; }

            /// <summary>Emitted once at the start of every method, where np.evaluate loads its parameters into locals the bodies
            /// read; null for none. Leaves the evaluation stack empty.</summary>
            internal Action<ILGenerator> Prologue { get; init; }

            /// <summary>P5.2: every operand rides its own dtype's container (<see cref="CompileFusedInnerLoop"/>).</summary>
            internal bool MixedWidth { get; init; }

            /// <summary>P5.3: a non-bool operand rides its own dtype at full width.</summary>
            internal bool SameWidth { get; init; }

            /// <summary>The operations of the vector body, as <c>NDExpr.VectorWork</c> counts them; decides the
            /// unrolling.</summary>
            internal int Operations { get; init; }

            /// <summary>The kernel's identity.</summary>
            internal string Key { get; init; }
        }

        /// <summary>
        /// One fused kernel: the methods of its memory patterns, and the choice between them. <see cref="Run"/> is the
        /// <see cref="NDInnerLoopFunc"/> the drivers call.
        /// </summary>
        /// <remarks>
        /// Safe to call from several threads. Emission runs under a lock, because the bodies keep the locals of the method they
        /// are emitting in fields of their own; a finished method is published by one reference write and never changes.
        /// </remarks>
        internal sealed unsafe class FusedLoop
        {
            /// <summary>The method for runs of which some inputs repeat one element and some go backwards.</summary>
            /// <param name="Repeating">Bit <c>k</c> set: input <c>k</c> repeats its one element.</param>
            /// <param name="Backwards">Bit <c>k</c> set: input <c>k</c> goes from its first element down.</param>
            /// <param name="Run">The method.</param>
            private sealed record MixedRuns(ulong Repeating, ulong Backwards, NDInnerLoopFunc Run);

            /// <summary>The inputs a pattern can tell apart, the bits of <see cref="MixedRuns"/>. A large tree is divided long before
            /// it reads more (NDExpr.Blocks.cs); a longer operand list, most of which a tree does not read, takes the loop over
            /// contiguous operands or the one over steps.</summary>
            internal const int PatternInputs = 64;

            private readonly FusedLoopSource _source;
            private readonly long[] _elementBytes;   // per operand: the byte step of a contiguous run
            private readonly ulong _reversible;      // bit k: input k's vectors can be loaded backwards
            private readonly bool _vector;
            private readonly bool _gathers;
            private readonly GatherSupport _gather;
            private readonly object _emitting = new();

            private readonly NDInnerLoopFunc _contiguous;
            private NDInnerLoopFunc _strided;
            private NDInnerLoopFunc _gatherToRun;
            private NDInnerLoopFunc _gatherToSteps;
            private MixedRuns[] _mixed = Array.Empty<MixedRuns>();

            /// <summary>Prepares a kernel: emits its method for contiguous operands, which nearly every kernel needs, so that a
            /// tree without an emitter is refused where it is compiled and not where it first runs.</summary>
            /// <param name="source">What to emit.</param>
            /// <exception cref="Exception">Whatever a node's emitter throws for a dtype it does not know.</exception>
            internal FusedLoop(FusedLoopSource source)
            {
                _source = source;
                var types = source.OperandTypes;
                _vector = source.VectorBody is not null && FusedSimdViable(types, source.Lane, source.MixedWidth, source.SameWidth);
                _elementBytes = Array.ConvertAll(types, t => (long)GetTypeSize(t));
                for (int op = 0; op < Math.Min(types.Length - 1, PatternInputs) && _vector; op++)
                {
                    // An input whose vector is a full one of its own elements; a bool one that becomes a mask of wider lanes
                    // and a partial one of a mixed-width kernel are loaded otherwise.
                    if (VectorTypeOf(op) == GetVectorType(LaneTypeOf(types[op])) && CanReverseLanes(StoredAs(types[op]))
                        && (types[op] != NPTypeCode.Boolean || source.Lane == NPTypeCode.Boolean))
                        _reversible |= 1UL << op;
                }

                // The gather loop loads every input as lanes of one dtype.
                bool oneDtype = _vector && !source.MixedWidth && source.Lane != NPTypeCode.Boolean && Array.TrueForAll(types, t => t == source.Lane);
                _gathers = oneDtype && TryGetGatherSupport(source.Lane, out _gather);
                Emit(ref _contiguous, "Run", EmitContiguous);
            }

            /// <summary>Whether the kernel computes in vectors on this host; false for one element after another.</summary>
            internal bool IsVector => _vector;

            /// <summary>
            /// Runs the kernel over one inner loop, through the method of the call's memory pattern.
            /// </summary>
            /// <param name="dataptrs">Per operand, the address of its first element.</param>
            /// <param name="strides">Per operand, the bytes from one element to the next.</param>
            /// <param name="count">The number of elements.</param>
            /// <param name="aux">The parameter block the prologue reads, or null.</param>
            internal void Run(void** dataptrs, long* strides, long count, void* aux) => MethodFor(strides)(dataptrs, strides, count, aux);

            /// <summary>The method for a set of strides, compiled now if no call has needed it. Who calls the kernel many times over one
            ///     set asks once and calls the method.</summary>
            /// <param name="strides">Per operand, the bytes from one element to the next.</param>
            /// <returns>A method that is right for these strides, and for others only by accident.</returns>
            internal NDInnerLoopFunc MethodFor(long* strides)
            {
                var run = _elementBytes;
                int nIn = run.Length - 1;
                ulong repeating = 0, backwards = 0;
                bool runs = strides[nIn] == run[nIn];
                for (int op = 0; op < nIn && runs; op++)
                {
                    if (strides[op] == run[op])
                        continue;
                    ulong bit = op < PatternInputs ? 1UL << op : 0;
                    if (strides[op] == 0 && _vector && bit != 0)
                        repeating |= bit;
                    else if (strides[op] == -run[op] && (_reversible & bit) != 0)
                        backwards |= bit;
                    else
                        runs = false;
                }

                if (runs)
                    return (repeating | backwards) == 0 ? _contiguous : MethodFor(repeating, backwards);

                if (_gathers)
                {
                    // Lane offsets are 32-bit, so a gather reaches only so far.
                    bool near = true;
                    for (int op = 0; op <= nIn && near; op++)
                        near = strides[op] <= GatherStrideLimit && strides[op] >= -GatherStrideLimit;
                    if (near)
                        return strides[nIn] == run[nIn]
                            ? _gatherToRun ?? Emit(ref _gatherToRun, "Gather", (il, ptrs, steps) => EmitGather(il, ptrs, steps, scatter: false))
                            : _gatherToSteps ?? Emit(ref _gatherToSteps, "GatherScatter", (il, ptrs, steps) => EmitGather(il, ptrs, steps, scatter: true));
                }

                return _strided ?? Emit(ref _strided, "Steps", EmitSteps);
            }

            /// <summary>The method for a contiguous output and inputs that are runs, repeat one element or go backwards.</summary>
            /// <param name="repeating">The inputs that repeat.</param>
            /// <param name="backwards">The inputs that go backwards.</param>
            /// <returns>The method.</returns>
            private NDInnerLoopFunc MethodFor(ulong repeating, ulong backwards)
            {
                // An immutable list, one or two long: a program meets as many patterns as its callers have shapes.
                foreach (var known in Volatile.Read(ref _mixed))
                    if (known.Repeating == repeating && known.Backwards == backwards)
                        return known.Run;
                return EmitMixed(repeating, backwards);
            }

            /// <summary>Emits the method of <see cref="MethodFor(ulong, ulong)"/>, unless another thread just has.</summary>
            /// <param name="repeating">The inputs that repeat.</param>
            /// <param name="backwards">The inputs that go backwards.</param>
            /// <returns>The method.</returns>
            /// <remarks>Apart from the search, which runs once per row: the emitter captures the pattern, and C# allocates what a
            /// lambda captures where the method that contains it begins, used or not.</remarks>
            private NDInnerLoopFunc EmitMixed(ulong repeating, ulong backwards)
            {
                lock (_emitting)
                {
                    foreach (var known in _mixed)
                        if (known.Repeating == repeating && known.Backwards == backwards)
                            return known.Run;
                    NDInnerLoopFunc method = null;
                    Emit(ref method, backwards == 0 ? "Repeat" : "Backwards", (il, ptrs, _) => EmitVectorLoop(il, ptrs, repeating, backwards));
                    var more = new MixedRuns[_mixed.Length + 1];
                    _mixed.CopyTo(more, 1);
                    more[0] = new MixedRuns(repeating, backwards, method);
                    Volatile.Write(ref _mixed, more);
                    return method;
                }
            }

            /// <summary>Emits one of the methods, unless another thread just has.</summary>
            /// <param name="method">The field to fill.</param>
            /// <param name="pattern">The pattern, for the method's name in a profiler or a disassembly.</param>
            /// <param name="loop">Emits the loop, given the operands' pointers and byte steps in locals.</param>
            /// <returns>The method.</returns>
            private NDInnerLoopFunc Emit(ref NDInnerLoopFunc method, string pattern, Action<ILGenerator, LocalBuilder[], LocalBuilder[]> loop)
            {
                lock (_emitting)
                {
                    if (method is not null)
                        return method;
                    var dm = new DynamicMethod(
                        name: $"NDInnerLoop_Fused{pattern}_{Sanitize(_source.Key)}",
                        returnType: typeof(void),
                        parameterTypes: new[] { typeof(void**), typeof(long*), typeof(long), typeof(void*) },
                        owner: typeof(DirectILKernelGenerator),
                        skipVisibility: true)
                    {
                        // Every local is written before it is read, so the frame need not be cleared on every call: over short
                        // rows a kernel is called once per row.
                        InitLocals = false,
                    };
                    var il = dm.GetILGenerator();
                    int nOp = _source.OperandTypes.Length;
                    var ptrs = new LocalBuilder[nOp];
                    var steps = new LocalBuilder[nOp];
                    for (int op = 0; op < nOp; op++)
                    {
                        ptrs[op] = il.DeclareLocal(typeof(byte*));
                        steps[op] = il.DeclareLocal(typeof(long));
                    }
                    EmitLoadInnerLoopArgs(il, nOp, ptrs, steps);
                    _source.Prologue?.Invoke(il);
                    loop(il, ptrs, steps);
                    il.Emit(OpCodes.Ret);

                    var compiled = dm.CreateDelegate<NDInnerLoopFunc>();
                    Volatile.Write(ref method, compiled);
                    return compiled;
                }
            }

            /// <summary>
            /// How many vectors one turn of the main loop computes.
            /// </summary>
            /// <param name="operations">The operations of the vector body (<see cref="FusedLoopSource.Operations"/>).</param>
            /// <returns>2 for the smallest trees, else 1.</returns>
            /// <remarks>
            /// No vector waits for the one before it, so the processor overlaps turns by itself and unrolling only saves the
            /// counter: 3% of a first-level-cache loop of one or two operations, nothing of a larger one. Four copies gained
            /// nothing over two, and every copy costs compile time and variables of the 1,024 the JIT keeps in registers.
            /// </remarks>
            private static int UnrollFor(int operations) => operations <= 4 ? 2 : 1;

            /// <summary>The loop over runs: vectors when the tree has a vector body, elements otherwise.</summary>
            /// <param name="il">The method.</param>
            /// <param name="ptrs">The operands' pointers.</param>
            /// <param name="steps">Their byte steps; unused, each is its element's size.</param>
            private void EmitContiguous(ILGenerator il, LocalBuilder[] ptrs, LocalBuilder[] steps)
            {
                if (_vector)
                {
                    EmitVectorLoop(il, ptrs, repeating: 0, backwards: 0);
                    return;
                }

                var carried = EmitCarried(il, ptrs);
                EmitWhile(il, EmitZero(il), i => EmitElement(il, ptrs, i, carried, backwards: 0), 1);
            }

            /// <summary>Emits the loading of what comes before the first element (<see cref="FusedLoopSource.Carried"/>).</summary>
            /// <param name="il">The method, before its loop.</param>
            /// <param name="ptrs">The operands' pointers.</param>
            /// <returns>Per input its local, set for that input alone; null for a loop that carries nothing.</returns>
            private LocalBuilder[] EmitCarried(ILGenerator il, LocalBuilder[] ptrs)
            {
                int op = _source.Carried;
                if (op < 0)
                    return null;
                var known = new LocalBuilder[_source.OperandTypes.Length - 1];
                known[op] = il.DeclareLocal(ElementTypeOf(op));
                il.Emit(OpCodes.Ldloc, ptrs[op]);
                EmitLoadIndirect(il, _source.OperandTypes[op]);
                il.Emit(OpCodes.Stloc, known[op]);
                return known;
            }

            /// <summary>Emits that a result is what comes before the next element, if the loop carries one.</summary>
            /// <param name="il">The method, behind the storing of the result.</param>
            /// <param name="known">What <see cref="EmitCarried"/> gave.</param>
            /// <param name="result">The result.</param>
            private void EmitCarry(ILGenerator il, LocalBuilder[] known, LocalBuilder result)
            {
                if (_source.Carried < 0)
                    return;
                il.Emit(OpCodes.Ldloc, result);
                il.Emit(OpCodes.Stloc, known[_source.Carried]);
            }

            /// <summary>
            /// The vector loop over runs, some inputs repeating or going backwards: the unrolled groups, single vectors, then the
            /// elements left.
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="ptrs">The operands' pointers.</param>
            /// <param name="repeating">The inputs that repeat their first element. Each is read once, before the loop.</param>
            /// <param name="backwards">The inputs that go from their first element down: a vector of one is loaded from its last
            /// element on and its lanes are turned round, one or two instructions more than a run.</param>
            private void EmitVectorLoop(ILGenerator il, LocalBuilder[] ptrs, ulong repeating, ulong backwards)
            {
                var types = _source.OperandTypes;
                int nIn = types.Length - 1;
                var lane = _source.Lane;
                bool bytes = lane == NPTypeCode.Boolean;
                long lanes = bytes ? VectorBytes : GetVectorCount(lane);
                int unroll = UnrollFor(_source.Operations);

                var repeatedVector = new LocalBuilder[nIn];
                var repeatedElement = new LocalBuilder[nIn];
                for (int op = 0; op < nIn; op++)
                {
                    if (!Has(repeating, op))
                        continue;
                    repeatedVector[op] = il.DeclareLocal(VectorTypeOf(op));
                    EmitFusedBroadcastScalar(il, types[op], lane, ptrs[op], _source.MixedWidth, _source.SameWidth);
                    il.Emit(OpCodes.Stloc, repeatedVector[op]);
                    repeatedElement[op] = il.DeclareLocal(GetClrType(types[op]));
                    il.Emit(OpCodes.Ldloc, ptrs[op]);
                    EmitLoadIndirect(il, types[op]);
                    il.Emit(OpCodes.Stloc, repeatedElement[op]);
                }

                // What turns the lanes of a vector round, one local per element type that needs it.
                var turns = new Dictionary<NPTypeCode, LocalBuilder>();
                for (int op = 0; op < nIn; op++)
                    if (Has(backwards, op) && !turns.ContainsKey(StoredAs(types[op])))
                        turns.Add(StoredAs(types[op]), EmitReverseControl(il, StoredAs(types[op])));

                var i = EmitZero(il);

                // One vector of the result, at element i + offset.
                void Group(long offset, FusedBody body = null)
                    => (body ?? _source.VectorBody)(il, Operands(il, repeatedVector, VectorTypeOf, ahead: false, op =>
                    {
                        if (!Has(backwards, op))
                        {
                            EmitFusedLoad(il, types[op], lane, ptrs[op], i, offset, _source.MixedWidth, _source.SameWidth);
                            return;
                        }

                        var stored = StoredAs(types[op]);
                        EmitAddressBackwards(il, ptrs[op], i, offset + lanes - 1, GetTypeSize(types[op]));
                        EmitVectorLoad(il, stored);
                        EmitReverseLanes(il, stored, turns[stored]);
                    }));

                if (_source.WatchedBody is not null)
                    EmitWatched(il, i, lanes, watched => Group(0, watched ? _source.WatchedBody : null),
                        () => EmitFusedStore(il, types[nIn], lane, ptrs[nIn], i, 0),
                        repeating == 0 && backwards == 0 && _source.AvxBody is not null ? ptrs : null);
                else
                {
                    if (unroll > 1)
                        EmitWhile(il, i, _ =>
                        {
                            for (int u = 0; u < unroll; u++)
                            {
                                Group(u * lanes);
                                EmitFusedStore(il, types[nIn], lane, ptrs[nIn], i, u * lanes);
                            }
                        }, unroll * lanes);

                    EmitWhile(il, i, _ =>
                    {
                        Group(0);
                        EmitFusedStore(il, types[nIn], lane, ptrs[nIn], i, 0);
                    }, lanes);
                }

                EmitWhile(il, i, _ => EmitElement(il, ptrs, i, repeatedElement, backwards), 1);
            }

            /// <summary>The vectors that <see cref="FusedLoopSource.VectorBody"/> computes once a NaN has shown, before
            /// <see cref="FusedLoopSource.WatchedBody"/> is tried again: where NaNs are, others often follow, and each try that meets one is
            /// lost.</summary>
            private const int VectorsAfterANaN = 32;

            /// <summary>
            /// Emits the loop over whole vectors that looks for a NaN in each vector of the result before storing it, and leaves the vector
            /// with one and a stretch behind it to the body that keeps NumPy's.
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="i">The counter: set by the caller, and left at the first element that fills no vector.</param>
            /// <param name="lanes">The elements of a vector.</param>
            /// <param name="group">Emits the vector at the counter: by the watched body for true, by the other for false.</param>
            /// <param name="store">Emits the storing of the vector on the stack.</param>
            /// <param name="wide">The contiguous input and output pointers when AVX can handle twice as many lanes.</param>
            /// <remarks>Nothing is stored before the look, so an output that is an input as well can be computed again from what it still
            /// holds.</remarks>
            private void EmitWatched(ILGenerator il, LocalBuilder i, long lanes, Action<bool> group, Action store, LocalBuilder[] wide)
            {
                var element = GetClrType(_source.Lane);
                long batch = wide is null ? lanes : 2 * _source.AvxBody.Vectors * lanes;
                LocalBuilder last = il.DeclareLocal(typeof(long)), stop = il.DeclareLocal(typeof(long));
                Label watched = il.DefineLabel(), kept = il.DefineLabel(), near = il.DefineLabel(), next = il.DefineLabel(), done = il.DefineLabel(), tail = il.DefineLabel();
                void Forward(long elements)
                {
                    il.Emit(OpCodes.Ldloc, i);
                    il.Emit(OpCodes.Ldc_I8, elements);
                    il.Emit(OpCodes.Add);
                }

                il.Emit(OpCodes.Ldarg_2);
                il.Emit(OpCodes.Ldc_I8, lanes);
                il.Emit(OpCodes.Sub);
                il.Emit(OpCodes.Stloc, last);

                il.MarkLabel(watched);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, last);
                if (wide is null)
                {
                    var result = il.DeclareLocal(VectorMethodCache.V(VectorBits, element));
                    il.Emit(OpCodes.Bgt, done);
                    group(true);
                    il.Emit(OpCodes.Stloc, result);
                    il.Emit(OpCodes.Ldloc, result);
                    il.Emit(OpCodes.Ldloc, result);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.EqualsAll(VectorBits, element), null);
                    il.Emit(OpCodes.Brfalse, kept);     // only a NaN is not equal to itself
                    il.Emit(OpCodes.Ldloc, result);
                    store();
                }
                else
                {
                    il.Emit(OpCodes.Ldc_I8, batch - lanes);
                    il.Emit(OpCodes.Sub);
                    il.Emit(OpCodes.Bgt, tail);
                    EmitAvxBatch(il, i, wide, kept);
                }
                Forward(batch);
                il.Emit(OpCodes.Stloc, i);
                il.Emit(OpCodes.Br, watched);

                if (wide is not null)
                {
                    il.MarkLabel(tail);
                    il.Emit(OpCodes.Ldloc, i);
                    il.Emit(OpCodes.Ldloc, last);
                    il.Emit(OpCodes.Bgt, done);
                }

                // stop = min(last, i + the rest of the stretch)
                il.MarkLabel(kept);
                Forward((VectorsAfterANaN - 1) * lanes);
                il.Emit(OpCodes.Stloc, stop);
                il.Emit(OpCodes.Ldloc, stop);
                il.Emit(OpCodes.Ldloc, last);
                il.Emit(OpCodes.Ble, near);
                il.Emit(OpCodes.Ldloc, last);
                il.Emit(OpCodes.Stloc, stop);
                il.MarkLabel(near);
                il.MarkLabel(next);
                group(false);
                store();
                Forward(lanes);
                il.Emit(OpCodes.Stloc, i);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, stop);
                il.Emit(OpCodes.Ble, next);
                il.Emit(OpCodes.Br, watched);
                il.MarkLabel(done);
            }

            // The horizontal test covers every result before the first store, so the
            // ordinary pinned loop can retry from this position even for an in-place call.
            private void EmitAvxBatch(ILGenerator il, LocalBuilder i, LocalBuilder[] ptrs, Label kept)
            {
                int groups = _source.AvxBody.Vectors;
                int size = GetTypeSize(_source.Lane);
                long lanes = 32 / size;
                var element = GetClrType(_source.Lane);
                var vector = VectorMethodCache.V(256, element);
                var loads = new Action<int>[groups];
                var results = new LocalBuilder[groups];
                for (int j = 0; j < groups; j++)
                {
                    results[j] = il.DeclareLocal(vector);
                    long offset = j * lanes;
                    loads[j] = Operands(il, null, _ => vector, ahead: false, op =>
                    {
                        EmitAddrIPlusOffset(il, ptrs[op], i, offset, size);
                        EmitVectorLoadAt(il, 256, element);
                    });
                }

                _source.AvxBody.Emit(il, loads, results);
                var unordered = typeof(Avx).GetMethod(nameof(Avx.CompareUnordered), new[] { vector, vector });
                for (int j = 0; j < groups; j++)
                {
                    il.Emit(OpCodes.Ldloc, results[j]);
                    il.Emit(OpCodes.Ldloc, results[j]);
                    il.EmitCall(OpCodes.Call, unordered, null);
                    if (j > 0)
                        il.EmitCall(OpCodes.Call, VectorMethodCache.BinaryX86(256, "Or", element), null);
                }
                il.EmitCall(OpCodes.Call, typeof(Avx).GetMethod(nameof(Avx.MoveMask), new[] { vector }), null);
                il.Emit(OpCodes.Brtrue, kept);
                for (int j = 0; j < groups; j++)
                {
                    EmitAddrIPlusOffset(il, ptrs[^1], i, j * lanes, size);
                    il.Emit(OpCodes.Ldloc, results[j]);
                    il.EmitCall(OpCodes.Call, VectorMethodCache.StoreX86(256, element), null);
                }
            }

            /// <summary>Whether a set of inputs holds one.</summary>
            /// <param name="inputs">The set: bit <c>k</c> for input <c>k</c>.</param>
            /// <param name="op">The input; one past <see cref="PatternInputs"/> is in no set.</param>
            /// <returns>True when it does.</returns>
            private static bool Has(ulong inputs, int op) => op < PatternInputs && (inputs & (1UL << op)) != 0;

            /// <summary>The dtype whose lanes an operand's vector has in memory: its own, and the raw 16 bits of a float16, which
            /// has no lanes of its own.</summary>
            /// <param name="type">The operand's dtype.</param>
            /// <returns>The dtype to load it as.</returns>
            private static NPTypeCode StoredAs(NPTypeCode type) => type == NPTypeCode.Half ? NPTypeCode.UInt16 : type;

            /// <summary>The element type of the vectors a dtype rides in: <see cref="GetSimdLaneType"/>, and a float16's raw
            /// bits.</summary>
            /// <param name="type">The dtype.</param>
            /// <returns>The CLR element type.</returns>
            private static Type LaneTypeOf(NPTypeCode type) => GetSimdLaneType(StoredAs(type));

            /// <summary>Emits the address of element <c>i + offset</c> of an operand that goes from its first element
            /// down.</summary>
            /// <param name="il">The method.</param>
            /// <param name="ptr">The address of its first element.</param>
            /// <param name="i">The element counter.</param>
            /// <param name="offset">Added to the counter.</param>
            /// <param name="size">The element's bytes.</param>
            private static void EmitAddressBackwards(ILGenerator il, LocalBuilder ptr, LocalBuilder i, long offset, int size)
            {
                il.Emit(OpCodes.Ldloc, ptr);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldc_I8, offset);
                il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Ldc_I8, (long)size);
                il.Emit(OpCodes.Mul);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Sub);
            }

            /// <summary>
            /// The inputs of one copy of a body: each is loaded once, where the body first reads it.
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="known">Per input, a local that already has its value, or null; null when there is none.</param>
            /// <param name="typeOf">The type an input is loaded as.</param>
            /// <param name="ahead">Whether an input that several places read is loaded before the body instead of at the first of
            /// them. A scalar body needs that: it branches, and what one branch has loaded the code after it has not.</param>
            /// <param name="load">Emits the loading of an input from memory.</param>
            /// <returns>What the body calls for an input.</returns>
            private Action<int> Operands(ILGenerator il, LocalBuilder[] known, Func<int, Type> typeOf, bool ahead, Action<int> load)
            {
                var locals = new LocalBuilder[_source.OperandTypes.Length - 1];
                for (int op = 0; op < locals.Length; op++)
                {
                    locals[op] = known?[op];
                    if (ahead && locals[op] is null && !_source.ReadOnce[op])
                        Keep(op);
                }

                return op =>
                {
                    if (locals[op] is null && _source.ReadOnce[op])
                    {
                        load(op);
                        return;
                    }

                    if (locals[op] is null)
                        Keep(op);
                    il.Emit(OpCodes.Ldloc, locals[op]);
                };

                void Keep(int op)
                {
                    load(op);
                    locals[op] = il.DeclareLocal(typeOf(op));
                    il.Emit(OpCodes.Stloc, locals[op]);
                }
            }

            /// <summary>The CLR type of input <paramref name="op"/>'s element.</summary>
            /// <param name="op">The input.</param>
            /// <returns>The type.</returns>
            private Type ElementTypeOf(int op) => GetClrType(_source.OperandTypes[op]);

            /// <summary>The CLR type of input <paramref name="op"/>'s vector: its own container in a mixed-width kernel, its own
            /// dtype at full width in a same-width one, the lane's vector otherwise (a bool input is a mask of it).</summary>
            /// <param name="op">The input.</param>
            /// <returns>The vector type.</returns>
            private Type VectorTypeOf(int op)
            {
                var type = _source.OperandTypes[op];
                if (_source.MixedWidth)
                    return VectorMethodCache.V(VectorBits * GetTypeSize(type) / GetTypeSize(_source.Lane), GetClrType(type));
                return VectorMethodCache.V(VectorBits, IsSameWidthOperand(_source.SameWidth, type, _source.Lane)
                    ? GetClrType(type)
                    : GetSimdLaneType(_source.Lane));
            }

            /// <summary>Emits one element of the result over runs.</summary>
            /// <param name="il">The method.</param>
            /// <param name="ptrs">The operands' pointers.</param>
            /// <param name="i">The element's index.</param>
            /// <param name="repeated">Per input, the local of the element it repeats, or of the one it carries
            /// (<see cref="EmitCarried"/>), or null for a run; null when there is neither.</param>
            /// <param name="backwards">The inputs that go from their first element down.</param>
            private void EmitElement(ILGenerator il, LocalBuilder[] ptrs, LocalBuilder i, LocalBuilder[] repeated, ulong backwards)
            {
                var types = _source.OperandTypes;
                int nIn = types.Length - 1;
                _source.ScalarBody(il, Operands(il, repeated, ElementTypeOf, ahead: true, op =>
                {
                    if (!Has(backwards, op))
                        EmitAddrIPlusOffset(il, ptrs[op], i, 0, GetTypeSize(types[op]));
                    else
                        EmitAddressBackwards(il, ptrs[op], i, 0, GetTypeSize(types[op]));
                    EmitLoadIndirect(il, types[op]);
                }));
                var result = il.DeclareLocal(GetClrType(types[nIn]));
                il.Emit(OpCodes.Stloc, result);
                EmitAddrIPlusOffset(il, ptrs[nIn], i, 0, GetTypeSize(types[nIn]));
                il.Emit(OpCodes.Ldloc, result);
                EmitStoreIndirect(il, types[nIn]);
                EmitCarry(il, repeated, result);
            }

            /// <summary>
            /// The loop for any strides, element by element.
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="ptrs">The operands' pointers, advanced by the loop: a running pointer costs an addition where
            /// <c>ptr + i * step</c> costs a multiplication per operand and element.</param>
            /// <param name="steps">Their byte steps, 0 for a repeating input.</param>
            private void EmitSteps(ILGenerator il, LocalBuilder[] ptrs, LocalBuilder[] steps)
            {
                var types = _source.OperandTypes;
                int nIn = types.Length - 1;
                var carried = EmitCarried(il, ptrs);
                EmitWhile(il, EmitZero(il), _ =>
                {
                    _source.ScalarBody(il, Operands(il, carried, ElementTypeOf, ahead: true, op =>
                    {
                        il.Emit(OpCodes.Ldloc, ptrs[op]);
                        EmitLoadIndirect(il, types[op]);
                    }));
                    var result = il.DeclareLocal(GetClrType(types[nIn]));
                    il.Emit(OpCodes.Stloc, result);
                    il.Emit(OpCodes.Ldloc, ptrs[nIn]);
                    il.Emit(OpCodes.Ldloc, result);
                    EmitStoreIndirect(il, types[nIn]);
                    EmitCarry(il, carried, result);
                    for (int op = 0; op <= nIn; op++)
                    {
                        il.Emit(OpCodes.Ldloc, ptrs[op]);
                        il.Emit(OpCodes.Ldloc, steps[op]);
                        il.Emit(OpCodes.Conv_I);
                        il.Emit(OpCodes.Add);
                        il.Emit(OpCodes.Stloc, ptrs[op]);
                    }
                }, 1);
            }

            /// <summary>
            /// The vector loop for strided 32- and 64-bit inputs of one dtype: AVX2 gathers with offsets computed once from the
            /// strides, and a contiguous store or one per lane (AVX2 has no scatter; the computation is still vectorized).
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="ptrs">The operands' pointers.</param>
            /// <param name="steps">Their byte steps, within <see cref="GatherStrideLimit"/>; 0 gathers one element into every
            /// lane.</param>
            /// <param name="scatter">Whether the output is strided.</param>
            private void EmitGather(ILGenerator il, LocalBuilder[] ptrs, LocalBuilder[] steps, bool scatter)
            {
                var types = _source.OperandTypes;
                var lane = _source.Lane;
                int nIn = types.Length - 1;
                int lanes = _gather.Lanes;
                int unroll = UnrollFor(_source.Operations);

                var offsets = new LocalBuilder[nIn];
                var step = il.DeclareLocal(typeof(int));
                for (int op = 0; op < nIn; op++)
                {
                    offsets[op] = il.DeclareLocal(_gather.IndexVectorType);
                    il.Emit(OpCodes.Ldloc, steps[op]);
                    il.Emit(OpCodes.Conv_I4);
                    il.Emit(OpCodes.Stloc, step);
                    for (int k = 0; k < lanes; k++)
                    {
                        il.Emit(OpCodes.Ldloc, step);
                        il.Emit(OpCodes.Ldc_I4, k);
                        il.Emit(OpCodes.Mul);
                    }
                    il.Emit(OpCodes.Call, _gather.IndexCreate);
                    il.Emit(OpCodes.Stloc, offsets[op]);
                }

                var i = EmitZero(il);
                var result = scatter ? il.DeclareLocal(GetVectorType(GetClrType(lane))) : null;

                void Group(long offset)
                {
                    _source.VectorBody(il, Operands(il, null, VectorTypeOf, ahead: false, op =>
                    {
                        EmitAddrIStridedOffset(il, ptrs[op], i, offset, steps[op]);
                        il.Emit(OpCodes.Ldloc, offsets[op]);
                        il.Emit(OpCodes.Ldc_I4_1);   // the offsets are bytes
                        il.Emit(OpCodes.Call, _gather.Gather);
                    }));
                    if (!scatter)
                    {
                        EmitAddrIPlusOffset(il, ptrs[nIn], i, offset, GetTypeSize(lane));
                        EmitVectorStore(il, lane);
                        return;
                    }

                    il.Emit(OpCodes.Stloc, result!);
                    for (int k = 0; k < lanes; k++)
                    {
                        EmitAddrIStridedOffset(il, ptrs[nIn], i, offset + k, steps[nIn]);
                        il.Emit(OpCodes.Ldloc, result!);
                        il.Emit(OpCodes.Ldc_I4, k);
                        il.Emit(OpCodes.Call, _gather.GetElement);
                        EmitStoreIndirect(il, lane);
                    }
                }

                if (unroll > 1)
                    EmitWhile(il, i, _ =>
                    {
                        for (int u = 0; u < unroll; u++)
                            Group(u * lanes);
                    }, unroll * lanes);
                EmitWhile(il, i, _ => Group(0), lanes);

                EmitWhile(il, i, _ =>
                {
                    _source.ScalarBody(il, Operands(il, null, ElementTypeOf, ahead: true, op =>
                    {
                        EmitAddrIStrided(il, ptrs[op], i, steps[op]);
                        EmitLoadIndirect(il, types[op]);
                    }));
                    var element = il.DeclareLocal(GetClrType(lane));
                    il.Emit(OpCodes.Stloc, element);
                    EmitAddrIStrided(il, ptrs[nIn], i, steps[nIn]);
                    il.Emit(OpCodes.Ldloc, element);
                    EmitStoreIndirect(il, lane);
                }, 1);
            }

            /// <summary>Declares the element counter and sets it to 0.</summary>
            /// <param name="il">The method.</param>
            /// <returns>The counter.</returns>
            private static LocalBuilder EmitZero(ILGenerator il)
            {
                var i = il.DeclareLocal(typeof(long));
                il.Emit(OpCodes.Ldc_I8, 0L);
                il.Emit(OpCodes.Stloc, i);
                return i;
            }

            /// <summary>
            /// Emits <c>while (i + step &lt;= count) { turn; i += step; }</c>. Loops of falling steps over one counter cover a
            /// range between them.
            /// </summary>
            /// <param name="il">The method.</param>
            /// <param name="i">The counter, set by the caller and left at the first element not covered.</param>
            /// <param name="turn">Emits the body, given the counter; the evaluation stack is empty before and after.</param>
            /// <param name="step">The elements one turn covers.</param>
            private static void EmitWhile(ILGenerator il, LocalBuilder i, Action<LocalBuilder> turn, long step)
            {
                var last = il.DeclareLocal(typeof(long));
                il.Emit(OpCodes.Ldarg_2);
                il.Emit(OpCodes.Ldc_I8, step);
                il.Emit(OpCodes.Sub);
                il.Emit(OpCodes.Stloc, last);

                var next = il.DefineLabel();
                var done = il.DefineLabel();
                il.MarkLabel(next);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, last);
                il.Emit(OpCodes.Bgt, done);
                turn(i);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldc_I8, step);
                il.Emit(OpCodes.Add);
                il.Emit(OpCodes.Stloc, i);
                il.Emit(OpCodes.Br, next);
                il.MarkLabel(done);
            }
        }
    }
}
