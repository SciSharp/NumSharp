using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

// =============================================================================
// NDExpr.Blocks.cs — a tree too large for one kernel runs as several, block by block
// =============================================================================
//
// One kernel per tree is the point of fusing: no temporary, one pass over memory. Past some twenty operations it stops
// paying, for two reasons:
//
//   • A LONG CHAIN WAITS FOR ITSELF. No element depends on another, so the processor works on as many vectors at a time as
//     its window of a few hundred instructions holds. Of a tree of 16 operations that is several; of one of 128 it is one,
//     and every operation then costs its latency instead of its throughput. Eight Exp in a row cost four times as much each
//     as one.
//   • THE JIT RUNS OUT OF VARIABLES. RyuJIT keeps 1,024 of a method in registers (DirectILKernelGenerator.FusedLoop.cs);
//     past that every vector is stored and loaded around every operation, 4 to 10 times slower, and a few hundred nodes
//     further its frame overflows the thread's stack and ends the process.
//
// So a large tree is cut into PARTS, each an expression of its own with a kernel of its own, and the parts run one after the
// other over blocks of elements so short that the values passing between them stay in the first-level cache. A cut costs a
// store and a load per vector, about one operation. The result is a NDInnerLoopFunc like any other kernel, so no driver
// knows the difference. Per operation and element, net10.0, in picoseconds (one kernel / parts):
//
//     t = t*y + x, float64      16 operations   60 /  60     64  124 /  62     192   690 /  62
//     t = exp(-t), float32       1 function    550 / 550      4 1275 / 605      12  2969 / 600
//
// WHERE TO CUT (NDExprParts). Nodes are taken readers first. A node joins the part that reads it when all its readers are in
// that one part and the part has room; otherwise it begins a part of its own, whose value the others read from memory. So a
// part has one result, a node that several parts read is computed once, and every value is the one the tree in one piece
// gives: a cut moves a value, it never changes the dtype it was computed at.
//
// A tree without a vector body has no register limit; it is cut into larger parts, for the sake of the stack alone.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The division of one typed expression into parts small enough for a kernel each.
    /// </summary>
    internal sealed class NDExprParts
    {
        /// <summary>
        ///     The operations one vector kernel is given (<see cref="NDExpr.VectorWork"/>): enough that a cut's store and load do
        ///     not show, few enough that the processor overlaps several vectors and the JIT stays far from its limit.
        /// </summary>
        /// <remarks>Measured with 8 to 64. A chain of multiplications and additions costs 60, 75 and 100 ps per operation and
        ///     element with 16, 24 and 32; a wide tree costs the same with any.</remarks>
        private const int VectorOperations = 16;

        /// <summary>The operations one element-by-element kernel is given. They keep their values in the general registers or on
        ///     the stack at the same cost, so this only bounds the kernel's frame.</summary>
        private const int ScalarOperations = 64;

        /// <summary>
        ///     What a function computed by a polynomial (Exp, Log, Sin, Cos, Tanh of float32) counts for: enough that no kernel
        ///     gets two, and still leaves room for the few operations around it.
        /// </summary>
        /// <remarks>One is some thirty instructions with a dozen constants and most of a chain's latency. Two nested Gelu take
        ///     a third less time in two kernels than in one.</remarks>
        internal const int WorkOfAFunction = 11;

        /// <summary>The most inputs a part may have, so that its loops can tell each one's memory pattern.</summary>
        private const int MaxInputs = DirectILKernelGenerator.FusedLoop.PatternInputs;

        /// <summary>One part: a node whose value other parts read, or the expression's root, with what is computed for it
        ///     alone.</summary>
        private sealed class Part
        {
            /// <summary>The node whose value the part computes.</summary>
            internal readonly NDExpr Root;

            private int _work;
            private int _inputs = 1;   // an upper bound: every operand of its nodes but those that are nodes of the part

            /// <summary>Begins a part.</summary>
            /// <param name="root">The node whose value it computes.</param>
            internal Part(NDExpr root) => Root = root;

            /// <summary>Whether another node fits.</summary>
            /// <param name="node">The node.</param>
            /// <param name="work">Its operations.</param>
            /// <param name="limit">The operations a part may have.</param>
            /// <returns>False when the node has to begin a part of its own.</returns>
            internal bool HasRoomFor(NDExpr node, int work, int limit)
                => _work + work <= limit && _inputs - 1 + node.OperandCount <= MaxInputs;

            /// <summary>Takes a node in.</summary>
            /// <param name="node">The node.</param>
            /// <param name="work">Its operations.</param>
            internal void Take(NDExpr node, int work)
            {
                _work += work;
                _inputs += node.OperandCount - 1;
            }
        }

        /// <summary>What is known of a node when its turn comes: all its readers have had theirs.</summary>
        /// <param name="Part">The part of its readers, or null when they are in several.</param>
        /// <param name="Always">Whether one of them computes it for every element; false when all sit in branches of a
        ///     where.</param>
        private readonly record struct Readers(Part Part, bool Always);

        /// <summary>A part as an expression of its own.</summary>
        /// <param name="Tree">The expression, over inputs numbered from 0.</param>
        /// <param name="Types">Per input, its dtype.</param>
        /// <param name="IsParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="From">Per input, which input of the whole expression it is, or -1 - the number of the part whose value
        ///     it is. Every source once.</param>
        private readonly record struct Piece(NDExpr Tree, NPTypeCode[] Types, bool[] IsParam, int[] From);

        /// <summary>A compiled part.</summary>
        /// <param name="Kernel">Its kernel.</param>
        /// <param name="Literals">The numbers the kernel reads behind its parameters (NDExpr.Literals.cs).</param>
        internal readonly record struct Compiled(NDInnerLoopFunc Kernel, NDExprLiteralSlot[] Literals);

        private readonly NDExpr _root;
        private readonly NPTypeCode[] _inputTypes;
        private readonly bool[] _isParam;
        private readonly Dictionary<NDExpr, NPTypeCode> _types;
        private readonly bool _vector;
        private readonly NDExprNumbers _numbers;
        private readonly NDExprLiteralSlot[] _literals;
        private readonly int _firstLiteral;
        private readonly NDExprNodeMap<long> _workBelow = new();   // per node a part computes: its operations and those of all it reads
        private readonly NDExprNodeMap<bool> _raises = new();      // the nodes that raise for some values, or read one that does
        private readonly NDExprNodeMap<Part> _partOf = new();

        /// <summary>Prepares the division of one expression.</summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="vector">Whether its kernel has a vector body.</param>
        /// <param name="numbers">The formulas among the inputs, or null.</param>
        /// <param name="literals">The numbers of its literals, as they lie in the caller's parameter block.</param>
        /// <param name="firstLiteral">The slots of the block before them.</param>
        private NDExprParts(NDExpr root, NPTypeCode[] inputTypes, bool[] isParam, Dictionary<NDExpr, NPTypeCode> types, bool vector, NDExprNumbers numbers,
            NDExprLiteralSlot[] literals, int firstLiteral)
        {
            _root = root;
            _inputTypes = inputTypes;
            _isParam = isParam;
            _types = types;
            _vector = vector;
            _numbers = numbers;
            _literals = literals;
            _firstLiteral = firstLiteral;
        }

        /// <summary>
        ///     Compiles an expression as several kernels, when it is too large for one.
        /// </summary>
        /// <param name="root">The expression, bound and typed.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="vector">Whether its kernel has a vector body.</param>
        /// <param name="work">The expression's operations, each node counted once.</param>
        /// <param name="compile">Compiles one part, given its tree, its inputs' dtypes and which of them are parameters. Every
        ///     node must come out at the dtype <paramref name="types"/> has for it.</param>
        /// <param name="numbers">The formulas of numbers among the inputs, or null. A part gets the formulas it reads back in its
        ///     tree and computes them in its own prologue: the caller's parameter block does not have them.</param>
        /// <param name="literals">The numbers of the expression's literals, as they lie in the caller's parameter block; null for a
        ///     raw compile, whose literals are constants.</param>
        /// <param name="firstLiteral">The slots of the block before them: the hoisted 0-d operands.</param>
        /// <returns>The loop over the parts, or null when one kernel does better.</returns>
        internal static unsafe NDInnerLoopFunc TryCompile(NDExpr root, NPTypeCode[] inputTypes, bool[] isParam,
            Dictionary<NDExpr, NPTypeCode> types, bool vector, int work, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile,
            NDExprNumbers numbers = null, NDExprLiteralSlot[] literals = null, int firstLiteral = 0)
        {
            // A quarter more than a part holds is cheaper left whole than cut.
            int most = vector ? VectorOperations : ScalarOperations;
            if (work <= most + most / 4)
                return null;
            var division = new NDExprParts(root, inputTypes, isParam, types, vector, numbers, literals, firstLiteral);
            var parts = division.Divide(work, most);
            return parts.Count < 2 ? null : division.Compile(parts, compile).Run;
        }

        /// <summary>
        ///     Whether some part has to compute this node: its value differs from element to element, or it calls a delegate,
        ///     which must not happen once per part that reads it. Any other node is computed by every part that reads it, like
        ///     the literal it nearly is.
        /// </summary>
        /// <param name="node">A node of the expression.</param>
        /// <returns>False for literals, parameters and what is computed from them alone.</returns>
        private bool IsComputedOnce(NDExpr node)
            => node is InputNode leaf ? _isParam is null || !_isParam[leaf.Index] : !node.IsLeaf && _workBelow.TryGet(node, out _);

        /// <summary>A node's operations, in the measure of its kind of kernel.</summary>
        /// <param name="node">The node.</param>
        /// <returns>At least 1 for a node that computes.</returns>
        private int WorkOf(NDExpr node) => _vector ? node.VectorWork(_types) : 1;

        /// <summary>
        ///     Assigns every node to a part.
        /// </summary>
        /// <param name="work">The expression's operations.</param>
        /// <param name="most">The operations a part may have.</param>
        /// <returns>The parts, each before the parts it reads.</returns>
        private List<Part> Divide(int work, int most)
        {
            int heaviest = 0;
            foreach (var node in NDExprSharedNodes.OperandsFirst(_root, out _))
            {
                int its = WorkOf(node);
                heaviest = Math.Max(heaviest, its);
                long below = its;
                bool once = node.Holds(NDExprContent.Call), raises = node.MayRaise(_types);
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    once |= IsComputedOnce(operand);
                    if (operand.IsLeaf)
                        continue;
                    raises |= _raises.TryGet(operand, out _);
                    if (_workBelow.TryGet(operand, out long theirs))
                        below += theirs;
                }

                // A node read twice counts twice here, so the sum doubles along a chain that shares; it only orders operands.
                if (once)
                    _workBelow.Set(node, Math.Min(below, long.MaxValue / 8));
                if (raises)
                    _raises.Set(node, true);
            }

            // Parts of equal size: 40 operations make parts of 14, not two of 16 and one of 8. A function that is most of a part
            // would find no room in smaller ones for the arithmetic around it.
            int equal = (int)Math.Ceiling(work / Math.Ceiling(work / (double)most));
            int limit = heaviest > equal / 2 ? most : equal;

            // Small operands join before large ones: a chain of a thousand products then takes each product along with its
            // addition and is cut once per part, where the other order would fill a part with additions alone.
            var order = NDExprSharedNodes.OperandsFirst(_root, out _, LargestFirst);
            var readers = new NDExprNodeMap<Readers>();
            var parts = new List<Part>();
            for (int i = order.Count - 1; i >= 0; i--)
            {
                var node = order[i];
                if (!IsComputedOnce(node))
                    continue;
                int its = WorkOf(node);
                if (!readers.TryGet(node, out var by))
                    by = new Readers(null, Always: true);   // the root

                // A mask costs more to store and to load than the comparison that made it, so it gets a little more room.
                int room = _types[node] == NPTypeCode.Boolean ? limit + limit / 4 : limit;
                // A where of an element-by-element kernel computes the branch an element takes and not the other. In a part of
                // its own a branch would be computed for every element: only a cost, unless a delegate or an exception shows it.
                bool stays = !_vector && !by.Always && (node.Holds(NDExprContent.Call) || _raises.TryGet(node, out _));
                var part = by.Part;
                if (part is null || !(stays || part.HasRoomFor(node, its, room)))
                {
                    parts.Add(part = new Part(node));
                    by = by with { Always = true };
                }

                part.Take(node, its);
                _partOf.Set(node, part);
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    if (operand.IsLeaf)
                        continue;
                    var reader = new Readers(part, by.Always && !(node is WhereNode && k > 0));
                    if (!readers.TryAdd(operand, reader, out var known))
                        readers.Set(operand, new Readers(ReferenceEquals(known.Part, part) ? part : null, known.Always || reader.Always));
                }
            }

            return parts;
        }

        /// <summary>Orders a node's operands for <see cref="NDExprSharedNodes.OperandsFirst"/>, which is walked backwards: the
        ///     smallest come up first.</summary>
        /// <param name="a">An operand.</param>
        /// <param name="b">Another.</param>
        /// <returns>Negative when <paramref name="a"/> is the larger.</returns>
        private int LargestFirst(NDExpr a, NDExpr b)
        {
            long left = 0, right = 0;
            if (!a.IsLeaf)
                _workBelow.TryGet(a, out left);
            if (!b.IsLeaf)
                _workBelow.TryGet(b, out right);
            return right.CompareTo(left);
        }

        /// <summary>Compiles the parts and gives the values that pass between them their buffers.</summary>
        /// <param name="parts">The parts, each before the parts it reads.</param>
        /// <param name="compile">Compiles one part.</param>
        /// <returns>The loop.</returns>
        private NDExprBlockLoop Compile(List<Part> parts, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile)
        {
            // They run in the opposite order: what a part reads has run before it.
            parts.Reverse();
            int last = parts.Count - 1;
            var number = new Dictionary<Part, int>(ReferenceEqualityComparer.Instance);
            foreach (var part in parts)
                number.Add(part, number.Count);

            var pieces = new Piece[parts.Count];
            var readLastBy = new int[parts.Count];
            for (int i = 0; i <= last; i++)
            {
                pieces[i] = Extract(parts[i], number);
                foreach (int source in pieces[i].From)
                    if (source < 0)
                        readLastBy[-1 - source] = i;   // ascending, so the last one stays
            }

            var plan = NDExprParamPlan.Create(_inputTypes, _isParam);
            var steps = new NDExprBlockLoop.Step[parts.Count];
            var bufferOf = new int[parts.Count];
            var bufferBytes = new List<int>();   // per buffer, the size of its elements
            var free = new List<int>();
            for (int i = 0; i <= last; i++)
            {
                var (tree, types, isParam, from) = pieces[i];
                var (kernel, literals) = compile(tree, types, isParam);
                var operands = new List<int>();
                var parameters = new List<int>();
                for (int k = 0; k < from.Length; k++)
                {
                    if (from[k] < 0)
                        operands.Add(-1 - bufferOf[-1 - from[k]]);
                    else if (isParam is not null && isParam[k])
                        parameters.Add(plan.ParamIndex![from[k]]);
                    else
                        operands.Add(plan.Slots is null ? from[k] : plan.Slots[from[k]]);
                }

                // Behind them the part's literals, each of which is one of the expression's at the same dtype.
                foreach (var slot in literals)
                    parameters.Add(_firstLiteral + Array.IndexOf(_literals, slot));

                if (i == last)
                    operands.Add(plan.OperandCount);
                else
                {
                    // The result gets its buffer before this part's inputs give theirs up: a kernel must not write what it reads.
                    int size = DirectILKernelGenerator.GetTypeSize(_types[parts[i].Root]);
                    int at = free.FindIndex(b => bufferBytes[b] == size);
                    if (at < 0)
                    {
                        bufferOf[i] = bufferBytes.Count;
                        bufferBytes.Add(size);
                    }
                    else
                    {
                        bufferOf[i] = free[at];
                        free.RemoveAt(at);
                    }

                    operands.Add(-1 - bufferOf[i]);
                }

                steps[i] = new NDExprBlockLoop.Step(kernel, operands.ToArray(), parameters.ToArray());
                foreach (int source in from)
                    if (source < 0 && readLastBy[-1 - source] == i)
                        free.Add(bufferOf[-1 - source]);
            }

            return new NDExprBlockLoop(steps, bufferBytes.ToArray());
        }

        /// <summary>Takes a part out of the expression.</summary>
        /// <param name="part">The part.</param>
        /// <param name="number">Every part's number.</param>
        /// <returns>The part over the inputs it reads and the values of the parts it reads.</returns>
        private Piece Extract(Part part, Dictionary<Part, int> number)
        {
            var from = new List<int>();
            var types = new List<NPTypeCode>();
            var context = new NDExprBindContext
            {
                NodeInstead = node => ReferenceEquals(node, part.Root) || !_partOf.TryGet(node, out var its) || ReferenceEquals(its, part)
                    ? null
                    : InputFor(-1 - number[its], _types[node]),
            };
            context.InputRewrite = leaf => _numbers?.FormulaOf(leaf.Index)?.BindArrays(context) ?? InputFor(leaf.Index, _inputTypes[leaf.Index]);
            var tree = part.Root.BindArrays(context);
            if (from.TrueForAll(IsParameter))
            {
                // A kernel streams at least one operand. A delegate over parameters alone reads none, so it gets one that it
                // never loads.
                int streamed = _isParam is null ? 0 : Array.IndexOf(_isParam, false);
                InputFor(streamed, _inputTypes[streamed]);
            }

            return new Piece(tree, types.ToArray(), _isParam is null ? null : from.ConvertAll(IsParameter).ToArray(), from.ToArray());

            bool IsParameter(int source) => source >= 0 && _isParam is not null && _isParam[source];

            NDExpr InputFor(int source, NPTypeCode type)
            {
                int k = from.IndexOf(source);
                if (k < 0)
                {
                    k = from.Count;
                    from.Add(source);
                    types.Add(type);
                }

                return NDExpr.Input(k);
            }
        }
    }

    /// <summary>
    ///     Runs the parts of a large expression one after the other over short blocks of elements. <see cref="Run"/> is the
    ///     <see cref="NDInnerLoopFunc"/> the drivers call; it holds no state, so any number of threads may be in it.
    /// </summary>
    internal sealed unsafe class NDExprBlockLoop
    {
        /// <summary>One part's kernel and where its operands are.</summary>
        /// <param name="Kernel">The kernel.</param>
        /// <param name="Operands">Its inputs and then its output: the iterator operand it is, or -1 - the buffer.</param>
        /// <param name="Parameters">The slots of the expression's parameter block it reads, in the order its own prologue loads
        ///     them.</param>
        internal readonly record struct Step(NDInnerLoopFunc Kernel, int[] Operands, int[] Parameters);

        /// <summary>What the buffers of one block may take together: half of the smallest first-level cache, which the arrays the
        ///     expression reads want too. Anything from 4 to 64 KB measured the same.</summary>
        private const int ScratchBytes = 16384;

        /// <summary>The most elements of a block, however small they are.</summary>
        private const int MaxBlock = 2048;

        /// <summary>Scratch up to this size is taken from the stack: over short rows the loop is entered once per row.</summary>
        private const int StackBytes = 1024;

        /// <summary>Blocks are a multiple of this many elements, so that every vector loop but the last block's ends without a
        ///     remainder.</summary>
        private const int ElementGranularity = 64;

        private const int CacheLine = 64;

        /// <summary>The number of kernels that run per block.</summary>
        internal int Parts => _steps.Length;

        private readonly Step[] _steps;
        private readonly int[] _bufferBytes;   // per buffer, the size of its elements
        private readonly long _block;
        private readonly int _operands;        // over all steps
        private readonly int _parameters;

        /// <summary>Lays the blocks out.</summary>
        /// <param name="steps">The parts in the order they run; the last one writes the iterator's output.</param>
        /// <param name="bufferBytes">Per buffer, the size of its elements; at least one.</param>
        internal NDExprBlockLoop(Step[] steps, int[] bufferBytes)
        {
            _steps = steps;
            _bufferBytes = bufferBytes;
            int together = 0;
            foreach (int size in bufferBytes)
                together += size;
            _block = Math.Clamp(ScratchBytes / together, ElementGranularity, MaxBlock) / ElementGranularity * ElementGranularity;
            foreach (var step in steps)
            {
                _operands += step.Operands.Length;
                _parameters += step.Parameters.Length;
            }
        }

        /// <summary>
        ///     Evaluates the expression over one inner loop.
        /// </summary>
        /// <param name="dataptrs">Per operand, the address of its first element.</param>
        /// <param name="strides">Per operand, the bytes from one element to the next.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="aux">The expression's parameter block, or null.</param>
        internal void Run(void** dataptrs, long* strides, long count, void* aux)
        {
            if (count <= 0)
                return;
            long block = Math.Min(count, _block);
            // Per operand of each part a pointer, a stride and what a block advances it by; then the parameters.
            long tables = Align(_operands * 3L * sizeof(long) + _parameters * (long)NDExprParamPlan.SlotBytes);
            long bytes = tables;
            foreach (int size in _bufferBytes)
                bytes += Align(block * size);
            if (bytes <= StackBytes)
            {
                RunOnStack(dataptrs, strides, count, aux, block, tables);
                return;
            }

            bytes += CacheLine;   // room to start on a cache line
            var scratch = SizeBucketedBufferPool.Take(bytes);
            try
            {
                RunBlocks(dataptrs, strides, count, aux, block, tables, (byte*)Align((long)scratch));
            }
            finally
            {
                SizeBucketedBufferPool.Return(scratch, bytes);
            }
        }

        /// <summary>Rounds up to a whole number of cache lines.</summary>
        /// <param name="bytes">A size, or an address.</param>
        /// <returns>The next multiple of 64.</returns>
        private static long Align(long bytes) => (bytes + CacheLine - 1) & -CacheLine;

        /// <summary><see cref="RunBlocks"/> with its scratch on the stack; apart, so that long loops do not carry the frame.</summary>
        /// <param name="dataptrs">The operands' addresses.</param>
        /// <param name="strides">The operands' byte steps.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="aux">The parameter block, or null.</param>
        /// <param name="block">The elements of one block.</param>
        /// <param name="tables">The bytes the operand tables take.</param>
        [SkipLocalsInit, MethodImpl(MethodImplOptions.NoInlining)]
        private void RunOnStack(void** dataptrs, long* strides, long count, void* aux, long block, long tables)
        {
            byte* scratch = stackalloc byte[StackBytes + CacheLine];
            RunBlocks(dataptrs, strides, count, aux, block, tables, (byte*)Align((long)scratch));
        }

        /// <summary>Runs every part over every block.</summary>
        /// <param name="dataptrs">The operands' addresses.</param>
        /// <param name="strides">The operands' byte steps.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="aux">The parameter block, or null.</param>
        /// <param name="block">The elements of one block.</param>
        /// <param name="tables">The bytes the operand tables take.</param>
        /// <param name="scratch">Memory for the tables and the buffers, on a cache line.</param>
        private void RunBlocks(void** dataptrs, long* strides, long count, void* aux, long block, long tables, byte* scratch)
        {
            void** at = (void**)scratch;
            long* steps = (long*)(at + _operands);
            long* advance = steps + _operands;
            byte* parameters = (byte*)(advance + _operands);

            int k = 0, p = 0;
            foreach (var step in _steps)
            {
                foreach (int operand in step.Operands)
                {
                    if (operand >= 0)
                    {
                        at[k] = dataptrs[operand];
                        steps[k] = strides[operand];
                        advance[k] = strides[operand] * block;
                    }
                    else
                    {
                        int buffer = -1 - operand;
                        long offset = tables;
                        for (int b = 0; b < buffer; b++)
                            offset += Align(block * _bufferBytes[b]);
                        at[k] = scratch + offset;
                        steps[k] = _bufferBytes[buffer];
                        advance[k] = 0;   // every block writes it anew
                    }

                    k++;
                }

                foreach (int parameter in step.Parameters)
                    Unsafe.CopyBlockUnaligned(parameters + (long)p++ * NDExprParamPlan.SlotBytes,
                        (byte*)aux + (long)parameter * NDExprParamPlan.SlotBytes, NDExprParamPlan.SlotBytes);
            }

            for (long done = 0; done < count; done += block)
            {
                long elements = Math.Min(block, count - done);
                k = p = 0;
                foreach (var step in _steps)
                {
                    step.Kernel(at + k, steps + k, elements, parameters + (long)p * NDExprParamPlan.SlotBytes);
                    k += step.Operands.Length;
                    p += step.Parameters.Length;
                }

                for (k = 0; k < _operands; k++)
                    at[k] = (byte*)at[k] + advance[k];
            }
        }
    }
}
