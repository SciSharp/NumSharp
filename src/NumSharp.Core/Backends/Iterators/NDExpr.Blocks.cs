using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

// =============================================================================
// NDExpr.Blocks.cs — a tree that one kernel does not suit runs as several, block by block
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
// HOW LONG A BLOCK IS. A part is called once a block and costs a call then, whatever it computes. A formula together with its
// derivatives has 60 parts and passes 27 values between them. A share of the first-level cache left it 64 elements, eight vectors of
// float32 a call, and the calls took longer than the arithmetic. So a block has at least the elements that are worth a call
// (NDExprBlockLoop.WorthACall) as long as the second-level cache holds them easily. A million option prices with five derivatives,
// ms: 42 -> 20 in float32, 89 -> 44 in float64.
//
// WHERE TO CUT (NDExprParts). Nodes are taken readers first. A node joins the part that reads it when all its readers are in
// that one part and the part has room; otherwise it begins a part of its own, whose value the others read from memory. So a
// part has one result, a node that several parts read is computed once, and every value is the one the tree in one piece
// gives: a cut moves a value, it never changes the dtype it was computed at.
//
// A tree without a vector body has no register limit; it is cut into larger parts, for the sake of the stack alone.
//
// OR WHERE THE WAY CHANGES (NDExpr.Routes.cs). One vector kernel has one number of lanes and a body for each of its nodes. An
// expression that does not fit in one is cut between the nodes that go different ways, however few they are: those of a vector kernel,
// those of an element kernel, and one part for each node that the engine has a loop for. Under a few dozen elements the blocks would
// cost more than they save, so such an expression keeps its element kernel for short inner loops, compiled when the first one comes.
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

        /// <summary>What <see cref="LanesOf"/> says of float16, whose vectors no other 2-byte dtype may share: its arithmetic widens
        ///     them.</summary>
        private const int HalfLanes = -2;

        /// <summary>One part: a node whose value other parts read, or the expression's root, with what is computed for it
        ///     alone.</summary>
        private sealed class Part
        {
            /// <summary>The node whose value the part computes.</summary>
            internal readonly NDExpr Root;

            /// <summary>The way its nodes go; null in an expression whose nodes all go one.</summary>
            internal readonly NDExprWay Way;

            private int _lanes;        // of its vectors, as LanesOf counts; 0 while it holds masks alone
            private int _work;
            private int _inputs = 1;   // an upper bound: every operand of its nodes but those that are nodes of the part

            /// <summary>Begins a part.</summary>
            /// <param name="root">The node whose value it computes.</param>
            /// <param name="way">That node's way, or null.</param>
            internal Part(NDExpr root, NDExprWay way)
            {
                Root = root;
                Way = way;
            }

            /// <summary>Its inputs, at most, and its output.</summary>
            internal int Streams => _inputs + 1;

            /// <summary>The bytes of a lane of its vectors.</summary>
            internal int LaneBytes => Math.Max(1, Math.Abs(_lanes));

            /// <summary>Whether a node goes the part's way: another of the same kernel, with as many lanes.</summary>
            /// <param name="way">The node's way.</param>
            /// <returns>False for a node of another kind, and always in a part that is a loop of the engine.</returns>
            internal bool IsFor(NDExprWay way)
                => way is null || way.Route == Way.Route && way.Route != NDExprRoute.Engine
                               && (_lanes == 0 && LanesOf(way) != HalfLanes || LanesOf(way) == 0 && _lanes != HalfLanes || LanesOf(way) == _lanes);

            /// <summary>Whether another node fits.</summary>
            /// <param name="node">The node.</param>
            /// <param name="work">Its operations.</param>
            /// <param name="limit">The operations a part may have.</param>
            /// <returns>False when the node has to begin a part of its own.</returns>
            internal bool HasRoomFor(NDExpr node, int work, int limit)
                => _work + work <= limit && _inputs - 1 + node.OperandCount <= MaxInputs;

            /// <summary>Takes a node in.</summary>
            /// <param name="node">The node.</param>
            /// <param name="way">Its way, or null.</param>
            /// <param name="work">Its operations.</param>
            internal void Take(NDExpr node, NDExprWay way, int work)
            {
                if (way is not null && _lanes == 0)
                    _lanes = LanesOf(way);
                _work += work;
                _inputs += node.OperandCount - 1;
            }
        }

        /// <summary>What two vector nodes must have in common to share a kernel.</summary>
        /// <param name="way">A node's way.</param>
        /// <returns>The bytes of a lane; 0 for a node over truth values, which fits in with any but float16's.</returns>
        private static int LanesOf(NDExprWay way) => way.Lane switch
        {
            NPTypeCode.Boolean or NPTypeCode.Empty => 0,
            NPTypeCode.Half => HalfLanes,
            var lane => DirectILKernelGenerator.GetTypeSize(lane),
        };

        /// <summary>A part as an expression of its own.</summary>
        /// <param name="Tree">The expression, over inputs numbered from 0; null for a loop of the engine.</param>
        /// <param name="Types">Per input, its dtype.</param>
        /// <param name="IsParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="From">Per input, which input of the whole expression it is, or -1 - the number of the part whose value
        ///     it is; every source once. Per operand of an engine loop the same, or the cell a number is in
        ///     (<see cref="NDExprBlockLoop.FirstCell"/> and below).</param>
        private readonly record struct Piece(NDExpr Tree, NPTypeCode[] Types, bool[] IsParam, int[] From);

        /// <summary>A compiled part.</summary>
        /// <param name="Kernel">Its kernel.</param>
        /// <param name="Literals">The numbers the kernel reads behind its parameters (NDExpr.Literals.cs).</param>
        internal readonly record struct Compiled(NDInnerLoopFunc Kernel, NDExprLiteralSlot[] Literals);

        private NDExpr _root;
        private readonly NPTypeCode[] _inputTypes;
        private readonly bool[] _isParam;
        private Dictionary<NDExpr, NPTypeCode> _types;
        private readonly bool _vector;
        private readonly NDExprNumbers _numbers;
        private readonly NDExprLiteralSlot[] _literals;
        private readonly int _firstLiteral;
        private NDExprRoutes _routes;                              // null in an expression whose nodes all go one way
        private readonly NDExprNodeMap<long> _workBelow = new();   // per node a part computes: its operations and those of all it reads
        private readonly NDExprNodeMap<Part> _partOf = new();

        /// <summary>Diagnostics: the last estimate this thread made, in picoseconds per element.</summary>
        [ThreadStatic] internal static long LastSaving;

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
        ///     Compiles an expression as several kernels, when one does not suit it: it is too large, or its nodes go different ways.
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
        /// <param name="undivided">Compiles the whole expression without ways of its own for each node, for the inner loops that are too
        ///     short for them: to compute one element after another, or in vectors when it has a vector body. Null where the nodes may
        ///     not go ways of their own, and for an expression with a vector body none of whose nodes has a better one.</param>
        /// <param name="takesWider">Whether functions go to the engine for its wider registers.</param>
        /// <returns>The loop over the parts, or null when one kernel does better.</returns>
        internal static unsafe NDInnerLoopFunc TryCompile(NDExpr root, NPTypeCode[] inputTypes, bool[] isParam,
            Dictionary<NDExpr, NPTypeCode> types, bool vector, int work, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile,
            NDExprNumbers numbers = null, NDExprLiteralSlot[] literals = null, int firstLiteral = 0, Func<NDInnerLoopFunc> undivided = null, bool takesWider = false)
        {
            var division = new NDExprParts(root, inputTypes, isParam, types, vector, numbers, literals, firstLiteral);
            if (undivided is not null && division.TryPlanRoutes(takesWider))
            {
                var routed = division.Divide(0, 0);
                long saving = LastSaving = division.Saving(routed);
                bool forced = NDExpr.Kernels == NDExprKernels.Divided;
                if (saving >= NDExprCosts.WorthDividing || forced)
                {
                    int fewest = vector ? NDExprCosts.FewestForWiderLoops(routed.FindAll(part => part.Way.Route == NDExprRoute.Engine).Count, saving)
                        : NDExprCosts.FewestElements(routed.Count, saving);
                    return division.Compile(routed, compile, undivided, forced ? 1 : fewest).Run;
                }

                division = new NDExprParts(root, inputTypes, isParam, types, vector, numbers, literals, firstLiteral);
            }

            // A quarter more than a part holds is cheaper left whole than cut.
            int most = vector ? VectorOperations : ScalarOperations;
            if (work <= most + most / 4)
                return null;
            var parts = division.Divide(work, most);
            return parts.Count < 2 ? null : division.Compile(parts, compile, null, 0).Run;
        }

        /// <summary>
        ///     Compiles several expressions as one loop with an output for each (NDExpr.Tuple.cs). Every expression, and every value
        ///     that several of them read, is a part, however large.
        /// </summary>
        /// <param name="tuple">The expressions, bound and typed, no two of them one node, each reading an operand that streams.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="compile">Compiles one part as the expression it is, which may divide it again.</param>
        /// <param name="numbers">The formulas of numbers among the inputs, or null.</param>
        /// <param name="literals">The numbers of the expressions' literals, as they lie in the caller's parameter block.</param>
        /// <param name="firstLiteral">The slots of the block before them.</param>
        /// <returns>The loop over the parts. Its operands are the streamed inputs, then the outputs in the tuple's order.</returns>
        internal static unsafe NDInnerLoopFunc CompileTuple(TupleNode tuple, NPTypeCode[] inputTypes, bool[] isParam, Dictionary<NDExpr, NPTypeCode> types,
            Func<NDExpr, NPTypeCode[], bool[], Compiled> compile, NDExprNumbers numbers, NDExprLiteralSlot[] literals, int firstLiteral)
        {
            var division = new NDExprParts(tuple, inputTypes, isParam, types, vector: false, numbers, literals, firstLiteral);
            // Half of the largest int: the room of a mask is a quarter more.
            return division.Compile(division.Divide(1, int.MaxValue / 2), compile, null, 0).Run;
        }

        /// <summary>
        ///     Plans the ways of the nodes, when some of them have a better one than the kernel that holds them all.
        /// </summary>
        /// <param name="takesWider">Whether functions go to the engine for its wider registers.</param>
        /// <returns>False when the expression stays as it is.</returns>
        private bool TryPlanRoutes(bool takesWider)
        {
            Collect();
            if (NDExprRoutes.TryPlan(_root, _inputTypes, _isParam, _types, takesWider) is not { } routes)
                return false;
            _routes = routes;
            _root = routes.Tree;
            _types = routes.Types;
            return true;
        }

        /// <summary>
        ///     What a division saves per element of a long inner loop, against one kernel that computes element by element, or in vectors
        ///     when the expression has a vector body (<see cref="NDExprCosts"/>).
        /// </summary>
        /// <param name="parts">The parts.</param>
        /// <returns>Picoseconds; negative when that kernel is the cheaper one.</returns>
        private long Saving(List<Part> parts)
        {
            if (_vector)
            {
                // The rest stays what it is, in vectors, and a large expression is cut without this too. The functions become cheaper, and each
                // costs a store before it and a load behind it.
                long functions = 0;
                foreach (var part in parts)
                    if (part.Way.Route == NDExprRoute.Engine)
                        functions += NDExprCosts.InVectors(part.Root, _types) - NDExprCosts.ByEngine(part.Root, _types)
                                     - NDExprCosts.VectorLoop(2, DirectILKernelGenerator.GetTypeSize(_types[part.Root]));
                return functions;
            }

            // The node a value passes through is counted by the part that stores it and by the one that loads it.
            long divided = 0;
            foreach (var part in parts)
                divided += part.Way.Route switch
                {
                    NDExprRoute.Elements => NDExprCosts.ElementLoop(part.Streams),
                    NDExprRoute.Vectors => NDExprCosts.VectorLoop(part.Streams, part.LaneBytes),
                    _ => 0,
                };
            long whole = NDExprCosts.ElementLoop(1 + _inputTypes.Length);
            foreach (var type in _inputTypes)
                whole += NDExprCosts.Load(type);
            foreach (var node in _types.Keys)
            {
                if (node.IsLeaf || !IsComputedOnce(node))
                    continue;
                int byElement = NDExprCosts.ByElement(node, _types);
                whole += byElement;
                var route = _routes.Of(node).Route;
                divided += route switch
                {
                    NDExprRoute.Elements => byElement,
                    NDExprRoute.Vectors => NDExprCosts.InVectors(node, _types),
                    _ => NDExprCosts.ByEngine(node, _types),
                };
                for (int k = 0; k < node.OperandCount && route == NDExprRoute.Elements; k++)
                    divided += NDExprCosts.Load(_types.TryGetValue(node.OperandAt(k), out var type) ? type : NPTypeCode.Empty);
            }

            return whole - divided;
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
        private int WorkOf(NDExpr node)
            => (_routes is null ? _vector : _routes.Of(node).Route == NDExprRoute.Vectors) ? node.VectorWork(_types) : 1;

        /// <summary>
        ///     Looks at every node once: what it and all below it cost, and which values differ from element to element.
        /// </summary>
        /// <returns>The operations of the heaviest node.</returns>
        private int Collect()
        {
            int heaviest = 0;
            _workBelow.Clear();
            foreach (var node in NDExprSharedNodes.OperandsFirst(_root, out _))
            {
                int its = WorkOf(node);
                heaviest = Math.Max(heaviest, its);
                long below = its;
                bool once = node.Holds(NDExprContent.Call);
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    once |= IsComputedOnce(operand);
                    if (!operand.IsLeaf && _workBelow.TryGet(operand, out long theirs))
                        below += theirs;
                }

                // A node read twice counts twice here, so the sum doubles along a chain that shares; it only orders operands.
                if (once)
                    _workBelow.Set(node, Math.Min(below, long.MaxValue / 8));
            }

            return heaviest;
        }

        /// <summary>
        ///     Assigns every node to a part.
        /// </summary>
        /// <param name="work">The expression's operations; not looked at when its nodes go different ways, which decide.</param>
        /// <param name="most">The operations a part may have, likewise.</param>
        /// <returns>The parts, each before the parts it reads.</returns>
        private List<Part> Divide(int work, int most)
        {
            int heaviest = Collect(), limit = 0;
            if (_routes is null)
            {
                // Parts of equal size: 40 operations make parts of 14, not two of 16 and one of 8. A function that is most of a
                // part would find no room in smaller ones for the arithmetic around it.
                int equal = (int)Math.Ceiling(work / Math.Ceiling(work / (double)most));
                limit = heaviest > equal / 2 ? most : equal;
            }

            // Small operands join before large ones: a chain of a thousand products then takes each product along with its
            // addition and is cut once per part, where the other order would fill a part with additions alone.
            var order = NDExprSharedNodes.OperandsFirst(_root, out _, LargestFirst);
            // Per node, the part of its readers; null when they are in several, and for one that begins a part whatever reads it.
            // All of them have had their turn when the node's comes.
            var readers = new NDExprNodeMap<Part>();
            var parts = new List<Part>();
            for (int i = order.Count - 1; i >= 0; i--)
            {
                var node = order[i];
                if (!IsComputedOnce(node))
                    continue;
                if (node is TupleNode)
                {
                    // Each of several expressions begins a part, one that another reads too.
                    for (int k = 0; k < node.OperandCount; k++)
                        readers.Set(node.OperandAt(k), null);
                    continue;
                }

                int its = WorkOf(node);
                var way = _routes?.Of(node);
                // A mask costs more to store and to load than the comparison that made it, so it gets a little more room.
                int room = way is null ? limit : way.Route == NDExprRoute.Vectors ? VectorOperations : ScalarOperations;
                if (_types[node] == NPTypeCode.Boolean)
                    room += room / 4;
                // The branch of a where may be a part of its own. That computes it for every element, as NumPy does.
                if (!readers.TryGet(node, out var part) || part is null || !(part.IsFor(way) && part.HasRoomFor(node, its, room)))
                    parts.Add(part = new Part(node, way));

                part.Take(node, way, its);
                _partOf.Set(node, part);
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    if (!operand.IsLeaf && !readers.TryAdd(operand, part, out var known) && !ReferenceEquals(known, part))
                        readers.Set(operand, null);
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
        /// <param name="undivided">Compiles the expression for short inner loops, or null when the blocks serve those too.</param>
        /// <param name="fewest">The elements an inner loop needs for the blocks.</param>
        /// <returns>The loop.</returns>
        /// <remarks>
        ///     One of several expressions may have been divided itself. Its parts then stand in this loop's row in its place: as a loop inside
        ///     the loop it would lay its blocks out anew for every block of this one, and tell the engine's loops among its parts that the
        ///     whole call is one block long, for which none of them builds a table or tries its vectors. Only where the inner loops of a call
        ///     are too short for its blocks does it stay whole, because it has a kernel of its own for those.
        /// </remarks>
        private unsafe NDExprBlockLoop Compile(List<Part> parts, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile, Func<NDInnerLoopFunc> undivided, int fewest)
        {
            // They run in the opposite order: what a part reads has run before it.
            parts.Reverse();
            int last = parts.Count - 1;
            var number = new Dictionary<Part, int>(ReferenceEqualityComparer.Instance);
            foreach (var part in parts)
                number.Add(part, number.Count);

            var cells = new List<NDExprBlockLoop.Cell>();   // the numbers that the engine's loops read
            var pieces = new Piece[parts.Count];
            var readLastBy = new int[parts.Count];
            for (int i = 0; i <= last; i++)
            {
                pieces[i] = parts[i].Way?.Route == NDExprRoute.Engine ? EngineOperands(parts[i], number, compile, cells) : Extract(parts[i], number);
                foreach (int source in pieces[i].From)
                    if (source is < 0 and > NDExprBlockLoop.FirstCell)
                        readLastBy[-1 - source] = i;   // ascending, so the last one stays
            }

            var plan = NDExprParamPlan.Create(_inputTypes, _isParam);
            // The operand of the iterator that a part writes; -1 for one whose value goes into a buffer. Another part may read the
            // value of an expression where it was written.
            var writes = new int[parts.Count];
            Array.Fill(writes, -1);
            int streams = 0;
            if (_root is TupleNode tuple)
            {
                for (int k = 0; k < tuple.OperandCount; k++)
                {
                    writes[number[_partOf.TryGet(tuple.OperandAt(k), out var its) ? its : null!]] = plan.OperandCount + k;
                    streams += DirectILKernelGenerator.GetTypeSize(_types[tuple.OperandAt(k)]);
                }

                foreach (var type in plan.OperandTypes)
                    streams += DirectILKernelGenerator.GetTypeSize(type);
            }
            else
                writes[last] = plan.OperandCount;

            var row = new Row(this, parts, pieces, writes, readLastBy, cells, plan, streams);
            int fewestInside = 0;
            for (int i = 0; i <= last; i++)
            {
                row.Kernels[i] = pieces[i].Tree is null ? (parts[i].Way.Loop, Array.Empty<int>()) : Assemble(pieces[i], plan, compile);
                if (row.Kernels[i].Loop.Target is NDExprBlockLoop inside)
                    fewestInside = Math.Max(fewestInside, inside.Fewest);
            }

            // The same kernels in another row for the short loops, so nothing is compiled twice.
            return fewestInside == 0 || undivided is not null
                ? row.LayOut(keepsDivided: false, undivided, fewest)
                : row.LayOut(keepsDivided: false, () => row.LayOut(keepsDivided: true, null, 0).Run, fewestInside);
        }

        /// <summary>
        ///     The compiled parts in the order they run. Laying them out gives every value that passes between two of them a buffer.
        /// </summary>
        private sealed class Row
        {
            private readonly NDExprParts _division;
            private readonly List<Part> _parts;
            private readonly Piece[] _pieces;
            private readonly int[] _writes;
            private readonly int[] _readLastBy;
            private readonly List<NDExprBlockLoop.Cell> _numbers;
            private readonly NDExprParamPlan _plan;
            private readonly int _streams;

            /// <summary>Per part, its kernel, and the slots of the expression's parameter block that it reads.</summary>
            internal readonly (NDInnerLoopFunc Loop, int[] Parameters)[] Kernels;

            /// <summary>Collects what is known of the parts; <see cref="Kernels"/> is filled afterwards.</summary>
            /// <param name="division">The division they belong to.</param>
            /// <param name="parts">The parts, each behind the parts it reads.</param>
            /// <param name="pieces">Per part, its expression and where its operands come from.</param>
            /// <param name="writes">Per part, the operand of the iterator it writes, or -1.</param>
            /// <param name="readLastBy">Per part, the last one that reads its value.</param>
            /// <param name="numbers">The numbers that the engine's loops read.</param>
            /// <param name="plan">The parameter plan of the expression's inputs.</param>
            /// <param name="streams">For several expressions, the bytes of one element of every array they read and write; 0 for
            ///     one.</param>
            internal Row(NDExprParts division, List<Part> parts, Piece[] pieces, int[] writes, int[] readLastBy, List<NDExprBlockLoop.Cell> numbers,
                NDExprParamPlan plan, int streams)
            {
                _division = division;
                _parts = parts;
                _pieces = pieces;
                _writes = writes;
                _readLastBy = readLastBy;
                _numbers = numbers;
                _plan = plan;
                _streams = streams;
                Kernels = new (NDInnerLoopFunc, int[])[parts.Count];
            }

            /// <summary>Lays the parts out as one loop.</summary>
            /// <param name="keepsDivided">Whether a part that was divided itself stays a loop inside this one; otherwise its parts stand
            ///     in the row in its place.</param>
            /// <param name="forShort">Makes the loop for inner loops that are too short, or null when this one serves those too.</param>
            /// <param name="fewest">The elements that are not too few.</param>
            /// <returns>The loop.</returns>
            internal NDExprBlockLoop LayOut(bool keepsDivided, Func<NDInnerLoopFunc> forShort, int fewest)
            {
                var steps = new List<NDExprBlockLoop.Step>();
                var numbers = new List<NDExprBlockLoop.Cell>(_numbers);
                var buffers = new Buffers();
                var bufferOf = new int[_parts.Count];
                for (int i = 0; i < _parts.Count; i++)
                {
                    var (_, _, isParam, from) = _pieces[i];
                    var operands = new List<int>();
                    for (int k = 0; k < from.Length; k++)
                    {
                        if (from[k] <= NDExprBlockLoop.FirstCell)
                            operands.Add(from[k]);
                        else if (from[k] < 0)
                            operands.Add(_writes[-1 - from[k]] is >= 0 and var written ? written : -1 - bufferOf[-1 - from[k]]);
                        else if (isParam is null || !isParam[k])
                            operands.Add(_plan.Slots is null ? from[k] : _plan.Slots[from[k]]);
                    }

                    // The result gets its buffer before this part's inputs give theirs up: a kernel must not write what it reads.
                    operands.Add(_writes[i] >= 0
                        ? _writes[i]
                        : -1 - (bufferOf[i] = buffers.Take(DirectILKernelGenerator.GetTypeSize(_division._types[_parts[i].Root]))));

                    var (loop, parameters) = Kernels[i];
                    if (!keepsDivided && loop.Target is NDExprBlockLoop divided)
                        Insert(divided, operands, parameters, steps, numbers, buffers);
                    else
                        steps.Add(new NDExprBlockLoop.Step(loop, operands.ToArray(), parameters, _pieces[i].Tree is null));
                    for (int k = 0; k < from.Length; k++)
                        // An engine loop may read one value twice; its buffer is given up once.
                        if (from[k] is < 0 and > NDExprBlockLoop.FirstCell && _writes[-1 - from[k]] < 0 && _readLastBy[-1 - from[k]] == i && Array.IndexOf(from, from[k]) == k)
                            buffers.GiveUp(bufferOf[-1 - from[k]]);
                }

                return new NDExprBlockLoop(steps.ToArray(), buffers.Sizes, numbers.ToArray(), forShort, fewest, _streams);
            }

            /// <summary>Puts the parts of a divided part into the row in its place. Its operands, buffers, numbers and slots get the
            ///     names they have there.</summary>
            /// <param name="divided">The part's own loop.</param>
            /// <param name="operands">What each of its iterator operands is in the row.</param>
            /// <param name="parameters">What each slot of its parameter block is in the expression's.</param>
            /// <param name="steps">The row; receives its parts.</param>
            /// <param name="numbers">The numbers that the engine's loops read; receives its own.</param>
            /// <param name="buffers">The buffers; its own are free again when its last part has run.</param>
            private static void Insert(NDExprBlockLoop divided, List<int> operands, int[] parameters, List<NDExprBlockLoop.Step> steps, List<NDExprBlockLoop.Cell> numbers,
                Buffers buffers)
            {
                var own = Array.ConvertAll(divided.BufferBytes.ToArray(), buffers.Take);
                int firstNumber = numbers.Count;
                foreach (var cell in divided.Cells)
                    numbers.Add(cell with
                    {
                        // What computes a number is handed arrays that it never reads. A buffer has no address yet when it runs, so any array
                        // of the iterator stands in for one.
                        Operands = cell.Operands is null ? null : Array.ConvertAll(cell.Operands, operand => Math.Max(0, NameOf(operand))),
                        Parameters = Array.ConvertAll(cell.Parameters, slot => parameters[slot]),
                    });
                foreach (var step in divided.Steps)
                    steps.Add(step with { Operands = Array.ConvertAll(step.Operands, NameOf), Parameters = Array.ConvertAll(step.Parameters, slot => parameters[slot]) });
                foreach (int buffer in own)
                    buffers.GiveUp(buffer);

                int NameOf(int operand) => operand >= 0 ? operands[operand]
                    : operand <= NDExprBlockLoop.FirstCell ? operand - firstNumber
                    : -1 - own[-1 - operand];
            }
        }

        /// <summary>The buffers of a loop over blocks, each for values of one size, taken again when nothing reads them any more.</summary>
        private sealed class Buffers
        {
            private readonly List<int> _bytes = new();   // per buffer, the size of its elements
            private readonly List<int> _free = new();    // the one given up last stands last

            /// <summary>Per buffer, the size of its elements.</summary>
            internal int[] Sizes => _bytes.ToArray();

            /// <summary>Takes a buffer.</summary>
            /// <param name="size">The size of its elements.</param>
            /// <returns>Its number: the free one that was given up last, which is most likely to be in the first-level cache still, or a
            ///     new one.</returns>
            internal int Take(int size)
            {
                int at = _free.FindLastIndex(buffer => _bytes[buffer] == size);
                if (at < 0)
                {
                    _bytes.Add(size);
                    return _bytes.Count - 1;
                }

                int buffer = _free[at];
                _free.RemoveAt(at);
                return buffer;
            }

            /// <summary>Gives a buffer up: everything that reads its value has run.</summary>
            /// <param name="buffer">Its number.</param>
            internal void GiveUp(int buffer) => _free.Add(buffer);
        }

        /// <summary>Compiles a part, and finds what its prologue loads in the expression's parameter block.</summary>
        /// <param name="piece">The part.</param>
        /// <param name="plan">The parameter plan of the expression's inputs.</param>
        /// <param name="compile">Compiles one part.</param>
        /// <returns>The kernel, and the slots it reads in the order it reads them.</returns>
        /// <exception cref="InvalidOperationException">The part has a literal at a dtype that the expression does not have it at: the
        ///     two were typed differently, a defect of the plan.</exception>
        private (NDInnerLoopFunc Kernel, int[] Parameters) Assemble(in Piece piece, NDExprParamPlan plan, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile)
        {
            var (kernel, literals) = compile(piece.Tree, piece.Types, piece.IsParam);
            var parameters = new List<int>();
            for (int k = 0; k < piece.From.Length; k++)
                if (piece.IsParam is not null && piece.IsParam[k])
                    parameters.Add(plan.ParamIndex![piece.From[k]]);
            // Behind them the part's literals, each of which is one of the expression's at the same dtype.
            foreach (var slot in literals)
                parameters.Add(SlotOf(slot));
            return (kernel, parameters.ToArray());
        }

        /// <summary>The place of a literal in the expression's parameter block.</summary>
        /// <param name="literal">The literal and the dtype it took.</param>
        /// <returns>The slot.</returns>
        /// <exception cref="InvalidOperationException">The expression has no such literal: a defect of the plan.</exception>
        private int SlotOf(in NDExprLiteralSlot literal)
        {
            int at = _literals is null ? -1 : Array.IndexOf(_literals, literal);
            return at >= 0 ? _firstLiteral + at : throw new InvalidOperationException("a part of the expression typed one of its literals differently.");
        }

        /// <summary>Finds the operands of a part that is a loop of the engine: arrays, the values of other parts, and numbers.</summary>
        /// <param name="part">The part.</param>
        /// <param name="number">Every part's number.</param>
        /// <param name="compile">Compiles the formula of a number.</param>
        /// <param name="cells">The numbers that the loops of the expression read; receives this one's.</param>
        /// <returns>The operands' sources in the loop's order (<see cref="Piece.From"/>, a number as the cell that holds it), without
        ///     a tree.</returns>
        private Piece EngineOperands(Part part, Dictionary<Part, int> number, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile, List<NDExprBlockLoop.Cell> cells)
        {
            var from = new int[part.Root.OperandCount];
            for (int k = 0; k < from.Length; k++)
            {
                var operand = part.Root.OperandAt(k);
                if (IsComputedOnce(operand))
                {
                    from[k] = operand is InputNode leaf ? leaf.Index : -1 - number[_partOf.TryGet(operand, out var its) ? its : null!];
                    continue;
                }

                from[k] = NDExprBlockLoop.FirstCell - cells.Count;
                cells.Add(CellOf(operand, number, compile));
            }

            return new Piece(null, null, null, from);
        }

        /// <summary>Where a number comes from that an engine loop reads.</summary>
        /// <param name="value">A literal, a 0-d operand, or a formula of these.</param>
        /// <param name="number">Every part's number.</param>
        /// <param name="compile">Compiles the formula.</param>
        /// <returns>The cell to fill before the blocks.</returns>
        private NDExprBlockLoop.Cell CellOf(NDExpr value, Dictionary<Part, int> number, Func<NDExpr, NPTypeCode[], bool[], Compiled> compile)
        {
            if (value is ConstNode literal)
            {
                if (literal.IsNumbered)
                    return new NDExprBlockLoop.Cell(null, null, new[] { SlotOf(literal.SlotAt(_types[literal])) }, 0, 0);
                var (low, high) = literal.BytesAt(_types[literal]);
                return new NDExprBlockLoop.Cell(null, null, Array.Empty<int>(), low, high);
            }

            var plan = NDExprParamPlan.Create(_inputTypes, _isParam);
            if (value is InputNode leaf && _numbers?.FormulaOf(leaf.Index) is null)
                return new NDExprBlockLoop.Cell(null, null, new[] { plan.ParamIndex![leaf.Index] }, 0, 0);

            // A formula: a kernel of its own computes one element, which reads no array.
            var piece = Extract(new Part(value, null), number);
            var (kernel, parameters) = Assemble(piece, plan, compile);
            var operands = new List<int>();
            for (int k = 0; k < piece.From.Length; k++)
                if (piece.IsParam is null || !piece.IsParam[k])
                    operands.Add(plan.Slots is null ? piece.From[k] : plan.Slots[piece.From[k]]);
            return new NDExprBlockLoop.Cell(kernel, operands.ToArray(), parameters, 0, 0);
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
        /// <param name="Operands">Its inputs and then its output: the iterator operand it is, -1 - the buffer, or
        ///     <see cref="FirstCell"/> - the cell.</param>
        /// <param name="Parameters">The slots of the expression's parameter block it reads, in the order its own prologue loads
        ///     them.</param>
        /// <param name="IsEngine">Whether it is a loop of the engine, which is told the elements of the whole call instead: they
        ///     decide whether building a table pays.</param>
        internal readonly record struct Step(NDInnerLoopFunc Kernel, int[] Operands, int[] Parameters, bool IsEngine);

        /// <summary>A number that loops of the engine read: 16 bytes that are filled once, before the first block.</summary>
        /// <param name="Kernel">Computes it as one element, or null.</param>
        /// <param name="Operands">The iterator operands that kernel is handed and does not read.</param>
        /// <param name="Parameters">The slots its prologue loads; without a kernel the one slot that holds the number, or none for
        ///     the number that <paramref name="Low"/> and <paramref name="High"/> are.</param>
        /// <param name="Low">The first 8 bytes of a number known when the expression was compiled.</param>
        /// <param name="High">The other 8.</param>
        internal readonly record struct Cell(NDInnerLoopFunc Kernel, int[] Operands, int[] Parameters, ulong Low, ulong High);

        /// <summary>How an operand names a cell: this for cell 0, one less for each further one. No buffer has such a number.</summary>
        internal const int FirstCell = -(1 << 24);

        /// <summary>The loops that the parts' kernels have for one set of strides (<see cref="LoopsFor"/>).</summary>
        /// <param name="Strides">Per operand of the iterator, the bytes from one element to the next.</param>
        /// <param name="Loops">Per part, its loop.</param>
        private sealed record Chosen(long[] Strides, NDInnerLoopFunc[] Loops);

        /// <summary>What the buffers of one block may take together: half of the smallest first-level cache, which the arrays the
        ///     expression reads want too. Anything from 4 to 64 KB measured the same.</summary>
        private const int ScratchBytes = 16384;

        /// <summary>
        ///     The elements a block has wherever the second-level cache holds them easily. A part is called once a block, which costs
        ///     some 10 ns, and computes a float32 in 0.1: over the 64 elements that the values of a formula with 24 of them leave of the
        ///     first-level cache, the calls took longer than the arithmetic. From here on they do not show: 512 to 2,048 elements take
        ///     the same time, over arrays from memory and over ones in the caches.
        /// </summary>
        private const int WorthACall = 512;

        /// <summary>What a block may take for the sake of <see cref="WorthACall"/>: a quarter of the smallest second-level cache. Most
        ///     values are read soon after they were written, so few of them really come from there.</summary>
        private const int NearBytes = 65536;

        /// <summary>The most elements of a block, however small they are.</summary>
        private const int MaxBlock = 2048;

        /// <summary>What a block of several expressions may take, the arrays they read and write included. It is where one expression
        ///     leaves an array for the next one to read, so it has to stay in the first-level cache while the processor fetches what
        ///     comes next: over arrays from memory a quarter of that cache is a fifth faster than most of it. With less, the calls
        ///     begin to show where everything lies in the caches.</summary>
        private const int TupleBytes = 12288;

        /// <summary>Scratch up to this size is taken from the stack: over short rows the loop is entered once per row, and the pool
        ///     takes some 30 ns to give a buffer and to get it back.</summary>
        private const int StackBytes = 4096;

        /// <summary>Blocks are a multiple of this many elements, so that every vector loop but the last block's ends without a
        ///     remainder.</summary>
        private const int ElementGranularity = 64;

        private const int CacheLine = 64;

        /// <summary>The number of kernels that run per block.</summary>
        internal int Parts => _steps.Length;

        /// <summary>The parts in the order they run.</summary>
        internal ReadOnlySpan<Step> Steps => _steps;

        /// <summary>Per buffer, the size of its elements.</summary>
        internal ReadOnlySpan<int> BufferBytes => _bufferBytes;

        /// <summary>The numbers that loops of the engine among the parts read.</summary>
        internal ReadOnlySpan<Cell> Cells => _cells;

        /// <summary>The elements of a block; no limit where nothing passes from one part to another.</summary>
        internal long BlockElements => _block;

        /// <summary>The elements an inner loop needs for the parts; a shorter one is computed by a kernel that is not divided, compiled
        ///     when the first is met. 0 where the parts serve every length.</summary>
        internal int Fewest => _undivided is null ? 0 : _fewest;

        private readonly Step[] _steps;
        private readonly Cell[] _cells;
        private readonly Lazy<NDInnerLoopFunc> _undivided;   // for inner loops too short for blocks; null when there is no such kernel
        private readonly int _fewest;          // the elements that are not too few
        private readonly int[] _bufferBytes;   // per buffer, the size of its elements
        private readonly long _block;
        private readonly int _operands;        // over all steps
        private readonly int _parameters;      // over all steps, or the most a cell has
        private readonly int _arrays;          // the iterator's operands that a step names
        private readonly (int Operand, int Parameter)[] _first;   // per step, where its operands and parameters begin; no parameter: a loop of the engine
        private Chosen _chosen;
        private (int Writer, int Last)[] _uses;   // for MayWriteOver

        /// <summary>Lays the blocks out.</summary>
        /// <param name="steps">The parts in the order they run; the last one writes the iterator's output, or each of several
        ///     expressions' its own.</param>
        /// <param name="bufferBytes">Per buffer, the size of its elements.</param>
        /// <param name="cells">The numbers that the engine's loops among the parts read.</param>
        /// <param name="undivided">Compiles the kernel for short inner loops; null when the blocks serve those too.</param>
        /// <param name="fewest">The elements an inner loop needs for the blocks; ignored without such a kernel.</param>
        /// <param name="streams">For several expressions, the bytes of one element of every array they read and write; 0 for one
        ///     expression.</param>
        internal NDExprBlockLoop(Step[] steps, int[] bufferBytes, Cell[] cells, Func<NDInnerLoopFunc> undivided, int fewest, int streams = 0)
        {
            _fewest = fewest;
            _steps = steps;
            _bufferBytes = bufferBytes;
            _cells = cells;
            // It may be compiled on whichever thread meets the first short loop, with little stack left.
            _undivided = undivided is null ? null : new Lazy<NDInnerLoopFunc>(() => NDExprStack.WithRoom(undivided));
            int element = streams;   // the bytes that one element takes in all of them
            foreach (int size in bufferBytes)
                element += size;
            // One loop of the engine has nothing to keep in the cache for the next one: it takes everything at once.
            _block = element == 0 ? long.MaxValue
                : Math.Clamp(Math.Max((streams == 0 ? ScratchBytes : TupleBytes) / element, Math.Min(WorthACall, NearBytes / element)), ElementGranularity, MaxBlock)
                  / ElementGranularity * ElementGranularity;
            _first = new (int, int)[steps.Length];
            for (int s = 0; s < steps.Length; s++)
            {
                var step = steps[s];
                _first[s] = (_operands, step.IsEngine ? -1 : _parameters);
                _operands += step.Operands.Length;
                _parameters += step.Parameters.Length;
                foreach (int operand in step.Operands)
                    _arrays = Math.Max(_arrays, operand + 1);
            }

            foreach (var cell in cells)
                _parameters = Math.Max(_parameters, cell.Parameters.Length);
        }

        /// <summary>
        ///     Whether an output of several expressions may lie where an input does: everything that reads the input has run when the
        ///     output is written, in every block.
        /// </summary>
        /// <param name="output">The iterator operand that is written.</param>
        /// <param name="input">The iterator operand that is read.</param>
        /// <returns>True when no part after the one that writes <paramref name="output"/> reads <paramref name="input"/>. That one
        ///     may: a kernel loads an element before it stores there.</returns>
        internal bool MayWriteOver(int output, int input)
        {
            var parts = Volatile.Read(ref _uses);
            if (parts is null)
            {
                // Per array the part that writes it and the last one that has it as an operand. Listed by the first question, for all of
                // them: an optimizer over hundreds of weights asks for each. Two threads may both do it, to the same effect.
                parts = new (int, int)[_arrays];
                Array.Fill(parts, (int.MaxValue, -1));
                for (int s = 0; s < _steps.Length; s++)
                {
                    var operands = _steps[s].Operands;
                    foreach (int operand in operands)
                        if (operand >= 0)
                            parts[operand].Last = s;
                    if (operands[^1] >= 0)
                        parts[operands[^1]].Writer = Math.Min(parts[operands[^1]].Writer, s);
                }

                Volatile.Write(ref _uses, parts);
            }

            return parts[input].Last <= parts[output].Writer;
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
            if (count < _fewest && _undivided is not null)
            {
                _undivided.Value(dataptrs, strides, count, aux);
                return;
            }

            long block = Math.Min(count, _block);
            // Per operand of each part a pointer, a stride and what a block advances it by; then the parameters and the cells.
            long tables = Align(_operands * 3L * sizeof(long) + (_parameters + _cells.Length) * (long)NDExprParamPlan.SlotBytes);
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

        /// <summary>
        ///     The loop of each part. A kernel has one for every pattern of strides (DirectILKernelGenerator.FusedLoop.cs), and the
        ///     strides are the same in all blocks of a call, and in nearly all calls, so it is chosen here once and not by every kernel
        ///     for every block.
        /// </summary>
        /// <param name="strides">The strides of the iterator's operands.</param>
        /// <param name="steps">The strides of every part's operands, one part after the other.</param>
        /// <returns>Per part, its loop: the kernel itself for a loop of the engine.</returns>
        private NDInnerLoopFunc[] LoopsFor(long* strides, long* steps)
        {
            var latest = Volatile.Read(ref _chosen);
            var now = new ReadOnlySpan<long>(strides, _arrays);
            if (latest is not null && now.SequenceEqual(latest.Strides))
                return latest.Loops;

            var loops = new NDInnerLoopFunc[_steps.Length];
            for (int s = 0; s < loops.Length; s++)
                loops[s] = _steps[s].Kernel.Target is DirectILKernelGenerator.FusedLoop fused ? fused.MethodFor(steps + _first[s].Operand) : _steps[s].Kernel;
            // Two threads may both store theirs, and one is forgotten.
            Volatile.Write(ref _chosen, new Chosen(now.ToArray(), loops));
            return loops;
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
            byte* cells = parameters + _parameters * (long)NDExprParamPlan.SlotBytes;
            for (int c = 0; c < _cells.Length; c++)
                Fill(_cells[c], cells + c * (long)NDExprParamPlan.SlotBytes, dataptrs, aux, parameters);

            // Where each buffer lies, added up once: hundreds of parts have as many buffers, and each is an operand of several.
            Span<long> places = _bufferBytes.Length <= 64 ? stackalloc long[_bufferBytes.Length] : new long[_bufferBytes.Length];
            long place = tables;
            for (int b = 0; b < places.Length; b++)
            {
                places[b] = place;
                place += Align(block * _bufferBytes[b]);
            }

            int k = 0, p = 0;
            foreach (ref readonly var step in _steps.AsSpan())
            {
                foreach (int operand in step.Operands)
                {
                    if (operand >= 0)
                    {
                        at[k] = dataptrs[operand];
                        steps[k] = strides[operand];
                        advance[k] = strides[operand] * block;
                    }
                    else if (operand <= FirstCell)
                    {
                        at[k] = cells + (FirstCell - operand) * (long)NDExprParamPlan.SlotBytes;
                        steps[k] = advance[k] = 0;
                    }
                    else
                    {
                        int buffer = -1 - operand;
                        at[k] = scratch + places[buffer];
                        steps[k] = _bufferBytes[buffer];
                        advance[k] = 0;   // every block writes it anew
                    }

                    k++;
                }

                foreach (int parameter in step.Parameters)
                    Unsafe.CopyBlockUnaligned(parameters + (long)p++ * NDExprParamPlan.SlotBytes,
                        (byte*)aux + (long)parameter * NDExprParamPlan.SlotBytes, NDExprParamPlan.SlotBytes);
            }

            var loops = LoopsFor(strides, steps);
            var first = _first;
            for (long done = 0; ;)
            {
                long elements = Math.Min(block, count - done);
                for (int s = 0; s < loops.Length; s++)
                {
                    var (operand, parameter) = first[s];
                    loops[s](at + operand, steps + operand, elements, parameter < 0 ? &count : parameters + parameter * (long)NDExprParamPlan.SlotBytes);
                }

                done += elements;
                if (done >= count)
                    return;
                k = 0;
                for (; k <= _operands - Vector<long>.Count; k += Vector<long>.Count)
                    (Vector.Load((long*)at + k) + Vector.Load(advance + k)).Store((long*)at + k);
                for (; k < _operands; k++)
                    at[k] = (byte*)at[k] + advance[k];
            }
        }

        /// <summary>Puts a number where the engine's loops read it.</summary>
        /// <param name="cell">Where it comes from.</param>
        /// <param name="to">Its 16 bytes.</param>
        /// <param name="dataptrs">The operands' addresses.</param>
        /// <param name="aux">The expression's parameter block, or null.</param>
        /// <param name="parameters">Room for the parameters of a kernel, which the steps fill afterwards.</param>
        private static void Fill(in Cell cell, byte* to, void** dataptrs, void* aux, byte* parameters)
        {
            const int slot = NDExprParamPlan.SlotBytes;
            if (cell.Kernel is null)
            {
                if (cell.Parameters.Length == 0)
                {
                    ((ulong*)to)[0] = cell.Low;
                    ((ulong*)to)[1] = cell.High;
                }
                else
                    Unsafe.CopyBlockUnaligned(to, (byte*)aux + cell.Parameters[0] * (long)slot, slot);
                return;
            }

            for (int p = 0; p < cell.Parameters.Length; p++)
                Unsafe.CopyBlockUnaligned(parameters + p * (long)slot, (byte*)aux + cell.Parameters[p] * (long)slot, slot);
            int inputs = cell.Operands.Length;
            void** one = stackalloc void*[inputs + 1];
            long* steps = stackalloc long[inputs + 1];
            for (int k = 0; k < inputs; k++)
            {
                one[k] = dataptrs[cell.Operands[k]];
                steps[k] = 0;
            }

            one[inputs] = to;
            steps[inputs] = 0;
            cell.Kernel(one, steps, 1, parameters);
        }
    }
}
