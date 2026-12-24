using System;
using System.Collections.Generic;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Costs.cs — whether dividing an expression by the ways of its nodes pays
// =============================================================================
//
// A division costs a store and a load for every value that passes from one part to the next, and what the engine's conversion loops
// take, where one element kernel converts an int8 to int64 on its way into a multiplication for nothing. For `x * z + z` over int8 and
// int64 the element kernel needs 0.25 ns an element and the parts 0.32. For np.sign beside an addition it is 6 against 0.15. So the
// two are estimated, in picoseconds per element, and the cheaper one is taken.
//
// The figures are orders of magnitude, from the scan of every function, dtype pair, comparison and conversion as `F(x) + c`
// (16,384 elements, one 2023 desktop core, .NET 10). What both ways compute alike, a call of the C library or a delegate, is in
// neither sum.
//
// where= asks for the whole of it: whether an expression is cheap enough to be computed for the elements a mask leaves out as well.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>Estimates of what one element of a node costs, in picoseconds, in each of the ways to compute it.</summary>
    internal static class NDExprCosts
    {
        /// <summary>A gain below this is not worth more kernels to compile.</summary>
        internal const int WorthDividing = 25;

        /// <summary>One vector instruction, or the load or store of one vector, per byte of an element.</summary>
        private const int VectorByte = 6;

        /// <summary>A function that has no instruction, computed for one element.</summary>
        private const int Function = 3000;

        /// <summary>
        ///     The elements an inner loop needs for a division to pay: below, its element kernel is faster. Entering the block loop
        ///     and each of its parts costs some 9 ns, however few the elements.
        /// </summary>
        /// <param name="parts">The parts.</param>
        /// <param name="saving">What they save per element, in picoseconds.</param>
        /// <returns>From 8, where a function of the C library has paid for it, to 64.</returns>
        internal static int FewestElements(int parts, long saving) => (int)Math.Clamp(9000 * (1 + parts) / Math.Max(1, saving), 8, 64);

        /// <summary>What an element kernel costs besides its nodes: a turn of its loop, and a load or a store per operand.</summary>
        /// <param name="streams">Its inputs and its output.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int ElementLoop(int streams) => 50 + 40 * streams;

        /// <summary>What loading a value costs an element kernel beyond that: a complex number is moved about as a structure.</summary>
        /// <param name="type">Its dtype.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int Load(NPTypeCode type) => type == NPTypeCode.Complex ? 200 : 0;

        /// <summary>What the loads and the store of a vector kernel cost.</summary>
        /// <param name="streams">Its inputs and its output.</param>
        /// <param name="bytes">The bytes of a lane.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int VectorLoop(int streams, int bytes) => VectorByte * bytes * streams;

        /// <summary>
        ///     What an expression costs per element, its loads included, however it is computed.
        /// </summary>
        /// <param name="tree">The expression, bound.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <returns>Picoseconds, the order of magnitude; <see cref="NDIterRef.OnlySelected"/> for an expression that must not be
        ///     computed for an element nobody asked for, because it calls a delegate or raises for some values.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static long OfAnyElement(NDExpr tree, NPTypeCode[] inputTypes, bool[] isParam)
        {
            if (tree.Holds(NDExprContent.Call))
                return NDIterRef.OnlySelected;
            tree.ResolveNumPyTypes(inputTypes, out var types, isParam);
            long sum = 0;
            for (int i = 0; i < inputTypes.Length; i++)
                if (isParam is null || !isParam[i])   // a parameter is loaded once per call
                    sum += VectorLoop(1, inputTypes[i].SizeOf()) + Load(inputTypes[i]);
            foreach (var node in NDExprSharedNodes.OperandsFirst(tree, out _))
            {
                if (node.MayRaise(types))
                    return NDIterRef.OnlySelected;
                // A function costs about the same in every way but for two dtypes: float32 has most of them in vectors, and float16 is
                // computed in those. Complex numbers have no vectors at all.
                sum += ByElement(node, types) < Function ? types[node] == NPTypeCode.Complex ? ByElement(node, types) : InVectors(node, types)
                    : types[node] is NPTypeCode.Single or NPTypeCode.Half ? ByEngine(node, types)
                    : Function;
            }

            return sum;
        }

        /// <summary>What a node costs in the element kernel. The conversions its operands need are nodes of their own.</summary>
        /// <param name="node">The node.</param>
        /// <param name="types">The nodes' dtypes.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int ByElement(NDExpr node, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var my = types[node];
            var first = types.TryGetValue(node.OperandAt(0), out var t) ? t : my;
            if (node is CastNode)
                return Conversion(first, my);
            bool half = my == NPTypeCode.Half || first == NPTypeCode.Half;
            bool complex = first == NPTypeCode.Complex;
            bool real = NDExprVec.IsFloatLane(my == NPTypeCode.Boolean ? first : my);
            return node switch
            {
                UnaryNode { IsFunction: true } or UnaryNode { Op: UnaryOp.Sign or UnaryOp.Spacing or UnaryOp.Angle } or CallNode or FunctionNode => Function,
                BinaryNode { Op: BinaryOp.Hypot or BinaryOp.Heaviside or BinaryOp.ATan2 or BinaryOp.Mod or BinaryOp.FloorDivide or BinaryOp.Fmod
                    or BinaryOp.LogAddExp or BinaryOp.LogAddExp2 or BinaryOp.Power } => Function,
                ComparisonNode when first is NPTypeCode.Int64 or NPTypeCode.UInt64 && types.TryGetValue(node.OperandAt(1), out var other) && other != first
                                                                                  && other is NPTypeCode.Int64 or NPTypeCode.UInt64 => Function,   // through decimal
                ComparisonNode when complex => Function,
                WhereNode => 600,   // half of a random condition is predicted wrong
                _ when half => Function,
                MinMaxNode or ClipNode => real ? 400 : 120,
                RoundNode => 900,
                UnaryNode { Op: UnaryOp.Reciprocal } when !real => 1000,
                UnaryNode { Op: UnaryOp.BitwiseCount } => 500,
                UnaryNode { Op: UnaryOp.Sqrt } or BinaryNode { Op: BinaryOp.Divide } => my == NPTypeCode.Double ? 500 : 300,
                UnaryNode when complex => 400,   // loaded and passed as a structure
                UnaryNode { Op: UnaryOp.Real or UnaryOp.Imag or UnaryOp.Conjugate or UnaryOp.Positive } => 0,
                UnaryNode { Op: UnaryOp.Floor or UnaryOp.Ceil or UnaryOp.Truncate or UnaryOp.Round or UnaryOp.Rint } => real ? 120 : 0,
                BinaryNode { Op: BinaryOp.LeftShift or BinaryOp.RightShift or BinaryOp.CopySign } => 200,
                _ => real ? 80 : 50,
            };
        }

        /// <summary>What a conversion costs in the element kernel.</summary>
        /// <param name="from">The dtype it has.</param>
        /// <param name="to">The dtype it gets.</param>
        /// <returns>Picoseconds per element.</returns>
        private static int Conversion(NPTypeCode from, NPTypeCode to)
        {
            if (from == to)
                return 0;
            if (from == NPTypeCode.Half)
                return 600;
            if (to == NPTypeCode.Half)
                return Function;
            bool fromReal = NDExprVec.IsFloatLane(from), toReal = NDExprVec.IsFloatLane(to);
            return to == NPTypeCode.Boolean ? 80
                : fromReal && toReal ? 250
                : fromReal || from == NPTypeCode.Complex ? 700      // through the checks for NaN and overflow
                : toReal ? from == NPTypeCode.UInt64 ? 300 : 180
                : 15;                                               // part of the load
        }

        /// <summary>What a node costs in a vector kernel, apart from loads and stores.</summary>
        /// <param name="node">The node.</param>
        /// <param name="types">The nodes' dtypes.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int InVectors(NDExpr node, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var my = types[node];
            int bytes = 0;
            for (int k = 0; k < node.OperandCount; k++)
                if (types.TryGetValue(node.OperandAt(k), out var t))
                    bytes = Math.Max(bytes, DirectILKernelGenerator.GetTypeSize(t));
            if (my != NPTypeCode.Boolean)
                bytes = DirectILKernelGenerator.GetTypeSize(my);
            int instructions = node switch
            {
                BinaryNode { Op: BinaryOp.Multiply } when my is NPTypeCode.Int64 or NPTypeCode.UInt64 or NPTypeCode.SByte or NPTypeCode.Byte => 4,   // no instruction of its own
                BinaryNode { Op: BinaryOp.Divide } or UnaryNode { Op: UnaryOp.Sqrt } => 8,
                _ => node.VectorWork(types),
            };
            return VectorByte * bytes * instructions;
        }

        /// <summary>What a node costs as a loop of the engine, its loads and its store included.</summary>
        /// <param name="node">The node.</param>
        /// <param name="types">The nodes' dtypes.</param>
        /// <returns>Picoseconds per element.</returns>
        internal static int ByEngine(NDExpr node, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            int bytes = DirectILKernelGenerator.GetTypeSize(types[node]);
            for (int k = 0; k < node.OperandCount; k++)
                if (types.TryGetValue(node.OperandAt(k), out var t))
                    bytes += DirectILKernelGenerator.GetTypeSize(t);
            bool simple = node is CastNode or ComparisonNode or WhereNode or MinMaxNode or ClipNode or UnaryNode { Op: UnaryOp.Real or UnaryOp.Imag }
                          || types[node] == NPTypeCode.Complex && node is BinaryNode { Op: BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply };
            return (simple ? 20 : 400) + VectorByte * bytes;
        }
    }
}
