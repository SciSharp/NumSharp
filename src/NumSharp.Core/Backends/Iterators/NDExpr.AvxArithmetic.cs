using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    // On an AVX processor without AVX2 the runtime picks 128 bits for general
    // SIMD. An arithmetic tree over one real dtype can use all 256 bits. Its
    // ordinary 128-bit body still owns NaN selection, short runs and the tail.
    private DirectILKernelGenerator.AvxBatch? AvxArithmetic(
        IReadOnlyDictionary<NDExpr, NPTypeCode> types, NPTypeCode lane, NDExprParamPlan plan,
        LocalBuilder[]? parameters, NDExprLiteralLocals? literals)
    {
        if (DirectILKernelGenerator.VectorBits != 128 || !Avx.IsSupported || Avx2.IsSupported
            || lane is not (NPTypeCode.Single or NPTypeCode.Double) || this is not BinaryNode)
            return null;

        int inputs = plan.OperandCount + plan.ParamCount;
        foreach (var (node, type) in types)
        {
            // Unnumbered literals have special identity handling in BinaryNode.
            if (type != lane || node is not (InputNode or ConstNode { IsNumbered: true } or
                BinaryNode { Op: BinaryOp.Add or BinaryOp.Subtract or BinaryOp.Multiply or BinaryOp.Divide }))
                return null;
            if (node is ConstNode)
                inputs++;
        }

        var order = NDExprSharedNodes.OperandsFirst(this, out _);
        // Four independent chains hide the latency of successive operations and
        // fit the 16 AVX registers with at most three inputs and one running value
        // per chain. Keep wide trees, short formulas and 32-bit processes at one.
        int vectors = IntPtr.Size == 8 && inputs <= 3 && IsChain(order) ? 4 : 1;
        return new DirectILKernelGenerator.AvxBatch(vectors, Emit);

        void Emit(ILGenerator il, Action<int>[] load, LocalBuilder[] results)
        {
            NDExprCompileContext? scalar = null;
            var locals = new Dictionary<NDExpr, LocalBuilder[]>(ReferenceEqualityComparer.Instance);
            foreach (BinaryNode node in order)
            {
                var values = ReferenceEquals(node, this) ? results : new LocalBuilder[results.Length];
                // Schedule one operation across independent vectors before emitting
                // the next dependent operation. The order within each lane stays exact.
                for (int j = 0; j < values.Length; j++)
                {
                    Read(node.OperandAt(0), j);
                    Read(node.OperandAt(1), j);
                    DirectILKernelGenerator.EmitVectorOperationAt(il, node.Op, lane, 256);
                    il.Emit(OpCodes.Stloc, values[j] ??= il.DeclareLocal(results[0].LocalType));
                }
                locals.Add(node, values);
            }

            void Read(NDExpr operand, int j)
            {
                if (operand is InputNode input)
                {
                    int slot = plan.Slots?[input.Index] ?? input.Index;
                    if (slot >= 0)
                    {
                        load[j](slot);
                        return;
                    }
                    il.Emit(OpCodes.Ldloc, parameters![plan.ParamIndex![input.Index]]);
                }
                else if (operand is ConstNode literal)
                {
                    literal.EmitScalar(il, scalar ??= new NDExprCompileContext(plan.OperandTypes, lane, Array.Empty<LocalBuilder>(),
                        false, types, lane, null, null, null) { Literals = literals });
                }
                else
                {
                    il.Emit(OpCodes.Ldloc, locals[operand][j]);
                    return;
                }
                DirectILKernelGenerator.EmitVectorCreateAt(il, lane, 256);
            }
        }

        static bool IsChain(List<NDExpr> nodes)
        {
            if (nodes.Count is < 8 or > 20)
                return false;
            for (int k = 1; k < nodes.Count; k++)
            {
                var a = nodes[k].OperandAt(0);
                var b = nodes[k].OperandAt(1);
                if (!(ReferenceEquals(a, nodes[k - 1]) && b.IsLeaf || ReferenceEquals(b, nodes[k - 1]) && a.IsLeaf))
                    return false;
            }
            return true;
        }
    }
}
