using System;
using System.Collections.Generic;
using System.Text;

// =============================================================================
// NDExpr.EqualNodes.cs — a part that is written twice is computed once
// =============================================================================
//
// np.exp(x) / (1 + np.exp(x)) calls np.exp twice, and so did the fused loop; whoever sees it writes e = np.exp(x) first. An
// expression often has no such place: the repetition is inside NDExpr.Gelu, or two functions of the caller each build
// (a - b). Binding a program merges equal parts into one node, which from then on is a shared node like any other
// (NDExpr.SharedNodes.cs): computed at its first reader, kept in a local, evaluated once where a statement or a text function
// needs it as an array.
//
// WHAT IS EQUAL. The same operation with the same settings over equal operands: the text a node writes into the kernel's cache
// key, with its operands named by number. Two nodes with one text compute the same bits, because that is what lets two kernels
// share the key.
//
// WHAT IS NOT MERGED
//   • a part that calls a delegate: f(x) - f(x) calls f twice, and f may be a random source;
//   • literals: each reader types its own (NDExpr.Nodes.cs);
//   • parts in different branches. An element-by-element kernel computes one branch of a where for each element, so a part
//     of the first branch and an equal one of the second are never both computed; merged, the value would be needed before the
//     branch, for every element. A part is merged into an equal one only where that one is computed anyway: in the same block
//     of code or in one around it. A reduction and any other statement of its own is computed before the kernel starts, in
//     whatever branch it is written, so equal ones are always one.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    public sealed partial class NDExprProgram
    {
        /// <summary>
        ///     Finds the parts of an expression that are written several times and leaves one node of each.
        /// </summary>
        private sealed class NDExprEqualNodes
        {
            /// <summary>The nodes of one number: equal parts, in the order they were met.</summary>
            private readonly List<List<NDExpr>> _equal = new();

            /// <summary>Per node, its number: equal parts have one. An operand has a smaller number than what reads it.</summary>
            private readonly NDExprNodeMap<int> _numbers = new();

            /// <summary>Per node, the block that holds all its readers met so far.</summary>
            private readonly NDExprNodeMap<NDExprSharedNodes.Block> _blocks = new();

            /// <summary>Per node that is given up, the equal one that takes its place.</summary>
            private readonly NDExprNodeMap<NDExpr> _instead = new();

            /// <summary>The body of the kernel, around every branch.</summary>
            private readonly NDExprSharedNodes.Block _body = new(null, null);

            /// <summary>Only <see cref="Merge"/> makes one.</summary>
            private NDExprEqualNodes()
            {
            }

            /// <summary>Merges the equal parts of an expression.</summary>
            /// <param name="root">The expression, bound.</param>
            /// <returns>The expression with one node for each part, or <paramref name="root"/> when nothing in it is written
            ///     twice.</returns>
            /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
            /// (<see cref="NDExprStack"/>).</exception>
            public static NDExpr Merge(NDExpr root)
            {
                var order = NDExprSharedNodes.OperandsFirst(root, out _);
                var equal = new NDExprEqualNodes();
                if (!equal.Number(order))
                    return root;
                equal.Choose(root);
                if (equal._instead.Count == 0)
                    return root;
                var context = new NDExprBindContext();
                context.NodeInstead = node => equal._instead.TryGet(node, out var same) ? same.BindArrays(context) : null;
                return root.BindArrays(context);
            }

            /// <summary>Gives every node its number.</summary>
            /// <param name="order">The nodes, each after its operands.</param>
            /// <returns>Whether two nodes got the same one.</returns>
            private bool Number(List<NDExpr> order)
            {
                var known = new Dictionary<string, int>(StringComparer.Ordinal);
                var text = new StringBuilder();
                var signature = new NDExprSignature(text, _numbers);
                bool any = false;
                foreach (var node in order)
                {
                    int number = _equal.Count;
                    if (!node.Holds(NDExprContent.Call))
                    {
                        text.Clear();
                        node.WriteNode(text, signature);
                        // a == b and Equal(a, b) have one kernel, and two answers for text beside numbers. A test for nonzero that a
                        // reduction asks of its operand (np.count_nonzero) is not the caller's own x != 0 (np.sum of it).
                        if (node is ComparisonNode { AnswersWithoutLoop: true })
                            text.Append("op");
                        else if (node is ComparisonNode { IsTruthTest: true })
                            text.Append("truth");
                        if (!known.TryAdd(text.ToString(), number))
                        {
                            number = known[text.ToString()];
                            any = true;
                        }
                    }

                    if (number == _equal.Count)
                        _equal.Add(new List<NDExpr>(1));
                    _equal[number].Add(node);
                    _numbers.Set(node, number);
                }

                return any;
            }

            /// <summary>Decides for each number which nodes stay, readers before what they read: a node that is given up reads nothing
            ///     any more, so an operand only it had is gone with it.</summary>
            /// <param name="root">The expression.</param>
            private void Choose(NDExpr root)
            {
                _blocks.Set(root, _body);
                var stay = new List<(NDExpr Node, NDExprSharedNodes.Block Block)>();
                for (int number = _equal.Count - 1; number >= 0; number--)
                {
                    stay.Clear();
                    foreach (var node in _equal[number])
                        if (_blocks.TryGet(node, out var block))
                            stay.Add((node, block));
                    if (stay.Count > 1)
                    {
                        // The outermost first: only an equal part that is computed in a block around a node's own can take its place.
                        stay.Sort((a, b) => a.Block.Depth.CompareTo(b.Block.Depth));
                        for (int i = 1; i < stay.Count; i++)
                            for (int k = 0; k < i; k++)
                                if (ReferenceEquals(NDExprSharedNodes.Block.Around(stay[k].Block, stay[i].Block), stay[k].Block))
                                {
                                    _instead.Set(stay[i].Node, stay[k].Node);
                                    stay.RemoveAt(i--);
                                    break;
                                }
                    }

                    foreach (var (node, block) in stay)
                        ReadOperands(node, block);
                }
            }

            /// <summary>Records a node as a reader of its operands.</summary>
            /// <param name="node">The node.</param>
            /// <param name="block">The block it is computed in.</param>
            private void ReadOperands(NDExpr node, NDExprSharedNodes.Block block)
            {
                // np.select becomes a chain of wheres: each condition after the first, and everything behind it, is in the other
                // branch of the where before.
                int conditions = node is SelectNode ? node.OperandCount / 2 : node is WhereNode ? 1 : 0;
                var around = block;
                var branches = new List<NDExprSharedNodes.Block>();
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var from = block;
                    if (conditions > 0 && k < conditions)
                    {
                        from = around;
                        branches.Add(new NDExprSharedNodes.Block(around, null));
                        around = new NDExprSharedNodes.Block(around, null);
                    }
                    else if (conditions > 0)
                        from = k - conditions < conditions ? branches[k - conditions] : around;

                    var operand = node.OperandAt(k);
                    if (operand is ReduceNode or WeightedAverageNode or ArrayFunctionNode)
                        from = _body;
                    if (!operand.IsLeaf && !_blocks.TryAdd(operand, from, out var known))
                        _blocks.Set(operand, NDExprSharedNodes.Block.Around(known, from));
                }
            }
        }
    }
}
