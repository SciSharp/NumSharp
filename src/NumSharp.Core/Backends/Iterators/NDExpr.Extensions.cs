using System;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    /// <summary>
    /// Define a new expression type in terms of an existing graph. Construct the definition once,
    /// without evaluating it. Its inputs, dtype rules, sharing and compiled kernels are preserved.
    /// </summary>
    /// <param name="definition">The forward expression, also available as operand zero.</param>
    /// <exception cref="ArgumentNullException"><paramref name="definition"/> is null.</exception>
    /// <example>
    /// <code>
    /// public sealed class SquaredNorm(NDExpr x) : NDExpr(NDExpr.Sum(NDExpr.Square(x))) { }
    /// </code>
    /// </example>
    protected NDExpr(NDExpr definition) : this(definition, null) { }

    /// <summary>Makes a node that computes nothing itself.</summary>
    /// <param name="definition">What an evaluation runs in its place.</param>
    /// <param name="rules">Its reverse rules, not copied; null for the one that asks <see cref="PropagateGradient"/>.</param>
    /// <exception cref="ArgumentNullException"><paramref name="definition"/> is null.</exception>
    private NDExpr(NDExpr definition, GradientRule[] rules) : this()
    {
        Reads(definition, nameof(definition));
        Is(NDExprContent.Extension);
        _asFirst = new Extended(definition);
        // Register the edge on this instance only. The callback runs during differentiation,
        // after construction and after all readers have contributed to the incoming gradient.
        Derivatives.Add(this, rules ?? [new GradientRule(definition, (upstream, _) => PropagateGradient(upstream))]);
    }

    /// <summary>What a node with a definition has beside the fields of every node. It lies where the others have
    /// <see cref="_asFirst"/>, so that ordinary nodes keep their size.</summary>
    /// <param name="definition">What an evaluation runs in the node's place.</param>
    /// <remarks>The node holds it. A weak table from the nodes to their definitions would do as well, but the garbage collector
    /// follows a chain through such a table one link per pass: over a graph of 4,000 layers in classes of the caller's a full
    /// collection took 5 s.</remarks>
    private sealed class Extended(NDExpr definition)
    {
        /// <summary>What an evaluation runs in the node's place.</summary>
        public readonly NDExpr Definition = definition;

        /// <summary>What <see cref="_asFirst"/> is for any other node.</summary>
        public object AsFirst;
    }

    /// <summary>Whether this node computes nothing itself. In a program, and in every walk that looks for one, what reads the node
    /// reads its <see cref="Definition"/>. (A node above such a node holds an extension too, and has no definition.)</summary>
    internal bool HasDefinition => Holds(NDExprContent.Extension) && _asFirst is Extended;

    /// <summary>The graph passed to the protected constructor. It remains symbolic.</summary>
    /// <exception cref="InvalidOperationException">Internal: the node is one of NumSharp's own, which have none.</exception>
    protected NDExpr Definition => _asFirst is Extended own
        ? own.Definition : throw new InvalidOperationException("Only a derived expression has a definition.");

    /// <summary>
    /// Pass the incoming gradient to <see cref="Definition"/>. The default preserves the chain
    /// rule. Override this for a gradient transform such as reversal or scaling on this edge.
    /// The reverse pass still differentiates the definition itself. Use <see cref="CustomGradient"/>
    /// in the definition for independent rules for several inputs.
    /// </summary>
    /// <param name="upstream">The incoming gradient, in the shape of the definition. For a definition that reads
    /// <see cref="Prev"/> it is that of one step of the <see cref="Scan"/>.</param>
    /// <returns>A symbolic contribution to the definition, or null to stop this path.</returns>
    protected virtual NDExpr PropagateGradient(NDExpr upstream) => upstream;

    // Only roots that hold an extension and are printed, compiled for dtypes or evaluated over a class of arrays need an entry.
    // A cached graph may hold arrays and delegates, so its lifetime follows its root.
    private static readonly ConditionalWeakTable<NDExpr, NDExpr> ExpandedDefinitions = new();

    /// <summary>Carries the reverse rules of this node over to its numbered twin in the step of a scan, or from there back to
    /// the arrays. They stay on a separate node, so that expanding the step for the program cache drops the original
    /// closures.</summary>
    /// <param name="body">The twin.</param>
    /// <param name="rules">This node's rules.</param>
    /// <param name="numbered">The twins of the nodes so far. It is complete when a rule is first called.</param>
    /// <param name="stepLeaf">The twin of a leaf, or null for one that stays as it is.</param>
    /// <returns>A node with the value of <paramref name="body"/> and the rules.</returns>
    /// <remarks>An input without a twin is one that the step does not read, an array that a delegate has captured for example.
    /// It stays the caller's own node, and the pass over the arrays takes its gradient
    /// (<see cref="ReversePass"/>).</remarks>
    private NDExpr BindScanGradient(NDExpr body, GradientRule[] rules, NDExprNodeMap<NDExpr> numbered,
        Func<NDExpr, NDExpr> stepLeaf)
    {
        // The inputs of a rule are already numbered when we finish its forward node. A callback
        // can also refer to Definition, its output, or other nodes of the original step. Rewrite
        // its result only when differentiating, using the completed map and fresh pass-local state.
        NDExpr StepNode(NDExpr original) => numbered.TryGet(original, out var step) ? step : null;

        GradientRule BindRule(GradientRule rule)
        {
            var input = rule.Input;
            var mapped = input.IsLeaf ? stepLeaf(input) : StepNode(input);
            return new GradientRule(mapped ?? input, (upstream, _) =>
            {
                var contribution = rule.Contribution(upstream, this);
                if (contribution is null || ReferenceEquals(contribution, upstream))
                    return contribution;
                return NDExprStack.WithRoom(() =>
                {
                    var context = new NDExprBindContext
                    {
                        KeepsLeaves = true,
                        NodeInstead = StepNode,
                        LeafRewrite = stepLeaf,
                        ScanLeaf = stepLeaf
                    };
                    // The incoming gradient has its place in the step already. Walking through it for every rule would
                    // take quadratic time in a step with a rule on each of its layers.
                    if (!upstream.IsLeaf)
                        context.Rebuilt.Set(upstream, upstream);
                    return contribution.BindArrays(context);
                });
            }, rule.TakesAnyShape);
        }

        return new RuledNode(body, Array.ConvertAll(rules, BindRule));
    }

    /// <summary>The expression without the nodes that have a definition: each of them replaced by that. For whoever asks a node what
    /// it is, as printing does. An evaluation does not need it, since the walks to its program go through such nodes.</summary>
    /// <returns>The expression, made once for each root; this node itself when it holds no such node.</returns>
    /// <remarks>Keep the original graph for inspection and reverse mode. The definition graph has no identity operations, so a
    /// wrapper around a reduction, text value or weak literal still behaves exactly like the original. One binding context
    /// preserves shared subgraphs.</remarks>
    /// <exception cref="Exception">What copying the graph raises: nothing of its own.</exception>
    internal NDExpr ExpandExtensions() => Holds(NDExprContent.Extension)
        ? ExpandedDefinitions.GetValue(this, static root => NDExprStack.WithRoom(() =>
            root.BindArrays(new NDExprBindContext { KeepsLeaves = true })))
        : this;
}
