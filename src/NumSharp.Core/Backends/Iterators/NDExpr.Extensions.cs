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

    private NDExpr(NDExpr definition, GradientRule[] rules) : this()
    {
        Reads(definition, nameof(definition));
        Is(NDExprContent.Extension);
        Definitions.Add(this, definition);
        // Register the edge on this instance only. The callback runs during differentiation,
        // after construction and after all readers have contributed to the incoming gradient.
        Derivatives.Add(this, rules ?? [new GradientRule(definition, (upstream, _) => PropagateGradient(upstream))]);
    }

    /// <summary>The graph passed to the protected constructor. It remains symbolic.</summary>
    protected NDExpr Definition => Definitions.TryGetValue(this, out var body)
        ? body : throw new InvalidOperationException("Only a derived expression has a definition.");

    /// <summary>
    /// Pass the incoming gradient to <see cref="Definition"/>. The default preserves the chain
    /// rule. Override this for a gradient transform such as reversal or scaling on this edge.
    /// The reverse pass still differentiates the definition itself. Use <see cref="CustomGradient"/>
    /// in the definition for independent rules for several inputs.
    /// </summary>
    /// <param name="upstream">The incoming gradient, possibly a broadcastable scalar.</param>
    /// <returns>A symbolic contribution to the definition, or null to stop this path.</returns>
    protected virtual NDExpr PropagateGradient(NDExpr upstream) => upstream;

    // Ordinary nodes keep their existing size. Only extensions and roots containing them need
    // these entries. A cached graph may hold arrays and delegates, so its lifetime follows its root.
    private static readonly ConditionalWeakTable<NDExpr, NDExpr> Definitions = new();
    private static readonly ConditionalWeakTable<NDExpr, NDExpr> ExpandedDefinitions = new();

    // A scan replaces its arrays and Prev with numbered scalar inputs. Keep reverse rules on
    // a separate node so expanding the step for the program cache drops the original closures.
    private sealed class ScanDefinition(NDExpr body, GradientRule[] rules) : NDExpr(body, rules) { }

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
                return NDExprStack.WithRoom(() => contribution.BindArrays(new NDExprBindContext
                {
                    KeepsLeaves = true,
                    NodeInstead = StepNode,
                    LeafRewrite = stepLeaf,
                    ScanLeaf = stepLeaf
                }));
            });
        }

        return new ScanDefinition(body, Array.ConvertAll(rules, BindRule));
    }

    // Keep the original graph for inspection and reverse mode. Compile the definition graph,
    // with no identity operations, so a wrapper around a reduction, text value or weak literal
    // still behaves exactly like the original. One binding context preserves shared subgraphs.
    internal NDExpr ExpandExtensions() => Holds(NDExprContent.Extension)
        ? ExpandedDefinitions.GetValue(this, static root => NDExprStack.WithRoom(() =>
            root.BindArrays(new NDExprBindContext { KeepsLeaves = true })))
        : this;
}
