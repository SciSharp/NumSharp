using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration.Differentiation;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    /// <summary>
    /// Build reverse-mode derivatives of a real expression in the order of <paramref name="wrt"/>.
    /// For an array output this differentiates the sum of its elements. Use <see cref="Vjp"/> for a weighted sum.
    /// </summary>
    /// <remarks>
    /// The returned expressions share nodes with the forward computation. Evaluate them together to reuse shared
    /// values. Reuse the graph when array contents change. Rebuild it if shapes change.
    /// Variables are identified by array reference, or by node identity for an intermediate. An unused variable
    /// receives zero. A separate alias of a variable, an unbound positional input or an unsupported operation
    /// on the path raises an exception. For views, use a graph operation such as Take on the tracked variable.
    /// </remarks>
    /// <param name="loss">Expression whose derivative is required.</param>
    /// <param name="wrt">Real floating-point variables or intermediate nodes.</param>
    /// <returns>One expression per variable with that variable's shape and dtype.</returns>
    public static NDExpr[] Gradient(NDExpr loss, params NDExpr[] wrt)
        => Differentiate(loss, null, wrt);

    /// <summary>
    /// Build the same derivatives as <see cref="Gradient"/> and evaluate them together. This is
    /// an expression operation. No eager operations are recorded and no gradient state accumulates
    /// between calls. For repeated execution, build the derivative expressions once with Gradient.
    /// </summary>
    /// <param name="wrt">The embedded variables or intermediate expressions, in result order.</param>
    /// <returns>One gradient array per variable. The caller owns the returned arrays.</returns>
    public NDArray[] Backward(params NDExpr[] wrt)
        => NDExprOverSubclass.Evaluate(Gradient(this, wrt), null, null);

    /// <summary>Build the vector-Jacobian product for a seed of exactly the output shape.</summary>
    /// <param name="output">The expression to differentiate.</param>
    /// <param name="seed">The incoming derivative at the output.</param>
    /// <param name="wrt">Variables or intermediate nodes.</param>
    /// <returns>The derivatives weighted by the seed.</returns>
    public static NDExpr[] Vjp(NDExpr output, NDExpr seed, params NDExpr[] wrt)
    {
        ArgumentNullException.ThrowIfNull(seed);
        return Differentiate(output, seed, wrt);
    }

    private static NDExpr[] Differentiate(NDExpr loss, NDExpr seed, NDExpr[] wrt)
    {
        ArgumentNullException.ThrowIfNull(loss);
        ArgumentNullException.ThrowIfNull(wrt);
        if (wrt.Length == 0)
            throw new ArgumentException("At least one differentiation variable is required.", nameof(wrt));
        if (loss.Holds(NDExprContent.Input) || seed?.Holds(NDExprContent.Input) == true)
            throw new NotSupportedException("Gradients require embedded arrays with known shapes and dtypes.");
        bool identity = false;
        foreach (var variable in wrt)
        {
            ArgumentNullException.ThrowIfNull(variable, nameof(wrt));
            if (variable is ConstNode || variable.Holds(NDExprContent.Input))
                throw new ArgumentException("Use an embedded array or an intermediate expression as a variable.", nameof(wrt));
            if (loss is ArrayNode leaf && variable is ArrayNode input && ReferenceEquals(leaf.Array, input.Array))
                identity = true;
        }
        if (loss is ArrayNode && !identity)
            throw new ArgumentException("The loss is an array with no recorded operations. Build the loss as an NDExpr before evaluating it.", nameof(loss));
        return NDExprStack.WithRoom(() => new Reverse(loss, null, null).Run(seed, wrt, isPartial: false));
    }

    /// <summary>Return an identity node that stops the reverse pass along this edge only.</summary>
    public static NDExpr StopGradient(NDExpr x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return CustomGradient(x);
    }

    internal sealed record GradientRule(NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution);
    private static readonly ConditionalWeakTable<NDExpr, GradientRule[]> Derivatives = new();

    // Keep the forward node immutable. The identity carries the rule so unrelated readers of value are unaffected.
    internal static NDExpr CustomGradient(NDExpr value,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
        => WithGradient(Positive(value), rules);

    // Only for a newly built, unpublished node. Combinators keep their forward formula and kernels.
    private static NDExpr WithGradient(NDExpr node,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
    {
        Derivatives.Add(node, Array.ConvertAll(rules, rule => new GradientRule(rule.Input, rule.Contribution)));
        return node;
    }

    internal static bool TryGradientRules(NDExpr node, out GradientRule[] rules)
        => Derivatives.TryGetValue(node, out rules);

    // Whole-array nodes needed by the reverse rules. Public np.* overloads have their own
    // signature, rank, axis and subclass contracts. Keep these narrower helpers internal.
    /// <summary>Matrix product of rank-two or batched operands, with optional last-axis swaps.</summary>
    internal static NDExpr MatMul(NDExpr a, NDExpr b, bool transposeA = false, bool transposeB = false)
        => new ArrayFunctionNode(new Differentiation.MatMul(transposeA, transposeB), a, b);

    /// <summary>Reshape an expression in C order. All dimensions must be specified.</summary>
    internal static NDExpr Reshape(NDExpr x, params long[] dims)
        => new ArrayFunctionNode(new Differentiation.Reshape(dims), x);

    /// <summary>Permute the axes of an expression using an explicit permutation of nonnegative axes.</summary>
    internal static NDExpr Transpose(NDExpr x, params int[] axes)
        => new ArrayFunctionNode(new Differentiation.Transpose(axes), x);

    /// <summary>Broadcast an expression to the given shape.</summary>
    internal static NDExpr BroadcastTo(NDExpr x, params long[] dims)
        => new ArrayFunctionNode(new Differentiation.BroadcastTo(dims), x);

    internal static NDExpr Flip(NDExpr x, int axis) => new ArrayFunctionNode(new Differentiation.Flip(axis), x);

    /// <summary>Read an in-bounds, unit-stride slice, using a nonnegative axis, start and exclusive stop.</summary>
    internal static NDExpr Slice(NDExpr x, int axis, long start, long stop)
        => new ArrayFunctionNode(new SliceOf(axis, start, stop), x);

    /// <summary>Concatenate expressions along a nonnegative axis.</summary>
    internal static NDExpr Concatenate(int axis, params NDExpr[] parts)
        => new ArrayFunctionNode(new Concat(axis), (NDExpr[])parts.Clone());

    internal static NDExpr Pick(NDExpr x, NDExpr at) => new ArrayFunctionNode(Differentiation.Pick.Instance, x, at);
}
