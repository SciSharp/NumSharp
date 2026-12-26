using System;
using System.Runtime.CompilerServices;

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
        // A reverse rule may itself reuse the caller's argument array. Validation, reachability
        // and the final result order must all see the same variables.
        wrt = (NDExpr[])wrt.Clone();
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
        // A reverse callback may start another pass, even on this same graph. At the runtime
        // stack limit stop here: retrying the callback on a different thread could deadlock.
        NDExprStack.Descend();
        return new ReversePass(loss, null, null).Run(seed, wrt, isPartial: false);
    }

    /// <summary>Return an identity node that stops the reverse pass along this edge only.</summary>
    public static NDExpr StopGradient(NDExpr x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return CustomGradient(x);
    }

    private sealed record GradientRule(NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution);
    private static readonly ConditionalWeakTable<NDExpr, GradientRule[]> Derivatives = new();

    /// <summary>
    /// Give a new expression the value of <paramref name="value"/> and a custom reverse rule for each input.
    /// Other uses of the original value keep their original derivatives.
    /// </summary>
    /// <param name="value">The forward expression.</param>
    /// <param name="rules">Each input is an array or intermediate in the forward expression. Its callback
    /// receives the upstream gradient and the new output node and returns that input's contribution.
    /// Omitted inputs receive no contribution through this node. An empty list stops differentiation.</param>
    /// <returns>A separate node with the specified reverse rules.</returns>
    public static NDExpr CustomGradient(NDExpr value,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
    {
        ArgumentNullException.ThrowIfNull(value);
        ArgumentNullException.ThrowIfNull(rules);
        return WithGradient(Positive(value), rules);
    }

    // Only for a newly built, unpublished node. Combinators keep their forward formula and kernels.
    private static NDExpr WithGradient(NDExpr node,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
    {
        // Validate exactly the pair we store. The caller can reuse the rules array.
        Derivatives.Add(node, Array.ConvertAll(rules, static rule =>
        {
            var (input, contribution) = rule;
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(contribution);
            return new GradientRule(input, contribution);
        }));
        return node;
    }

    /// <summary>Multiply two matrices or batches of matrices. The transpose flags swap the last two axes.</summary>
    public static NDExpr MatMul(NDExpr a, NDExpr b, bool transposeA = false, bool transposeB = false)
        => new ArrayFunctionNode(new MatMulFunction(transposeA, transposeB), a, b);

    /// <summary>Reshape in C order. Supply every dimension explicitly, or none for a scalar.</summary>
    public static NDExpr Reshape(NDExpr x, params long[] dims)
        => new ArrayFunctionNode(new ReshapeFunction(CheckedDimensions(dims)), x);

    /// <summary>Permute the axes using an explicit permutation of nonnegative axis numbers.</summary>
    public static NDExpr Transpose(NDExpr x, params int[] axes)
    {
        ArgumentNullException.ThrowIfNull(axes);
        axes = (int[])axes.Clone();
        for (int i = 0; i < axes.Length; i++)
        {
            if ((uint)axes[i] >= (uint)axes.Length)
                throw new ArgumentOutOfRangeException(nameof(axes), "Expected a permutation of the input axes.");
            if (axes.AsSpan(0, i).Contains(axes[i]))
                throw new ValueError("repeated axis in transpose");
        }
        return new ArrayFunctionNode(new TransposeFunction(axes), x);
    }

    /// <summary>Broadcast an expression to an explicit shape.</summary>
    public static NDExpr BroadcastTo(NDExpr x, params long[] dims)
        => new ArrayFunctionNode(new BroadcastToFunction(CheckedDimensions(dims)), x);

    // Validate, key and execute with one private copy, including when an argument array is reused.
    private static long[] CheckedDimensions(long[] dims)
    {
        ArgumentNullException.ThrowIfNull(dims);
        dims = (long[])dims.Clone();
        foreach (long dim in dims)
            ArgumentOutOfRangeException.ThrowIfNegative(dim, nameof(dims));
        return dims;
    }

    /// <summary>Reverse the elements along one axis. Negative axes count from the end.</summary>
    public static NDExpr Flip(NDExpr x, int axis) => new ArrayFunctionNode(new FlipFunction(axis), x);

    /// <summary>Read a unit-stride slice on a nonnegative axis. Both bounds must be in range and the stop is exclusive.</summary>
    public static NDExpr Slice(NDExpr x, int axis, long start, long stop)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(axis);
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        ArgumentOutOfRangeException.ThrowIfLessThan(stop, start);
        return new ArrayFunctionNode(new SliceFunction(axis, start, stop), x);
    }

    /// <summary>Join one or more expressions along a nonnegative axis.</summary>
    public static NDExpr Concatenate(int axis, params NDExpr[] parts)
    {
        ArgumentNullException.ThrowIfNull(parts);
        ArgumentOutOfRangeException.ThrowIfNegative(axis);
        if (parts.Length == 0)
            throw new ValueError("need at least one array to concatenate");
        return new ArrayFunctionNode(new ConcatFunction(axis), (NDExpr[])parts.Clone());
    }

    /// <summary>Gather indices along the last axis. The indices and data must have matching leading dimensions.</summary>
    public static NDExpr Pick(NDExpr x, NDExpr at) => new ArrayFunctionNode(PickFunction.Instance, x, at);
}
