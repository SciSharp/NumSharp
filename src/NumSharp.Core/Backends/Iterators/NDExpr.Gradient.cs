using System;
using System.Collections.Generic;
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
    /// A <see cref="Shift"/> without a fill is differentiated over the slices that an evaluation reads, so an
    /// element that no place of the result reads receives zero.
    /// </remarks>
    /// <param name="loss">Expression whose derivative is required.</param>
    /// <param name="wrt">Real floating-point variables or intermediate nodes.</param>
    /// <returns>One expression per variable with that variable's shape and dtype.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="loss"/>, <paramref name="wrt"/> or a variable is
    /// null.</exception>
    /// <exception cref="ArgumentException">There is no variable, one of them is a number, a positional input, not
    /// floating-point or an intermediate that <paramref name="loss"/> does not read, or
    /// <paramref name="loss"/> is another array.</exception>
    /// <exception cref="NotSupportedException">A node on the path has no derivative here, or the expression reads
    /// positional inputs, a variable through another array over the same memory, or an np.matrix.</exception>
    public static NDExpr[] Gradient(NDExpr loss, params NDExpr[] wrt)
        => Differentiate(loss, null, wrt);

    /// <summary>
    /// Build the same derivatives as <see cref="Gradient"/> and evaluate them together. This is
    /// an expression operation. No eager operations are recorded and no gradient state accumulates
    /// between calls. For repeated execution, build the derivative expressions once with Gradient.
    /// </summary>
    /// <param name="wrt">The embedded variables or intermediate expressions, in result order.</param>
    /// <returns>One gradient array per variable. The caller owns the returned arrays.</returns>
    /// <exception cref="Exception">What <see cref="Gradient"/> and <c>np.evaluate</c> raise.</exception>
    public NDArray[] Backward(params NDExpr[] wrt)
        => NDExprOverSubclass.Evaluate(Gradient(this, wrt), null, null);

    /// <summary>Build the vector-Jacobian product for a seed of exactly the output shape.</summary>
    /// <param name="output">The expression to differentiate.</param>
    /// <param name="seed">The incoming derivative at the output.</param>
    /// <param name="wrt">Variables or intermediate nodes.</param>
    /// <returns>The derivatives weighted by the seed.</returns>
    /// <exception cref="ArgumentException"><paramref name="seed"/> does not have the shape of
    /// <paramref name="output"/>, or what <see cref="Gradient"/> says of its arguments.</exception>
    /// <exception cref="Exception">What else <see cref="Gradient"/> raises.</exception>
    public static NDExpr[] Vjp(NDExpr output, NDExpr seed, params NDExpr[] wrt)
    {
        ArgumentNullException.ThrowIfNull(seed);
        return Differentiate(output, seed, wrt);
    }

    /// <summary>Checks the arguments of the three functions above and runs the reverse pass.</summary>
    /// <param name="loss">The expression.</param>
    /// <param name="seed">The gradient of its result, or null for 1.</param>
    /// <param name="wrt">The variables.</param>
    /// <returns>A gradient per variable.</returns>
    /// <exception cref="Exception">See <see cref="Gradient"/> and <see cref="Vjp"/>.</exception>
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
        return new ReversePass(loss).Run(seed, wrt, isPartial: false);
    }

    /// <summary>
    /// Stop the reverse pass along this edge only: what reads the result gets the value of
    /// <paramref name="x"/>, and <paramref name="x"/> gets no gradient from there. Other uses of it keep theirs.
    /// </summary>
    /// <param name="x">An expression of any dtype, a condition among them. A number adapts its dtype to what it
    /// meets, as it does without this function.</param>
    /// <returns>A separate node. For a number the number itself, which has no gradient to stop.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
    public static NDExpr StopGradient(NDExpr x)
    {
        ArgumentNullException.ThrowIfNull(x);
        return x is ConstNode ? x : new RuledNode(x, Array.Empty<GradientRule>());
    }

    /// <summary>What a node hands back to one input.</summary>
    /// <param name="Input">What the gradient is of.</param>
    /// <param name="Contribution">Makes it from the node's gradient and the node; null for none.</param>
    /// <param name="TakesAnyShape">Whether the function computes element by element, so that one number may stand for
    /// a gradient whose elements are all the same. True for our own only.</param>
    private sealed record GradientRule(NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution, bool TakesAnyShape = false);

    /// <summary>The nodes with reverse rules of their own, which take the place of the ones for their kind.</summary>
    private static readonly ConditionalWeakTable<NDExpr, GradientRule[]> Derivatives = new();

    /// <summary>Whether this is an array under reverse rules of the caller's: a node of <see cref="CustomGradient"/>, or of
    /// a class of theirs. Such a rule may reduce the gradient, so a loop over elements cannot stand for it. (What is made
    /// of numbers is no array, and as one it would lose its adapting dtype.)</summary>
    internal bool HasRulesOfTheCaller
        => Holds(NDExprContent.Extension) && !IsOfNumbers
            && Derivatives.TryGetValue(this, out var rules) && Array.Exists(rules, static rule => !rule.TakesAnyShape);

    /// <summary>
    /// An expression under other reverse rules. It computes nothing: an evaluation runs the value in its place
    /// (<see cref="HasDefinition"/>), so conditions, text and the adapting dtype of a number come through as
    /// they are.
    /// </summary>
    /// <param name="value">The expression.</param>
    /// <param name="rules">The rules, not copied. None stops the gradient.</param>
    private sealed class RuledNode(NDExpr value, GradientRule[] rules) : NDExpr(value, rules);

    /// <summary>
    /// Give a new expression the value of <paramref name="value"/> and a custom reverse rule for each input.
    /// Other uses of the original value keep their original derivatives.
    /// </summary>
    /// <param name="value">The forward expression, of any dtype.</param>
    /// <param name="rules">
    /// <para>Each input is an array or a node of <paramref name="value"/>, the same object: an expression that is
    /// written a second time is another node. An array need not be read by <paramref name="value"/>, for a
    /// delegate in it may have captured it.</para>
    /// <para>The callback receives the gradient of the new node, in that node's shape, and the node itself, and
    /// returns that input's contribution. One that is larger than the input is summed to its shape. It runs once,
    /// when a gradient is built.</para>
    /// <para>Omitted inputs receive no contribution through this node. An empty list stops differentiation.</para>
    /// </param>
    /// <returns>A separate node with the specified reverse rules.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="value"/>, <paramref name="rules"/>, an input or a
    /// callback is null.</exception>
    /// <exception cref="ArgumentException">An input is an expression, or <see cref="Prev"/>, that
    /// <paramref name="value"/> does not read.</exception>
    /// <remarks>
    /// In the body of <see cref="Scan"/> the rules of a value that reads <see cref="Prev"/> belong to one step. The
    /// gradient and the values they refer to are those of that step, one number each: a rule can clip them, but
    /// cannot reduce them, and what the value reads whole (a <c>Sum(w)</c>) needs a rule of its own. A value that
    /// does not read <see cref="Prev"/> is there before the loop, and its rules get the gradient of all steps.
    /// </remarks>
    public static NDExpr CustomGradient(NDExpr value,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
    {
        ArgumentNullException.ThrowIfNull(value);
        ArgumentNullException.ThrowIfNull(rules);
        // Validate exactly the pairs we store. The caller can reuse the rules array.
        var own = RulesOf(rules, takeAnyShape: false);
        ThrowIfNotRead(value, own);
        return new RuledNode(value, own);
    }

    /// <summary>Puts rules on a node of our own that was just built and that nobody else has. It keeps its formula and
    /// its kernel.</summary>
    /// <param name="node">The node.</param>
    /// <param name="rules">The rules, for operands of the node. They compute element by element.</param>
    /// <returns><paramref name="node"/>.</returns>
    private static NDExpr WithGradient(NDExpr node,
        params (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules)
    {
        Derivatives.Add(node, RulesOf(rules, takeAnyShape: true));
        return node;
    }

    /// <summary>Copies and checks a list of rules.</summary>
    /// <param name="rules">The list.</param>
    /// <param name="takeAnyShape">See <see cref="GradientRule"/>.</param>
    /// <returns>A new array.</returns>
    /// <exception cref="ArgumentNullException">An input or a callback is null.</exception>
    private static GradientRule[] RulesOf((NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[] rules, bool takeAnyShape)
        => Array.ConvertAll(rules, rule =>
        {
            var (input, contribution) = rule;
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(contribution);
            return new GradientRule(input, contribution, takeAnyShape);
        });

    /// <summary>Refuses a rule for an expression that a value does not read. The reverse pass goes from node to node
    /// and would never come by that one, so its gradient would be zero without a word.</summary>
    /// <param name="value">The value.</param>
    /// <param name="rules">Its rules.</param>
    /// <exception cref="ArgumentException">There is such a rule.</exception>
    private static void ThrowIfNotRead(NDExpr value, GradientRule[] rules)
    {
        // An array is found wherever it is read, and a delegate in the value may have captured it.
        HashSet<NDExpr> missing = null;
        foreach (var rule in rules)
            if ((!rule.Input.IsLeaf || rule.Input is PrevNode) && !ReferenceEquals(rule.Input, value))
                (missing ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(rule.Input);
        if (missing is null)
            return;

        // The nearest nodes first. An input is nearly always an operand of the value or close to one, and the graph
        // below it may be as deep as a network.
        var met = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
        var next = new Queue<NDExpr>();
        next.Enqueue(value);
        while (next.TryDequeue(out var node))
            for (int i = 0; i < node.OperandCount; i++)
            {
                var operand = node.OperandAt(i);
                if (missing.Remove(operand) && missing.Count == 0)
                    return;
                if (!operand.IsLeaf && met.Add(operand))
                    next.Enqueue(operand);
            }

        foreach (var input in missing)
            throw new ArgumentException($"The value does not read {input}, the input of one of its rules, so the rule would never be asked. An expression that is written a second time is another node: keep it in a variable and use that for the value and for the rule.", nameof(rules));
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
