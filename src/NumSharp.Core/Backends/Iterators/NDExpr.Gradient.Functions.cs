using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;

namespace NumSharp.Backends.Iteration.Differentiation;

/// <summary>What these functions share: a text for the printed formula, NumPy's names where NumPy has the function.</summary>
internal abstract class Op : NDExprArrayFunction
{
    /// <summary>Stores the name and the settings that tell two calls apart.</summary>
    /// <param name="name">The function's name on <c>np</c>.</param>
    /// <param name="settings">Its settings as text.</param>
    protected Op(string name, string settings) : base(name, settings)
    {
    }

    /// <summary>The keywords behind the operands in the printed formula, or null.</summary>
    protected virtual string Keywords => null;

    /// <inheritdoc/>
    internal sealed override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
        => Compute(engine, operands);

    /// <summary>The function.</summary>
    /// <param name="engine">The operands' engine.</param>
    /// <param name="operands">The operands, evaluated.</param>
    /// <returns>A new array, or a view of an operand.</returns>
    protected abstract NDArray Compute(TensorEngine engine, NDArray[] operands);

    /// <inheritdoc/>
    internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
    {
        var type = operands[0].Own;
        for (int i = 1; i < operands.Length; i++)
            type = DTypePromotion.PromoteTypes(type, operands[i].Own);
        return type;
    }

    /// <inheritdoc/>
    internal override void Write(NDExprFormula formula, NDExpr[] operands)
    {
        formula.Write("np." + Name + "(");
        for (int i = 0; i < operands.Length; i++)
        {
            if (i > 0)
                formula.Write(", ");
            formula.Alone(operands[i]);
        }

        formula.Write(Keywords is { } keywords ? ", " + keywords + ")" : ")");
    }

    /// <summary>Dimensions as NumPy prints a tuple, for keys and formulas.</summary>
    /// <param name="dims">The dimensions.</param>
    /// <returns>For example <c>(2, 3)</c>.</returns>
    internal static string Tuple(IReadOnlyCollection<long> dims) => "(" + string.Join(", ", dims.Select(d => d.ToString(CultureInfo.InvariantCulture))) + (dims.Count == 1 ? ",)" : ")");
}

/// <summary><c>np.matmul</c>, either operand transposed in its last two axes: the gradient of a product needs both, and a view of its own for
///     each would be a statement more.</summary>
internal sealed class MatMul : Op
{
    /// <summary>Whether the first operand is transposed.</summary>
    internal readonly bool TransposeA;

    /// <summary>Whether the second operand is transposed.</summary>
    internal readonly bool TransposeB;

    /// <summary>Stores the settings.</summary>
    /// <param name="transposeA">Whether the first operand is transposed.</param>
    /// <param name="transposeB">Whether the second operand is transposed.</param>
    internal MatMul(bool transposeA, bool transposeB) : base("matmul", $"{transposeA},{transposeB}") => (TransposeA, TransposeB) = (transposeA, transposeB);

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = default;
        long[] a = Turned(operands[0].dimensions, TransposeA), b = Turned(operands[1].dimensions, TransposeB);
        if (a.Length < 2 || b.Length < 2 || a[^1] != b[^2] || !DefaultEngine.TryBroadcast(new[] { new Shape(a[..^2], copy: false), new Shape(b[..^2], copy: false) }, out var batch))
            return false;
        result = new Shape(batch.dimensions.Concat(new[] { a[^2], b[^1] }).ToArray(), copy: false);
        return true;
    }

    /// <summary>Dimensions with the last two exchanged.</summary>
    /// <param name="dims">The dimensions.</param>
    /// <param name="turned">Whether to exchange them.</param>
    /// <returns>A new array, or <paramref name="dims"/>.</returns>
    private static long[] Turned(long[] dims, bool turned) => turned && dims.Length > 1 ? dims[..^2].Concat(new[] { dims[^1], dims[^2] }).ToArray() : dims;

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
    {
        var a = operands[0];
        var b = operands[1];
        if (a.ndim < 2 || b.ndim < 2)
            throw new NotSupportedException("NDExpr.MatMul requires two matrices or batches of matrices.");
        using var left = TransposeA ? engine.SwapAxes(a, -1, -2) : null;
        using var right = TransposeB ? engine.SwapAxes(b, -1, -2) : null;
        return engine.Matmul(left ?? a, right ?? b);
    }

    /// <inheritdoc/>
    internal override void Write(NDExprFormula formula, NDExpr[] operands)
    {
        formula.Write("np.matmul(");
        formula.Alone(operands[0]);
        formula.Write(TransposeA ? ".swapaxes(-1, -2), " : ", ");
        formula.Alone(operands[1]);
        formula.Write(TransposeB ? ".swapaxes(-1, -2))" : ")");
    }
}

/// <summary><c>np.reshape</c>: a view, or a copy of an operand that does not lie in one piece.</summary>
internal sealed class Reshape : Op
{
    private readonly long[] _dims;

    /// <summary>Stores the shape.</summary>
    /// <param name="dims">The dimensions, all known.</param>
    internal Reshape(long[] dims) : base("reshape", Tuple(dims)) => _dims = (long[])dims.Clone();

    /// <inheritdoc/>
    protected override string Keywords => Tuple(_dims);

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = new Shape(_dims, copy: false);
        return result.size == operands[0].size;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => operands[0].reshape(new Shape(_dims, copy: false));
}

/// <summary><c>np.transpose</c>: a view.</summary>
internal sealed class Transpose : Op
{
    /// <summary>The operand's axis behind each axis of the result.</summary>
    internal readonly int[] Axes;

    /// <summary>Stores the order.</summary>
    /// <param name="axes">A permutation of the axes.</param>
    internal Transpose(int[] axes) : base("transpose", string.Join(",", axes)) => Axes = (int[])axes.Clone();

    /// <inheritdoc/>
    protected override string Keywords => "(" + string.Join(", ", Axes) + ")";

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        var dims = operands[0].dimensions;
        result = dims.Length == Axes.Length ? new Shape(Axes.Select(a => dims[a]).ToArray(), copy: false) : default;
        return dims.Length == Axes.Length;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => engine.Transpose(operands[0], Axes);
}

/// <summary><c>np.broadcast_to</c>: a view that repeats itself, for a function that needs its operand in full.</summary>
internal sealed class BroadcastTo : Op
{
    private readonly long[] _dims;

    /// <summary>Stores the shape.</summary>
    /// <param name="dims">The dimensions.</param>
    internal BroadcastTo(long[] dims) : base("broadcast_to", Tuple(dims)) => _dims = (long[])dims.Clone();

    /// <inheritdoc/>
    protected override string Keywords => Tuple(_dims);

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = new Shape(_dims, copy: false);
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.broadcast_to(operands[0], new Shape(_dims, copy: false));
}

/// <summary><c>np.flip</c> along one axis: a view.</summary>
internal sealed class Flip : Op
{
    /// <summary>The axis.</summary>
    internal readonly int Axis;

    /// <summary>Stores the axis.</summary>
    /// <param name="axis">The axis.</param>
    internal Flip(int axis) : base("flip", axis.ToString(CultureInfo.InvariantCulture)) => Axis = axis;

    /// <inheritdoc/>
    protected override string Keywords => Axis.ToString(CultureInfo.InvariantCulture);

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = operands[0];
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.FlipAxes(operands[0], new[] { Axis });
}

/// <summary>A stretch of one axis, <c>x[..., start:stop, ...]</c>: a view.</summary>
internal sealed class SliceOf : Op
{
    /// <summary>The axis.</summary>
    internal readonly int Axis;

    /// <summary>The first position.</summary>
    internal readonly long Start;

    /// <summary>The position behind the last one.</summary>
    internal readonly long Stop;

    /// <summary>Stores the stretch.</summary>
    /// <param name="axis">The axis, not negative.</param>
    /// <param name="start">The first position.</param>
    /// <param name="stop">The position behind the last one.</param>
    internal SliceOf(int axis, long start, long stop) : base("slice", FormattableString.Invariant($"{axis},{start},{stop}")) => (Axis, Start, Stop) = (axis, start, stop);

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        var dims = (long[])operands[0].dimensions.Clone();
        dims[Axis] = Stop - Start;
        result = new Shape(dims, copy: false);
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
        => operands[0][string.Concat(Enumerable.Repeat(":, ", Axis)) + FormattableString.Invariant($"{Start}:{Stop}")];

    /// <inheritdoc/>
    internal override void Write(NDExprFormula formula, NDExpr[] operands)
    {
        formula.Alone(operands[0]);
        formula.Write("[" + string.Concat(Enumerable.Repeat(":, ", Axis)) + FormattableString.Invariant($"{Start}:{Stop}]"));
    }
}

/// <summary>Zeros with the operand written into a stretch of one axis: the gradient of <see cref="SliceOf"/>, <c>np.pad</c>.</summary>
internal sealed class PadInto : Op
{
    private readonly long _length;

    /// <summary>The axis.</summary>
    internal readonly int Axis;

    /// <summary>Where the operand begins.</summary>
    internal readonly long Start;

    /// <summary>Stores the place.</summary>
    /// <param name="axis">The axis.</param>
    /// <param name="start">Where the operand begins.</param>
    /// <param name="length">The length of the axis in the result.</param>
    internal PadInto(int axis, long start, long length) : base("pad_into", FormattableString.Invariant($"{axis},{start},{length}")) => (Axis, Start, _length) = (axis, start, length);

    /// <inheritdoc/>
    protected override string Keywords => FormattableString.Invariant($"axis={Axis}, start={Start}, length={_length}");

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        var dims = (long[])operands[0].dimensions.Clone();
        dims[Axis] = _length;
        result = new Shape(dims, copy: false);
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
    {
        TryShapeOver(new[] { operands[0].Shape }, out var shape);
        var result = new NDArray(operands[0].dtype, shape, true, engine);
        result[string.Concat(Enumerable.Repeat(":, ", Axis)) + FormattableString.Invariant($"{Start}:{Start + operands[0].Shape.dimensions[Axis]}")] = operands[0];
        return result;
    }
}

/// <summary><c>np.concatenate</c> along one axis.</summary>
internal sealed class Concat : Op
{
    /// <summary>The axis.</summary>
    internal readonly int Axis;

    /// <summary>Stores the axis.</summary>
    /// <param name="axis">The axis, not negative.</param>
    internal Concat(int axis) : base("concatenate", axis.ToString(CultureInfo.InvariantCulture)) => Axis = axis;

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        var dims = (long[])operands[0].dimensions.Clone();
        dims[Axis] = operands.Sum(o => o.dimensions[Axis]);
        result = new Shape(dims, copy: false);
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.concatenate(operands, Axis, null, null, "same_kind");
}

/// <summary><c>np.take_along_axis</c> of the last axis: the score of each target, for a cross entropy.</summary>
internal sealed class Pick : Op
{
    /// <summary>The only one.</summary>
    internal static readonly Pick Instance = new();

    /// <summary>Makes it.</summary>
    private Pick() : base("take_along_axis", "-1")
    {
    }

    /// <inheritdoc/>
    protected override string Keywords => "-1";

    /// <inheritdoc/>
    internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = operands[1];
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.take_along_axis(operands[0], operands[1], -1);
}

/// <summary>Zeros of a shape to which an array is added at some positions: the gradient of a look-up, NumPy's <c>np.add.at</c>.</summary>
/// <remarks>Operands: the positions and what is added. <see cref="AlongLast"/> says which look-up: rows of the first axis (np.take, an
///     embedding) or one element of the last axis each (<see cref="Pick"/>).</remarks>
internal sealed class ScatterAdd : Op
{
    private readonly long[] _dims;

    /// <summary>Whether a position is one of the last axis; else of the first one.</summary>
    internal readonly bool AlongLast;

    /// <summary>Stores the shape of the result.</summary>
    /// <param name="dims">The dimensions.</param>
    /// <param name="alongLast">Whether a position is one of the last axis.</param>
    internal ScatterAdd(long[] dims, bool alongLast) : base("scatter_add", $"{Tuple(dims)},{alongLast}") => (_dims, AlongLast) = (dims, alongLast);

    /// <inheritdoc/>
    internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[1].Own;

    /// <inheritdoc/>
    internal override bool TryShapeOver(Shape[] operands, out Shape result)
    {
        result = new Shape(_dims, copy: false);
        return true;
    }

    /// <inheritdoc/>
    protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
    {
        using var at = operands[0].astype(DType.Int64, order: 'C');
        using var values = operands[1].copy();
        var result = new NDArray(values.dtype, new Shape(_dims, copy: false), true, engine);
        try
        {
            switch (values.typecode)
            {
                case NPTypeCode.Double: Add<double>(result, at, values); break;
                case NPTypeCode.Single: Add<float>(result, at, values); break;
                case NPTypeCode.Half: Add<Half>(result, at, values); break;
                case NPTypeCode.Decimal: Add<decimal>(result, at, values); break;
                default: throw new NotSupportedException($"scatter_add has no loop for {values.dtype}.");
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    // The adjoint of gather must sum repeated indices. The input buffers are dense copies.
    private void Add<T>(NDArray result, NDArray at, NDArray values) where T : unmanaged, INumber<T>
    {
        long rows = AlongLast ? _dims[^1] : _dims[0];
        long width = AlongLast ? 1 : _dims.Skip(1).Aggregate(1L, (x, y) => checked(x * y));
        if (checked(at.size * width) != values.size || (AlongLast && checked(at.size * rows) != result.size))
            throw new ArgumentException("Inconsistent gather gradient dimensions.");
        for (long i = 0; i < at.size; i++)
        {
            long index = at.GetAtIndex<long>(i);
            long row = index < 0 ? index + rows : index;
            if ((ulong)row >= (ulong)rows)
                throw new IndexOutOfRangeException(FormattableString.Invariant($"index {index} is out of bounds for axis with size {rows}"));
            long dest = AlongLast ? i * rows + row : row * width;
            for (long j = 0; j < width; j++)
                result.SetAtIndex<T>(result.GetAtIndex<T>(dest + j) + values.GetAtIndex<T>(i * width + j), dest + j);
        }
    }
}
