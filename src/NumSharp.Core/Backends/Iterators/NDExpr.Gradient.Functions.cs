using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    /// <summary>What these functions share: a text for the printed formula, NumPy's names where NumPy has the function.</summary>
    private abstract class GradientArrayFunction : NDExprArrayFunction
    {
        /// <summary>Stores the name and the settings that tell two calls apart.</summary>
        /// <param name="name">The function's name on <c>np</c>.</param>
        /// <param name="settings">Its settings as text.</param>
        protected GradientArrayFunction(string name, string settings) : base(name, settings)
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
        public static string Tuple(IReadOnlyCollection<long> dims) => "(" + string.Join(", ", dims.Select(d => d.ToString(CultureInfo.InvariantCulture))) + (dims.Count == 1 ? ",)" : ")");
    }

    /// <summary><c>np.matmul</c>, either operand transposed in its last two axes: the gradient of a product needs both, and a view of its own for
    ///     each would be a statement more.</summary>
    private sealed class MatMulFunction : GradientArrayFunction
    {
        /// <summary>Whether the first operand is transposed.</summary>
        public readonly bool TransposeA;

        /// <summary>Whether the second operand is transposed.</summary>
        public readonly bool TransposeB;

        /// <summary>Stores the settings.</summary>
        /// <param name="transposeA">Whether the first operand is transposed.</param>
        /// <param name="transposeB">Whether the second operand is transposed.</param>
        public MatMulFunction(bool transposeA, bool transposeB) : base("matmul", $"{transposeA},{transposeB}") => (TransposeA, TransposeB) = (transposeA, transposeB);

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
            formula.Operand(operands[0], TransposeA ? NDExprBinding.Call : NDExprBinding.Comparison);
            formula.Write(TransposeA ? ".swapaxes(-1, -2), " : ", ");
            formula.Operand(operands[1], TransposeB ? NDExprBinding.Call : NDExprBinding.Comparison);
            formula.Write(TransposeB ? ".swapaxes(-1, -2))" : ")");
        }
    }

    /// <summary><c>np.reshape</c>: a view, or a copy of an operand that does not lie in one piece.</summary>
    private sealed class ReshapeFunction : GradientArrayFunction
    {
        private readonly long[] _dims;

        /// <summary>Stores the shape.</summary>
        /// <param name="dims">The validated dimensions. Takes ownership of the array.</param>
        public ReshapeFunction(long[] dims) : base("reshape", Tuple(dims)) => _dims = dims;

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
    private sealed class TransposeFunction : GradientArrayFunction
    {
        /// <summary>The operand's axis behind each axis of the result.</summary>
        public readonly int[] Axes;

        /// <summary>Stores the order.</summary>
        /// <param name="axes">The validated permutation. Takes ownership of the array.</param>
        public TransposeFunction(int[] axes) : base("transpose", string.Join(",", axes)) => Axes = axes;

        /// <inheritdoc/>
        protected override string Keywords => Tuple(Array.ConvertAll(Axes, axis => (long)axis));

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
    private sealed class BroadcastToFunction : GradientArrayFunction
    {
        private readonly long[] _dims;

        /// <summary>Stores the shape.</summary>
        /// <param name="dims">The validated dimensions. Takes ownership of the array.</param>
        public BroadcastToFunction(long[] dims) : base("broadcast_to", Tuple(dims)) => _dims = dims;

        /// <inheritdoc/>
        protected override string Keywords => Tuple(_dims);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = new Shape(_dims, copy: false);
            var source = operands[0].dimensions;
            int offset = _dims.Length - source.Length;
            if (offset < 0)
                return false;
            for (int i = 0; i < source.Length; i++)
                if (source[i] != 1 && source[i] != _dims[offset + i])
                    return false;
            return true;
        }

        /// <inheritdoc/>
        protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.broadcast_to(operands[0], new Shape(_dims, copy: false));
    }

    /// <summary><c>np.flip</c> along one axis: a view.</summary>
    private sealed class FlipFunction : GradientArrayFunction
    {
        /// <summary>The axis.</summary>
        public readonly int Axis;

        /// <summary>Stores the axis.</summary>
        /// <param name="axis">The axis.</param>
        public FlipFunction(int axis) : base("flip", axis.ToString(CultureInfo.InvariantCulture)) => Axis = axis;

        /// <inheritdoc/>
        protected override string Keywords => Axis.ToString(CultureInfo.InvariantCulture);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            return Axis >= -result.NDim && Axis < result.NDim;
        }

        /// <inheritdoc/>
        protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
            => NDArray.FlipAxes(operands[0], new[] { Shape.check_and_adjust_axis(operands[0].ndim, Axis) });
    }

    /// <summary>A stretch of one axis, <c>x[..., start:stop, ...]</c>: a view.</summary>
    private sealed class SliceFunction : GradientArrayFunction
    {
        /// <summary>The axis.</summary>
        public readonly int Axis;

        /// <summary>The first position.</summary>
        public readonly long Start;

        /// <summary>The position behind the last one.</summary>
        public readonly long Stop;

        /// <summary>Stores the stretch.</summary>
        /// <param name="axis">The axis, not negative.</param>
        /// <param name="start">The first position.</param>
        /// <param name="stop">The position behind the last one.</param>
        public SliceFunction(int axis, long start, long stop) : base("slice", FormattableString.Invariant($"{axis},{start},{stop}")) => (Axis, Start, Stop) = (axis, start, stop);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = default;
            if (Axis >= operands[0].NDim || Stop > operands[0].dimensions[Axis])
                return false;
            var dims = (long[])operands[0].dimensions.Clone();
            dims[Axis] = Stop - Start;
            result = new Shape(dims, copy: false);
            return true;
        }

        /// <inheritdoc/>
        protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
        {
            var x = operands[0];
            Shape.check_and_adjust_axis(x.ndim, Axis);
            if (Stop > x.Shape.dimensions[Axis])
                throw new ArgumentOutOfRangeException("stop");
            return NDArray.SliceAlongAxis(x, Axis, Start, Stop);
        }

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Operand(operands[0], NDExprBinding.Call);
            formula.Write("[" + string.Concat(Enumerable.Repeat(":, ", Axis)) + FormattableString.Invariant($"{Start}:{Stop}]"));
        }
    }

    /// <summary>Zeros with the operand written into a stretch of one axis: the gradient of <see cref="SliceFunction"/>, <c>np.pad</c>.</summary>
    private sealed class PadIntoFunction : GradientArrayFunction
    {
        private readonly long _length;

        /// <summary>The axis.</summary>
        public readonly int Axis;

        /// <summary>Where the operand begins.</summary>
        public readonly long Start;

        /// <summary>Stores the place.</summary>
        /// <param name="axis">The axis.</param>
        /// <param name="start">Where the operand begins.</param>
        /// <param name="length">The length of the axis in the result.</param>
        public PadIntoFunction(int axis, long start, long length) : base("pad_into", FormattableString.Invariant($"{axis},{start},{length}")) => (Axis, Start, _length) = (axis, start, length);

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
    private sealed class ConcatFunction : GradientArrayFunction
    {
        /// <summary>The axis.</summary>
        public readonly int Axis;

        /// <summary>Stores the axis.</summary>
        /// <param name="axis">The axis, not negative.</param>
        public ConcatFunction(int axis) : base("concatenate", axis.ToString(CultureInfo.InvariantCulture)) => Axis = axis;

        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.concatenate(");
            formula.List(operands);
            formula.Keyword("axis", Axis.ToString(CultureInfo.InvariantCulture));
            formula.Write(")");
        }

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = default;
            if (Axis >= operands[0].NDim)
                return false;
            var dims = (long[])operands[0].dimensions.Clone();
            foreach (var shape in operands.AsSpan(1))
            {
                if (shape.NDim != dims.Length)
                    return false;
                for (int i = 0; i < dims.Length; i++)
                    if (i != Axis && dims[i] != shape.dimensions[i])
                        return false;
                dims[Axis] = checked(dims[Axis] + shape.dimensions[Axis]);
            }
            result = new Shape(dims, copy: false);
            return true;
        }

        /// <inheritdoc/>
        protected override NDArray Compute(TensorEngine engine, NDArray[] operands) => NDArray.concatenate(operands, Axis, null, null, "same_kind");
    }

    /// <summary><c>np.take_along_axis</c> of the last axis: the score of each target, for a cross entropy.</summary>
    private sealed class PickFunction : GradientArrayFunction
    {
        /// <summary>The only one.</summary>
        public static readonly PickFunction Instance = new();

        /// <summary>Makes it.</summary>
        private PickFunction() : base("take_along_axis", "-1")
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
            return MatchingRows(operands[0], operands[1]);
        }

        /// <inheritdoc/>
        protected override NDArray Compute(TensorEngine engine, NDArray[] operands)
        {
            if (!MatchingRows(operands[0].Shape, operands[1].Shape))
                throw new ArgumentException("NDExpr.Pick requires matching leading dimensions and a last axis.");
            return NDArray.take_along_axis(operands[0], operands[1], -1);
        }

        private static bool MatchingRows(Shape x, Shape at)
            => x.NDim > 0 && x.NDim == at.NDim &&
               x.dimensions.AsSpan(0, x.NDim - 1).SequenceEqual(at.dimensions.AsSpan(0, at.NDim - 1));
    }

    /// <summary>Zeros of a shape to which an array is added at some positions: the gradient of a look-up, NumPy's <c>np.add.at</c>.</summary>
    /// <remarks>Operands: the positions and what is added. <see cref="AlongLast"/> says which look-up: rows of the first axis (np.take, an
    ///     embedding) or one element of the last axis each (<see cref="PickFunction"/>).</remarks>
    private sealed class ScatterAddFunction : GradientArrayFunction
    {
        private readonly long[] _dims;

        /// <summary>Whether a position is one of the last axis; else of the first one.</summary>
        public readonly bool AlongLast;

        /// <summary>Stores the shape of the result.</summary>
        /// <param name="dims">The dimensions.</param>
        /// <param name="alongLast">Whether a position is one of the last axis.</param>
        public ScatterAddFunction(long[] dims, bool alongLast) : base("scatter_add", $"{Tuple(dims)},{alongLast}") => (_dims, AlongLast) = (dims, alongLast);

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
            long picksPerRow = AlongLast ? at.Shape.dimensions[^1] : 1;
            if (checked(at.size * width) != values.size ||
                (AlongLast && picksPerRow != 0 && checked(at.size / picksPerRow * rows) != result.size))
                throw new ArgumentException("Inconsistent gather gradient dimensions.");
            for (long i = 0; i < at.size; i++)
            {
                long index = at.GetAtIndex<long>(i);
                long row = index < 0 ? index + rows : index;
                if ((ulong)row >= (ulong)rows)
                    throw new IndexOutOfRangeException(FormattableString.Invariant($"index {index} is out of bounds for axis with size {rows}"));
                long dest = AlongLast ? i / picksPerRow * rows + row : row * width;
                for (long j = 0; j < width; j++)
                    result.SetAtIndex<T>(result.GetAtIndex<T>(dest + j) + values.GetAtIndex<T>(i * width + j), dest + j);
            }
        }
    }
}
