using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Kernels;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    private sealed partial class ReversePass
    {
        /// <summary>The gradients of a function that reads its operands whole.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        /// <exception cref="NotSupportedException">The function has no rule.</exception>
        private void OfArrayFunction(ArrayFunctionNode y, E g)
        {
            E x = y.OperandAt(0);
            switch (y.Function)
            {
                case MatMulFunction product:
                    OfProduct(y, product, g);
                    break;
                case ReshapeFunction:
                    Send(x, () => E.Reshape(InFull(g, y), DimsOf(x)));
                    break;
                case TransposeFunction transpose:
                    Send(x, () => E.Transpose(InFull(g, y), Inverse(transpose.Axes)));
                    break;
                case BroadcastToFunction:
                    Send(x, () => Unbroadcast(g, ShapeOf(y), ShapeOf(x), TypeOf(y)));
                    break;
                case FlipFunction flip:
                    Send(x, () => E.Flip(InFull(g, y), flip.Axis));
                    break;
                case SliceFunction slice:
                    Send(x, () => new ArrayFunctionNode(new PadIntoFunction(slice.Axis, slice.Start, DimsOf(x)[slice.Axis]), InFull(g, y)));
                    break;
                case PadIntoFunction pad:
                    Send(x, () => E.Slice(InFull(g, y), pad.Axis, pad.Start, pad.Start + DimsOf(x)[pad.Axis]));
                    break;
                case ConcatFunction concat:
                    long at = 0;
                    for (int i = 0; i < y.OperandCount; i++)
                    {
                        long start = at, stop = at += DimsOf(y.OperandAt(i))[concat.Axis];
                        Send(y.OperandAt(i), () => E.Slice(InFull(g, y), concat.Axis, start, stop));
                    }

                    break;
                case PickFunction:
                    Send(x, () => new ArrayFunctionNode(new ScatterAddFunction(DimsOf(x), alongLast: true), y.OperandAt(1), InFull(g, y)));
                    break;
                case ScatterAddFunction scatter:
                    Send(y.OperandAt(1), () => scatter.AlongLast ? E.Pick(InFull(g, y), x) : E.Take(InFull(g, y), x, 0));
                    break;
                case NDExprTake take:
                    // Without an axis the operand is read as one row; that is the first axis of an operand with one.
                    if (take.Axis is not (0 or null) || take.Axis is null && DimsOf(x).Length != 1)
                        throw NoDerivative(y);
                    long rows = DimsOf(x)[0];
                    // The positions the look-up read, which for these two modes are not the ones it was given. In int64, where the number of
                    // rows has room: 300 of them do not go into the dtype of int8 positions.
                    E At() => E.Cast(y.OperandAt(1), NPTypeCode.Int64);
                    E at0 = ClipModes.ClipmodeConverter(take.Mode) switch
                    {
                        ClipModes.ClipModeWrap => E.Mod(At(), (E)rows),
                        ClipModes.ClipModeClip => E.Clip(At(), 0, (E)(rows - 1)),
                        _ => y.OperandAt(1)
                    };
                    Send(x, () => new ArrayFunctionNode(new ScatterAddFunction(DimsOf(x), alongLast: false), at0, InFull(g, y)));
                    break;
                case NDExprScan { SkipsNaN: false } scan:
                    OfCumulative(y, scan, g);
                    break;
                case NDExprShifted shifted:
                    OfShift(y, shifted.Offset, shifted.Axis, g);
                    break;
                case NDExprRecurrence recurrence:
                    OfRecurrence(y, recurrence, g);
                    break;
                default:
                    throw NoDerivative(y);
            }

            // Builds a gradient only for an operand that wants one; the rules above give it in the operand's own shape, and here it gets the
            // operand's dtype: float32 rows joined to float64 ones have a float32 gradient.
            void Send(E operand, Func<E> gradient)
            {
                if (Reaches(operand))
                    Accumulate(operand, InTypeOf(operand, y, gradient()));
            }
        }

        /// <summary>A copy of a node's dimensions.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The dimensions.</returns>
        private long[] DimsOf(E node) => (long[])ShapeOf(node).dimensions.Clone();

        /// <summary>The permutation that undoes another.</summary>
        /// <param name="axes">The permutation.</param>
        /// <returns>The other one.</returns>
        private static int[] Inverse(int[] axes)
        {
            var back = new int[axes.Length];
            for (int i = 0; i < axes.Length; i++)
                back[axes[i]] = i;
            return back;
        }

        /// <summary>The gradients of a matrix product: for each operand another product, with the other operand transposed.</summary>
        /// <param name="y">The node.</param>
        /// <param name="product">Which operands were transposed.</param>
        /// <param name="g">Its gradient.</param>
        private void OfProduct(E y, MatMulFunction product, E g)
        {
            E a = y.OperandAt(0), b = y.OperandAt(1), full = InFull(g, y);
            bool ta = product.TransposeA, tb = product.TransposeB;
            if (Reaches(a))
                Receive(a, ta ? E.MatMul(b, full, tb, true) : E.MatMul(full, b, false, !tb));
            if (!Reaches(b))
                return;
            long[] left = DimsOf(a), right = DimsOf(b);
            if (right.Length == 2 && left.Length > 2 && !ta && !tb)
            {
                // One matrix applied to every row of a batch: all the rows are one long matrix. The sum over the batch is then inside the
                // product, instead of a matrix per batch element that is added up.
                Receive(b, E.MatMul(E.Reshape(a, left[..^1].Aggregate(1L, (n, d) => n * d), left[^1]), E.Reshape(full, left[..^1].Aggregate(1L, (n, d) => n * d), right[1]), true));
                return;
            }

            Receive(b, tb ? E.MatMul(full, a, true, ta) : E.MatMul(a, full, !ta));

            // An operand with fewer batch axes was read for each of the others.
            void Receive(E operand, E contribution) => Accumulate(operand, InTypeOf(operand, y, Unbroadcast(contribution, ShapeOf(contribution), ShapeOf(operand), TypeOf(y))));
        }

        /// <summary>The gradient of a running total: the running total from the other end. Of a running product it is a recurrence from there, so
        ///     that a factor of 0 is one like any other; <c>cumsum(g * y) / x</c> would divide by it.</summary>
        /// <param name="y">The node.</param>
        /// <param name="scan">Which one.</param>
        /// <param name="g">Its gradient.</param>
        private void OfCumulative(E y, NDExprScan scan, E g)
        {
            E x = y.OperandAt(0);
            if (!Reaches(x))
                return;
            // NumPy's PyArray_CheckAxis ravels for axis=None and for a scalar.
            // The result always has the axis, even when the input was a scalar.
            var input = ShapeOf(x);
            int rank = ShapeOf(y).NDim;
            int axis = scan.Axis is { } given ? given < 0 ? given + rank : given : 0;
            E full = E.Flip(InFull(g, y), axis);
            E dx;
            if (scan.Total == NDExprReduceKind.Sum)
                dx = E.Flip(E.CumSum(full, axis), axis);
            else
            {
                // y[i] is the product up to i. Of x[k] each later y[i] has everything before k, which is y[k - 1], and the factors
                // between k and i, which the recurrence collects: back[k] = g[k] + x[k + 1] * back[k + 1].
                E values = input.NDim == rank ? x : E.Reshape(x, input.size);
                E later = E.Shift(E.Flip(values, axis), 1, axis, fill: 0.0);
                dx = E.Shift(y, 1, axis, fill: 1.0) * E.Flip(E.Scan(full + later * E.Prev, 0.0, axis), axis);
            }

            Accumulate(x, InTypeOf(x, y, input.NDim == rank ? dx : E.Reshape(dx, input.dimensions)));
        }

        /// <summary>The gradients of a shift with a fill: the shift back, and what stood at the filled places.</summary>
        /// <param name="y">The node.</param>
        /// <param name="by">How far.</param>
        /// <param name="axis">Along which axis.</param>
        /// <param name="g">Its gradient.</param>
        private void OfShift(E y, long by, int axis, E g)
        {
            E x = y.OperandAt(0), fill = y.OperandAt(1), full = InFull(g, y);
            var dims = DimsOf(y);
            axis = axis < 0 ? axis + dims.Length : axis;
            long n = dims[axis];
            by = Math.Clamp(by, -n, n);
            if (Reaches(x))
                Accumulate(x, InTypeOf(x, y, E.Shift(full, -by, axis, fill: 0.0)));
            if (!Reaches(fill) || by == 0)
                return;
            long filled = Math.Abs(by), start = by > 0 ? 0 : n - filled;
            var there = filled == n ? full : E.Slice(full, axis, start, start + filled);
            var shape = ShapeOf(fill);
            int own = shape.NDim - (dims.Length - axis);
            // A per-position fill is sliced in the forward pass. Put its weights back at those
            // positions before summing the axes shared by several output elements.
            if (filled < n && own >= 0 && shape.dimensions[own] == n)
                there = new ArrayFunctionNode(new PadIntoFunction(axis, start, n), there);
            Accumulate(fill, InTypeOf(fill, y, Unbroadcast(there, ShapeOf(there), shape, TypeOf(y))));
        }

        /// <summary>
        /// The operands as the forward scan reads them. A rule returned by another rule can
        /// keep this mapping for a later derivative, so it must not retain the reverse pass.
        /// </summary>
        private sealed class ScanInputs
        {
            private readonly E _output;
            private readonly int _carried;
            private readonly Shape _grid;
            private readonly E[] _flat;

            /// <summary>Map the operands once, before any rule can capture them.</summary>
            public ScanInputs(ReversePass pass, E output, NDExprRecurrence scan)
            {
                _output = output;
                _carried = scan.Carried;
                if (scan.Axis is not null)
                    return;

                // With axis=None the forward loop broadcasts the operands together before
                // reading them as one row in C order. Vectors already have that layout.
                int count = output.OperandCount - 1;   // init stands last
                int i = 0;
                while (i < count && pass.ShapeOf(output.OperandAt(i)).NDim <= 1)
                    i++;
                if (i == count)
                    return;

                var shapes = new Shape[count];
                for (i = 0; i < count; i++)
                    shapes[i] = pass.ShapeOf(output.OperandAt(i));
                DefaultEngine.TryBroadcast(shapes, out _grid);   // checked by ShapeOf(output)
                _flat = new E[scan.StepInputs.Length];
                for (i = 0; i < _flat.Length; i++)
                {
                    if (i == _carried)
                        continue;
                    var source = Original(i);
                    if (!pass.ShapeOf(source).dimensions.AsSpan().SequenceEqual(_grid.dimensions))
                        source = E.BroadcastTo(source, _grid.dimensions);
                    _flat[i] = E.Reshape(source, _grid.size);
                }
            }

            /// <summary>The operand of a numbered input other than Prev.</summary>
            public E Original(int input) => _output.OperandAt(input < _carried ? input : input - 1);

            /// <summary>The same input as it is read at each step.</summary>
            public E AtStep(int input) => _flat is null ? Original(input) : _flat[input];

            /// <summary>Restore the grid before summing shared rows or columns.</summary>
            public void GiveTo(ReversePass pass, int input, E share)
            {
                var operand = Original(input);
                if (_flat is null)
                    pass.Give(_output, operand, share);
                else if (pass.Reaches(operand))
                {
                    var restored = E.Reshape(pass.InFull(share, _output), _grid.dimensions);
                    var reduced = pass.Unbroadcast(restored, _grid, pass.ShapeOf(operand), pass.TypeOf(_output));
                    pass.Accumulate(operand, pass.InTypeOf(operand, _output, reduced));
                }
            }
        }

        /// <summary>The gradients of a recurrence, <c>y[t] = f(y[t - 1], x[t])</c>: backpropagation through time, which is a recurrence from the
        ///     other end.</summary>
        /// <param name="y">The node.</param>
        /// <param name="scan">The recurrence.</param>
        /// <param name="g">Its gradient.</param>
        /// <remarks>
        ///     With <c>d[t]</c> the derivative of step t by the element before, the gradient of the element at t is what its readers give it and
        ///     what the next step passes back: <c>back[t] = g[t] + d[t + 1] * back[t + 1]</c>. The factors are elementwise expressions over the
        ///     operands and the results shifted by one, so nothing here is a loop of its own: NumSharp's kernels run both ways.
        ///     A step with a rule of the caller's need not have such a factor (<see cref="OfRuledRecurrence"/>).
        /// </remarks>
        private void OfRecurrence(E y, NDExprRecurrence scan, E g)
        {
            var dims = DimsOf(y);
            int axis = scan.Axis is { } given ? given < 0 ? given + dims.Length : given : 0, inputs = y.OperandCount;
            E init = y.OperandAt(inputs - 1);
            var source = new ScanInputs(this, y, scan);

            // Init broadcasts against a single step, right-aligned after removing the
            // scan axis. Kept puts that axis back only if it falls among init's axes.
            var start = ShapeOf(init);
            bool extraAxes = start.NDim >= dims.Length;   // allowed only for a single value
            E fill = start.IsScalar ? init : extraAxes ? E.Reshape(init) : Kept(init, ShapeOf(y), [axis], keepdims: false);
            var before = E.Shift(y, 1, axis, fill: fill);

            var types = Enumerable.Range(0, inputs).Select(i => i == scan.Carried ? TypeOf(y) : TypeOf(source.Original(i))).ToArray();
            E passed;
            if (scan.Body.Holds(NDExprContent.Extension))
                passed = OfRuledRecurrence(y, scan, InFull(g, y), axis, before, source, types);
            else
            {
                var factors = new ReversePass(scan.Body, scan.StepInputs, types, Shape.NewScalar(), this)
                    .Run(null, scan.StepInputs, isPartial: true);
                E Factor(int input) => factors[input] is { } factor ? Bound(factor, StepsAsArrays(y, scan, before, source)) : null;

                E back = InFull(g, y), step = Factor(scan.Carried);
                if (step is not null)
                    back = FromTheEnd(y, scan, back, step, axis);
                for (int i = 0; i < inputs; i++)
                    if (i != scan.Carried && factors[i] is not null)
                        source.GiveTo(this, i, Times(back, Factor(i)));
                passed = step is null ? null : Times(back, step);
            }

            // What the first step hands to the element before it is init's. Of no steps there is none.
            if (passed is not null && Reaches(init) && dims[axis] > 0)
            {
                var first = E.Slice(passed, axis, 0, 1);
                var kept = DimsOf(first).ToList();
                kept.RemoveAt(axis);
                var step = new Shape(kept.ToArray(), copy: false);
                var contribution = Unbroadcast(E.Reshape(first, step.dimensions), step, extraAxes ? Shape.NewScalar() : start, TypeOf(y));
                Accumulate(init, InTypeOf(init, y, contribution));
            }
        }

        /// <summary>The gradient of each element of a scan, from the last one on: what its readers give it, and what the step that comes after it
        ///     hands back.</summary>
        /// <param name="y">The node.</param>
        /// <param name="scan">The recurrence.</param>
        /// <param name="g">What its readers give each element.</param>
        /// <param name="step">The derivative of each step by the element before it.</param>
        /// <param name="axis">The axis, not negative.</param>
        /// <returns>An expression of the scan's shape.</returns>
        private E FromTheEnd(E y, NDExprRecurrence scan, E g, E step, int axis)
        {
            // A non-finite slope times the initial zero would poison even the last step,
            // which has no successor. A scalar array can change on the next evaluation,
            // and a literal has to remain finite after conversion to the step's dtype.
            bool finite = IsNumber(step, out double slope) && ((step is CastNode cast ? cast.Target : TypeOf(y)) switch
            {
                NPTypeCode.Half => Half.IsFinite((Half)slope),
                NPTypeCode.Single => float.IsFinite((float)slope),
                _ => double.IsFinite(slope),
            });
            E later = finite
                ? step : E.Shift(E.Flip(InFull(step, y), axis), 1, axis, fill: 0.0);
            return E.Flip(E.Scan(E.Flip(g, axis) + later * E.Prev, 0.0, scan.Axis), axis);
        }

    }
}
