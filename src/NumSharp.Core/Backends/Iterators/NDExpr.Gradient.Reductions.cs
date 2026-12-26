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
        /// <summary>The axes a reduction goes over.</summary>
        /// <param name="axis">The argument; null for all.</param>
        /// <param name="ndim">The operand's rank.</param>
        /// <returns>The axes, ascending.</returns>
        private static int[] AxesOf(NDAxis? axis, int ndim)
        {
            var axes = axis is { } given ? given.Normalize(ndim) : Enumerable.Range(0, ndim).ToArray();
            Array.Sort(axes);
            return axes;
        }

        /// <summary>What has a reduction's shape, laid out to broadcast with the reduction's operand: the reduced axes come back with a length of
        ///     1. That is free when they are the leading ones or were kept, and a view otherwise.</summary>
        /// <param name="g">The value, or what broadcasts to it.</param>
        /// <param name="operand">The operand's shape.</param>
        /// <param name="axes">The reduced axes, ascending.</param>
        /// <param name="keepdims">Whether they were kept.</param>
        /// <returns>The value.</returns>
        private E Kept(E g, Shape operand, int[] axes, bool keepdims)
        {
            long[] has = ShapeOf(g).dimensions;
            if (keepdims || has.Length == 0)
                return g;
            var dims = new List<long>();
            int next = has.Length - 1;
            // From the last axis, where broadcasting starts, until all of g's own are placed.
            for (int axis = operand.NDim - 1; next >= 0; axis--)
                dims.Insert(0, Array.IndexOf(axes, axis) >= 0 ? 1 : has[next--]);
            return dims.Count == has.Length ? g : E.Reshape(g, dims.ToArray());
        }

        /// <summary>The gradients of a reduction.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        /// <exception cref="NotSupportedException">The reduction has no rule, or reads a start or a mean of the caller's.</exception>
        private void OfReduction(ReduceNode y, E g)
        {
            var args = y.Arguments;
            E x = y.Child;
            if (!Reaches(x))
                return;
            if (args.Initial is not null || args.Mean is not null)
                throw NoDerivative(y);
            var shape = ShapeOf(x);
            int[] axes = AxesOf(args.Axis, shape.NDim);
            E kept = Kept(g, shape, axes, args.Keepdims);
            double count = axes.Aggregate(1.0, (n, axis) => n * shape.dimensions[axis]);
            // What takes no part: the caller's where, and NaN for the nan family.
            bool skipsNaN = y.IsNanFamily || y.Kind is NDExprReduceKind.NanMean or NDExprReduceKind.NanMax or NDExprReduceKind.NanMin or NDExprReduceKind.NanVar or NDExprReduceKind.NanStd;
            E mask = args.Where is null ? skipsNaN ? !E.IsNaN(x) : null : skipsNaN ? args.Where & !E.IsNaN(x) : args.Where;
            // NumPy's _count_reduce_items reduces a view of the mask over the input, including
            // repeated rows and axes missing from a scalar or lower-rank mask.
            if (mask is not null && !ShapeOf(mask).dimensions.AsSpan().SequenceEqual(shape.dimensions))
                mask = E.BroadcastTo(mask, shape.dimensions);
            E number = mask is null ? count : CountOf(mask, axes, TypeOf(y));
            switch (y.Kind)
            {
                case NDExprReduceKind.Sum:
                    Reduced(kept);
                    break;
                case NDExprReduceKind.Mean or NDExprReduceKind.NanMean:
                    Reduced(Over(kept, number));
                    break;
                case NDExprReduceKind.Max or NDExprReduceKind.Min or NDExprReduceKind.NanMax or NDExprReduceKind.NanMin:
                    var isExtreme = E.Equal(x, Kept(y, shape, axes, args.Keepdims));
                    Reduced(Evenly(kept, mask is null ? isExtreme : isExtreme & mask, axes, TypeOf(y)));
                    break;
                case NDExprReduceKind.Ptp:
                    Reduced(Evenly(kept, E.Equal(x, E.Max(x, axes, keepdims: true)), axes, TypeOf(y)) - Evenly(kept, E.Equal(x, E.Min(x, axes, keepdims: true)), axes, TypeOf(y)));
                    break;
                case NDExprReduceKind.Var or NDExprReduceKind.Std or NDExprReduceKind.NanVar or NDExprReduceKind.NanStd:
                    // An element that takes no part is not computed with either: its NaN times a zero would be a NaN in the second derivative.
                    E taken = mask is null ? x : E.Where(mask, x, 0);
                    var mean = mask is null ? E.Mean(x, axes, keepdims: true) : E.Sum(taken, axes, keepdims: true) / number;
                    double ddof = args.Correction ?? args.Ddof;
                    // Of two C# numbers in C#: as nodes their quotient would be a NumPy float64, which widens a float32 gradient.
                    E slope = mask is null ? 2 / (count - ddof) : 2 / (ddof == 0 ? number : number - ddof);
                    bool isStd = y.Kind is NDExprReduceKind.Std or NDExprReduceKind.NanStd;
                    if (isStd)
                    {
                        // Of equal elements it is 0, and then so is its gradient in PyTorch. The division is kept from that 0 as well: what it
                        // gives there is not taken, but its derivative would be.
                        E std = Kept(y, shape, axes, args.Keepdims), isZero = E.Equal(std, 0);
                        kept = E.Where(isZero, 0, Over(kept, 2 * E.Where(isZero, 1, std)));
                    }

                    Reduced(Times(kept, slope * (taken - mean)));
                    break;
                case NDExprReduceKind.Prod:
                    // axis=() leaves each element in its own group. The product of the other factors is one.
                    if (axes.Length == 0)
                    {
                        Reduced(kept);
                        break;
                    }
                    // What takes no part is a factor of 1.
                    Reduced(Times(kept, ProductOfTheOthers(mask is null ? x : E.Where(mask, x, 1), args.Axis, axes, shape)));
                    break;
                default:
                    throw NoDerivative(y);
            }

            // To the operand, whose shape a gradient of the kept shape broadcasts to; and to the elements that took part alone.
            void Reduced(E contribution)
            {
                contribution = mask is null ? contribution : E.Where(mask, contribution, 0);
                Accumulate(x, InTypeOf(x, y, contribution));
            }
        }

        /// <summary>How many elements a condition holds for along some axes, as a number of the network's own dtype: <c>np.where(c, 1.0, 0.0)</c>
        ///     would be float64 and widen every gradient behind it.</summary>
        /// <param name="condition">The condition.</param>
        /// <param name="axes">The axes, kept with a length of 1.</param>
        /// <param name="type">The dtype.</param>
        /// <returns>The expression.</returns>
        private static E CountOf(E condition, int[] axes, NPTypeCode type) => E.Sum(E.Cast(condition, type), axes, keepdims: true);

        /// <summary>The gradient of an extreme, evenly among the elements that are it, as torch.amax has it. An extreme that is NaN equals no
        ///     element, and 0 / 0 then says so: zeros would hide the NaN.</summary>
        /// <param name="g">The extreme's gradient, laid out for the operand.</param>
        /// <param name="isExtreme">Which elements are the extreme.</param>
        /// <param name="axes">The axes.</param>
        /// <param name="type">The node's dtype.</param>
        /// <returns>The operand's gradient.</returns>
        private E Evenly(E g, E isExtreme, int[] axes, NPTypeCode type) => Times(g, E.Cast(isExtreme, type)) / CountOf(isExtreme, axes, type);

        /// <summary>For each element the product of all the others: the derivative of a product that an element of 0 does not break, as
        ///     <c>y / x</c> would.</summary>
        /// <param name="x">The operand.</param>
        /// <param name="axis">The reduction's argument.</param>
        /// <param name="axes">The axes it stands for.</param>
        /// <param name="shape">The operand's shape.</param>
        /// <returns>An expression of the operand's shape.</returns>
        /// <exception cref="NotSupportedException">Several axes of more.</exception>
        private static E ProductOfTheOthers(E x, NDAxis? axis, int[] axes, Shape shape)
        {
            if (axes.Length > 1 && axis is not null)
                throw new NotSupportedException("Gradients of products over multiple axes are unsupported.");
            bool isFlat = axes.Length != 1;
            E row = isFlat ? E.Reshape(x, shape.size) : x;
            int along = isFlat ? 0 : axes[0];
            // The product of what comes before an element, and of what comes behind it, each with a 1 where there is nothing.
            E before = E.Shift(E.CumProd(row, along), 1, along, fill: 1.0), behind = E.Flip(E.Shift(E.CumProd(E.Flip(row, along), along), 1, along, fill: 1.0), along);
            return isFlat ? E.Reshape(before * behind, (long[])shape.dimensions.Clone()) : before * behind;
        }

        /// <summary>The gradients of a weighted average: of the values, and of the weights.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        private void OfAverage(WeightedAverageNode y, E g)
        {
            E values = y.OperandAt(0), weights = y.OperandAt(1), laid = weights;
            var shape = ShapeOf(values);
            int[] axes = AxesOf(y.Axis, shape.NDim), order = null;
            long[] own = DimsOf(weights);
            if (!own.AsSpan().SequenceEqual(shape.dimensions))
            {
                // Weights for the averaged axes alone, in the order the caller named those. np.average gives every other axis a length of 1;
                // broadcast as they are, they would lie along the last axis, which a square array does not even notice.
                int[] named = y.Axis.Value.Normalize(shape.NDim);
                order = Enumerable.Range(0, named.Length).OrderBy(i => named[i]).ToArray();
                laid = E.Reshape(order.Length > 1 ? E.Transpose(weights, order) : weights, shape.dimensions.Select((n, axis) => Array.IndexOf(axes, axis) >= 0 ? n : 1).ToArray());
            }

            // np.average adds the weights up in the dtype of the result.
            laid = TypeOf(weights) == TypeOf(y) ? laid : E.Cast(laid, TypeOf(y));
            E kept = Over(Kept(g, shape, axes, y.Keepdims), E.Sum(laid, axes, keepdims: true));
            if (Reaches(values))
                Accumulate(values, InTypeOf(values, y, Times(kept, laid)));
            if (!Reaches(weights))
                return;
            E back = Unbroadcast(kept * (values - Kept(y, shape, axes, y.Keepdims)), shape, ShapeOf(laid));
            if (order is not null)
            {
                back = E.Reshape(back, Array.ConvertAll(order, i => own[i]));
                back = order.Length > 1 ? E.Transpose(back, Inverse(order)) : back;
            }

            Accumulate(weights, InTypeOf(weights, y, back));
        }

    }
}
