using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScopedCovered]
        private NDArray ExecuteNumericRule<T, TRule>(OrderedFold fold, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts, string name)
            where T : unmanaged where TRule : struct, ISequentialNanRule<T>
        {
            FloatingPointErrors.State errors = FloatingPointErrors.Active;
            if (errors is null || errors.Needed == FloatingPointStatus.None ||
                name is "gcd" or "lcm" or "left_shift" or "right_shift" or "copysign" or "heaviside")
                return ExecuteOrderedFold<T, TRule>(fold, iterator, mask, skip, starts);

            BinaryOp operation = name switch
            {
                "subtract" => BinaryOp.Subtract,
                "divide" => BinaryOp.Divide,
                "floor_divide" => BinaryOp.FloorDivide,
                "power" or "float_power" => BinaryOp.Power,
                "remainder" => BinaryOp.Mod,
                "fmod" => BinaryOp.Fmod,
                "hypot" => BinaryOp.Hypot,
                "arctan2" => BinaryOp.ATan2,
                "logaddexp" => BinaryOp.LogAddExp,
                "logaddexp2" => BinaryOp.LogAddExp2,
                "nextafter" => BinaryOp.NextAfter,
                _ => throw new InvalidOperationException($"No status rule for {name}.")
            };
            NDArray result;
            OrderedStatus previous = CheckedFold<T, TRule>.Current;
            FloatingPointStatus status;
            CheckedFold<T, TRule>.Current = new OrderedStatus(operation, IsTemporal(fold.Loop), fold.Operand.typecode,
                iterator?.HasStationaryInput ?? false, errors.Needed);
            try
            {
                result = ExecuteOrderedFold<T, CheckedFold<T, TRule>>(fold, iterator, mask, skip, starts);
                status = CheckedFold<T, TRule>.Current.Status;
            }
            finally
            {
                CheckedFold<T, TRule>.Current = previous;
            }
            if (status != FloatingPointStatus.None)
                errors.Report(starts is not null ? "reduceat" : fold.Axis >= 0 ? "accumulate" : "reduce", status);
            return result;
        }

        private struct OrderedStatus(BinaryOp op, bool temporal, NPTypeCode operand, bool stationary, FloatingPointStatus needed)
        {
            internal readonly BinaryOp Operation = op;
            internal readonly bool Temporal = temporal;
            internal readonly NPTypeCode Operand = operand;
            internal readonly bool Stationary = stationary;
            internal readonly FloatingPointStatus Needed = needed;
            internal FloatingPointStatus Status;
        }

        private readonly struct CheckedFold<T, TRule> : ISequentialNanRule<T>
            where T : unmanaged where TRule : struct, ISequentialNanRule<T>
        {
            // A reduction is synchronous. The unchecked rule remains the hot path when no
            // policy needs flags, and callbacks run after the previous context is restored.
            [ThreadStatic] internal static OrderedStatus Current;

            public static T Fold(T acc, T next)
            {
                T result = TRule.Fold(acc, next);
                ref OrderedStatus context = ref Current;
                if ((context.Status & context.Needed) != context.Needed)
                    context.Status |= FloatingPointErrors.Fold(context.Operation, context.Temporal, context.Operand, context.Stationary,
                        acc, next, result);
                return result;
            }
        }
    }
}
