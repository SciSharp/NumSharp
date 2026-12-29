using System;
using System.Numerics;
using NumSharp.Backends;

namespace NumSharp
{
    public partial class MaskedArrayModule
    {
        internal static NDMaskedArray ReduceUfunc(object target, NDAxis? axis, DType dtype, int fill,
            Func<NDArray, NDAxis?, DType, NDArray> reduce)
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray masked = target as NDMaskedArray;
            NDArray mask = masked?._mask;
            NDArray data = mask is null ? UfuncMethodData(target) : masked.filled(fill);
            if (data.ndim == 0)
            {
                data = data.reshape(Shape.Vector(1));
                if (mask is not null)
                    mask = mask.reshape(Shape.Vector(1));
            }
            NDArray result = reduce(data, axis, mask is null ? null : dtype);
            NDArray resultMask = mask is null ? null : np.ufunc.logical_and.reduce(mask, axis);
            if (result.ndim == 0)
                return resultMask is not null && resultMask.GetBoolean() ? np.ma.NDMasked
                    : Yield(scope, new NDMaskedArray(result, null));
            return Yield(scope, new NDMaskedArray(result, resultMask));
        }

        internal static NDMaskedArray AccumulateUfunc(object target, NDAxis? axis,
            Func<NDArray, NDAxis?, DType, NDArray, NDArray> accumulate)
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray masked = target as NDMaskedArray;
            // _MaskedBinaryOperation.filly is zero for add and all three logical operations.
            NDArray data = masked?._mask is null ? UfuncMethodData(target) : masked.filled(0);
            return Yield(scope, new NDMaskedArray(accumulate(data, axis, null, null), null));
        }

        internal static NDMaskedArray OuterUfunc(object a, object b,
            Func<NDArray, NDArray, NDArray, NDArray, DType, NDArray> outer)
        {
            using NDScope scope = NDScope.Open();
            NDArray left = UfuncMethodData(a);
            NDArray right = UfuncMethodData(b);
            NDArray result = outer(left, right, null, null, null);
            NDArray mask = OuterUfuncMask(a, b, left, right);
            if (mask is { ndim: 0 })
            {
                if (mask.GetBoolean())
                    return np.ma.NDMasked;
                mask = null;
            }
            if (mask is not null)
            {
                // NumPy restores the left operand using ordinary trailing-axis broadcasting.
                // The outer operation itself adds trailing singleton axes only for the arithmetic.
                try
                {
                    np.copyto(result, left, where: mask);
                }
                catch (InvalidCastException error)
                {
                    throw new TypeError(error.Message, error);
                }
            }
            if (result.ndim == 0 && result.Storage.IsVString)
            {
                object element = result.GetAtIndex(0);
                throw new AttributeError($"'{NDMaskedArray.ElementPythonTypeName(element)}' object has no attribute 'shape'", "shape", element);
            }
            return Yield(scope, new NDMaskedArray(result, mask));
        }

        internal static NDMaskedArray ReduceExtremumUfunc(object target, NDAxis? axis, bool maximum)
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray masked = target as NDMaskedArray;
            NDArray data = UfuncMethodData(target);
            NDArray inputMask = masked?._mask;
            if (inputMask is not null)
            {
                object fill = data.typecode switch
                {
                    NPTypeCode.Complex64 => maximum
                        ? new Complex64(float.NegativeInfinity, float.NegativeInfinity)
                        : new Complex64(float.PositiveInfinity, float.PositiveInfinity),
                    NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64 => maximum ? long.MinValue + 1 : long.MaxValue,
                    _ => maximum ? np.ma.maximum_fill_value(data.dtype) : np.ma.minimum_fill_value(data.dtype),
                };
                data = masked.filled(fill);
            }

            NDArray result = maximum ? np.ufunc.maximum.reduce(data, axis) : np.ufunc.minimum.reduce(data, axis);
            NDArray mask = inputMask is null ? null : np.ufunc.logical_and.reduce(inputMask, axis);
            if (mask is not null && mask.ndim == 0 && !mask.GetBoolean())
                mask = null;
            NDMaskedArray answer = new NDMaskedArray(result, mask);
            // With nomask NumPy reduces the original subclass. Filling a masked operand instead
            // invokes the reduction on a view of plain data, whose fill and hardness are defaults.
            if (masked is not null && inputMask is null)
                answer.UpdateFrom(masked);
            return Yield(scope, answer);
        }

        internal static NDMaskedArray OuterExtremumUfunc(object a, object b,
            Func<NDArray, NDArray, NDArray, NDArray, DType, NDArray> outer)
        {
            using NDScope scope = NDScope.Open();
            NDArray left = UfuncMethodData(a);
            NDArray right = UfuncMethodData(b);
            NDArray mask = OuterUfuncMask(a, b, left, right);
            if (a is NDMaskedArray { _mask: not null } maskedA)
                left = maskedA.filled();
            if (b is NDMaskedArray { _mask: not null } maskedB)
                right = maskedB.filled();
            NDArray result = outer(left, right, null, null, null);
            if (result.ndim == 0)
            {
                object element = result.GetAtIndex(0);
                if (result.Storage.IsVString)
                    throw new AttributeError($"'{NDMaskedArray.ElementPythonTypeName(element)}' object has no attribute 'view'", "view", element);
                string type = NDScalarType.Of(result.dtype.Meta).__name__;
                throw new AttributeError($"'numpy.{type}' object has no attribute '_mask' and no __dict__ for setting new attributes",
                    "_mask", element);
            }
            return Yield(scope, new NDMaskedArray(result, mask));
        }

        private static NDArray OuterUfuncMask(object a, object b, NDArray left, NDArray right)
        {
            NDArray leftMask = (a as NDMaskedArray)?._mask;
            NDArray rightMask = (b as NDMaskedArray)?._mask;
            if (leftMask is null && rightMask is null)
                return null;
            // Match getmaskarray's shape without allocating a full inactive boolean operand.
            using NDArray inactive = leftMask is null || rightMask is null ? NDArray.Scalar(false) : null;
            using NDArray leftInactive = leftMask is null ? np.broadcast_to(inactive, left.Shape) : null;
            using NDArray rightInactive = rightMask is null ? np.broadcast_to(inactive, right.Shape) : null;
            return np.ufunc.logical_or.outer(leftMask ?? leftInactive, rightMask ?? rightInactive);
        }

        private static NDArray UfuncMethodData(object value)
            => value switch
            {
                NDMaskedArray masked => masked._data,
                sbyte or byte or short or ushort or int or uint or long or ulong or Half or float or double or Complex
                    => UnmanagedStorage.FromAnyScalar(value, null),
                _ => np.asanyarray(value),
            };
    }
}
