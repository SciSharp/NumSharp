namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Method forms of numpy.ma's universal functions.</summary>
            public static partial class ma
            {
                /// <summary>Method forms of <c>np.ma.add</c>.</summary>
                public static partial class add
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int axis = 0, DType dtype = null)
                        => reduce(target, (NDAxis?)new NDAxis(axis), dtype);

                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int[] axis, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <summary>Sums along the given axes after filling masked entries with zero.</summary>
                    /// <param name="target">An array, masked array or array-like.</param>
                    /// <param name="axis">The axis or tuple of axes, or null to reduce every axis.</param>
                    /// <param name="dtype">The accumulator dtype, applied when the input has an explicit mask.</param>
                    /// <returns>A sum masked wherever the whole slice is masked.</returns>
                    public static NDMaskedArray reduce(object target, NDAxis? axis, DType dtype = null)
                    {
                        using NDScope scope = NDScope.Open();
                        NDArray mask = (target as NDMaskedArray)?._mask;
                        NDArray data = FilledTarget(target, 0);
                        if (data.ndim == 0)
                        {
                            data = reshape(data, Shape.Vector(1));
                            if (mask is not null)
                                mask = reshape(mask, Shape.Vector(1));
                        }

                        NDArray sum = np.sum(data, axis, mask is null ? null : dtype);
                        // matrix.__array_wrap__ turns a direct ufunc's scalar or vector result into a row.
                        if (target is NDMatrix && sum.ndim < 2)
                            sum = reshape(asarray(sum), new Shape(1, sum.size));
                        if (sum.ndim == 0)
                        {
                            // StringDType returns a Python value, so NumPy's following tr.shape access fails.
                            if (sum.Storage.IsVString)
                            {
                                object element = sum.GetAtIndex(0);
                                throw new AttributeError($"'{NDMaskedArray.ElementPythonTypeName(element)}' object has no attribute 'shape'", "shape", element);
                            }
                            return mask is not null && np.all(mask) ? np.ma.NDMasked
                                : MaskedArrayModule.Yield(scope, new NDMaskedArray(sum, null));
                        }

                        NDArray resultMask = mask is null ? null : np.all(mask, axis);
                        return MaskedArrayModule.Yield(scope, new NDMaskedArray(sum, resultMask));
                    }
                }

                /// <summary>Method forms of <c>np.ma.multiply</c>.</summary>
                public static partial class multiply
                {
                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)new NDAxis(axis));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Computes running products along one axis after filling masked entries with one.</summary>
                    /// <param name="target">An array, masked array or array-like.</param>
                    /// <param name="axis">One axis. A null axis is accepted for a one-dimensional input.</param>
                    /// <returns>Running products in an array with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                    {
                        using NDScope scope = NDScope.Open();
                        NDArray data = FilledTarget(target, 1);
                        int normalized = NDAxis.NormalizeUfuncSingleAxis(axis, data.ndim, "accumulate");
                        NDArray product = np.cumprod(data, normalized);
                        return MaskedArrayModule.Yield(scope, new NDMaskedArray(product, null));
                    }
                }

                private static NDArray FilledTarget(object target, int identity)
                {
                    if (target is NDMaskedArray masked)
                        return masked._mask is null ? masked._data : masked.filled(identity);
                    return target is NDArray array ? NDSubclass.PlainView(array) : asanyarray(target);
                }
            }
        }
    }
}
