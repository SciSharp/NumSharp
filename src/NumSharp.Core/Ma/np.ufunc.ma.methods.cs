namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class ma
            {
                public static partial class add
                {
                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.add.accumulate);

                    /// <summary>Applies add to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.add.outer);
                }

                public static partial class multiply
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int axis = 0, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int[] axis, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <summary>Reduces along the selected axes after filling masked entries with one.</summary>
                    /// <remarks>The dtype applies when the input has an explicit mask.</remarks>
                    public static NDMaskedArray reduce(object target, NDAxis? axis, DType dtype = null)
                        => MaskedArrayModule.ReduceUfunc(target, axis, dtype, 1,
                            static (data, axes, loop) => np.ufunc.multiply.reduce(data, axes, loop));

                    /// <summary>Applies multiply to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.multiply.outer);
                }

                /// <summary>Method forms of <c>np.ma.logical_and</c>.</summary>
                public static class logical_and
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int axis = 0, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int[] axis, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <summary>Reduces along the selected axes after filling masked entries with zero.</summary>
                    /// <remarks>The dtype applies when the input has an explicit mask.</remarks>
                    public static NDMaskedArray reduce(object target, NDAxis? axis, DType dtype = null)
                        => MaskedArrayModule.ReduceUfunc(target, axis, dtype, 0,
                            static (data, axes, loop) => np.ufunc.logical_and.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.logical_and.accumulate);

                    /// <summary>Applies logical_and to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.logical_and.outer);
                }

                /// <summary>Method forms of <c>np.ma.logical_or</c>.</summary>
                public static class logical_or
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int axis = 0, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int[] axis, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <summary>Reduces along the selected axes after filling masked entries with zero.</summary>
                    /// <remarks>The dtype applies when the input has an explicit mask.</remarks>
                    public static NDMaskedArray reduce(object target, NDAxis? axis, DType dtype = null)
                        => MaskedArrayModule.ReduceUfunc(target, axis, dtype, 0,
                            static (data, axes, loop) => np.ufunc.logical_or.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.logical_or.accumulate);

                    /// <summary>Applies logical_or to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.logical_or.outer);
                }

                /// <summary>Method forms of <c>np.ma.logical_xor</c>.</summary>
                public static class logical_xor
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int axis = 0, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <inheritdoc cref="reduce(object, NDAxis?, DType)"/>
                    public static NDMaskedArray reduce(object target, int[] axis, DType dtype = null)
                        => reduce(target, (NDAxis?)axis, dtype);

                    /// <summary>Reduces along the selected axes after filling masked entries with zero.</summary>
                    /// <remarks>The dtype applies when the input has an explicit mask.</remarks>
                    public static NDMaskedArray reduce(object target, NDAxis? axis, DType dtype = null)
                        => MaskedArrayModule.ReduceUfunc(target, axis, dtype, 0,
                            static (data, axes, loop) => np.ufunc.logical_xor.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.logical_xor.accumulate);

                    /// <summary>Applies logical_xor to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.logical_xor.outer);
                }

                /// <summary>Method forms of <c>np.ma.maximum</c>.</summary>
                public static class maximum
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?)"/>
                    public static NDMaskedArray reduce(object target, int axis)
                        => reduce(target, (NDAxis?)axis);

                    /// <inheritdoc cref="reduce(object, NDAxis?)"/>
                    public static NDMaskedArray reduce(object target, int[] axis)
                        => reduce(target, (NDAxis?)axis);

                    /// <summary>Finds the maximum along the selected axes. A null axis reduces every axis.</summary>
                    public static NDMaskedArray reduce(object target, NDAxis? axis = null)
                        => MaskedArrayModule.ReduceExtremumUfunc(target, axis, maximum: true);

                    /// <summary>Applies maximum to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterExtremumUfunc(a, b, np.ufunc.maximum.outer);
                }

                /// <summary>Method forms of <c>np.ma.minimum</c>.</summary>
                public static class minimum
                {
                    /// <inheritdoc cref="reduce(object, NDAxis?)"/>
                    public static NDMaskedArray reduce(object target, int axis)
                        => reduce(target, (NDAxis?)axis);

                    /// <inheritdoc cref="reduce(object, NDAxis?)"/>
                    public static NDMaskedArray reduce(object target, int[] axis)
                        => reduce(target, (NDAxis?)axis);

                    /// <summary>Finds the minimum along the selected axes. A null axis reduces every axis.</summary>
                    public static NDMaskedArray reduce(object target, NDAxis? axis = null)
                        => MaskedArrayModule.ReduceExtremumUfunc(target, axis, maximum: false);

                    /// <summary>Applies minimum to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterExtremumUfunc(a, b, np.ufunc.minimum.outer);
                }
            }
        }
    }
}
