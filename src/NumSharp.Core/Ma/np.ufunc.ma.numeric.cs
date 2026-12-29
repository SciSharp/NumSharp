namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class ma
            {
                /// <summary>Method forms of <c>np.ma.bitwise_and</c>.</summary>
                public static class bitwise_and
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
                            static (data, axes, loop) => np.ufunc.bitwise_and.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.bitwise_and.accumulate);

                    /// <summary>Applies bitwise_and to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.bitwise_and.outer);
                }

                /// <summary>Method forms of <c>np.ma.bitwise_or</c>.</summary>
                public static class bitwise_or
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
                            static (data, axes, loop) => np.ufunc.bitwise_or.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.bitwise_or.accumulate);

                    /// <summary>Applies bitwise_or to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.bitwise_or.outer);
                }

                /// <summary>Method forms of <c>np.ma.bitwise_xor</c>.</summary>
                public static class bitwise_xor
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
                            static (data, axes, loop) => np.ufunc.bitwise_xor.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.bitwise_xor.accumulate);

                    /// <summary>Applies bitwise_xor to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.bitwise_xor.outer);
                }

                /// <summary>Method forms of <c>np.ma.subtract</c>.</summary>
                public static class subtract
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
                            static (data, axes, loop) => np.ufunc.subtract.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.subtract.accumulate);

                    /// <summary>Applies subtract to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.subtract.outer);
                }

                /// <summary>Method forms of <c>np.ma.hypot</c>.</summary>
                public static class hypot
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
                            static (data, axes, loop) => np.ufunc.hypot.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with zero.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.hypot.accumulate);

                    /// <summary>Applies hypot to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.hypot.outer);
                }

                /// <summary>Method forms of <c>np.ma.arctan2</c>.</summary>
                public static class arctan2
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
                        => MaskedArrayModule.ReduceUfunc(target, axis, dtype, 1.0,
                            static (data, axes, loop) => np.ufunc.arctan2.reduce(data, axes, loop));

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int axis = 0)
                        => accumulate(target, (NDAxis?)axis);

                    /// <inheritdoc cref="accumulate(object, NDAxis?)"/>
                    public static NDMaskedArray accumulate(object target, int[] axis)
                        => accumulate(target, (NDAxis?)axis);

                    /// <summary>Accumulates along one axis after filling masked entries with one.</summary>
                    /// <returns>A running result with no mask.</returns>
                    public static NDMaskedArray accumulate(object target, NDAxis? axis)
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 1.0, np.ufunc.arctan2.accumulate);

                    /// <summary>Applies arctan2 to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.arctan2.outer);
                }

            }
        }
    }
}
