namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class ma
            {
                /// <summary>Method forms of <c>np.ma.equal</c>.</summary>
                public static class equal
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.equal.accumulate);

                    /// <summary>Applies equal to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.equal.outer);
                }

                /// <summary>Method forms of <c>np.ma.not_equal</c>.</summary>
                public static class not_equal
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.not_equal.accumulate);

                    /// <summary>Applies not_equal to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.not_equal.outer);
                }

                /// <summary>Method forms of <c>np.ma.less</c>.</summary>
                public static class less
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.less.accumulate);

                    /// <summary>Applies less to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.less.outer);
                }

                /// <summary>Method forms of <c>np.ma.less_equal</c>.</summary>
                public static class less_equal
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.less_equal.accumulate);

                    /// <summary>Applies less_equal to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.less_equal.outer);
                }

                /// <summary>Method forms of <c>np.ma.greater</c>.</summary>
                public static class greater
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.greater.accumulate);

                    /// <summary>Applies greater to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.greater.outer);
                }

                /// <summary>Method forms of <c>np.ma.greater_equal</c>.</summary>
                public static class greater_equal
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
                        => MaskedArrayModule.AccumulateUfunc(target, axis, 0, np.ufunc.greater_equal.accumulate);

                    /// <summary>Applies greater_equal to every pair of elements and combines the two masks.</summary>
                    public static NDMaskedArray outer(object a, object b)
                        => MaskedArrayModule.OuterUfunc(a, b, np.ufunc.greater_equal.outer);
                }

            }
        }
    }
}
