using System;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class floor_divide
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.FloorDivide);
            }

            public static partial class power
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Power);
            }

            public static partial class float_power
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.FloatPower);
            }

            public static partial class fmod
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Fmod);
            }

            public static partial class equal
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.Equal);
            }

            public static partial class not_equal
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.NotEqual);
            }

            public static partial class less
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.Less);
            }

            public static partial class less_equal
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.LessEqual);
            }

            public static partial class greater
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.Greater);
            }

            public static partial class greater_equal
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, ComparisonOp.GreaterEqual);
            }

            public static partial class left_shift
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.LeftShift);
            }

            public static partial class right_shift
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.RightShift);
            }

            public static partial class gcd
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Gcd);
            }

            public static partial class lcm
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Lcm);
            }

            public static partial class hypot
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Hypot);
            }

            public static partial class arctan2
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.ATan2);
            }

            public static partial class logaddexp
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.LogAddExp);
            }

            public static partial class logaddexp2
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.LogAddExp2);
            }

            public static partial class nextafter
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.NextAfter);
            }

            public static partial class copysign
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.CopySign);
            }

            public static partial class heaviside
            {
                /// <summary>Updates the selected cells in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Heaviside);
            }

            private static void ApplyAt(NDArray a, object indices, object b, ComparisonOp operation)
            {
                ArgumentNullException.ThrowIfNull(a);
                a.TensorEngine.UpdateAt(a, indices, b, operation);
            }
        }
    }
}
