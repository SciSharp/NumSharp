using System;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class subtract
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Subtract);
            }

            public static partial class multiply
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Multiply);
            }

            public static partial class true_divide
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Divide);
            }

            public static partial class remainder
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Mod);
            }

            public static partial class minimum
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.Minimum);
            }

            public static partial class fmax
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.FMax);
            }

            public static partial class fmin
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.FMin);
            }

            public static partial class logical_and
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseAnd, logical: true);
            }

            public static partial class logical_or
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseOr, logical: true);
            }

            public static partial class logical_xor
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseXor, logical: true);
            }

            public static partial class bitwise_and
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseAnd);
            }

            public static partial class bitwise_or
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseOr);
            }

            public static partial class bitwise_xor
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices, object b)
                    => ApplyAt(a, indices, b, BinaryOp.BitwiseXor);
            }

            /// <summary>Method forms of <see cref="np.negative"/>.</summary>
            public static partial class negative
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Negate);
            }

            /// <summary>Method forms of <see cref="np.absolute"/>.</summary>
            public static partial class absolute
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Abs);
            }

            /// <summary>Method forms of <see cref="np.square"/>.</summary>
            public static partial class square
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Square);
            }

            private static void ApplyAt(NDArray a, object indices, object b, BinaryOp operation, bool logical = false)
            {
                ArgumentNullException.ThrowIfNull(a);
                a.TensorEngine.UpdateAt(a, indices, b, operation, logical);
            }

            private static void ApplyAt(NDArray a, object indices, UnaryOp operation, string name = null)
            {
                ArgumentNullException.ThrowIfNull(a);
                a.TensorEngine.UpdateAt(a, indices, operation, name);
            }
        }
    }
}
