using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class positive
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Positive);
            }

            public static partial class sign
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Sign);
            }

            public static partial class reciprocal
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Reciprocal);
            }

            public static partial class invert
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.BitwiseNot);
            }

            public static partial class logical_not
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.LogicalNot);
            }

            public static partial class sqrt
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Sqrt);
            }

            public static partial class cbrt
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Cbrt);
            }

            public static partial class exp
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Exp);
            }

            public static partial class exp2
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Exp2);
            }

            public static partial class expm1
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Expm1);
            }

            public static partial class log
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Log);
            }

            public static partial class log2
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Log2);
            }

            public static partial class log10
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Log10);
            }

            public static partial class log1p
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Log1p);
            }

            public static partial class sin
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Sin);
            }

            public static partial class cos
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Cos);
            }

            public static partial class tan
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Tan);
            }

            public static partial class arcsin
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.ASin);
            }

            public static partial class arccos
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.ACos);
            }

            public static partial class arctan
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.ATan);
            }

            public static partial class isfinite
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.IsFinite);
            }

            public static partial class isinf
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.IsInf);
            }

            public static partial class isnan
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.IsNan);
            }

            public static partial class signbit
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.SignBit);
            }

            public static partial class floor
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Floor);
            }

            public static partial class ceil
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Ceil);
            }

            public static partial class trunc
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Truncate);
            }

            public static partial class rint
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Rint);
            }
        }
    }
}
