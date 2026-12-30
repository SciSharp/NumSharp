using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class arccosh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Acosh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arccosh), dtypes, signature, casting, reduction);
            }

            public static partial class arcsinh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Asinh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arcsinh), dtypes, signature, casting, reduction);
            }

            public static partial class arctanh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Atanh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arctanh), dtypes, signature, casting, reduction);
            }

            public static partial class bitwise_count
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.BitwiseCount);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(bitwise_count), dtypes, signature, casting, reduction);
            }

            public static partial class conjugate
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Conjugate);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(conjugate), dtypes, signature, casting, reduction);
            }

            public static partial class cosh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Cosh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(cosh), dtypes, signature, casting, reduction);
            }

            public static partial class deg2rad
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Deg2Rad);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(deg2rad), dtypes, signature, casting, reduction);
            }

            public static partial class degrees
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Rad2Deg, nameof(degrees));

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(degrees), dtypes, signature, casting, reduction);
            }

            public static partial class fabs
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Fabs);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(fabs), dtypes, signature, casting, reduction);
            }

            public static partial class isnat
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.IsNan, nameof(isnat));

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(isnat), dtypes, signature, casting, reduction);
            }

            public static partial class rad2deg
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Rad2Deg);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(rad2deg), dtypes, signature, casting, reduction);
            }

            public static partial class radians
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Deg2Rad, nameof(radians));

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(radians), dtypes, signature, casting, reduction);
            }

            public static partial class sinh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Sinh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(sinh), dtypes, signature, casting, reduction);
            }

            public static partial class spacing
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Spacing);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(spacing), dtypes, signature, casting, reduction);
            }

            public static partial class tanh
            {
                /// <summary>Applies the ufunc in place, visiting repeated indices in order.</summary>
                public static void at(NDArray a, object indices)
                    => ApplyAt(a, indices, UnaryOp.Tanh);

                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(tanh), dtypes, signature, casting, reduction);
            }
        }
    }
}
