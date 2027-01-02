namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class matmul
            {
                /// <summary>Resolves the input and output descriptors without executing the generalized ufunc.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(matmul), dtypes, signature, casting, reduction);
            }

            public static partial class matvec
            {
                /// <summary>Resolves the input and output descriptors without executing the generalized ufunc.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(matvec), dtypes, signature, casting, reduction);
            }

            public static partial class vecdot
            {
                /// <summary>Resolves the input and output descriptors without executing the generalized ufunc.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(vecdot), dtypes, signature, casting, reduction);
            }

            public static partial class vecmat
            {
                /// <summary>Resolves the input and output descriptors without executing the generalized ufunc.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(vecmat), dtypes, signature, casting, reduction);
            }
        }
    }
}
