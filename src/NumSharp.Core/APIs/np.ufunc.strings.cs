using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Ufunc methods on the unary text operations exported by NumPy's strings module.</summary>
            public static class strings
            {
                public static class str_len
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(str_len));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(str_len), dtypes, signature, casting, reduction);
                }

                public static class isalnum
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isalnum));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isalnum), dtypes, signature, casting, reduction);
                }

                public static class isalpha
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isalpha));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isalpha), dtypes, signature, casting, reduction);
                }

                public static class isdecimal
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isdecimal));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isdecimal), dtypes, signature, casting, reduction);
                }

                public static class isdigit
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isdigit));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isdigit), dtypes, signature, casting, reduction);
                }

                public static class islower
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(islower));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(islower), dtypes, signature, casting, reduction);
                }

                public static class isnumeric
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isnumeric));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isnumeric), dtypes, signature, casting, reduction);
                }

                public static class isspace
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isspace));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isspace), dtypes, signature, casting, reduction);
                }

                public static class istitle
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(istitle));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(istitle), dtypes, signature, casting, reduction);
                }

                public static class isupper
                {
                    /// <summary>Applies the text ufunc at each index and writes its result back as text.</summary>
                    public static void at(NDArray a, object indices) => At(a, indices, nameof(isupper));

                    /// <summary>Resolves the input text descriptor and the result dtype.</summary>
                    public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                        object signature = null, string casting = "same_kind", bool reduction = false)
                        => Resolve(nameof(isupper), dtypes, signature, casting, reduction);
                }

                private static void At(NDArray a, object indices, string name)
                {
                    ArgumentNullException.ThrowIfNull(a);
                    a.TensorEngine.UpdateTextAt(a, indices, name);
                }

                private static (DType Input, DType Output) Resolve(string name,
                    (object Input, object Output) dtypes, object signature, string casting, bool reduction)
                {
                    NPY_CASTING rule = DTypeCasting.ParseCasting(casting);
                    if (reduction)
                        throw new ValueError("ufunc is not compatible with reduction operations.");
                    UnaryUfuncSignature fixedTypes = ReadUnaryUfuncSignature(name, signature, 1);
                    UnaryUfuncLoop loop = DefaultEngine.ResolveTextUnaryUfuncDTypes(name,
                        ReadUfuncOperandDType(dtypes.Input, true), ReadUfuncOperandDType(dtypes.Output, false).Descriptor,
                        fixedTypes, rule);
                    return (loop.Input, loop.Output);
                }
            }
        }
    }
}
