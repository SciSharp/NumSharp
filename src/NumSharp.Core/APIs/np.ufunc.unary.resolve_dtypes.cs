using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class positive
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(positive), dtypes, signature, casting, reduction);
            }

            public static partial class sign
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(sign), dtypes, signature, casting, reduction);
            }

            public static partial class reciprocal
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(reciprocal), dtypes, signature, casting, reduction);
            }

            public static partial class invert
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(invert), dtypes, signature, casting, reduction);
            }

            public static partial class logical_not
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(logical_not), dtypes, signature, casting, reduction);
            }

            public static partial class sqrt
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(sqrt), dtypes, signature, casting, reduction);
            }

            public static partial class cbrt
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(cbrt), dtypes, signature, casting, reduction);
            }

            public static partial class exp
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(exp), dtypes, signature, casting, reduction);
            }

            public static partial class exp2
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(exp2), dtypes, signature, casting, reduction);
            }

            public static partial class expm1
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(expm1), dtypes, signature, casting, reduction);
            }

            public static partial class log
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(log), dtypes, signature, casting, reduction);
            }

            public static partial class log2
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(log2), dtypes, signature, casting, reduction);
            }

            public static partial class log10
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(log10), dtypes, signature, casting, reduction);
            }

            public static partial class log1p
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(log1p), dtypes, signature, casting, reduction);
            }

            public static partial class sin
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(sin), dtypes, signature, casting, reduction);
            }

            public static partial class cos
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(cos), dtypes, signature, casting, reduction);
            }

            public static partial class tan
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(tan), dtypes, signature, casting, reduction);
            }

            public static partial class arcsin
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arcsin), dtypes, signature, casting, reduction);
            }

            public static partial class arccos
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arccos), dtypes, signature, casting, reduction);
            }

            public static partial class arctan
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(arctan), dtypes, signature, casting, reduction);
            }

            public static partial class isfinite
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(isfinite), dtypes, signature, casting, reduction);
            }

            public static partial class isinf
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(isinf), dtypes, signature, casting, reduction);
            }

            public static partial class isnan
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(isnan), dtypes, signature, casting, reduction);
            }

            public static partial class signbit
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(signbit), dtypes, signature, casting, reduction);
            }

            public static partial class floor
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(floor), dtypes, signature, casting, reduction);
            }

            public static partial class ceil
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(ceil), dtypes, signature, casting, reduction);
            }

            public static partial class trunc
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(trunc), dtypes, signature, casting, reduction);
            }

            public static partial class rint
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(rint), dtypes, signature, casting, reduction);
            }

            public static partial class negative
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(negative), dtypes, signature, casting, reduction);
            }

            public static partial class absolute
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(absolute), dtypes, signature, casting, reduction);
            }

            public static partial class square
            {
                /// <summary>Resolves the input and output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Output) resolve_dtypes((object Input, object Output) dtypes,
                    object signature = null, string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(square), dtypes, signature, casting, reduction);
            }

            public static partial class modf
            {
                /// <summary>Resolves the input and both output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Fractional, DType Integral) resolve_dtypes(
                    (object Input, object Fractional, object Integral) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(modf), dtypes, signature, casting, reduction);
            }

            public static partial class frexp
            {
                /// <summary>Resolves the input and both output descriptors without executing the ufunc.</summary>
                public static (DType Input, DType Mantissa, DType Exponent) resolve_dtypes(
                    (object Input, object Mantissa, object Exponent) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveUnaryDTypes(nameof(frexp), dtypes, signature, casting, reduction);
            }

            private static (DType Input, DType Output) ResolveUnaryDTypes(
                string name, (object Input, object Output) dtypes, object signature, string casting, bool reduction)
            {
                UnaryUfuncLoop loop = ResolveUnaryDTypesCore(name, dtypes.Input, dtypes.Output, null, signature, casting, reduction, 1);
                return (loop.Input, loop.Output);
            }

            private static (DType Input, DType Output, DType SecondOutput) ResolveUnaryDTypes(
                string name, (object Input, object Output, object SecondOutput) dtypes, object signature, string casting, bool reduction)
            {
                UnaryUfuncLoop loop = ResolveUnaryDTypesCore(name, dtypes.Input, dtypes.Output, dtypes.SecondOutput,
                    signature, casting, reduction, 2);
                return (loop.Input, loop.Output, loop.SecondOutput);
            }

            private static UnaryUfuncLoop ResolveUnaryDTypesCore(string name, object input, object output, object secondOutput,
                object signature, string casting, bool reduction, int outputs)
            {
                NPY_CASTING rule = DTypeCasting.ParseCasting(casting);
                if (reduction)
                    throw new ValueError("ufunc is not compatible with reduction operations.");
                UnaryUfuncSignature fixedTypes = ReadUnaryUfuncSignature(name, signature, outputs);
                return DefaultEngine.ResolveUnaryUfuncDTypes(name, ReadUfuncOperandDType(input, true),
                    ReadUfuncOperandDType(output, false).Descriptor, ReadUfuncOperandDType(secondOutput, false).Descriptor,
                    fixedTypes, rule, outputs);
            }

            private static UnaryUfuncSignature ReadUnaryUfuncSignature(string name, object signature, int outputs)
            {
                if (signature is null)
                    return default;
                if (signature is ITuple tuple)
                {
                    if (tuple.Length == 1)
                    {
                        if (tuple[0] is null)
                            throw new TypeError("a single item type tuple cannot contain None.");
                        throw new TypeError("Use `dtype` or  fill the tuple with more than one 'None'.");
                    }
                    int count = 1 + outputs;
                    if (tuple.Length != count)
                        throw new ValueError(FormattableString.Invariant($"a type-tuple must be specified of length {count} for ufunc '{name}'"));
                    return new UnaryUfuncSignature(ReadSignatureDType(tuple[0], true), ReadSignatureDType(tuple[1], false),
                        outputs == 2 ? ReadSignatureDType(tuple[2], false) : null);
                }

                string text = UfuncSignatureText.Parse(name, signature, inputs: 1, outputs);
                return new UnaryUfuncSignature(ReadSignatureTypeChar(text[0]), ReadSignatureTypeChar(text[3]),
                    outputs == 2 ? ReadSignatureTypeChar(text[4]) : null);
            }
        }
    }
}
