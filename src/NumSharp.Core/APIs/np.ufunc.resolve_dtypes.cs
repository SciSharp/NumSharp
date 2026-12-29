using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;
using System.Runtime.CompilerServices;
using NumSharp.Backends;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class add
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.add), dtypes, signature, casting, reduction);
            }

            public static partial class subtract
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.subtract), dtypes, signature, casting, reduction);
            }

            public static partial class multiply
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.multiply), dtypes, signature, casting, reduction);
            }

            public static partial class true_divide
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.divide), dtypes, signature, casting, reduction);
            }

            public static partial class floor_divide
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.floor_divide), dtypes, signature, casting, reduction);
            }

            public static partial class power
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.power), dtypes, signature, casting, reduction);
            }

            public static partial class float_power
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.float_power), dtypes, signature, casting, reduction);
            }

            public static partial class remainder
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.remainder), dtypes, signature, casting, reduction);
            }

            public static partial class fmod
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.fmod), dtypes, signature, casting, reduction);
            }

            public static partial class maximum
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.maximum), dtypes, signature, casting, reduction);
            }

            public static partial class minimum
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.minimum), dtypes, signature, casting, reduction);
            }

            public static partial class fmax
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.fmax), dtypes, signature, casting, reduction);
            }

            public static partial class fmin
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.fmin), dtypes, signature, casting, reduction);
            }

            public static partial class equal
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.equal), dtypes, signature, casting, reduction);
            }

            public static partial class not_equal
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.not_equal), dtypes, signature, casting, reduction);
            }

            public static partial class less
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.less), dtypes, signature, casting, reduction);
            }

            public static partial class less_equal
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.less_equal), dtypes, signature, casting, reduction);
            }

            public static partial class greater
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.greater), dtypes, signature, casting, reduction);
            }

            public static partial class greater_equal
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.greater_equal), dtypes, signature, casting, reduction);
            }

            public static partial class logical_and
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.logical_and), dtypes, signature, casting, reduction);
            }

            public static partial class logical_or
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.logical_or), dtypes, signature, casting, reduction);
            }

            public static partial class logical_xor
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.logical_xor), dtypes, signature, casting, reduction);
            }

            public static partial class bitwise_and
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.bitwise_and), dtypes, signature, casting, reduction);
            }

            public static partial class bitwise_or
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.bitwise_or), dtypes, signature, casting, reduction);
            }

            public static partial class bitwise_xor
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.bitwise_xor), dtypes, signature, casting, reduction);
            }

            public static partial class left_shift
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.left_shift), dtypes, signature, casting, reduction);
            }

            public static partial class right_shift
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.right_shift), dtypes, signature, casting, reduction);
            }

            public static partial class gcd
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.gcd), dtypes, signature, casting, reduction);
            }

            public static partial class lcm
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.lcm), dtypes, signature, casting, reduction);
            }

            public static partial class hypot
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.hypot), dtypes, signature, casting, reduction);
            }

            public static partial class arctan2
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.arctan2), dtypes, signature, casting, reduction);
            }

            public static partial class logaddexp
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.logaddexp), dtypes, signature, casting, reduction);
            }

            public static partial class logaddexp2
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.logaddexp2), dtypes, signature, casting, reduction);
            }

            public static partial class nextafter
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.nextafter), dtypes, signature, casting, reduction);
            }

            public static partial class copysign
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.copysign), dtypes, signature, casting, reduction);
            }

            public static partial class heaviside
            {
                /// <summary>Resolves the input and output descriptors of the NumPy ufunc loop without executing it.</summary>
                public static (DType Left, DType Right, DType Output) resolve_dtypes(
                    (object Left, object Right, object Output) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                    => ResolveDTypes(nameof(np.heaviside), dtypes, signature, casting, reduction);
            }

            public static partial class divmod
            {
                /// <summary>Resolves the input, quotient and remainder descriptors without executing the loop.</summary>
                public static (DType Left, DType Right, DType Quotient, DType Remainder) resolve_dtypes(
                    (object Left, object Right, object Quotient, object Remainder) dtypes, object signature = null,
                    string casting = "same_kind", bool reduction = false)
                {
                    NPY_CASTING rule = DTypeCasting.ParseCasting(casting);
                    if (reduction)
                        throw new ValueError("ufunc is not compatible with reduction operations.");
                    BinaryUfuncSignature fixedTypes = ReadUfuncSignature(nameof(divmod), signature, 2);
                    BinaryUfuncLoop loop = DefaultEngine.ResolveBinaryUfuncDTypes(nameof(divmod),
                        ReadUfuncOperandDType(dtypes.Left, true), ReadUfuncOperandDType(dtypes.Right, true),
                        ReadUfuncOperandDType(dtypes.Quotient, false).Descriptor, ReadUfuncOperandDType(dtypes.Remainder, false).Descriptor,
                        fixedTypes, rule, reduction: false, outputs: 2);
                    return (loop.Left, loop.Right, loop.Output, loop.SecondOutput);
                }
            }

            private static (DType Left, DType Right, DType Output) ResolveDTypes(
                string name, (object Left, object Right, object Output) dtypes, object signature, string casting, bool reduction)
            {
                NPY_CASTING rule = DTypeCasting.ParseCasting(casting);
                BinaryUfuncSignature fixedTypes = ReadUfuncSignature(name, signature, 1);
                UfuncDTypeOperand left = ReadUfuncOperandDType(dtypes.Left, !reduction);
                UfuncDTypeOperand right = ReadUfuncOperandDType(dtypes.Right, true);
                DType output = ReadUfuncOperandDType(dtypes.Output, false).Descriptor;
                if (reduction)
                {
                    if (fixedTypes.Output is not null)
                        throw new ValueError("Reduction signature must end with None, instead pass the first DType in the signature.");
                    if (output is not null)
                        throw new TypeError("Output dtype must not be passed for reductions, pass the first input instead.");
                }

                BinaryUfuncLoop loop = DefaultEngine.ResolveBinaryUfuncDTypes(name, left, right, output, null,
                    fixedTypes, rule, reduction, outputs: 1);
                return (loop.Left, loop.Right, loop.Output);
            }

            private static UfuncDTypeOperand ReadUfuncOperandDType(object value, bool required)
            {
                if (value is DType descriptor)
                    return new UfuncDTypeOperand(descriptor);
                DTypeMeta weak = WeakUfuncDType(value);
                if (weak is not null)
                    return new UfuncDTypeOperand(weak.default_descr(), weak);
                if (value is not null)
                    throw new TypeError("Provided dtype must be a valid NumPy dtype, int, float, complex, or None.");
                if (required)
                    throw new TypeError("All input dtypes must be provided (except the first one in reductions)");
                return default;
            }

            private static DTypeMeta WeakUfuncDType(object value)
                => ReferenceEquals(value, NDScalarType.PyInt) ? DTypeRegistry.PyLong
                    : ReferenceEquals(value, NDScalarType.PyFloat) ? DTypeRegistry.PyFloat
                    : ReferenceEquals(value, NDScalarType.PyComplex) ? DTypeRegistry.PyComplex : null;

            private static BinaryUfuncSignature ReadUfuncSignature(string name, object signature, int outputs)
            {
                if (signature is null)
                    return default;
                int count = 2 + outputs;
                if (signature is ITuple tuple)
                {
                    if (tuple.Length == 1 && tuple[0] is null)
                        throw new TypeError("a single item type tuple cannot contain None.");
                    if (tuple.Length == 1)
                        throw new TypeError("Use `dtype` or  fill the tuple with more than one 'None'.");
                    if (tuple.Length != count)
                        throw new ValueError(FormattableString.Invariant($"a type-tuple must be specified of length {count} for ufunc '{name}'"));
                    return new BinaryUfuncSignature(ReadSignatureDType(tuple[0], true), ReadSignatureDType(tuple[1], true),
                        ReadSignatureDType(tuple[2], false), outputs == 2 ? ReadSignatureDType(tuple[3], false) : null);
                }

                return BinaryUfuncSignature.ParseTypeString(name, signature, outputs, ReadSignatureTypeChar);
            }

            // A signature contains legacy type codes. Resolve the class directly, without parsing a
            // one-character dtype string or constructing a flexible descriptor just to read its class.
            private static DTypeMeta ReadSignatureTypeChar(char type) => type switch
            {
                '?' => DTypeRegistry.Bool,
                'b' => DTypeRegistry.Int8,
                'B' => DTypeRegistry.UInt8,
                'h' => DTypeRegistry.Int16,
                'H' => DTypeRegistry.UInt16,
                'i' => DTypeRegistry.CInt,
                'I' => DTypeRegistry.CUInt,
                'l' => DTypeRegistry.CLongIs32Bit ? DTypeRegistry.Int32 : DTypeRegistry.Int64,
                'L' => DTypeRegistry.CLongIs32Bit ? DTypeRegistry.UInt32 : DTypeRegistry.UInt64,
                'q' => DTypeRegistry.CLongLong,
                'Q' => DTypeRegistry.CULongLong,
                'n' or 'p' => IntPtr.Size == 8 ? DTypeRegistry.Int64 : DTypeRegistry.Int32,
                'N' or 'P' => IntPtr.Size == 8 ? DTypeRegistry.UInt64 : DTypeRegistry.UInt32,
                'e' => DTypeRegistry.Half,
                'f' => DTypeRegistry.Single,
                'd' => DTypeRegistry.Double,
                'g' => DTypeRegistry.LongDouble,
                'F' => DTypeRegistry.Complex64,
                'D' => DTypeRegistry.Complex128,
                'G' => DTypeRegistry.CLongDouble,
                'm' => DTypeRegistry.TimeDelta64,
                'M' => DTypeRegistry.DateTime64,
                'c' or 'S' => DTypeRegistry.Bytes,
                'U' => DTypeRegistry.Str,
                'V' => DTypeRegistry.Void,
                'T' => DTypeRegistry.VString,
                'O' => NDScalarType.Object_.ToDescriptor().Meta,
                _ => throw new ValueError("Invalid data-type for array"),
            };

            private static DTypeMeta ReadSignatureDType(object value, bool input)
            {
                if (value is null)
                    return null;
                if (value is DTypeMeta meta)
                {
                    if (input && meta._abstract)
                        throw new TypeError("Input DTypes to the signature must not be abstract.  The behaviour may be defined in the future.");
                    return meta;
                }

                DType descriptor = value switch
                {
                    DType type => type,
                    string text => dtype(text),
                    NDScalarType scalar => dtype(scalar),
                    Type clrType => dtype(clrType),
                    _ => throw new TypeError($"Cannot interpret '{NDPyObject.Repr(value)}' as a data type")
                };
                DefaultEngine.ThrowIfNotGeneralDType(descriptor);
                return descriptor.Meta;
            }
        }
    }
}
