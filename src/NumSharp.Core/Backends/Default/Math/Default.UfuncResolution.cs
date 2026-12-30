using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    internal readonly record struct UfuncDTypeOperand(DType Descriptor, DTypeMeta Weak = null)
    {
        internal DTypeMeta Meta => Weak ?? Descriptor?.Meta;
    }

    internal readonly record struct BinaryUfuncSignature(DTypeMeta Left, DTypeMeta Right, DTypeMeta Output, DTypeMeta SecondOutput)
    {
        internal bool Matches(BinaryUfuncLoop loop)
            => (Left is null || Left == loop.Left.Meta) && (Right is null || Right == loop.Right.Meta)
                && (Output is null || Output == loop.Output.Meta) && (SecondOutput is null || SecondOutput == loop.SecondOutput?.Meta);

        internal static BinaryUfuncSignature ParseTypeString(string name, object signature, int outputs, Func<char, DTypeMeta> parseType)
        {
            string text = UfuncSignatureText.Parse(name, signature, inputs: 2, outputs);
            return new BinaryUfuncSignature(parseType(text[0]), parseType(text[1]), parseType(text[4]),
                outputs == 2 ? parseType(text[5]) : null);
        }
    }

    internal static class UfuncSignatureText
    {
        internal static string Parse(string name, object signature, int inputs, int outputs)
        {
            string text = signature switch
            {
                string specification => specification,
                byte[] bytes => NDUtf8.DecodeStrict(bytes),
                _ => throw new TypeError("the signature object to ufunc must be a string or a tuple.")
            };
            if (text.Length == 1 && text[0] <= 0x7f)
                throw new TypeError("Use `dtype` or  fill the tuple with more than one 'None'.");
            if (text.Length != inputs + 2 + outputs || System.Text.Encoding.UTF8.GetByteCount(text) != text.Length ||
                text[inputs] != '-' || text[inputs + 1] != '>')
                throw new ValueError(FormattableString.Invariant(
                    $"a type-string for {name}, {inputs} typecode(s) before and {outputs} after the -> sign"));
            return text;
        }
    }

    internal readonly record struct BinaryUfuncLoop(DType Left, DType Right, DType Output, DType SecondOutput = null)
    {
        internal static BinaryUfuncLoop Uniform(DType dtype, int outputs = 1)
            => new(dtype, dtype, dtype, outputs == 2 ? dtype : null);
    }

    public partial class DefaultEngine
    {
        internal static BinaryUfuncLoop ResolveBinaryUfuncDTypes(string name, UfuncDTypeOperand left, UfuncDTypeOperand right,
            DType output, DType secondOutput, BinaryUfuncSignature signature, NPY_CASTING casting, bool reduction, int outputs)
        {
            if (name is "matmul" or "matvec" or "vecdot" or "vecmat")
                return ResolveProductUfuncDTypes(name, left, right, output, signature, casting, reduction);
            if (name == "ldexp")
                return ResolveLdexpDTypes(left, right, output, signature, casting, reduction);
            DType firstInput = left.Descriptor ?? right.Descriptor;
            bool logical = IsLogicalUfunc(name);
            bool comparison = IsComparisonUfunc(name);
            DTypeMeta a = signature.Left ?? left.Meta;
            DTypeMeta b = signature.Right ?? right.Meta;

            if (reduction && name is "add" or "multiply" && firstInput.Meta is not DatetimeDTypeMeta &&
                right.Descriptor.Meta is not DatetimeDTypeMeta && left.Weak is null && right.Weak is null)
            {
                DType[] descriptors = NDReduceLikeResolution.Resolve(name, accumulate: false, right.Descriptor, left.Descriptor,
                    signature.Left, "resolve_dtypes", signature.Right, casting).Descriptors;
                return new BinaryUfuncLoop(descriptors[0], descriptors[1], descriptors[2]);
            }

            if (reduction)
                signature = signature with { Output = signature.Left };
            if (signature.Output is null && signature.SecondOutput is null)
            {
                // A fixed input class may take the opposite Python literal through the legacy
                // search. Keep weak adoption when the literal would fit the other actual class.
                if (signature.Left is null && signature.Right is not null && left.Weak is not null &&
                    (right.Weak is not null || !CanAdoptUfuncWeakScalar(left.Weak, right.Descriptor)))
                    a = firstInput.Meta;
                if (signature.Right is null && signature.Left is not null && right.Weak is not null &&
                    (left.Weak is not null || !CanAdoptUfuncWeakScalar(right.Weak, firstInput)))
                    b = right.Descriptor.Meta;
            }
            DTypeMeta effectiveA = a ?? b;
            DType effectiveLeft = DescriptorForLoop(firstInput, effectiveA);
            DType effectiveRight = DescriptorForLoop(right.Descriptor, b);
            DType secondInput = right.Descriptor;
            bool originalTemporal = firstInput.Meta is DatetimeDTypeMeta || secondInput.Meta is DatetimeDTypeMeta;
            bool variable = effectiveA is VStringDTypeMeta || b is VStringDTypeMeta || signature.Output is VStringDTypeMeta;
            bool directNumeric = effectiveA == b && IsBinaryUfuncNumber(b) && SupportsNumericUfuncLoop(name, b)
                && (signature.Output is null || signature.Output == b)
                && (signature.SecondOutput is null || signature.SecondOutput == b);
            bool legacyTextAdd = name == "add" && !variable && !directNumeric &&
                firstInput.Meta is StringDTypeMeta && secondInput.Meta is StringDTypeMeta;
            bool legacyTextMultiply = name == "multiply" && !variable && !directNumeric &&
                (firstInput.Meta is StringDTypeMeta && secondInput.kind is 'i' or 'u' or 'm' or 'M' ||
                 secondInput.Meta is StringDTypeMeta && firstInput.kind is 'i' or 'u' or 'm' or 'M');
            bool legacyTemporal = originalTemporal && !variable && !directNumeric &&
                name is "add" or "subtract" or "multiply" or "divide" or "floor_divide" or "remainder" or "divmod";
            bool forceNumeric = !variable && signature.Output is { } wanted && IsBinaryUfuncNumber(wanted) &&
                !comparison && (outputs == 1 || signature.SecondOutput == wanted);
            BinaryUfuncLoop loop;
            if (logical)
                loop = ResolveLogicalDTypes(name, effectiveA, b, signature, reduction);
            else if (legacyTextAdd)
            {
                if (firstInput.Meta != secondInput.Meta)
                    throw new UFuncBinaryResolutionError(name, firstInput, secondInput);
                loop = ResolveFixedTextAdd(firstInput, secondInput);
            }
            else if (legacyTextMultiply)
                loop = ResolveFixedTextMultiply(firstInput, secondInput, reduction ? left.Descriptor : output);
            else if (legacyTemporal)
            {
                // The legacy datetime type resolvers select from the actual descriptors, even
                // for a partial signature. The original dtypes still control the cast checks.
                loop = ResolveTemporalUfuncDTypes(name, firstInput, right.Descriptor, left.Meta ?? right.Meta, right.Meta,
                    default, comparison, left.Meta);
            }
            else if (comparison && reduction)
                loop = ResolveComparisonReduction(name, a, b, signature);
            else if (forceNumeric)
                loop = ResolveNumericUfuncDTypes(name, effectiveA, b, signature, comparison, reduction, outputs, a);
            else if (IsFlexibleUfuncDType(effectiveA) || IsFlexibleUfuncDType(b) || IsFlexibleUfuncDType(signature.Output))
                loop = ResolveFlexibleUfuncDTypes(name, effectiveLeft, effectiveRight, effectiveA, b, output, signature, comparison, reduction, a);
            else if (effectiveA is DatetimeDTypeMeta || b is DatetimeDTypeMeta ||
                     signature.Output is DatetimeDTypeMeta || signature.SecondOutput is DatetimeDTypeMeta)
                loop = ResolveTemporalUfuncDTypes(name, effectiveLeft, effectiveRight, effectiveA, b, signature, comparison, a);
            else
                loop = ResolveNumericUfuncDTypes(name, effectiveA, b, signature, comparison, reduction, outputs, a);

            if (!legacyTemporal && !legacyTextAdd && !legacyTextMultiply && !signature.Matches(loop))
            {
                if (variable)
                    throw outputs == 1 ? new UFuncNoLoopError(name, 2, a, b, signature.Output)
                        : new UFuncNoLoopError(name, 2, a, b, signature.Output, signature.SecondOutput);
                throw NoMatchingUfuncLoop(name);
            }

            if (!(logical && loop.Left == DType.Boolean))
            {
                if (!CanAdoptUfuncWeakScalar(left.Weak, loop.Left) && !DTypeCasting.CanCastTypeTo(firstInput, loop.Left, casting))
                    throw new UFuncInputCastingError(name, 2, DTypeCasting.CastingToString(casting), firstInput, loop.Left, 0);
                if (!CanAdoptUfuncWeakScalar(right.Weak, loop.Right) && !DTypeCasting.CanCastTypeTo(right.Descriptor, loop.Right, casting))
                    throw new UFuncInputCastingError(name, 2, DTypeCasting.CastingToString(casting), right.Descriptor, loop.Right, 1);
            }

            ValidateResolvedOutput(name, outputs, casting, loop.Output, reduction ? left.Descriptor : output, 2);
            if (outputs == 2)
                ValidateResolvedOutput(name, outputs, casting, loop.SecondOutput, secondOutput, 3);
            if (reduction && !DTypeCasting.EquivTypes(loop.Left, loop.Output))
                throw new TypeError($"the resolved dtypes are not compatible with {name}.resolve_dtypes. " +
                    $"Resolved ({loop.Left.ToString(true)}, {loop.Right.ToString(true)}, {loop.Output.ToString(true)})");
            return loop;
        }

        private static bool CanAdoptUfuncWeakScalar(DTypeMeta weak, DType loop)
            => weak is not null && (weak == DTypeRegistry.PyLong && loop.kind is 'i' or 'u' or 'f' or 'c' ||
                weak == DTypeRegistry.PyFloat && loop.kind is 'f' or 'c' || weak == DTypeRegistry.PyComplex && loop.kind == 'c');

        private static void ValidateResolvedOutput(string name, int outputs, NPY_CASTING casting, DType from, DType to, int index)
        {
            if (to is not null && !DTypeCasting.CanCastTypeTo(from, to, casting))
                throw new UFuncOutputCastingError(name, outputs, DTypeCasting.CastingToString(casting), from, to, index);
        }

        private static bool IsComparisonUfunc(string name)
            => name is "equal" or "not_equal" or "less" or "less_equal" or "greater" or "greater_equal";

        private static bool IsLogicalUfunc(string name)
            => name is "logical_and" or "logical_or" or "logical_xor";

        private static bool IsFloatTierUfunc(string name)
            => name is "arctan2" or "hypot" or "logaddexp" or "logaddexp2" or "nextafter" or "copysign" or "heaviside";

        private static bool IsIntegerUfunc(string name)
            => name is "bitwise_and" or "bitwise_or" or "bitwise_xor" or "left_shift" or "right_shift" or "gcd" or "lcm";

        private static bool IsExtremumUfunc(string name) => name is "maximum" or "minimum" or "fmax" or "fmin";

        private static bool IsFlexibleUfuncDType(DTypeMeta type)
            => type?.Kind is 'S' or 'U' or 'T' or 'V' || type is VStringDTypeMeta;

        private static bool IsBinaryUfuncNumber(DTypeMeta type) => type.Kind is 'b' or 'i' or 'u' or 'f' or 'c';

        private static TypeError NoMatchingUfuncLoop(string name)
            => new($"No loop matching the specified signature and casting was found for ufunc {name}");

        private static DType DescriptorForLoop(DType source, DTypeMeta loop)
        {
            if (loop is PyScalarDTypeMeta)
                return loop.default_descr();
            if (source?.Meta == loop)
                return loop.ensure_canonical(source);
            if (source is not null && loop is StringDTypeMeta && source.Meta is not VStringDTypeMeta)
                return DTypePromotion.CastDescrToDType(source, loop);
            return loop.default_descr();
        }

        private static BinaryUfuncLoop ResolveLogicalDTypes(string name, DTypeMeta a, DTypeMeta b, BinaryUfuncSignature signature, bool reduction)
        {
            DType type = !reduction && a == b && IsBinaryUfuncNumber(a) ? a.default_descr() : DType.Boolean;
            DTypeMeta requested = signature.Left ?? signature.Right;
            if (!reduction && requested is not null && requested != DTypeRegistry.Bool &&
                IsBinaryUfuncNumber(requested) && signature.Output is null or { Kind: 'b' })
            {
                DType numeric = requested.default_descr();
                if ((signature.Left is not null || CanAdoptUfuncWeakScalar(a, numeric)
                        || DTypeCasting.CanCastTypeTo(a.default_descr(), numeric, NPY_CASTING.NPY_SAFE_CASTING)) &&
                    (signature.Right is not null || CanAdoptUfuncWeakScalar(b, numeric)
                        || DTypeCasting.CanCastTypeTo(b.default_descr(), numeric, NPY_CASTING.NPY_SAFE_CASTING)))
                    type = numeric;
            }
            BinaryUfuncLoop loop = new(type, type, DType.Boolean);
            if (signature.Matches(loop))
                return loop;
            if (a is VStringDTypeMeta || b is VStringDTypeMeta || signature.Output is VStringDTypeMeta)
                throw new UFuncNoLoopError(name, 2, a, b, signature.Output);
            throw NoMatchingUfuncLoop(name);
        }

        private static BinaryUfuncLoop ResolveComparisonReduction(string name, DTypeMeta a, DTypeMeta b, BinaryUfuncSignature signature)
        {
            if (b == DTypeRegistry.Bool && IsFlexibleUfuncDType(a))
                throw new UFuncNoLoopError(name, 2, a, b, signature.Output);
            if (signature.Left is null && b == DTypeRegistry.Bool ||
                signature.Left == DTypeRegistry.Bool && (signature.Right is null || signature.Right == DTypeRegistry.Bool) &&
                a is not VStringDTypeMeta && b is not VStringDTypeMeta)
                return BinaryUfuncLoop.Uniform(DType.Boolean);
            if (b is VStringDTypeMeta || a is VStringDTypeMeta ||
                signature == default && a is not null && a is not DatetimeDTypeMeta && b is DatetimeDTypeMeta)
                throw new UFuncNoLoopError(name, 2, a ?? DTypeRegistry.Bool, b, signature.Output);
            throw NoMatchingUfuncLoop(name);
        }

        private static BinaryUfuncLoop ResolveNumericUfuncDTypes(string name, DTypeMeta a, DTypeMeta b,
            BinaryUfuncSignature signature, bool comparison, bool reduction, int outputs, DTypeMeta originalFirst)
        {
            bool floatTier = IsFloatTierUfunc(name);
            DTypeMeta requestedOutput = signature.Output ?? signature.SecondOutput;
            bool partialPair = outputs == 2 && requestedOutput is not null &&
                (signature.Output is null || signature.SecondOutput is null);
            bool fixedOutput = !comparison && requestedOutput is not null &&
                (!partialPair || CanSelectPartlySpecifiedPair(a, b, requestedOutput, signature));
            if (comparison && a == DTypeRegistry.PyLong && b == DTypeRegistry.PyLong)
            {
                DType objectLoop = NDScalarType.Object_.ToDescriptor();
                return new BinaryUfuncLoop(objectLoop, objectLoop, DType.Boolean);
            }

            // The signed/unsigned 64-bit comparison loops compare the inputs at their original widths.
            if (comparison && (signature.Output is null || signature.Output == DTypeRegistry.Bool))
            {
                if (a.Kind == 'i' && b.TypeCode == NPTypeCode.UInt64 && (signature.Left is null || a.TypeCode == NPTypeCode.Int64))
                    return new BinaryUfuncLoop(DType.Int64, DType.UInt64, DType.Boolean);
                if (b.Kind == 'i' && a.TypeCode == NPTypeCode.UInt64 && (signature.Right is null || b.TypeCode == NPTypeCode.Int64))
                    return new BinaryUfuncLoop(DType.UInt64, DType.Int64, DType.Boolean);
            }

            DTypeMeta common = fixedOutput ? signature.Output ?? signature.SecondOutput : DTypePromotion.CommonDType(a, b);
            if (common._abstract)
                common = common.default_descr().Meta;
            DTypeMeta lane = common;
            if (floatTier && !fixedOutput && !IsFloatTierDtype(common.TypeCode))
            {
                NPTypeCode t = a._abstract || b._abstract
                    ? common.TypeCode.PromoteToFloatLoop()
                    : PromoteATan2Binary(a.TypeCode, b.TypeCode);
                if (common.Kind is 'b' or 'i' or 'u')
                    lane = DTypeRegistry.FromTypeCode(t);
            }
            if (name == "divide" && !fixedOutput && PromoteTrueDivisionLoop(common.TypeCode) != common.TypeCode)
                lane = DTypeRegistry.Double;
            if (name == "float_power" && !fixedOutput)
                lane = FloatPowerLoop(a, b);
            if (!fixedOutput && signature == default && a != b &&
                !comparison && name is not ("add" or "subtract" or "multiply" or "gcd" or "lcm") && !IsExtremumUfunc(name))
                lane = CanonicalSequentialLoop(lane);

            if (name == "subtract" && lane == DTypeRegistry.Bool)
                throw new TypeError("numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.");
            if (!fixedOutput && lane == DTypeRegistry.Bool &&
                name is "floor_divide" or "remainder" or "fmod" or "power" or "divmod" or "left_shift" or "right_shift")
                lane = DTypeRegistry.Int8;
            if (comparison && reduction && lane != DTypeRegistry.Bool)
                throw NoMatchingUfuncLoop(name);

            if (!SupportsNumericUfuncLoop(name, lane))
            {
                if (name is "gcd" or "lcm" && (fixedOutput || signature == default))
                    throw NDStringUfuncs.VStringNoLoop(name, [originalFirst, b], signature.Output);
                if (signature != default)
                    throw NoMatchingUfuncLoop(name);
                throw NDStringUfuncs.NotSupportedForInputTypes(name);
            }

            DType descriptor = lane.default_descr();
            return comparison ? new BinaryUfuncLoop(descriptor, descriptor, DType.Boolean) : BinaryUfuncLoop.Uniform(descriptor, outputs);
        }

        private static bool CanSelectPartlySpecifiedPair(DTypeMeta a, DTypeMeta b, DTypeMeta requested, BinaryUfuncSignature signature)
        {
            if (!SupportsNumericUfuncLoop("divmod", requested))
                return false;
            DType target = requested.default_descr();
            return (signature.Left is not null || DTypeCasting.CanCastTypeTo(a.default_descr(), target, NPY_CASTING.NPY_SAFE_CASTING))
                && (signature.Right is not null || DTypeCasting.CanCastTypeTo(b.default_descr(), target, NPY_CASTING.NPY_SAFE_CASTING));
        }

        private static DTypeMeta CanonicalSequentialLoop(DTypeMeta selected)
            // The legacy linear search walks C int before C long, and double before long double.
            => selected.TypeCode switch
            {
                NPTypeCode.Int32 => DTypeRegistry.CInt,
                NPTypeCode.UInt32 => DTypeRegistry.CUInt,
                NPTypeCode.Double => DTypeRegistry.Double,
                NPTypeCode.Complex => DTypeRegistry.Complex128,
                _ => selected
            };

        private static bool SupportsNumericUfuncLoop(string name, DTypeMeta lane)
        {
            if (IsFloatTierUfunc(name))
                return IsFloatTierDtype(lane.TypeCode);
            if (IsIntegerUfunc(name))
                return lane.Kind is 'i' or 'u' || lane.Kind == 'b' && name is "bitwise_and" or "bitwise_or" or "bitwise_xor";
            return name switch
            {
                "float_power" => lane == DTypeRegistry.Double || lane == DTypeRegistry.LongDouble ||
                    lane == DTypeRegistry.Complex128 || lane == DTypeRegistry.CLongDouble,
                "divide" => lane.Kind is 'f' or 'c',
                "floor_divide" or "remainder" or "fmod" or "divmod" => lane.Kind is 'i' or 'u' or 'f',
                "power" => lane.Kind is 'i' or 'u' or 'f' or 'c',
                _ => IsBinaryUfuncNumber(lane)
            };
        }

        private static NPTypeCode PromoteTrueDivisionLoop(NPTypeCode type)
            => type.GetGroup() < 3 ? NPTypeCode.Double : type;

        private static DTypeMeta FloatPowerLoop(DTypeMeta left, DTypeMeta right)
        {
            bool extended = left == right && (left == DTypeRegistry.LongDouble || left == DTypeRegistry.CLongDouble);
            bool complex = left.Kind == 'c' || right.Kind == 'c'
                || left == DTypeRegistry.PyComplex || right == DTypeRegistry.PyComplex;
            return complex ? extended ? DTypeRegistry.CLongDouble : DTypeRegistry.Complex128
                : extended ? DTypeRegistry.LongDouble : DTypeRegistry.Double;
        }
    }
}
