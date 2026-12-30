using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    internal readonly record struct UnaryUfuncSignature(DTypeMeta Input, DTypeMeta Output, DTypeMeta SecondOutput)
    {
        internal bool Matches(in UnaryUfuncLoop loop) => loop.Input is not null &&
            (Input is null || Input == loop.Input.Meta) &&
            (Output is null || Output == loop.Output.Meta) &&
            (SecondOutput is null || SecondOutput == loop.SecondOutput?.Meta);
    }

    internal readonly record struct UnaryUfuncLoop(DType Input, DType Output, DType SecondOutput = null);

    public partial class DefaultEngine
    {
        internal static UnaryUfuncLoop ResolveUnaryUfuncDTypes(string name, UfuncDTypeOperand input, DType output,
            DType secondOutput, UnaryUfuncSignature signature, NPY_CASTING casting, int outputs)
        {
            UnaryUfuncLoop loop = signature == default
                ? ResolveDefaultUnaryUfuncDTypes(name, input.Descriptor)
                : ResolveUnarySignature(name, input, signature, outputs);

            if (!ReferenceEquals(input.Descriptor, loop.Input) && (input.Weak is null || signature.Input is null) &&
                !CanAdoptUfuncWeakScalar(input.Weak, loop.Input) &&
                !DTypeCasting.CanCastTypeTo(input.Descriptor, loop.Input, casting))
                throw new UFuncInputCastingError(name, 1, DTypeCasting.CastingToString(casting), input.Descriptor, loop.Input, 0);
            ValidateResolvedOutput(name, outputs, casting, loop.Output, output, 1);
            if (outputs == 2)
                ValidateResolvedOutput(name, outputs, casting, loop.SecondOutput, secondOutput, 2);
            return loop;
        }

        internal static UnaryUfuncLoop ResolveDefaultUnaryUfuncDTypes(string name, DType input)
        {
            UnaryUfuncLoop loop = DefaultUnaryLoop(name, input);
            if (loop.Input is not null)
                return loop;
            if (name == "negative" && input.Meta == DTypeRegistry.Bool)
                throw BooleanNegativeError();
            if (UsesUnaryClassError(name) || input.Meta is VStringDTypeMeta)
                throw UnaryClassError(name, input.Meta, default, name is "modf" or "frexp" ? 2 : 1);
            if (name == "isnat")
                throw IsNaTOnlyTemporal();
            throw NDStringUfuncs.NotSupportedForInputTypes(name);
        }

        private static UnaryUfuncLoop DefaultUnaryLoop(string name, DType input)
        {
            DTypeMeta type = input.Meta;
            if (HasUnaryLoop(name, type))
                return BuildUnaryLoop(name, type.ensure_canonical(input));
            if (type == DTypeRegistry.Bool && name is "square" or "reciprocal" or "conjugate" or "bitwise_count")
                return BuildUnaryLoop(name, PromoteBooleanArithmeticLoop(type.TypeCode));
            if (type.Kind is 'b' or 'i' or 'u' && UsesUnaryFloatPromotion(name))
                return BuildUnaryLoop(name, PromoteUnaryFloatInput(type.TypeCode));
            return default;
        }

        private static UnaryUfuncLoop ResolveUnarySignature(string name, UfuncDTypeOperand operand, UnaryUfuncSignature signature, int outputs)
        {
            DType input = operand.Descriptor;
            DTypeMeta effectiveInput = signature.Input ?? operand.Meta;
            UnaryUfuncLoop natural = DefaultUnaryLoop(name, input);
            if (name == "isnat")
            {
                if (signature.Input is VStringDTypeMeta || signature.Output is VStringDTypeMeta)
                    throw UnaryClassError(name, effectiveInput, signature, outputs);
                // NumPy's legacy isnat resolver inspects the original operand and elides the signature.
                if (natural.Input is not null)
                    return natural;
                if (operand.Weak is not null && signature.Input is DatetimeDTypeMeta fixedType &&
                    (signature.Output is null || signature.Output == DTypeRegistry.Bool))
                    return BuildUnaryLoop(name, fixedType.default_descr());
                if (input.Meta is VStringDTypeMeta)
                {
                    if (signature.Input is DatetimeDTypeMeta temporal)
                        throw new TypeError($"cannot cast dtype {input.ToString(true)} to {temporal}.");
                    if (signature.Input is null)
                        throw UnaryClassError(name, effectiveInput, signature, outputs);
                }
                throw IsNaTOnlyTemporal();
            }
            if (signature.Matches(natural))
                return natural;
            bool legacy = effectiveInput is not VStringDTypeMeta && signature.Output is not VStringDTypeMeta &&
                signature.SecondOutput is not VStringDTypeMeta;

            if (signature.Input is not null)
            {
                if (HasUnaryLoop(name, effectiveInput))
                {
                    // The legacy datetime resolvers reuse the actual operand's descriptor and unit.
                    UnaryUfuncLoop direct = BuildUnaryLoop(name, DescriptorForLoop(input, effectiveInput));
                    if (signature.Matches(direct))
                        return effectiveInput is DatetimeDTypeMeta && operand.Weak is null
                            ? ResolveLegacyUnaryTemporalLoop(name, input, effectiveInput, natural)
                            : direct;
                }
            }

            if (legacy && (input.kind == 'm' && name == "sign" || input.Meta is DatetimeDTypeMeta && IsUnaryClassifier(name)))
                return natural;

            if (signature.Input is null && legacy)
            {
                DTypeMeta requested = signature.Output ?? signature.SecondOutput;
                if (requested is not null)
                {
                    // Unspecified input slots first search loops to which the source can safely cast.
                    if (TryUnaryOutputLoop(name, input, signature, requested, out UnaryUfuncLoop selected))
                        return selected.Input.Meta is DatetimeDTypeMeta && operand.Weak is null
                            ? ResolveLegacyUnaryTemporalLoop(name, input, selected.Input.Meta, natural)
                            : selected;

                    // A homogeneous output signature is the spelling of dtype=. After the safe search, NumPy
                    // retries with that same input fixed, then validates the actual cast against casting=.
                    if (signature.Output is not null && (outputs == 1 || signature.Output == signature.SecondOutput) &&
                        HasUnaryLoop(name, requested))
                    {
                        UnaryUfuncLoop fallback = BuildUnaryLoop(name, DescriptorForLoop(input, requested));
                        if (signature.Matches(fallback))
                            return requested is DatetimeDTypeMeta
                                ? ResolveLegacyUnaryTemporalLoop(name, input, requested, natural)
                                : fallback;
                    }
                }
            }

            if (!legacy)
                throw UnaryClassError(name, effectiveInput, signature, outputs);
            if (signature.Output == DTypeRegistry.Bool && signature.Input is null ||
                signature.Input == DTypeRegistry.Bool && signature.Output == DTypeRegistry.Bool)
            {
                if (name == "negative" && input.Meta is not VStringDTypeMeta)
                    throw BooleanNegativeError();
                if (input.Meta is not VStringDTypeMeta && (name is "positive" or "sign") ||
                    name == "signbit" && signature.Input is not null)
                    throw UnaryClassError(name, effectiveInput, signature, outputs);
            }
            if (signature.Output is null && signature.SecondOutput is null &&
                (signature.Input?.Kind is 'b' or 'i' or 'u' && UsesUnaryFloatPromotion(name) ||
                 signature.Input == DTypeRegistry.Bool && name is "reciprocal" or "square" or "conjugate" or "bitwise_count"))
                throw UnaryClassError(name, effectiveInput, signature, outputs);
            if (name == "absolute" && signature.Input is null && signature.Output?.Kind == 'c' && input.kind != 'c')
                throw UnaryClassError(name, effectiveInput, signature, outputs);
            if (name == "sign" && input.Meta is not VStringDTypeMeta && signature.Output == DTypeRegistry.TimeDelta64 &&
                (signature.Input is null || signature.Input == signature.Output))
                throw UnaryClassError(name, effectiveInput, signature, outputs);
            throw NoMatchingUfuncLoop(name);
        }

        private static UnaryUfuncLoop ResolveLegacyUnaryTemporalLoop(string name, DType input, DTypeMeta selected,
            UnaryUfuncLoop natural)
        {
            // Parametric legacy loops call their descriptor resolver with the actual operand and no signature.
            if (input.Meta is VStringDTypeMeta)
                throw new TypeError($"cannot cast dtype {input.ToString(true)} to {selected}.");
            if (natural.Input is not null)
                return natural;
            if (name == "negative" && input.Meta == DTypeRegistry.Bool)
                throw BooleanNegativeError();
            if (UsesUnaryClassError(name))
            {
                DType canonical = input.Meta.ensure_canonical(input);
                return new UnaryUfuncLoop(canonical, canonical);
            }
            throw NDStringUfuncs.NotSupportedForInputTypes(name);
        }

        private static bool TryUnaryOutputLoop(string name, DType input, UnaryUfuncSignature signature,
            DTypeMeta requested, out UnaryUfuncLoop loop)
        {
            if (TrySafeUnaryCandidate(name, input, signature, requested, out loop))
                return true;
            // Absolute's complex loops have a real result. They are visited after the real loops of that width.
            DTypeMeta complex = requested == DTypeRegistry.Single ? DTypeRegistry.Complex64 :
                requested == DTypeRegistry.Double ? DTypeRegistry.Complex128 :
                requested == DTypeRegistry.LongDouble ? DTypeRegistry.CLongDouble : null;
            return name == "absolute" && complex is not null && TrySafeUnaryCandidate(name, input, signature, complex, out loop);
        }

        private static bool TrySafeUnaryCandidate(string name, DType input, UnaryUfuncSignature signature,
            DTypeMeta candidate, out UnaryUfuncLoop loop)
        {
            loop = HasUnaryLoop(name, candidate) ? BuildUnaryLoop(name, DescriptorForLoop(input, candidate)) : default;
            return signature.Matches(loop) && DTypeCasting.CanCastTypeTo(input, loop.Input, NPY_CASTING.NPY_SAFE_CASTING);
        }

        private static bool HasUnaryLoop(string name, DTypeMeta type) => name switch
        {
            "positive" or "negative" or "sign" => type.Kind is 'i' or 'u' or 'f' or 'c' or 'm',
            "absolute" => type.Kind is 'b' or 'i' or 'u' or 'f' or 'c' or 'm',
            "reciprocal" or "square" or "conjugate" => type.Kind is 'i' or 'u' or 'f' or 'c',
            "bitwise_count" => type.Kind is 'i' or 'u',
            "invert" => type.Kind is 'b' or 'i' or 'u',
            "logical_not" => type.Kind is 'b' or 'i' or 'u' or 'f' or 'c',
            "isfinite" or "isinf" => type.Kind is 'b' or 'i' or 'u' or 'f' or 'c' or 'm' or 'M',
            "isnan" => type.Kind is 'b' or 'i' or 'u' or 'f' or 'c' or 'm' or 'M' || type is VStringDTypeMeta,
            "isnat" => type is DatetimeDTypeMeta,
            "floor" or "ceil" or "trunc" => type.Kind is 'b' or 'i' or 'u' or 'f',
            "cbrt" or "signbit" or "modf" or "frexp" or "deg2rad" or "degrees" or "rad2deg" or "radians" or
                "fabs" or "spacing" => type.Kind == 'f',
            "sqrt" or "exp" or "exp2" or "expm1" or "log" or "log2" or "log10" or "log1p" or
                "sin" or "cos" or "tan" or "arcsin" or "arccos" or "arctan" or "rint" or "arccosh" or "arcsinh" or
                "arctanh" or "cosh" or "sinh" or "tanh" => type.Kind is 'f' or 'c',
            _ => false,
        };

        private static bool IsUnaryClassifier(string name) => name is "isfinite" or "isinf" or "isnan";

        private static bool UsesUnaryFloatPromotion(string name)
            => name is "sqrt" or "cbrt" or "exp" or "exp2" or "expm1" or "log" or "log2" or "log10" or "log1p" or
                "sin" or "cos" or "tan" or "arcsin" or "arccos" or "arctan" or "signbit" or "rint" or "modf" or "frexp" or
                "arccosh" or "arcsinh" or "arctanh" or "cosh" or "sinh" or "tanh" or "deg2rad" or "degrees" or "rad2deg" or
                "radians" or "fabs" or "spacing";

        private static bool UsesUnaryClassError(string name) => name is "positive" or "sign" or "negative" or "absolute";

        private static UnaryUfuncLoop BuildUnaryLoop(string name, DType input)
        {
            DType output = name switch
            {
                "logical_not" or "signbit" or "isfinite" or "isinf" or "isnan" or "isnat" => DType.Boolean,
                "bitwise_count" => DType.Byte,
                "sign" when input.kind == 'm' => DType.Double,
                "absolute" when input.Meta == DTypeRegistry.CLongDouble => DTypeRegistry.LongDouble.default_descr(),
                "absolute" when input.Meta == DTypeRegistry.Complex64 => DType.Single,
                "absolute" when input.Meta == DTypeRegistry.Complex128 => DType.Double,
                _ => input,
            };
            return new UnaryUfuncLoop(input, output, name switch
            {
                "modf" => output,
                "frexp" => FrexpExponentDType,
                _ => null,
            });
        }

        private static TypeError UnaryClassError(string name, DTypeMeta input, UnaryUfuncSignature signature, int outputs)
            => outputs == 1 ? new UFuncNoLoopError(name, 1, input, signature.Output) :
                new UFuncNoLoopError(name, 1, input, signature.Output, signature.SecondOutput);

        private static TypeError BooleanNegativeError()
            => new("The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.");
    }
}
