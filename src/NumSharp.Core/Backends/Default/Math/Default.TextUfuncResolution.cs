using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static int TextUnaryKind(string name) => name switch
        {
            "str_len" => NDTextElements.StrLenKind,
            "isalnum" => NDTextElements.IsAlnumKind,
            "isalpha" => NDTextElements.IsAlphaKind,
            "isdecimal" => NDTextElements.IsDecimalKind,
            "isdigit" => NDTextElements.IsDigitKind,
            "islower" => NDTextElements.IsLowerKind,
            "isnumeric" => NDTextElements.IsNumericKind,
            "isspace" => NDTextElements.IsSpaceKind,
            "istitle" => NDTextElements.IsTitleKind,
            "isupper" => NDTextElements.IsUpperKind,
            _ => throw new System.ArgumentOutOfRangeException(nameof(name))
        };

        internal static UnaryUfuncLoop ResolveTextUnaryUfuncDTypes(string name, UfuncDTypeOperand operand,
            DType output, UnaryUfuncSignature signature, NPY_CASTING casting)
            => ResolveTextUnaryUfuncDTypes(name, TextUnaryKind(name), operand, output, signature, casting);

        private static UnaryUfuncLoop ResolveTextUnaryUfuncDTypes(string name, int kind, UfuncDTypeOperand operand,
            DType output, UnaryUfuncSignature signature, NPY_CASTING casting)
        {
            DTypeMeta selected = signature.Input ?? operand.Meta;
            DType natural = kind == NDTextElements.StrLenKind ? DType.Int64 : DType.Boolean;
            if (selected is not (StringDTypeMeta or VStringDTypeMeta) ||
                selected == DTypeRegistry.Bytes && kind is NDTextElements.IsDecimalKind or NDTextElements.IsNumericKind ||
                signature.Output is { } requested && requested != natural.Meta)
                throw new UFuncNoLoopError(name, 1, selected, signature.Output);

            DType source = operand.Descriptor;
            DType input;
            if (source.Meta == selected)
                input = selected.ensure_canonical(source);
            else if (operand.Weak is not null || selected is VStringDTypeMeta)
                input = selected.default_descr();
            else if (source.Meta is VStringDTypeMeta)
                throw new TypeError($"cannot cast dtype {source.ToString(true)} to {selected}.");
            else if (source.Meta is VoidDTypeMeta && CanCastResolvedDescriptor(source, selected.default_descr(), NPY_CASTING.NPY_UNSAFE_CASTING))
                input = ((StringDTypeMeta)selected).Descr(source.itemsize);
            else
                input = selected.ensure_canonical(DTypePromotion.CastDescrToDType(source, selected));

            if (operand.Weak is null && source != input &&
                !(source.Meta is VoidDTypeMeta && selected is VStringDTypeMeta
                    ? casting >= NPY_CASTING.NPY_SAME_KIND_CASTING : CanCastResolvedDescriptor(source, input, casting)))
                throw new UFuncInputCastingError(name, 1, DTypeCasting.CastingToString(casting), source, input, 0);
            if (output is not null && !CanCastResolvedDescriptor(natural, output, casting))
                throw new UFuncOutputCastingError(name, 1, DTypeCasting.CastingToString(casting), natural, output, 1);
            return new UnaryUfuncLoop(input, natural);
        }
    }
}
