using System;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static BinaryUfuncLoop ResolveFlexibleUfuncDTypes(string name, DType left, DType right,
            DTypeMeta a, DTypeMeta b, DType output, BinaryUfuncSignature signature, bool comparison, bool reduction, DTypeMeta firstOperand)
        {
            bool leftVariable = a is VStringDTypeMeta, rightVariable = b is VStringDTypeMeta;
            bool vstring = leftVariable || rightVariable || signature.Output is VStringDTypeMeta;
            if (vstring)
            {
                if (name is "add" || comparison || name is "minimum" or "maximum")
                {
                    bool sameVariable = leftVariable && rightVariable;
                    bool mixUnicode = leftVariable && b == DTypeRegistry.Str || rightVariable && a == DTypeRegistry.Str;
                    if (sameVariable || mixUnicode && (name == "add" || comparison))
                    {
                        DType first = leftVariable ? left : DTypeRegistry.VString.default_descr();
                        DType second = rightVariable ? right : DTypeRegistry.VString.default_descr();
                        if (comparison && reduction)
                            throw NDStringUfuncs.VStringNoLoop(name, [DTypeRegistry.Bool, b], DTypeRegistry.Bool);
                        return new BinaryUfuncLoop(first, second,
                            comparison ? DType.Boolean : NDVStringArithmetic.BinaryOutputDescr(first, second));
                    }
                }
                if (name == "multiply" && leftVariable != rightVariable)
                {
                    DTypeMeta count = leftVariable ? b : a;
                    if (count.Kind is 'i' or 'u' || count == DTypeRegistry.PyLong)
                    {
                        DType countLoop = count.TypeCode == NPTypeCode.UInt64 ? DType.UInt64 : DType.Int64;
                        return leftVariable ? new BinaryUfuncLoop(left, countLoop, left) : new BinaryUfuncLoop(countLoop, right, right);
                    }
                }

                if (name == "divmod")
                    throw new UFuncNoLoopError(name, 2, firstOperand, b, signature.Output, signature.SecondOutput);
                throw new UFuncNoLoopError(name, 2, firstOperand, b, signature.Output);
            }

            if (a is StringDTypeMeta && b == a)
            {
                if (name == "add")
                {
                    return ResolveFixedTextAdd(left, right);
                }
                if (comparison && !reduction)
                    return new BinaryUfuncLoop(left, right, DType.Boolean);
                if (comparison && reduction)
                    throw NoMatchingUfuncLoop(name);
            }

            if (name == "multiply" && (a is StringDTypeMeta) != (b is StringDTypeMeta))
            {
                bool countFirst = b is StringDTypeMeta;
                DTypeMeta count = countFirst ? a : b;
                if (count.Kind is 'i' or 'u' || count == DTypeRegistry.PyLong || count is DatetimeDTypeMeta)
                {
                    DTypeMeta requestedCount = countFirst ? signature.Left : signature.Right;
                    if (requestedCount is not null && requestedCount != DTypeRegistry.Int64)
                        throw NoMatchingUfuncLoop(name);
                    return ResolveFixedTextMultiply(left, right, output);
                }
            }

            if (name == "add" && a is StringDTypeMeta && b is StringDTypeMeta)
                throw new UFuncBinaryResolutionError(name, left, right);
            if (comparison)
            {
                if (signature.Left is null && signature.Right is null && signature.Output == DTypeRegistry.Bool)
                    return BinaryUfuncLoop.Uniform(DType.Boolean);
                if (signature != default)
                    throw NoMatchingUfuncLoop(name);
                throw NDStringUfuncs.VStringNoLoop(name, [a, b], signature.Output);
            }
            // The legacy explicit-signature search reports failure to find a loop
            // before it attempts to validate the casts from the original operands.
            if (signature.Left is not null || signature.Right is not null)
                throw NoMatchingUfuncLoop(name);
            if (name is "gcd" or "lcm")
                throw NDStringUfuncs.NoLoop(name, left, right);
            if (IsExtremumUfunc(name) || name is "add" or "subtract" or "multiply")
                throw NDStringUfuncs.NoLoop(name, left, right);
            if (signature != default)
                throw NoMatchingUfuncLoop(name);
            throw NDStringUfuncs.NotSupportedForInputTypes(name);
        }

        private static BinaryUfuncLoop ResolveFixedTextAdd(DType left, DType right)
        {
            StringDTypeMeta type = (StringDTypeMeta)left.Meta;
            long width = ((long)left.itemsize + right.itemsize) / type.UnitSize;
            return new BinaryUfuncLoop(left, right, type.Descr(width));
        }

        private static BinaryUfuncLoop ResolveFixedTextMultiply(DType left, DType right, DType output)
        {
            bool countFirst = right.Meta is StringDTypeMeta;
            DType text = countFirst ? right : left;
            if (output is null)
                throw new TypeError("The 'out' kwarg is necessary when using the string multiply ufunc directly. Use numpy.strings.multiply to multiply strings without specifying 'out'.");
            DType result = DTypePromotion.CastDescrToDType(output, text.Meta);
            return countFirst ? new BinaryUfuncLoop(DType.Int64, text, result) : new BinaryUfuncLoop(text, DType.Int64, result);
        }
    }
}
