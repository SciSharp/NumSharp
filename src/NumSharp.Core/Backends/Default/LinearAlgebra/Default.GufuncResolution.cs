using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static BinaryUfuncLoop ResolveProductUfuncDTypes(string name, UfuncDTypeOperand left,
            UfuncDTypeOperand right, DType output, BinaryUfuncSignature signature, NPY_CASTING casting, bool reduction)
        {
            if (reduction)
                signature = signature with { Output = signature.Left };
            DTypeMeta leftClass = signature.Left ?? left.Meta;
            DTypeMeta rightClass = signature.Right ?? right.Meta;
            DTypeMeta firstClass = leftClass ?? rightClass;
            DTypeMeta requested = signature.Output;
            bool variableText = firstClass is VStringDTypeMeta || rightClass is VStringDTypeMeta || requested is VStringDTypeMeta;
            bool numeric = (firstClass is PyScalarDTypeMeta || IsBinaryUfuncNumber(firstClass)) &&
                (rightClass is PyScalarDTypeMeta || IsBinaryUfuncNumber(rightClass));

            // The generated product ufuncs use SimpleUniformOperationTypeResolver. A requested
            // output class fixes the homogeneous loop. Without it, keep the promoted class,
            // including C int, long, long double and complex long double.
            DTypeMeta selected = requested ?? (numeric ? DTypePromotion.CommonDType(firstClass, rightClass) : null);
            if (selected is PyScalarDTypeMeta)
                selected = selected.default_descr().Meta;
            if (selected is null || !IsBinaryUfuncNumber(selected) || variableText)
            {
                bool uniformOutput = requested is not null &&
                    (signature.Left is null || signature.Left == requested) &&
                    (signature.Right is null || signature.Right == requested);
                if (!variableText && signature != default && !uniformOutput)
                    throw NoMatchingUfuncLoop(name);
                bool legacyFlexible = IsFlexibleUfuncDType(firstClass) || IsFlexibleUfuncDType(rightClass);
                bool classError = uniformOutput || variableText ||
                    !legacyFlexible && (firstClass is DatetimeDTypeMeta || rightClass is DatetimeDTypeMeta);
                throw classError
                    ? new UFuncNoLoopError(name, 2, leftClass, rightClass, requested)
                    : new UFuncNoLoopError(name, 2, left.Descriptor, right.Descriptor, null);
            }
            UfuncDTypeOperand first = left.Descriptor is null ? right : left;
            DType descriptor = selected.default_descr();
            BinaryUfuncLoop loop = BinaryUfuncLoop.Uniform(descriptor);
            if (!signature.Matches(loop))
            {
                // The legacy search permits a partial signature to override the common
                // class when each remaining input can safely reach the specified loop.
                DTypeMeta fixedClass = signature.Left ?? signature.Right;
                if (requested is not null || !IsBinaryUfuncNumber(fixedClass))
                    throw NoMatchingUfuncLoop(name);
                descriptor = fixedClass.default_descr();
                loop = BinaryUfuncLoop.Uniform(descriptor);
                if (!signature.Matches(loop) ||
                    signature.Left is null && !CanSelectProductInput(first, descriptor) ||
                    signature.Right is null && !CanSelectProductInput(right, descriptor))
                    throw NoMatchingUfuncLoop(name);
            }

            ValidateProductInput(name, first, descriptor, signature.Left, casting, 0);
            ValidateProductInput(name, right, descriptor, signature.Right, casting, 1);
            DType destination = reduction ? left.Descriptor : output;
            if (destination is not null && !CanCastResolvedDescriptor(descriptor, destination, casting))
                throw new UFuncOutputCastingError(name, 1, DTypeCasting.CastingToString(casting), descriptor, destination, 2);
            return loop;
        }

        private static bool CanSelectProductInput(UfuncDTypeOperand input, DType loop)
            => CanAdoptUfuncWeakScalar(input.Weak, loop) ||
                CanCastResolvedDescriptor(input.Descriptor, loop, NPY_CASTING.NPY_SAFE_CASTING);

        private static void ValidateProductInput(string name, UfuncDTypeOperand input, DType loop, DTypeMeta signature,
            NPY_CASTING casting, int index)
        {
            DType actual = ResolvedActualScalarDescriptor(input, loop, signature);
            if (!CanCastResolvedDescriptor(actual, loop, casting))
                throw new UFuncInputCastingError(name, 2, DTypeCasting.CastingToString(casting), actual, loop, index);
        }
    }
}
