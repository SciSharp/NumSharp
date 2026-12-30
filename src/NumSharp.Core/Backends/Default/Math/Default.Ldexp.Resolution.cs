using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // NumPy's generated loops put the narrow exponent before the wide exponent within
        // the first two mantissa tiers, then keep the registered order for the other tiers.
        private static readonly BinaryUfuncLoop[] LdexpLoops =
        [
            LdexpLoop(DType.Half, DTypeRegistry.CInt),
            LdexpLoop(DType.Single, DTypeRegistry.CInt),
            LdexpLoop(DType.Half, DTypeRegistry.Int64),
            LdexpLoop(DType.Single, DTypeRegistry.Int64),
            LdexpLoop(DType.Double, DTypeRegistry.CInt),
            LdexpLoop(DType.Double, DTypeRegistry.Int64),
            LdexpLoop(DTypeRegistry.LongDouble.default_descr(), DTypeRegistry.CInt),
            LdexpLoop(DTypeRegistry.LongDouble.default_descr(), DTypeRegistry.Int64)
        ];

        private static BinaryUfuncLoop LdexpLoop(DType mantissa, DTypeMeta exponent)
            => new(mantissa, exponent.default_descr(), mantissa);

        private static BinaryUfuncLoop ResolveLdexpDTypes(UfuncDTypeOperand left, UfuncDTypeOperand right,
            DType output, BinaryUfuncSignature signature, NPY_CASTING casting, bool reduction)
        {
            if (reduction)
            {
                output = left.Descriptor;
                signature = signature with { Output = signature.Left };
            }

            UfuncDTypeOperand mantissa = left.Descriptor is null ? right : left;
            DTypeMeta requestedRight = signature.Right ?? right.Meta;
            DTypeMeta requestedLeft = signature.Left ?? left.Meta ?? requestedRight;
            foreach (BinaryUfuncLoop loop in LdexpLoops)
                if (loop.Left.Meta == requestedLeft && loop.Right.Meta == requestedRight && signature.Matches(loop))
                    return ValidateLdexpLoop(loop, mantissa, right, output, signature, casting);

            UfuncDTypeOperand searchMantissa = reduction && left.Descriptor is null && signature.Right is { } exponentClass
                ? new UfuncDTypeOperand(exponentClass.default_descr()) : mantissa;
            bool weakPair = searchMantissa.Weak is not null && right.Weak is not null;
            foreach (BinaryUfuncLoop loop in LdexpLoops)
            {
                if (!signature.Matches(loop) ||
                    !CanSelectLdexpInput(searchMantissa, loop.Left, signature.Left, weakPair, right.Descriptor) ||
                    !CanSelectLdexpInput(right, loop.Right, signature.Right, weakPair, searchMantissa.Descriptor))
                    continue;
                return ValidateLdexpLoop(loop, mantissa, right, output, signature, casting);
            }

            DTypeMeta leftClass = signature.Left ?? left.Meta;
            DTypeMeta rightClass = signature.Right ?? right.Meta;
            if (leftClass is VStringDTypeMeta || rightClass is VStringDTypeMeta || signature.Output is VStringDTypeMeta)
                throw new UFuncNoLoopError("ldexp", 2, leftClass, rightClass, signature.Output);
            throw signature == default ? IndexedSafeLoopError("ldexp") : NoMatchingUfuncLoop("ldexp");
        }

        private static bool CanSelectLdexpInput(UfuncDTypeOperand operand, DType loop, DTypeMeta signature,
            bool weakPair, DType other)
            => signature is not null || !weakPair && other.kind != 'b' && operand.Weak == DTypeRegistry.PyLong &&
                CanAdoptUfuncWeakScalar(operand.Weak, loop) ||
                DTypeCasting.CanCastTypeTo(operand.Descriptor, loop, NPY_CASTING.NPY_SAFE_CASTING);

        private static BinaryUfuncLoop ValidateLdexpLoop(BinaryUfuncLoop loop, UfuncDTypeOperand left, UfuncDTypeOperand right,
            DType output, BinaryUfuncSignature signature, NPY_CASTING casting)
        {
            ValidateLdexpInput(left, loop.Left, signature.Left, casting, 0);
            ValidateLdexpInput(right, loop.Right, signature.Right, casting, 1);
            if (output is not null && !CanCastResolvedDescriptor(loop.Output, output, casting))
                throw new UFuncOutputCastingError("ldexp", 1, DTypeCasting.CastingToString(casting), loop.Output, output, 2);
            return loop;
        }

        private static void ValidateLdexpInput(UfuncDTypeOperand operand, DType loop, DTypeMeta signature, NPY_CASTING casting, int index)
        {
            DType actual = ResolvedActualScalarDescriptor(operand, loop, signature);
            if (!CanCastResolvedDescriptor(actual, loop, casting))
                throw new UFuncInputCastingError("ldexp", 2, DTypeCasting.CastingToString(casting), actual, loop, index);
        }

        private static unsafe (DType Left, DType Right, DType Output, NDInnerLoopFunc Kernel) ResolveIndexedLdexp(DType a, DType b)
        {
            BinaryUfuncLoop loop = ResolveLdexpDTypes(new UfuncDTypeOperand(a), new UfuncDTypeOperand(b), null,
                default, NPY_CASTING.NPY_UNSAFE_CASTING, reduction: false);
            NDInnerLoopFunc kernel = (loop.Left.typecode, loop.Right.typecode) switch
            {
                (NPTypeCode.Half, NPTypeCode.Int32) => IndexedLdexp<Half, int>,
                (NPTypeCode.Half, _) => IndexedLdexp<Half, long>,
                (NPTypeCode.Single, NPTypeCode.Int32) => IndexedLdexp<float, int>,
                (NPTypeCode.Single, _) => IndexedLdexp<float, long>,
                (NPTypeCode.Double, NPTypeCode.Int32) => IndexedLdexp<double, int>,
                _ => IndexedLdexp<double, long>
            };
            return (loop.Left, loop.Right, loop.Output, kernel);
        }

        private static unsafe void IndexedLdexp<T, TExponent>(void** args, long* strides, long count, void* state)
            where T : unmanaged, IFloatingPointIeee754<T> where TExponent : unmanaged, IBinaryInteger<TExponent>
        {
            long exponent = long.CreateTruncating(*(TExponent*)args[1]);
            *(T*)args[2] = T.ScaleB(*(T*)args[0], DirectILKernelGenerator.ClampExp(exponent));
        }
    }
}
