using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static DType ResolvedActualScalarDescriptor(UfuncDTypeOperand input, DType loop, DTypeMeta signature)
        {
            if (input.Weak is not { } weak)
                return input.Descriptor;
            DTypeMeta scalar = signature ?? weak.common_dtype(loop.Meta) ?? loop.Meta.common_dtype(weak);
            return scalar?.default_descr() ?? input.Descriptor;
        }

        // These descriptor-only calls check castability without interpreting bytes or
        // handing a structured operand to a numeric kernel.
        private static bool CanCastResolvedDescriptor(DType from, DType to, NPY_CASTING casting)
        {
            if (from.Meta is VoidDTypeMeta)
            {
                if (casting != NPY_CASTING.NPY_UNSAFE_CASTING)
                    return false;
                if (from.RecordLayout is { } record)
                    return record.Ordered.Length == 1 && CanCastResolvedDescriptor(record.Ordered[0].DType, to, casting);
                return from.SubarrayLayout is not { } subarray || CanCastResolvedDescriptor(subarray.BaseType, to, casting);
            }
            if (to.Meta is VoidDTypeMeta)
            {
                if (to.RecordLayout is { } record)
                {
                    if (casting != NPY_CASTING.NPY_UNSAFE_CASTING)
                        return false;
                    foreach (StructuredDTypeLayout.Field field in record.Ordered)
                        if (!CanCastResolvedDescriptor(from, field.DType, casting))
                            return false;
                    return true;
                }
                if (to.SubarrayLayout is { } subarray)
                    return casting >= NPY_CASTING.NPY_SAFE_CASTING && CanCastResolvedDescriptor(from, subarray.BaseType, casting);
                return casting == NPY_CASTING.NPY_UNSAFE_CASTING || casting >= NPY_CASTING.NPY_SAFE_CASTING &&
                    (to.itemsize == 0 || to.itemsize >= from.itemsize);
            }
            return DTypeCasting.CanCastTypeTo(from, to, casting);
        }
    }
}
