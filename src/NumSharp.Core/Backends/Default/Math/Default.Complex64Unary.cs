using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        private unsafe NDArray ExecuteComplex64Unary(string name, NDArray source, NPTypeCode outputType,
            NDArray @out, NDArray where, NDInnerLoopFunc kernel)
        {
            const NPTypeCode inputType = NPTypeCode.Complex64;
            if (@out is not null && @out.typecode == NPTypeCode.String)
                return IntoTextOut(name, outputType, source.Shape, new[] { source }, @out, where,
                    mask => ExecuteComplex64Unary(name, source, outputType, null, mask, kernel));
            if (@out is not null)
                ValidateOutCast(outputType, @out.typecode, name, nin: 1);

            NDArray result = @out;
            if (result is null || where is not null || !SameDims(source.Shape, result.Shape))
            {
                Shape resultShape = where is null && @out is null
                    ? Shape.NewLikeLayout(source.Shape, 'K', source.Shape.dimensions)
                    : ResolveUfuncIterationShape(source.Shape.Clean(), new[] { source }, @out, where);
                result ??= NewArray(outputType, WhereResultShape(resultShape, source.Shape, null, where), false);
            }

            NDArray[] operands = where is null ? new[] { source, result } : new[] { source, result, where };
            NDIterPerOpFlags[] operandFlags = where is null ? s_ufuncUnaryOutFlags : s_ufuncUnaryOutMaskedFlags;
            bool buffer = source.typecode != inputType || result.typecode != outputType;
            NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
            NPTypeCode[] operandTypes = null;
            if (buffer)
            {
                flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.GROWINNER | NDIterGlobalFlags.DELAY_BUFALLOC;
                operandTypes = where is null
                    ? new[] { inputType, outputType }
                    : new[] { inputType, outputType, NPTypeCode.Empty };
            }

            using NDIterRef iter = NDIterRef.MultiNew(operands.Length, operands, flags, NPY_ORDER.NPY_KEEPORDER,
                buffer ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING, operandFlags, operandTypes);
            iter.ForEach(kernel);
            return @out is null && where is null ? result.PyArray_Return() : result;
        }
    }
}
