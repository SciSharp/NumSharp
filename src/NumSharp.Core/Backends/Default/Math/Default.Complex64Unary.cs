using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private unsafe NDArray ExecuteComplex64PowerUnary(NDArray input, UnaryOp operation, NDArray output, NDArray where,
            FloatingPointErrors.State errors, FloatingPointStatus status)
        {
            NDInnerLoopFunc kernel = operation switch
            {
                UnaryOp.Square => RunComplex64PowerUnaryChunk<Complex64Square>,
                UnaryOp.Reciprocal => RunComplex64PowerUnaryChunk<Complex64Reciprocal>,
                _ => RunComplex64PowerUnaryChunk<Complex64Sqrt>
            };
            return ExecuteComplex64Unary(UfuncName(operation), input, NPTypeCode.Complex64, output, where, kernel, errors, status);
        }

        private interface IComplex64PowerUnary
        {
            static abstract Complex64 Compute(Complex64 input);
        }

        private readonly struct Complex64Square : IComplex64PowerUnary
        {
            public static Complex64 Compute(Complex64 input) => NDComplexMath.Square64(input);
        }

        private readonly struct Complex64Reciprocal : IComplex64PowerUnary
        {
            public static Complex64 Compute(Complex64 input) => IndexedComplex64Reciprocal(input);
        }

        private readonly struct Complex64Sqrt : IComplex64PowerUnary
        {
            public static Complex64 Compute(Complex64 input) => IndexedComplex64Sqrt(input);
        }

        private static unsafe void RunComplex64PowerUnaryChunk<TOp>(void** data, long* strides, long count, void* unused)
            where TOp : struct, IComplex64PowerUnary
        {
            byte* source = (byte*)data[0], destination = (byte*)data[1];
            for (long i = 0; i < count; i++)
            {
                Unsafe.WriteUnaligned(destination, TOp.Compute(Unsafe.ReadUnaligned<Complex64>(source)));
                source += strides[0];
                destination += strides[1];
            }
        }

        [NDScoped]
        private unsafe NDArray ExecuteComplex64Unary(string name, NDArray source, NPTypeCode outputType,
            NDArray @out, NDArray where, NDInnerLoopFunc kernel, FloatingPointErrors.State errors = null,
            FloatingPointStatus status = FloatingPointStatus.None)
        {
            const NPTypeCode inputType = NPTypeCode.Complex64;
            ValidateWhereMask(where);
            if (@out is not null && @out.typecode == NPTypeCode.String)
                return IntoTextOut(name, outputType, source.Shape, new[] { source }, @out, where,
                    mask => ExecuteComplex64Unary(name, source, outputType, null, mask, kernel, errors, status));
            if (@out is not null)
                ValidateOutCast(outputType, @out.typecode, name, nin: 1, outDescriptor: @out.dtype);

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
            NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP |
                                      NDIterGlobalFlags.ZEROSIZE_OK;
            NPTypeCode[] operandTypes = null;
            if (buffer)
            {
                flags |= NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.GROWINNER | NDIterGlobalFlags.DELAY_BUFALLOC;
                operandTypes = where is null
                    ? new[] { inputType, outputType }
                    : new[] { inputType, outputType, NPTypeCode.Empty };
            }

            using NDIterRef iter = NDIterRef.UfuncNew(operands.Length, operands, flags, NPY_ORDER.NPY_KEEPORDER,
                buffer ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING, operandFlags, operandTypes,
                byteStridedLoop: true);
            try
            {
                iter.ForEach(kernel);
                if (status != FloatingPointStatus.None)
                    errors.Report(name, status);
            }
            // Report before resolving the iterator's temporary writeback, as NumPy's unary loop does.
            catch (Exception) when (iter.MarkFailed()) { }
            return @out is null && where is null ? result.PyArray_Return() : result;
        }
    }
}
