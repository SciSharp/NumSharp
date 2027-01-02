using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static class LdexpOperandConfiguration
        {
            internal static readonly NDIterPerOpFlags[] Plain = LdexpOperandFlags(s_ufuncBinaryOutFlags);
            internal static readonly NDIterPerOpFlags[] Masked = LdexpOperandFlags(s_ufuncBinaryOutMaskedFlags);
        }

        private static NDIterPerOpFlags[] LdexpOperandFlags(NDIterPerOpFlags[] source)
        {
            NDIterPerOpFlags[] flags = (NDIterPerOpFlags[])source.Clone();
            flags[2] |= NDIterPerOpFlags.ALLOCATE;
            return flags;
        }

        // Broadcasting the operands through bounded iterator chunks avoids materializing two full Cartesian inputs.
        [NDAnchored]
        private static unsafe NDArray LdexpViaIterator(NDArray left, NDArray right, DType mantissa, NDArray output, NDArray mask,
            FloatingPointErrors.State errors)
        {
            bool narrow = ExponentFitsInt32(right.typecode);
            DType exponent = narrow ? DTypeRegistry.CInt.default_descr() : DType.Int64;
            NDArray[] operands = mask is null ? [left, right, output] : [left, right, output, mask];
            DType[] descriptors = mask is null ? [mantissa, exponent, mantissa] : [mantissa, exponent, mantissa, DType.Boolean];
            NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.BUFFERED |
                NDIterGlobalFlags.GROWINNER | NDIterGlobalFlags.ZEROSIZE_OK;
            if (output is not null)
                flags |= NDIterGlobalFlags.COPY_IF_OVERLAP;
            if (output?.Storage.IsVString == true)
                flags |= NDIterGlobalFlags.REFS_OK;
            NDIterRef iterator = NDIterRef.AdvancedNew(operands.Length, operands, flags, NPY_ORDER.NPY_KEEPORDER,
                NPY_CASTING.NPY_UNSAFE_CASTING, mask is null ? LdexpOperandConfiguration.Plain : LdexpOperandConfiguration.Masked,
                opDescrs: descriptors);
            NDArray target = iterator.GetOperandArray()[2];
            try
            {
                LdexpStatus state = new(output?.typecode ?? mantissa.typecode, errors?.Needed ?? FloatingPointStatus.None);
                try
                {
                    NDInnerLoopFunc kernel = (mantissa.typecode, narrow) switch
                    {
                        (NPTypeCode.Half, true) => LdexpChunk<Half, int>,
                        (NPTypeCode.Half, false) => LdexpChunk<Half, long>,
                        (NPTypeCode.Single, true) => LdexpChunk<float, int>,
                        (NPTypeCode.Single, false) => LdexpChunk<float, long>,
                        (NPTypeCode.Double, true) => LdexpChunk<double, int>,
                        _ => LdexpChunk<double, long>
                    };
                    iterator.ForEach(kernel, &state);
                    if ((state.Status & state.Needed) != FloatingPointStatus.None)
                        errors.Report("ldexp", state.Status);
                }
                catch
                {
                    iterator.MarkFailed();
                    throw;
                }
                finally
                {
                    iterator.Dispose();
                }
                return output ?? target.PyArray_Return();
            }
            catch
            {
                if (output is null)
                    target.Dispose();
                throw;
            }
        }

        private struct LdexpStatus(NPTypeCode destination, FloatingPointStatus needed)
        {
            internal readonly NPTypeCode Destination = destination;
            internal readonly FloatingPointStatus Needed = needed;
            internal FloatingPointStatus Status;
        }

        private static unsafe void LdexpChunk<T, TExponent>(void** pointers, long* strides, long count, void* aux)
            where T : unmanaged, IFloatingPointIeee754<T> where TExponent : unmanaged, IBinaryInteger<TExponent>
        {
            byte* left = (byte*)pointers[0], right = (byte*)pointers[1], output = (byte*)pointers[2];
            long lx = strides[0], rx = strides[1], ox = strides[2];
            ref LdexpStatus state = ref *(LdexpStatus*)aux;
            // A stride-zero exponent only needs one lane read and clamp for this segment.
            if (rx == 0 && (state.Status & state.Needed) == state.Needed)
            {
                int exponent = DirectILKernelGenerator.ClampExp(long.CreateTruncating(Unsafe.ReadUnaligned<TExponent>(right)));
                for (long i = 0; i < count; i++)
                    Unsafe.WriteUnaligned(output + i * ox, T.ScaleB(Unsafe.ReadUnaligned<T>(left + i * lx), exponent));
                return;
            }
            for (long i = 0; i < count; i++)
            {
                T value = Unsafe.ReadUnaligned<T>(left + i * lx);
                long exponent = long.CreateTruncating(Unsafe.ReadUnaligned<TExponent>(right + i * rx));
                T result = T.ScaleB(value, DirectILKernelGenerator.ClampExp(exponent));
                if ((state.Status & state.Needed) != state.Needed)
                    state.Status |= FloatingPointErrors.Ldexp(value, exponent, result) |
                        FloatingPointErrors.LdexpOutputCast(result, state.Destination);
                Unsafe.WriteUnaligned(output + i * ox, result);
            }
        }
    }
}
