using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static readonly NDIterPerOpFlags[] IntegerPowerWritebackFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP
        };

        private struct IntegerPowerWritebackState
        {
            internal bool Masked;
            internal bool Failed;
        }

        private static unsafe void RunIntegerPowerUntilError(NDArray lhs, NDArray rhs, NDArray target,
            NPTypeCode loop, NDArray where)
        {
            bool masked = where is not null;
            NDArray[] operands = masked ? new[] { lhs, rhs, target, where } : new[] { lhs, rhs, target };
            NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP |
                NDIterGlobalFlags.BUFFERED | NDIterGlobalFlags.GROWINNER | NDIterGlobalFlags.DELAY_BUFALLOC;
            // Keep the output buffer in its own dtype. A read/write buffer keeps
            // unwritten cells, including values that the power loop cannot represent.
            NPTypeCode[] dtypes = masked
                ? new[] { loop, loop, NPTypeCode.Empty, NPTypeCode.Empty }
                : new[] { loop, loop, NPTypeCode.Empty };
            using NDIterRef iter = NDIterRef.MultiNew(operands.Length, operands, flags, NPY_ORDER.NPY_KEEPORDER,
                NPY_CASTING.NPY_UNSAFE_CASTING, masked ? s_ufuncBinaryOutMaskedFlags : IntegerPowerWritebackFlags, dtypes);
            NDCastInfo cast = target.typecode == loop && target.dtype.isnative ? null
                : DTypeCasting.GetDTypeTransferFunction(false, 0, 0, DType.From(loop), target.dtype, false, out _);
            NDInnerLoopFunc run = loop switch
            {
                NPTypeCode.SByte => IntegerPowerLoop<sbyte>(cast),
                NPTypeCode.Int16 => IntegerPowerLoop<short>(cast),
                NPTypeCode.Int32 => IntegerPowerLoop<int>(cast),
                _ => IntegerPowerLoop<long>(cast)
            };
            IntegerPowerWritebackState state = new() { Masked = masked };
            iter.ForEach(run, &state);
            if (state.Failed)
            {
                _ = iter.MarkFailed();
                throw new ValueError(NegativeIntegerPower);
            }
        }

        private static unsafe NDInnerLoopFunc IntegerPowerLoop<T>(NDCastInfo cast) where T : unmanaged, IBinaryInteger<T>
            => (data, strides, count, auxiliary) => IntegerPowerChunk<T>(data, strides, count, auxiliary, cast);

        private static unsafe void IntegerPowerChunk<T>(void** data, long* strides, long count, void* auxiliary, NDCastInfo cast)
            where T : unmanaged, IBinaryInteger<T>
        {
            ref IntegerPowerWritebackState state = ref *(IntegerPowerWritebackState*)auxiliary;
            byte* mask = state.Masked ? (byte*)data[3] : null;
            for (long i = 0; i < count; i++)
            {
                if (mask != null && mask[i * strides[3]] == 0)
                    continue;
                T exponent = Unsafe.ReadUnaligned<T>((byte*)data[1] + i * strides[1]);
                if (T.IsNegative(exponent))
                {
                    // NumPy exits this inner loop but keeps the exception pending
                    // through the following runs of the outer iterator.
                    state.Failed = true;
                    return;
                }
                T value = Unsafe.ReadUnaligned<T>((byte*)data[0] + i * strides[0]);
                T result = PowerIntegerFold<T>.Power(value, exponent);
                byte* output = (byte*)data[2] + i * strides[2];
                if (cast is null)
                    Unsafe.WriteUnaligned(output, result);
                else
                    cast.Run((byte*)&result, 0, output, 0, 1);
            }
        }
    }
}
