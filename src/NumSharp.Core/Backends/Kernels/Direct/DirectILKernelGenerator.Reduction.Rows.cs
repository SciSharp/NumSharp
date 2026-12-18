using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        // Do not reorder an inexact operation or a cast into an inexact accumulator.
        internal static bool CanReduceIntegerRows(NPTypeCode input, NPTypeCode accumulator, ReductionOp op)
            => (op is ReductionOp.Sum or ReductionOp.Prod) && accumulator.IsInteger()
                && (input.IsInteger() || input is NPTypeCode.Boolean or NPTypeCode.Char);

        /// <summary>
        /// NumPy's external reduction loop for flat integer add and multiply. The iterator
        /// supplies the start of each run, including the view offset and any stride reversal.
        /// </summary>
        internal readonly unsafe struct IntegerReductionRows<T> : INDReducingInnerLoop<T>
            where T : unmanaged, INumberBase<T>
        {
            private readonly NPTypeCode _input;
            private readonly ReductionOp _op;
            private readonly long _step;
            private readonly TypedElementReductionKernel<T> _kernel;

            internal IntegerReductionRows(NPTypeCode input, ReductionOp op, long step)
            {
                _input = input;
                _op = op;
                _step = step;
                var key = new ElementReductionKernelKey(input, InfoOf<T>.NPTypeCode, op, step == 1);
                _kernel = GetTypedElementReductionKernel<T>(key);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public bool Execute(void** dataptrs, long* strides, long count, ref T accumulator)
            {
                T row = ReduceRow(dataptrs[0], count);
                if (_op == ReductionOp.Sum)
                {
                    accumulator = unchecked(accumulator + row);
                    return true;
                }

                accumulator = unchecked(accumulator * row);
                // Once the product is zero modulo the accumulator width it cannot change.
                return accumulator != T.Zero;
            }

            /// <summary>
            /// Reduce consecutive runs into a dense vector. The caller sets the first read
            /// address to the low end of each run and retains the signed step between runs.
            /// </summary>
            internal void ReduceMatrix(byte* input, long rowStepBytes, long width, T* output, long rows)
            {
                for (long i = 0; i < rows; i++)
                    output[i] = ReduceRow(input + i * rowStepBytes, width);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private T ReduceRow(void* data, long count)
            {
                if (_step == 1)
                {
                    if (_input == NPTypeCode.Boolean)
                    {
                        // Foreign bool buffers can contain any nonzero byte for true.
                        long n = CountTrueSimdHelper((bool*)data, count);
                        return _op == ReductionOp.Sum ? T.CreateTruncating(n) : n == count ? T.One : T.Zero;
                    }

                    // The axis kernels sum small integers in bounded chunks before widening
                    // to 64 bits. A same-width dtype request must retain its own loop.
                    if (_op == ReductionOp.Sum && Avx2.IsSupported && count >= 16)
                    {
                        T value = default;
                        bool summed = _input switch
                        {
                            NPTypeCode.SByte => TrySumInnermostConcrete((sbyte*)data, &value, 1, count),
                            NPTypeCode.Byte => TrySumInnermostConcrete((byte*)data, &value, 1, count),
                            NPTypeCode.Int16 => TrySumInnermostConcrete((short*)data, &value, 1, count),
                            NPTypeCode.UInt16 or NPTypeCode.Char => TrySumInnermostConcrete((ushort*)data, &value, 1, count),
                            _ => false
                        };
                        if (summed) return value;
                    }
                }

                // The direct kernel takes element strides. The callback's stride is in bytes.
                long step = _step;
                return _kernel(data, &step, &count, 1, count);
            }
        }
    }
}
