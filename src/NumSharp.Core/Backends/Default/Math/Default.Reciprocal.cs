using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise reciprocal (1/x). Integer loops truncate toward zero
        /// and use NumPy's per-dtype sentinels for division by zero.
        /// </summary>
        public override NDArray Reciprocal(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "reciprocal", nd, null, @out, where);
            ValidateWhereMask(where);
            // reciprocal has no string loop: NumPy's legacy-resolver refusal (or the dtype= input-cast text), raised before the
            // integer-identity shortcut below reads the input's type code.
            Strings.NDStringUfuncs.ThrowIfUnary("reciprocal", nd, typeCode);

            // dtype= selects the loop; the input must reach it same_kind
            // (probed: reciprocal(f8, dtype=i4) raises the input cast error;
            // reciprocal(i4, dtype=f8) -> [1., .5, .333..., .25]).
            if (typeCode.HasValue)
                ValidateUnaryInputCast(nd.GetTypeCode, typeCode.Value, "reciprocal");

            var loopType = typeCode ?? nd.GetTypeCode;
            // NumPy resolves reciprocal(bool) to the int8 loop.
            if (loopType == NPTypeCode.Boolean)
                loopType = NPTypeCode.SByte;

            // Char is a 16-bit unsigned integer (NumSharp's uint16 masquerade): NumPy
            // reciprocal(uint16) takes the integer loop (1//x, 0 for |x|>=2), NOT a float
            // loop. IsInteger() deliberately excludes Char, so admit it explicitly here.
            if (loopType.IsInteger() || loopType == NPTypeCode.Char)
            {
                // Integer loop: C-truncating 1/x with the probed per-type 1/0 sentinel.
                // The hand loop is the compute path; a provided out/where gets a masked
                // identity copy through the shared Into machinery (plan §4.3.3 temp+copy route).
                // Both Boolean values are fixed points in the int8 loop. Convert
                // them while reading the original strides, without a temporary.
                bool same = loopType == nd.GetTypeCode ||
                            (loopType == NPTypeCode.SByte && nd.GetTypeCode == NPTypeCode.Boolean);
                using var converted = same ? null : Cast(nd, loopType, copy: true);
                var tmp = ReciprocalInteger(converted ?? nd);
                if (@out is null && where is null)
                    return tmp.PyArray_Return();
                using (tmp)
                    return ExecuteUnaryOp(tmp, UnaryOp.Positive, tmp.GetTypeCode, @out, where);
            }

            return ExecuteUnaryOp(nd, UnaryOp.Reciprocal, ResolveUnaryReturnType(nd, typeCode), @out, where);
        }

        private unsafe NDArray ReciprocalInteger(NDArray nd)
        {
            var s = nd.Shape;
            bool dense = s.IsContiguous || s.IsFContiguous;
            // Match the ufunc's KEEPORDER traversal, including a permuted
            // or flipped view. Iterate its innermost axis as a single run.
            if (!dense && TryKOrderPlan(s.dimensions, new ReadOnlySpan<Shape>(in s), out var layout, out var perm))
            {
                using var view = IntoKOrder(nd, nd.ndim, perm);
                return NDArray.AdoptLayout(ReciprocalRuns(view, false), layout);
            }
            return ReciprocalRuns(nd, dense);
        }

        private unsafe NDArray ReciprocalRuns(NDArray nd, bool dense)
        {
            var s = nd.Shape;
            var shape = dense ? CanonicalResultShape(s, !s.IsContiguous) : new Shape(s.dimensions, copy: false);
            var result = NewArray(nd.GetTypeCode == NPTypeCode.Boolean ? NPTypeCode.SByte : nd.GetTypeCode, shape, false);
            if (s.size == 0) return result;

            // NumPy loops_autovec.dispatch.c.src casts 1.0 / in back to the
            // integer dtype. Preserve our pinned Windows zero results, including
            // uint64 (that out-of-range cast differs between NumPy wheels).
            switch (nd.GetTypeCode)
            {
                case NPTypeCode.Boolean:
                    BooleanReciprocals((byte*)nd.Address + s.offset, (byte*)result.Address, s, dense);
                    break;
                case NPTypeCode.SByte: Run<sbyte>(0); break;
                case NPTypeCode.Byte: Run<byte>(0); break;
                case NPTypeCode.Int16: Run<short>(0); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: Run<ushort>(0); break;
                case NPTypeCode.Int32: Run(int.MinValue); break;
                case NPTypeCode.UInt32: Run(0u); break;
                case NPTypeCode.Int64: Run(long.MinValue); break;
                case NPTypeCode.UInt64: Run(1UL << 63); break;
                default: throw new NotSupportedException($"Integer reciprocal not supported for {nd.GetTypeCode}");
            }
            GC.KeepAlive(nd);
            return result;

            void Run<T>(T zeroResult) where T : unmanaged, IBinaryInteger<T>
            {
                T* src = (T*)nd.Address + s.offset;
                T* dst = (T*)result.Address;
                if (dense)
                {
                    IntegerReciprocals(src, dst, s.size, zeroResult);
                    return;
                }

                long cols = s.dimensions[^1], step = s.strides[^1];
                for (long i = 0; i < s.size; i += cols)
                {
                    T* row = src + FlatStrideOffset(i, s.dimensions, s.strides, s.NDim);
                    if (step == 1)
                        IntegerReciprocals(row, dst + i, cols, zeroResult);
                    else if (step == 0)
                    {
                        T value = IntegerReciprocal(*row, zeroResult);
                        for (long j = 0; j < cols; j++) dst[i + j] = value;
                    }
                    else
                        for (long j = 0; j < cols; j++, row += step)
                            dst[i + j] = IntegerReciprocal(*row, zeroResult);
                }
            }
        }

        private static unsafe void BooleanReciprocals(byte* src, byte* dst, Shape shape, bool dense)
        {
            long cols = dense ? shape.size : shape.dimensions[^1];
            long step = dense ? 1 : shape.strides[^1];
            for (long i = 0; i < shape.size; i += cols)
            {
                byte* row = dense ? src : src + FlatStrideOffset(i, shape.dimensions, shape.strides, shape.NDim);
                byte* output = dst + i;
                if (step == 0)
                {
                    System.Runtime.InteropServices.NativeMemory.Fill(output, (nuint)cols, *row == 0 ? (byte)0 : (byte)1);
                    continue;
                }
                if (step != 1)
                {
                    // CopyRun shuffles reversed and step-two byte runs. Use
                    // the destination for staging, including the scalar tail.
                    NumPyMinMaxReduce.CopyRun(output, 1, row, step, cols);
                    row = output;
                }
                // Boolean views can contain any nonzero byte, even 0xff.
                long j = 0;
                if (Vector.IsHardwareAccelerated)
                    for (; j <= cols - Vector<byte>.Count; j += Vector<byte>.Count)
                    {
                        var bytes = Unsafe.ReadUnaligned<Vector<byte>>(row + j);
                        Unsafe.WriteUnaligned(output + j, Vector.Min(bytes, Vector<byte>.One));
                    }
                for (; j < cols; j++)
                    output[j] = row[j] == 0 ? (byte)0 : (byte)1;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T IntegerReciprocal<T>(T x, T zeroResult) where T : unmanaged, IBinaryInteger<T>
            => x == T.Zero ? zeroResult : x == T.One || (T.IsNegative(T.AllBitsSet) && x == T.AllBitsSet) ? x : T.Zero;

        private static unsafe void IntegerReciprocals<T>(T* src, T* dst, long count, T zeroResult)
            where T : unmanaged, IBinaryInteger<T>
        {
            // Only +1 and (for signed inputs) -1 survive truncation. Equality
            // masks avoid division and never take the absolute value of MinValue.
            long i = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                var zero = Vector512.Create(zeroResult);
                for (; i <= count - Vector512<T>.Count; i += Vector512<T>.Count)
                {
                    var x = Vector512.Load(src + i);
                    var y = Vector512.Equals(x, Vector512<T>.One) & Vector512<T>.One;
                    if (T.IsNegative(T.AllBitsSet))
                        y |= Vector512.Equals(x, Vector512<T>.AllBitsSet);
                    if (zeroResult != T.Zero)
                        y |= Vector512.Equals(x, Vector512<T>.Zero) & zero;
                    y.Store(dst + i);
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var zero = Vector256.Create(zeroResult);
                for (; i <= count - Vector256<T>.Count; i += Vector256<T>.Count)
                {
                    var x = Vector256.Load(src + i);
                    var y = Vector256.Equals(x, Vector256<T>.One) & Vector256<T>.One;
                    if (T.IsNegative(T.AllBitsSet))
                        y |= Vector256.Equals(x, Vector256<T>.AllBitsSet);
                    if (zeroResult != T.Zero)
                        y |= Vector256.Equals(x, Vector256<T>.Zero) & zero;
                    y.Store(dst + i);
                }
            }
            if (Vector128.IsHardwareAccelerated)
            {
                var zero = Vector128.Create(zeroResult);
                for (; i <= count - Vector128<T>.Count; i += Vector128<T>.Count)
                {
                    var x = Vector128.Load(src + i);
                    var y = Vector128.Equals(x, Vector128<T>.One) & Vector128<T>.One;
                    if (T.IsNegative(T.AllBitsSet))
                        y |= Vector128.Equals(x, Vector128<T>.AllBitsSet);
                    if (zeroResult != T.Zero)
                        y |= Vector128.Equals(x, Vector128<T>.Zero) & zero;
                    y.Store(dst + i);
                }
            }
            for (; i < count; i++) dst[i] = IntegerReciprocal(src[i], zeroResult);
        }
    }
}
