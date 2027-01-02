using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Iteration;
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
            NPTypeCode? typeCode = UfuncLoopCode(dtype ?? NDArray.LoopOfInt(nd), "reciprocal", nd, null, @out, where);
            ValidateWhereMask(where);
            // reciprocal has no string loop: NumPy's legacy-resolver refusal (or the dtype= input-cast text), raised before the
            // integer-identity shortcut below reads the input's type code.
            Strings.NDStringUfuncs.ThrowIfUnary("reciprocal", nd, typeCode);

            // dtype= selects the loop; the input must reach it same_kind
            // (probed: reciprocal(f8, dtype=i4) raises the input cast error;
            // reciprocal(i4, dtype=f8) -> [1., .5, .333..., .25]).
            if (typeCode.HasValue)
                ValidateUnaryInputCast(nd.GetTypeCode, typeCode.Value, "reciprocal");

            // NumPy resolves reciprocal(bool) to the int8 loop.
            NPTypeCode loopType = PromoteBooleanArithmeticLoop(typeCode ?? nd.GetTypeCode);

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

            return ExecuteTrackedUnary(nd, UnaryOp.Reciprocal, ResolveUnaryReturnType(nd, typeCode), @out, where);
        }

        private unsafe NDArray ReciprocalInteger(NDArray nd)
        {
            if (nd.Storage.UsesByteStrides)
                return ReciprocalPackedInteger(nd);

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

        [NDScoped]
        private unsafe NDArray ReciprocalPackedInteger(NDArray input)
        {
            NPTypeCode type = input.typecode;
            Shape source = input.Shape;
            Shape layout = source.NDim < 2 || IsKOrderCVoter(source) ? source.Clean()
                : Shape.UfuncOutputShape((long[])source.dimensions.Clone(), new ReadOnlySpan<Shape>(in source),
                    TrivialLoopLaysOut(input, !input.dtype.isnative, out _));
            NDArray result = NewArray(PromoteBooleanArithmeticLoop(type), layout, false);
            if (source.size == 0)
                return result;

            NDInnerLoopFunc run = type switch
            {
                NPTypeCode.Boolean => RunBooleanReciprocals,
                NPTypeCode.SByte => RunIntegerReciprocals<sbyte>,
                NPTypeCode.Byte => RunIntegerReciprocals<byte>,
                NPTypeCode.Int16 => RunIntegerReciprocals<short>,
                NPTypeCode.Char or NPTypeCode.UInt16 => RunIntegerReciprocals<ushort>,
                NPTypeCode.Int32 => RunIntegerReciprocals<int>,
                NPTypeCode.UInt32 => RunIntegerReciprocals<uint>,
                NPTypeCode.Int64 => RunIntegerReciprocals<long>,
                NPTypeCode.UInt64 => RunIntegerReciprocals<ulong>,
                _ => throw new NotSupportedException($"Integer reciprocal not supported for {type}"),
            };
            using NDIterRef iter = NDIterRef.UfuncNew(2, new[] { input, result }, NDIterGlobalFlags.EXTERNAL_LOOP,
                NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_NO_CASTING, s_ufuncUnaryOutFlags, byteStridedLoop: true);
            iter.ForEach(run);
            return result;
        }

        private static unsafe void RunBooleanReciprocals(void** data, long* strides, long count, void* context)
        {
            byte* source = (byte*)data[0];
            byte* destination = (byte*)data[1];
            if (strides[0] == 1 && strides[1] == 1)
            {
                BooleanReciprocals(source, destination, count);
                return;
            }
            for (long i = 0; i < count; i++, source += strides[0], destination += strides[1])
                *destination = *source == 0 ? (byte)0 : (byte)1;
        }

        private static unsafe void RunIntegerReciprocals<T>(void** data, long* strides, long count, void* context)
            where T : unmanaged, IBinaryInteger<T>
        {
            T zero = ReciprocalOfZero<T>();
            if (strides[0] == sizeof(T) && strides[1] == sizeof(T))
            {
                IntegerReciprocals((T*)data[0], (T*)data[1], count, zero);
                return;
            }
            byte* source = (byte*)data[0];
            byte* destination = (byte*)data[1];
            for (long i = 0; i < count; i++, source += strides[0], destination += strides[1])
                Unsafe.WriteUnaligned(destination, IntegerReciprocal(Unsafe.ReadUnaligned<T>(source), zero));
        }

        private unsafe NDArray ReciprocalRuns(NDArray nd, bool dense)
        {
            var s = nd.Shape;
            var shape = dense ? CanonicalResultShape(s, !s.IsContiguous) : new Shape(s.dimensions, copy: false);
            NDArray result = NewArray(PromoteBooleanArithmeticLoop(nd.GetTypeCode), shape, false);
            if (s.size == 0) return result;

            if (dense)
            {
                IntegerReciprocals(nd.GetTypeCode, (byte*)nd.Address + s.offset * nd.dtypesize, (byte*)result.Address, s.size);
                GC.KeepAlive(nd);
                return result;
            }

            switch (nd.GetTypeCode)
            {
                case NPTypeCode.Boolean:
                    BooleanReciprocals((byte*)nd.Address + s.offset, (byte*)result.Address, s);
                    break;
                case NPTypeCode.SByte: Run<sbyte>(); break;
                case NPTypeCode.Byte: Run<byte>(); break;
                case NPTypeCode.Int16: Run<short>(); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: Run<ushort>(); break;
                case NPTypeCode.Int32: Run<int>(); break;
                case NPTypeCode.UInt32: Run<uint>(); break;
                case NPTypeCode.Int64: Run<long>(); break;
                case NPTypeCode.UInt64: Run<ulong>(); break;
                default: throw new NotSupportedException($"Integer reciprocal not supported for {nd.GetTypeCode}");
            }
            GC.KeepAlive(nd);
            return result;

            void Run<T>() where T : unmanaged, IBinaryInteger<T>
            {
                T* src = (T*)nd.Address + s.offset;
                T* dst = (T*)result.Address;
                T zeroResult = ReciprocalOfZero<T>();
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

        /// <summary>NumPy's integer 1 / 0.</summary>
        /// <typeparam name="T">The integer type.</typeparam>
        /// <returns>The bit pattern an out-of-range float64 converts to: the least int32 or int64 (and its bits as a uint64), 0 for
        ///     every other dtype.</returns>
        /// <remarks>loops_autovec.dispatch.c.src casts 1.0 / in back to the integer dtype. These are the pinned Windows results;
        ///     that cast differs between NumPy's wheels for uint64.</remarks>
        private static T ReciprocalOfZero<T>() where T : unmanaged, IBinaryInteger<T>
            => typeof(T) == typeof(int) ? T.CreateTruncating(int.MinValue)
                : typeof(T) == typeof(long) || typeof(T) == typeof(ulong) ? T.CreateTruncating(long.MinValue)
                : T.Zero;

        /// <summary>Computes the reciprocals of a dense run of integers.</summary>
        /// <param name="type">Their dtype; the results have it too, but bool's are int8.</param>
        /// <param name="src">The first integer.</param>
        /// <param name="dst">The first result.</param>
        /// <param name="count">The number of elements.</param>
        /// <exception cref="NotSupportedException"><paramref name="type"/> is not bool, char or an integer dtype.</exception>
        private static unsafe void IntegerReciprocals(NPTypeCode type, byte* src, byte* dst, long count)
        {
            switch (type)
            {
                case NPTypeCode.Boolean: BooleanReciprocals(src, dst, count); break;
                case NPTypeCode.SByte: Run<sbyte>(); break;
                case NPTypeCode.Byte: Run<byte>(); break;
                case NPTypeCode.Int16: Run<short>(); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: Run<ushort>(); break;
                case NPTypeCode.Int32: Run<int>(); break;
                case NPTypeCode.UInt32: Run<uint>(); break;
                case NPTypeCode.Int64: Run<long>(); break;
                case NPTypeCode.UInt64: Run<ulong>(); break;
                default: throw new NotSupportedException($"Integer reciprocal not supported for {type}");
            }

            void Run<T>() where T : unmanaged, IBinaryInteger<T>
                => IntegerReciprocals((T*)src, (T*)dst, count, ReciprocalOfZero<T>());
        }

        /// <summary>Computes the reciprocals of a strided view of bools, row by row.</summary>
        /// <param name="src">The view's first element.</param>
        /// <param name="dst">The first result; they are written in C order.</param>
        /// <param name="shape">The view's shape.</param>
        private static unsafe void BooleanReciprocals(byte* src, byte* dst, Shape shape)
        {
            long cols = shape.dimensions[^1];
            long step = shape.strides[^1];
            for (long i = 0; i < shape.size; i += cols)
            {
                byte* row = src + FlatStrideOffset(i, shape.dimensions, shape.strides, shape.NDim);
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

                BooleanReciprocals(row, output, cols);
            }
        }

        /// <summary>Computes the int8 reciprocals of a dense run of bools: themselves.</summary>
        /// <param name="src">The first bool. Boolean views can contain any nonzero byte, even 0xff.</param>
        /// <param name="dst">The first result; may be <paramref name="src"/>.</param>
        /// <param name="count">The number of elements.</param>
        private static unsafe void BooleanReciprocals(byte* src, byte* dst, long count)
        {
            long j = 0;
            if (Vector.IsHardwareAccelerated)
                for (; j <= count - Vector<byte>.Count; j += Vector<byte>.Count)
                {
                    var bytes = Unsafe.ReadUnaligned<Vector<byte>>(src + j);
                    Unsafe.WriteUnaligned(dst + j, Vector.Min(bytes, Vector<byte>.One));
                }
            for (; j < count; j++)
                dst[j] = src[j] == 0 ? (byte)0 : (byte)1;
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
