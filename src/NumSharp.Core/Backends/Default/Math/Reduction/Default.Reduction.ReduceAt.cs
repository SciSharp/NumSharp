using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using static NumSharp.Backends.NumPyMinMaxReduce;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        internal override unsafe NDArray ReduceAt(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
            BinaryOp operation)
        {
            NDArray starts = ReduceAtIndices(indices);
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(@out, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "reduceat");
            string name = operation switch
            {
                BinaryOp.Add => "add",
                BinaryOp.Multiply => "multiply",
                BinaryOp.Maximum => "maximum",
                BinaryOp.Minimum => "minimum",
                BinaryOp.FMax => "fmax",
                BinaryOp.FMin => "fmin",
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };
            ValidateReduceAtBounds(starts, array.Shape.dimensions[ax], name);
            if (operation != BinaryOp.Multiply && HasTemporalReductionOperand(array, dtype, @out))
                return ReduceAtTemporal(array, starts, ax, dtype, @out, operation);

            bool widen = operation is BinaryOp.Add or BinaryOp.Multiply;
            DType loop = ReduceAtLoop(array.dtype, dtype, @out?.dtype, name, widen);
            return ExecuteReduceAt(array, starts, ax, loop, @out, operation, name);
        }

        [NDScopedCovered]
        private unsafe NDArray ExecuteReduceAt(NDArray array, NDArray starts, int ax, DType loop, NDArray @out, BinaryOp operation, string name)
        {
            NDArray result = loop.GetTypeCode() switch
            {
                NPTypeCode.Boolean => RunReduceAt(array, starts, ax, loop, @out,
                    NumPyMinMaxLoops.Bool(operation is BinaryOp.Add or BinaryOp.Maximum or BinaryOp.FMax).Reduce),
                NPTypeCode.Byte => RunIntegerReduceAt<byte>(array, starts, ax, loop, @out, operation),
                NPTypeCode.SByte => RunIntegerReduceAt<sbyte>(array, starts, ax, loop, @out, operation),
                NPTypeCode.Int16 => RunIntegerReduceAt<short>(array, starts, ax, loop, @out, operation),
                NPTypeCode.UInt16 or NPTypeCode.Char => RunIntegerReduceAt<ushort>(array, starts, ax, loop, @out, operation),
                NPTypeCode.Int32 => RunIntegerReduceAt<int>(array, starts, ax, loop, @out, operation),
                NPTypeCode.UInt32 => RunIntegerReduceAt<uint>(array, starts, ax, loop, @out, operation),
                NPTypeCode.Int64 => RunIntegerReduceAt<long>(array, starts, ax, loop, @out, operation),
                NPTypeCode.UInt64 => RunIntegerReduceAt<ulong>(array, starts, ax, loop, @out, operation),
                NPTypeCode.Half => operation switch
                {
                    BinaryOp.Add => RunReduceAt(array, starts, ax, loop, @out, NumPyAddLoops.Half().Reduce),
                    BinaryOp.Multiply => RunReduceAt(array, starts, ax, loop, @out, NumPyMultiplyLoops.Half().Reduce),
                    BinaryOp.Maximum => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<Half, HalfMaxRule>().Reduce),
                    BinaryOp.FMax => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<Half, HalfFMaxRule>().Reduce),
                    BinaryOp.FMin => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<Half, HalfFMinRule>().Reduce),
                    _ => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<Half, HalfMinRule>().Reduce)
                },
                NPTypeCode.Single => RunFloatingReduceAt(array, starts, ax, loop, @out, operation, NumPyAddLoops.Single()),
                NPTypeCode.Double => RunFloatingReduceAt(array, starts, ax, loop, @out, operation, NumPyAddLoops.Double()),
                NPTypeCode.Decimal => operation switch
                {
                    BinaryOp.Add => RunReduceAt(array, starts, ax, loop, @out, NumPyAddLoops.Decimal().Reduce),
                    BinaryOp.Multiply => RunReduceAt(array, starts, ax, loop, @out, NumPyMultiplyLoops.Decimal().Reduce),
                    BinaryOp.Maximum or BinaryOp.FMax => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<decimal, DecimalMaxRule>().Reduce),
                    _ => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.Seq<decimal, DecimalMinRule>().Reduce)
                },
                NPTypeCode.Complex64 => RunReduceAt(array, starts, ax, loop, @out, (operation switch
                {
                    BinaryOp.Add => NumPyComplex64Loops.Add(),
                    BinaryOp.Multiply => NumPyComplex64Loops.Multiply(),
                    _ => NumPyComplex64Loops.Extremum(ExtremumReductionOperation(operation))
                }).Reduce),
                NPTypeCode.Complex => operation switch
                {
                    BinaryOp.Add => RunReduceAt(array, starts, ax, loop, @out, NumPyAddLoops.Complex().Reduce),
                    BinaryOp.Multiply => RunReduceAt(array, starts, ax, loop, @out, NumPyMultiplyLoops.Complex().Reduce),
                    BinaryOp.Maximum => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.ComplexLoop<ComplexMaxRule>().Reduce),
                    BinaryOp.FMax => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.ComplexLoop<ComplexFMaxRule>().Reduce),
                    BinaryOp.FMin => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.ComplexLoop<ComplexFMinRule>().Reduce),
                    _ => RunReduceAt(array, starts, ax, loop, @out, NumPyMinMaxLoops.ComplexLoop<ComplexMinRule>().Reduce)
                },
                _ => throw new NotSupportedException($"Cannot run {name}.reduceat with dtype {loop}.")
            };
            if (@out is null)
                result.Storage.AdoptLaneSharingDescr(loop);
            return result;
        }

        private static unsafe void ValidateReduceAtBounds(NDArray starts, long axisLength, string name)
        {
            long* offsets = (long*)starts.Address + starts.Shape.offset;
            for (long i = 0; i < starts.size; i++)
            {
                long start = offsets[i];
                if (start < 0 || start >= axisLength)
                    throw new IndexError(FormattableString.Invariant($"index {start} out-of-bounds in {name}.reduceat [0, {axisLength})"));
            }
        }

        [NDScopedCovered]
        private unsafe NDArray RunIntegerReduceAt<T>(NDArray input, NDArray starts, int axis, DType dtype, NDArray @out, BinaryOp operation)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
            => RunReduceAt(input, starts, axis, dtype, @out, operation switch
            {
                BinaryOp.Add => NumPyIntegerAddMulLoops.Add<T>().Reduce,
                BinaryOp.Multiply => NumPyIntegerAddMulLoops.Multiply<T>().Reduce,
                BinaryOp.Maximum or BinaryOp.FMax => NumPyMinMaxLoops.IntLane<T, MaxLane<T>>().Reduce,
                _ => NumPyMinMaxLoops.IntLane<T, MinLane<T>>().Reduce
            });

        [NDScopedCovered]
        private unsafe NDArray RunFloatingReduceAt<T>(NDArray input, NDArray starts, int axis, DType dtype, NDArray @out,
            BinaryOp operation, NumPyReduceIterator.Loop<T> addLoop)
            where T : unmanaged, IFloatingPointIeee754<T>
            => RunReduceAt(input, starts, axis, dtype, @out, operation switch
            {
                BinaryOp.Add => addLoop.Reduce,
                BinaryOp.Multiply => NumPyMultiplyLoops.Float<T>().Reduce,
                BinaryOp.Maximum => NumPyMinMaxLoops.Lane<T, MaxLane<T>>().Reduce,
                BinaryOp.FMax => NumPyMinMaxLoops.Lane<T, FMaxLane<T>>().Reduce,
                BinaryOp.FMin => NumPyMinMaxLoops.Lane<T, FMinLane<T>>().Reduce,
                _ => NumPyMinMaxLoops.Lane<T, MinLane<T>>().Reduce
            });

        [NDScopedCovered]
        private static unsafe NDArray ReduceAtIndices(object indices)
        {
            DType nativeIndex = DTypeRegistry.Int64.singleton;
            NDArray indexArray = indices as NDArray;
            if (indexArray is null)
            {
                // The CLR considers signed and unsigned primitive arrays equivalent in an 'is' test.
                Type sequenceType = indices?.GetType();
                if (sequenceType == typeof(long[]))
                    return NDArray.asanyarray(indices, nativeIndex, 'C');
                if (sequenceType == typeof(int[]))
                {
                    int[] integers = (int[])indices;
                    NDArray widened = NDArray.ForOverwrite(nativeIndex, Shape.Vector(integers.LongLength));
                    long* dst = (long*)widened.Address;
                    for (int i = 0; i < integers.Length; i++)
                        dst[i] = integers[i];
                    return widened;
                }
                if (indices is Array { Rank: > 1 })
                    throw new ValueError("object too deep for desired array");
                if (indices is string || indices is not (ITuple or System.Collections.IEnumerable))
                    throw new ValueError("object of too small depth for desired array");
                object[] items = UnmanagedStorage.SequenceItems(indices);
                foreach (object item in items)
                {
                    if ((item is Array && item.GetType() != typeof(byte[])) ||
                        item is NDArray { ndim: > 0 } || UnmanagedStorage.IsSequence(item))
                        throw new ValueError("setting an array element with a sequence. " +
                            "The requested array would exceed the maximum number of dimension of 1.");
                }
                NDArray packed = NDArray.ForOverwrite(nativeIndex, Shape.Vector(items.Length));
                long* values = (long*)packed.Address;
                const string overflow = "Python int too large to convert to C long";
                try
                {
                    for (int i = 0; i < items.Length; i++)
                    {
                        object value = items[i];
                        // A C# ulong in a list is a Python int. An ndarray of uint64 takes the safe-cast check below.
                        if (value is ulong u && u > long.MaxValue)
                            throw new OverflowError(overflow);
                        nativeIndex.Meta.setitem(nativeIndex, value, (byte*)(values + i), packed.Storage.InternalArray);
                    }
                }
                catch (OverflowError error) when (OperatingSystem.IsWindows() && error.Message == overflow)
                {
                    throw new OverflowError("int too big to convert");
                }
                return packed;
            }
            if (indexArray.ndim == 0)
                throw new ValueError("object of too small depth for desired array");
            if (indexArray.ndim != 1)
                throw new ValueError("object too deep for desired array");
            if (!DTypeCasting.CanCastTypeTo(indexArray.dtype, nativeIndex, NPY_CASTING.NPY_SAFE_CASTING))
                throw new TypeError($"Cannot cast array data from {indexArray.dtype.ToString(true)} " +
                    "to dtype('int64') according to the rule 'safe'");
            return indexArray.dtype == nativeIndex && indexArray.Shape.IsContiguous && indexArray.Storage.IsDataAligned
                ? indexArray : indexArray.astype(nativeIndex, order: 'C');
        }

        private static DType ReduceAtLoop(DType input, DType dtype, DType output, string operation, bool widen)
        {
            if (input.typecode == NPTypeCode.String || dtype?.typecode == NPTypeCode.String || output?.typecode == NPTypeCode.String)
            {
                if (!widen)
                    return ResolveIndexedExtremumTextLoop(operation, input, dtype, output);

                ReduceLikeResolution resolution = NDReduceLikeResolution.Resolve(operation, accumulate: true, input, output,
                    dtype?.Meta, method: "reduceat");
                DType descriptor = resolution.Descriptors[0];
                if (descriptor.hasobject)
                    throw new TypeError("reduceat currently only supports `object` dtype with references");
                return descriptor;
            }

            DType loop = dtype ?? (output is null ? input : DTypePromotion.PromoteTypes(output, input));
            if (widen && dtype is null && output is null)
            {
                if (input.kind == 'b' || input.kind == 'i' && input.itemsize < sizeof(long))
                    return DTypeRegistry.Int64.singleton;
                if (input.kind == 'u' && input.itemsize < sizeof(ulong))
                    return DTypeRegistry.UInt64.singleton;
            }
            return loop.isnative ? loop : loop.WithByteOrder(DType.NPY_NATIVE);
        }

        private static DType ResolveIndexedExtremumTextLoop(string operation, DType input, DType dtype, DType output)
        {
            DType first = dtype ?? output ?? input;
            if ((operation is "maximum" or "minimum") && dtype is null && first.Meta is VStringDTypeMeta && input.Meta is VStringDTypeMeta)
                throw new TypeError("reduceat currently only supports `object` dtype with references");
            if (first.typecode != NPTypeCode.String && dtype is not null && input.Meta is not VStringDTypeMeta)
                return dtype;
            if (first.Meta is VStringDTypeMeta || input.Meta is VStringDTypeMeta || dtype is not null)
                throw NDStringUfuncs.VStringNoLoop(operation, [dtype?.Meta ?? output?.Meta, input.Meta], dtype?.Meta);
            throw NDStringUfuncs.NoLoop(operation, first, input);
        }

        [NDScopedCovered]
        private unsafe NDArray RunReduceAt<T>(NDArray array, NDArray starts, int axis, DType loop, NDArray @out,
            delegate*<T, T*, long, long, T> fold, delegate*<T*, T*, long, long, bool> tryFoldInPlace = null,
            string overflowMessage = null)
            where T : unmanaged
        {
            if (@out is null && array.ndim == 1 && array.dtype == loop && array.Storage.IsDataAligned)
            {
                NDArray result = NewArray(loop, Shape.Vector(starts.size), fillZeros: false);
                if (starts.size != 0 && !ReduceAtLine((T*)array.Address + array.Shape.offset, (T*)result.Address,
                    ReduceAtContext.Create(array, starts, result, axis, fold, tryFoldInPlace)))
                    throw new OverflowError(overflowMessage);
                return result;
            }

            int ndim = array.ndim;
            int[] outputAxes = new int[ndim];
            int[] inputAxes = new int[ndim];
            int[] indexAxes = new int[ndim];
            Array.Fill(indexAxes, -1);
            for (int i = 0; i < ndim; i++)
                outputAxes[i] = inputAxes[i] = i;
            inputAxes[axis] = -1;
            indexAxes[axis] = 0;
            NDIterPerOpFlags[] opFlags =
            [
                NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.ALLOCATE |
                    NDIterPerOpFlags.NO_SUBTYPE | NDIterPerOpFlags.UPDATEIFCOPY | NDIterPerOpFlags.ALIGNED,
                NDIterPerOpFlags.READONLY | NDIterPerOpFlags.COPY | NDIterPerOpFlags.ALIGNED,
                NDIterPerOpFlags.READONLY,
            ];
            const NDIterGlobalFlags flags = NDIterGlobalFlags.ZEROSIZE_OK | NDIterGlobalFlags.MULTI_INDEX |
                NDIterGlobalFlags.COPY_IF_OVERLAP;
            NDArray[] arguments = [@out, array, starts];
            int[][] axisMaps = [outputAxes, inputAxes, indexAxes];
            long[] iterShape = new long[ndim];
            NDIterRef.FillAxisDataShapePass(arguments, 3, axisMaps, null, iterShape);
            NDIterRef.ThrowStridePassRefusals(3, arguments, opFlags, flags, iterShape, axisMaps);
            NDIterRef iterator = NDIterRef.AdvancedNew(3, arguments, flags, NPY_ORDER.NPY_KEEPORDER,
                NPY_CASTING.NPY_UNSAFE_CASTING, opFlags, opDtypes: null, opAxesNDim: ndim, opAxes: axisMaps,
                iterShape: iterShape, bufferSize: 0, opDescrs: [loop, loop, null], shapeValidated: true);
            try
            {
                NDArray[] operands = iterator.GetOperandArray();
                NDArray result = operands[0];
                NDArray source = operands[1];
                if (iterator.IterSize != 0 && result.size != 0)
                {
                    ReduceAtContext ctx = ReduceAtContext.Create(source, operands[2], result, axis, fold, tryFoldInPlace);
                    iterator.RemoveAxis(axis);
                    iterator.RemoveMultiIndex();
                    iterator.EnableExternalLoop();
                    bool overflow = false;
                    iterator.ExecuteGeneric(new ReduceAtKernel<T>(ctx, &overflow));
                    if (overflow)
                        throw new OverflowError(overflowMessage);
                }
                return @out ?? result;
            }
            catch (Exception) when (iterator.MarkFailed())
            {
                throw;
            }
            finally
            {
                iterator.Dispose();
            }
        }

        private readonly unsafe struct ReduceAtContext
        {
            internal readonly long* Starts;
            internal readonly long Count;
            internal readonly long AxisLength;
            internal readonly long InputStride;
            internal readonly long OutputStride;
            internal readonly nint Fold;
            internal readonly nint TryFoldInPlace;

            private ReduceAtContext(long* starts, long count, long axisLength, long inputStride, long outputStride, nint fold, nint foldInPlace)
            {
                Starts = starts;
                Count = count;
                AxisLength = axisLength;
                InputStride = inputStride;
                OutputStride = outputStride;
                Fold = fold;
                TryFoldInPlace = foldInPlace;
            }

            internal static ReduceAtContext Create<T>(NDArray source, NDArray starts, NDArray target, int axis,
                delegate*<T, T*, long, long, T> fold, delegate*<T*, T*, long, long, bool> tryFoldInPlace)
                where T : unmanaged
                => new((long*)starts.Address + starts.Shape.offset, starts.size, source.Shape.dimensions[axis],
                    source.Shape.strides[axis], target.Shape.strides[axis], (nint)fold, (nint)tryFoldInPlace);
        }

        private readonly unsafe struct ReduceAtKernel<T>(ReduceAtContext ctx, bool* overflow) : INDInnerLoop where T : unmanaged
        {
            public void Execute(void** p, long* s, long count)
            {
                byte* input = (byte*)p[1];
                byte* output = (byte*)p[0];
                for (long i = 0; i < count; i++)
                {
                    if (!ReduceAtLine((T*)input, (T*)output, ctx))
                        *overflow = true;
                    input += s[1];
                    output += s[0];
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool ReduceAtLine<T>(T* input, T* output, ReduceAtContext ctx) where T : unmanaged
        {
            if (ctx.TryFoldInPlace != 0)
                return ReduceAtLineInPlace(input, output, ctx);

            delegate*<T, T*, long, long, T> fold = (delegate*<T, T*, long, long, T>)ctx.Fold;
            for (long i = 0; i < ctx.Count; i++)
            {
                T* first = StartReduceAtSegment(input, ctx, i, out long rest);
                *output = rest > 0 ? fold(*first, first + ctx.InputStride, ctx.InputStride, rest) : *first;
                output += ctx.OutputStride;
            }
            return true;
        }

        private static unsafe bool ReduceAtLineInPlace<T>(T* input, T* output, ReduceAtContext ctx) where T : unmanaged
        {
            delegate*<T*, T*, long, long, bool> tryFold = (delegate*<T*, T*, long, long, bool>)ctx.TryFoldInPlace;
            bool success = true;
            for (long i = 0; i < ctx.Count; i++)
            {
                T* first = StartReduceAtSegment(input, ctx, i, out long rest);
                *output = *first;
                // NumPy's iterator visits every segment of this output line.
                if (rest > 0)
                    success &= tryFold(output, first + ctx.InputStride, ctx.InputStride, rest);
                output += ctx.OutputStride;
            }
            return success;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe T* StartReduceAtSegment<T>(T* input, in ReduceAtContext ctx, long index, out long rest)
            where T : unmanaged
        {
            long start = ctx.Starts[index];
            long end = index + 1 < ctx.Count ? ctx.Starts[index + 1] : ctx.AxisLength;
            rest = end - start - 1;
            return input + start * ctx.InputStride;
        }
    }
}
