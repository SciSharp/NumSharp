using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDAnchored]
        internal override unsafe NDArray ReduceBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
            bool initialGiven, object initial, NDArray @where, BinaryOp operation, bool logical)
        {
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(@out, @where);
            bool[] flags = ReductionArguments.AxisFlags(array.ndim, axis);
            string name = BitReductionName(operation, logical);
            DType loop = ResolveBitReductionLoop(array, dtype, @out, name, logical);
            if (@where is { WasPythonBool: true } && IsTrueScalarMask(@where))
                @where = null;
            ReductionArguments.ValidateOperands(array, flags, keepdims, @out, @where, name);

            NPTypeCode lane = loop.typecode;
            byte* seed = stackalloc byte[ReductionInitial.SlotBytes];
            Span<byte> slot = new(seed, ReductionInitial.SlotBytes);
            if (initialGiven && initial is null)
            {
                ValidateReductionWithoutIdentity(array.Shape, flags, @where, name);
                seed = null;
            }
            else if (!ReductionInitial.TryPack(initial, lane, slot))
            {
                slot.Clear();
                if (operation == BinaryOp.BitwiseAnd)
                {
                    if (lane == NPTypeCode.Boolean)
                        slot[0] = 1;
                    else
                        slot[..loop.itemsize].Fill(byte.MaxValue);
                }
            }

            // Temporal truth is the truth of the stored tick count; the numeric iterator buffers the cast.
            using NDArray inCast = IsTemporal(array.dtype) ? array.view(DType.Int64)
                : NDStringUfuncs.IsText(array) ? array.astype(loop) : null;
            NDArray source = inCast ?? array;
            using NDArray inCopy = @out is not null && NDMemOverlap.SolveMayShareMemory(@out, source, 0) != MemOverlap.No
                ? source.copy('K') : null;
            using NDArray maskCopy = @out is not null && @where is not null
                && NDMemOverlap.SolveMayShareMemory(@out, @where, 0) != MemOverlap.No ? @where.copy('K') : null;
            NDArray input = inCopy ?? source;
            NDArray mask = maskCopy ?? @where;
            NumPyReduceIterator iter = NumPyReduceIterator.Build(input.Shape, flags, keepdims, @out?.Shape, mask?.Shape,
                @out is not null && @out.typecode != lane, input.typecode != lane, NDIterBufferManager.CurrentBufferSize);
            NDArray result = @out ?? NewArray(loop, iter.ResultDims.Length == 0
                ? Shape.Scalar : new Shape(iter.ResultDims, iter.ResultStrides, copy: false), fillZeros: false);
            try
            {
                long skip = InitializeReduction(result, source, flags, keepdims, lane, seed);
                OrderedFold fold = new(input, result, -1, loop);
                ExecuteBitFold(fold, operation, iterator: iter, mask: mask, skip: skip);
                return @out ?? result.PyArray_Return();
            }
            catch
            {
                if (@out is null)
                    result.Dispose();
                throw;
            }
        }

        [NDAnchored]
        internal override unsafe NDArray AccumulateBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation,
            bool logical)
        {
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(@out, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "accumulate");
            DType loop = ResolveBitReductionLoop(array, dtype, @out, BitReductionName(operation, logical), logical);
            if (@out is not null && !SameDimensions(@out.Shape, array.Shape))
                throw MisfitOutError(@out, array, ax, loop);
            if (array.size == 0)
                return @out ?? NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);

            using NDArray cast = array.dtype == loop && array.Storage.IsDataAligned ? null : array.astype(loop);
            NDArray input = cast ?? array;
            bool direct = @out is not null && @out.dtype == loop && @out.Storage.IsDataAligned
                && (NDMemOverlap.IsElementwiseAlias(input, @out)
                    || NDMemOverlap.SolveMayShareMemory(@out, input, maxWork: 1) == MemOverlap.No);
            NDArray result = direct ? @out : NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);
            try
            {
                OrderedFold fold = new(input, result, ax, loop);
                ExecuteBitFold(fold, operation);
                if (@out is null || direct)
                    return result;
                UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_UNSAFE_CASTING);
                result.Dispose();
                return @out;
            }
            catch
            {
                if (!direct)
                    result.Dispose();
                throw;
            }
        }

        [NDScoped]
        internal override unsafe NDArray ReduceAtBits(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
            BinaryOp operation, bool logical)
        {
            NDArray starts = ReduceAtIndices(indices);
            UfuncLoopCode(dtype);
            ReductionArguments.ValidateParsedArguments(@out, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "reduceat");
            string name = BitReductionName(operation, logical);
            ValidateReduceAtBounds(starts, array.Shape.dimensions[ax], name);
            DType loop = ResolveBitReductionLoop(array, dtype, @out, name, logical);
            NDArray input = NDStringUfuncs.IsText(array) || IsTemporal(array.dtype) ? array.astype(loop) : array;
            return ExecuteBitFold(new OrderedFold(input, @out, ax, loop), operation, starts: starts);
        }

        private static string BitReductionName(BinaryOp operation, bool logical)
        {
            if (!logical)
                return UfuncName(operation);
            return operation switch
            {
                BinaryOp.BitwiseAnd => "logical_and",
                BinaryOp.BitwiseOr => "logical_or",
                _ => "logical_xor"
            };
        }

        private static DType ResolveBitReductionLoop(NDArray array, DType dtype, NDArray @out, string name, bool logical)
        {
            DType loop = dtype ?? (logical ? DType.Boolean : (@out is null ? array.dtype : DTypePromotion.PromoteTypes(@out.dtype, array.dtype)));
            NPTypeCode lane = loop.typecode;
            bool hasLoop = lane == NPTypeCode.Boolean || !logical && (lane.IsInteger() || lane == NPTypeCode.Char);
            if (!hasLoop && dtype is not null)
                throw new TypeError($"No loop matching the specified signature and casting was found for ufunc {name}");
            if (!hasLoop)
            {
                if (NDStringUfuncs.IsVString(array) || NDStringUfuncs.IsVString(@out))
                    throw NDStringUfuncs.VStringNoLoop(name, [@out?.dtype.Meta, array.dtype.Meta]);
                throw new TypeError($"ufunc '{name}' not supported for the input types, and the inputs could not " +
                    "be safely coerced to any supported types according to the casting rule ''safe''");
            }
            if (array.typecode == NPTypeCode.Void)
                throw new NotSupportedException($"{name} reductions and accumulations over void values are unsupported.");
            if (@out is not null && (NDStringUfuncs.IsText(@out) || IsTemporal(@out.dtype) || @out.typecode == NPTypeCode.Void))
                throw new NotSupportedException($"{name} reduces and accumulates into numeric or boolean outputs.");
            return loop.isnative ? loop : loop.WithByteOrder(DType.NPY_NATIVE);
        }

        private readonly struct OrderedFold
        {
            internal OrderedFold(NDArray input, NDArray output, int axis, DType loop, DType operand = null, nint seed = 0)
            {
                Input = input;
                Output = output;
                Axis = axis;
                Loop = loop;
                Operand = operand ?? loop;
                Seed = seed;
            }

            internal readonly NDArray Input;
            internal readonly NDArray Output;
            internal readonly int Axis;
            internal readonly DType Loop;
            internal readonly DType Operand;
            internal readonly nint Seed;
        }

        [NDScopedCovered]
        private unsafe NDArray ExecuteBitFold(OrderedFold fold, BinaryOp operation, NumPyReduceIterator iterator = null,
            NDArray mask = null, long skip = 0, NDArray starts = null)
            => fold.Loop.typecode switch
            {
                NPTypeCode.Boolean => operation switch
                {
                    BinaryOp.BitwiseAnd => ExecuteOrderedFold<byte, BoolAndFold>(fold, iterator, mask, skip, starts),
                    BinaryOp.BitwiseOr => ExecuteOrderedFold<byte, BoolOrFold>(fold, iterator, mask, skip, starts),
                    _ => ExecuteOrderedFold<byte, BoolXorFold>(fold, iterator, mask, skip, starts)
                },
                NPTypeCode.SByte => ExecuteIntegerBitFold<sbyte>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.Byte => ExecuteIntegerBitFold<byte>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.Int16 => ExecuteIntegerBitFold<short>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.UInt16 or NPTypeCode.Char => ExecuteIntegerBitFold<ushort>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.Int32 => ExecuteIntegerBitFold<int>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.UInt32 => ExecuteIntegerBitFold<uint>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.Int64 => ExecuteIntegerBitFold<long>(fold, operation, iterator, mask, skip, starts),
                NPTypeCode.UInt64 => ExecuteIntegerBitFold<ulong>(fold, operation, iterator, mask, skip, starts),
                _ => throw new InvalidOperationException($"No bitwise fold for the resolved dtype {fold.Loop}.")
            };

        [NDScopedCovered]
        private unsafe NDArray ExecuteIntegerBitFold<T>(OrderedFold fold, BinaryOp operation, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts) where T : unmanaged, IBitwiseOperators<T, T, T>
            => operation switch
            {
                BinaryOp.BitwiseAnd => ExecuteOrderedFold<T, BitAndFold<T>>(fold, iterator, mask, skip, starts),
                BinaryOp.BitwiseOr => ExecuteOrderedFold<T, BitOrFold<T>>(fold, iterator, mask, skip, starts),
                _ => ExecuteOrderedFold<T, BitXorFold<T>>(fold, iterator, mask, skip, starts)
            };

        [NDScopedCovered]
        private unsafe NDArray ExecuteOrderedFold<T, TRule>(OrderedFold fold, NumPyReduceIterator iterator,
            NDArray mask, long skip, NDArray starts) where T : unmanaged where TRule : struct, ISequentialNanRule<T>
        {
            NumPyReduceIterator.Loop<T, T> loop = NumPyMinMaxLoops.Seq<T, TRule>();
            if (starts is not null)
                return RunReduceAt(fold.Input, starts, fold.Axis, fold.Loop, fold.Output, loop.Reduce);
            if (iterator is null)
            {
                if (fold.Axis < 0)
                {
                    Shape inputShape = fold.Input.Shape;
                    long stride = inputShape.strides[0];
                    T* first = (T*)fold.Input.Address + inputShape.offset + skip * stride;
                    T accumulator = *(T*)fold.Seed;
                    if (skip < fold.Input.size)
                        accumulator = loop.Reduce(accumulator, first, stride, fold.Input.size - skip);
                    *((T*)fold.Output.Address + fold.Output.Shape.offset) = accumulator;
                }
                else
                {
                    NDAxisIter.ExecuteSameType<T, SequentialScan<T, TRule>>(fold.Input.Storage, fold.Output.Storage, fold.Axis);
                }
                return fold.Output;
            }

            return RunOrderedReduction(fold, iterator, mask, skip, loop);
        }

        private static unsafe NDArray RunOrderedReduction<TOut, TIn>(OrderedFold fold, NumPyReduceIterator iterator, NDArray mask,
            long skip, NumPyReduceIterator.Loop<TOut, TIn> loop, NumPyReduceIterator.ObserveTransfer observeOut = null)
            where TOut : unmanaged where TIn : unmanaged
        {
            NDArray output = fold.Output;
            NDArray input = fold.Input;
            byte* o = (byte*)output.Address + output.Shape.offset * output.dtypesize;
            byte* x = (byte*)input.Address + input.Shape.offset * input.dtypesize;
            byte* m = mask is null ? null : (byte*)mask.Address + mask.Shape.offset;
            if (NDStringUfuncs.IsText(input) || NDStringUfuncs.IsText(output))
            {
                NDTextNumericReduction.Transfers casts = new(input, output, fold.Loop, fold.Operand);
                iterator.Run(o, output.dtypesize, casts.OutToLoop, casts.LoopToOut, x, input.dtypesize, casts.InToLoop,
                    skip, loop, m);
            }
            else if (IsTemporal(fold.Loop) || IsTemporal(input.dtype) || IsTemporal(output.dtype))
            {
                iterator.Run(o, output.dtypesize, new TemporalReductionCast(output.dtype, fold.Loop).Run,
                    new TemporalReductionCast(fold.Loop, output.dtype).Run, x, input.dtypesize,
                    new TemporalReductionCast(input.dtype, fold.Operand).Run, skip, loop, m);
            }
            else
            {
                iterator.Run(o, output.typecode, x, input.typecode, m, fold.Loop.typecode, fold.Operand.typecode, skip, loop, observeOut);
            }
            return output;
        }

        // A bool view can contain any nonzero byte as true. A scan copies its first
        // element verbatim. Each subsequent operation combines truth values and emits 0 or 1.
        private readonly struct BoolAndFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte acc, byte next) => (byte)(acc != 0 && next != 0 ? 1 : 0);
        }

        private readonly struct BoolOrFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte acc, byte next) => (byte)(acc != 0 || next != 0 ? 1 : 0);
        }

        private readonly struct BoolXorFold : ISequentialNanRule<byte>
        {
            public static byte Fold(byte acc, byte next) => (byte)((acc != 0) ^ (next != 0) ? 1 : 0);
        }

        private readonly struct BitAndFold<T> : ISequentialNanRule<T> where T : unmanaged, IBitwiseOperators<T, T, T>
        {
            public static T Fold(T acc, T next) => acc & next;
        }

        private readonly struct BitOrFold<T> : ISequentialNanRule<T> where T : unmanaged, IBitwiseOperators<T, T, T>
        {
            public static T Fold(T acc, T next) => acc | next;
        }

        private readonly struct BitXorFold<T> : ISequentialNanRule<T> where T : unmanaged, IBitwiseOperators<T, T, T>
        {
            public static T Fold(T acc, T next) => acc ^ next;
        }
    }
}
