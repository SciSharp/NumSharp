using System;
using System.Collections.Generic;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        internal override unsafe void UpdateAt(NDArray a, object indices, object b, bool maximum)
        {
            NDArray value = b is NDArray array ? NDSubclass.PlainView(array) : NDArray.asanyarray(b, null, 'K');
            DType stringLoop = ResolveAtStringLoop(a.dtype, value.dtype, maximum, out bool text);
            NPTypeCode loop = text ? NPTypeCode.String : ResolveAtLoop(a, value);
            NDArray.PreparedIndex prepared = NDArray.PrepareUfuncAtIndex(a.Shape, indices);

            bool copy = ValidateAtSelection(a, value, prepared);
            NDArray target = copy ? a.copy('A') : a;

            if (!text && TryUpdateAtInteger1D(target, value, prepared, loop, maximum ? BinaryOp.Maximum : BinaryOp.Add))
            {
                if (copy)
                    UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
                return;
            }

            int rank = AtIndexRank(prepared);
            Span<long> dims = stackalloc long[rank];
            Span<long> targetStrides = stackalloc long[rank];
            Span<long> valueStrides = stackalloc long[rank];
            Span<long> coordinates = stackalloc long[rank];
            NDAtIndex selection = new NDAtIndex(target.Shape, value.Shape, prepared, dims, targetStrides, valueStrides, coordinates);
            if (selection.IsEmpty)
                return;
            if (stringLoop is not null)
                UpdateAtVString(target, value, stringLoop, maximum ? BinaryOp.Maximum : BinaryOp.Add, ref selection);
            else if (text)
                AddAtFixedText(target, value, ref selection);
            else
                UpdateAtNumeric(target, value, loop, maximum, ref selection);

            if (copy)
                UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
        }

        private static bool ValidateAtSelection(NDArray a, NDArray value, NDArray.PreparedIndex prepared)
        {
            bool copy = value is not null && NDMemOverlap.SolveMayShareMemory(a, value, maxWork: 1) != MemOverlap.No;
            if (!copy)
                foreach (NDArray.IndexOp op in prepared.Ops)
                    if (op.Array is not null && NDMemOverlap.SolveMayShareMemory(a, op.Array, maxWork: 1) != MemOverlap.No)
                    {
                        copy = true;
                        break;
                    }

            if (copy && !a.Shape.IsWriteable)
                throw new ValueError("WRITEBACKIFCOPY base is read-only");
            NDAtIndex.ValidateIndices(a.Shape, prepared);
            if (!a.Shape.IsWriteable)
                throw new ValueError("operand array with iterator write flag set is read-only");
            return copy;
        }

        private static int AtIndexRank(NDArray.PreparedIndex prepared)
        {
            int rank = prepared.FancyNdim + prepared.NewNdim;
            if (rank > 64)
                throw new IndexError(FormattableString.Invariant($"number of dimensions must be within [0, 64], indexing result would have {rank}"));
            return rank;
        }

        // NumPy's indexed loop for one integer index vector. Resolve the strides and operation once.
        private static bool TryUpdateAtInteger1D(NDArray target, NDArray value, NDArray.PreparedIndex prepared,
            NPTypeCode loop, BinaryOp operation)
        {
            if (target.typecode != loop || (value.typecode != loop && value.ndim != 0) || target.dtype.kind is not ('i' or 'u'))
                return false;
            NDArray indices = GetIndexed1DIndices(target, value, prepared);
            if (indices is null)
                return false;
            if (indices.size == 0)
                return true;

            using NDArray castValue = value.typecode == loop ? null : value.astype(target.dtype);
            NDArray operand = castValue ?? value;
            switch (loop)
            {
                case NPTypeCode.SByte: UpdateAtInteger1D<sbyte>(target, indices, operand, operation); break;
                case NPTypeCode.Byte: UpdateAtInteger1D<byte>(target, indices, operand, operation); break;
                case NPTypeCode.Int16: UpdateAtInteger1D<short>(target, indices, operand, operation); break;
                case NPTypeCode.UInt16: UpdateAtInteger1D<ushort>(target, indices, operand, operation); break;
                case NPTypeCode.Int32: UpdateAtInteger1D<int>(target, indices, operand, operation); break;
                case NPTypeCode.UInt32: UpdateAtInteger1D<uint>(target, indices, operand, operation); break;
                case NPTypeCode.Int64: UpdateAtInteger1D<long>(target, indices, operand, operation); break;
                case NPTypeCode.UInt64: UpdateAtInteger1D<ulong>(target, indices, operand, operation); break;
                default: return false;
            }
            return true;
        }

        private static NDArray GetIndexed1DIndices(NDArray target, NDArray value, NDArray.PreparedIndex prepared)
        {
            if (target.ndim != 1 || value.ndim > 1 || prepared.Ops.Length != 1 ||
                !target.Storage.IsDataAligned || !value.Storage.IsDataAligned)
                return null;
            NDArray.IndexOp op = prepared.Ops[0];
            if (op.Kind != NDArray.IndexKind.Fancy || op.Array.ndim != 1 || !op.Array.Storage.IsDataAligned ||
                op.Array.typecode is not (NPTypeCode.Int32 or NPTypeCode.Int64))
                return null;
            if (value.ndim == 1 && value.size != 1 && value.size != op.Array.size)
                throw new ValueError("array is not broadcastable to correct shape");
            return op.Array;
        }

        private static void UpdateAtInteger1D<T>(NDArray target, NDArray index, NDArray value, BinaryOp operation)
            where T : unmanaged, IBinaryInteger<T>
        {
            if (index.typecode == NPTypeCode.Int64)
                UpdateAtInteger1D<T, long>(target, index, value, operation);
            else
                UpdateAtInteger1D<T, int>(target, index, value, operation);
        }

        private static unsafe void UpdateAtInteger1D<T, TIndex>(NDArray target, NDArray index, NDArray value, BinaryOp operation)
            where T : unmanaged, IBinaryInteger<T>
            where TIndex : unmanaged, IBinaryInteger<TIndex>
        {
            T* dst = (T*)target.Address + target.Shape.offset;
            T* rhs = (T*)value.Address + value.Shape.offset;
            TIndex* idx = (TIndex*)index.Address + index.Shape.offset;
            long length = target.size;
            long dstStride = target.Shape.strides[0];
            long indexStride = index.Shape.strides[0];
            long rhsStride = value.size <= 1 ? 0 : value.Shape.strides[0];
            long count = index.size;
            if (operation == BinaryOp.Maximum)
            {
                for (long i = 0; i < count; i++)
                {
                    long offset = long.CreateTruncating(idx[i * indexStride]);
                    T* element = dst + (offset < 0 ? offset + length : offset) * dstStride;
                    *element = T.Max(*element, rhs[i * rhsStride]);
                }
            }
            else if (operation == BinaryOp.Add)
            {
                for (long i = 0; i < count; i++)
                {
                    long offset = long.CreateTruncating(idx[i * indexStride]);
                    T* element = dst + (offset < 0 ? offset + length : offset) * dstStride;
                    *element = unchecked(*element + rhs[i * rhsStride]);
                }
            }
            else
            {
                for (long i = 0; i < count; i++)
                {
                    long offset = long.CreateTruncating(idx[i * indexStride]);
                    T* element = dst + (offset < 0 ? offset + length : offset) * dstStride;
                    T first = *element, second = rhs[i * rhsStride];
                    *element = operation switch
                    {
                        BinaryOp.Subtract => unchecked(first - second),
                        BinaryOp.Multiply => unchecked(first * second),
                        BinaryOp.FMax => T.Max(first, second),
                        BinaryOp.Minimum or BinaryOp.FMin => T.Min(first, second),
                        BinaryOp.BitwiseAnd => first & second,
                        BinaryOp.BitwiseOr => first | second,
                        _ => first ^ second
                    };
                }
            }
            GC.KeepAlive(target);
            GC.KeepAlive(index);
            GC.KeepAlive(value);
        }

        private static NPTypeCode ResolveAtLoop(NDArray target, NDArray value)
        {
            (NPTypeCode left, NPTypeCode right) = ResolveAtOperandTypes(target, value);
            return left == right ? left : DTypePromotion.PromoteTypes(left, right);
        }

        private static (NPTypeCode Left, NPTypeCode Right) ResolveAtOperandTypes(NDArray target, NDArray value)
        {
            NPTypeCode first = target.typecode;
            NPTypeCode second = value.typecode;
            if (first == second)
                return (first, second);

            // ufunc.at takes strong operands and opts into legacy minimum-scalar promotion for a scalar paired with an array.
            if (target.ndim == 0 && value.ndim != 0 && AtPromotionKind(value.dtype) >= AtPromotionKind(target.dtype))
                first = AtScalarType(target, value.dtype.kind);
            else if (value.ndim == 0 && target.ndim != 0 && AtPromotionKind(target.dtype) >= AtPromotionKind(value.dtype))
                second = AtScalarType(value, target.dtype.kind);
            return (first, second);
        }

        private static int AtPromotionKind(DType dtype) => dtype.kind switch
        {
            'b' => 0,
            'i' or 'u' => 1,
            'f' or 'c' => 2,
            _ => 3
        };

        private static NPTypeCode AtScalarType(NDArray scalar, char arrayKind)
        {
            DType minimum = DTypePromotion.MinScalarType(scalar);
            if (arrayKind != 'i' || minimum.kind != 'u')
                return minimum.typecode;

            // A nonnegative integer that fits in the corresponding signed type can take a signed loop.
            ulong value = scalar.GetUInt64();
            return minimum.typecode switch
            {
                NPTypeCode.Byte when value <= (ulong)sbyte.MaxValue => NPTypeCode.SByte,
                NPTypeCode.UInt16 when value <= (ulong)short.MaxValue => NPTypeCode.Int16,
                NPTypeCode.UInt32 when value <= int.MaxValue => NPTypeCode.Int32,
                NPTypeCode.UInt64 when value <= long.MaxValue => NPTypeCode.Int64,
                _ => minimum.typecode
            };
        }

        private static DType ResolveAtStringLoop(DType target, DType value, bool maximum, out bool text)
        {
            text = target.typecode == NPTypeCode.String || value.typecode == NPTypeCode.String;
            if (!text)
                return null;

            string name = maximum ? "maximum" : "add";
            bool leftVString = target.Meta is VStringDTypeMeta, rightVString = value.Meta is VStringDTypeMeta;
            if (leftVString || rightVString)
            {
                if (!(leftVString && rightVString) && (maximum || target.kind != 'U' && value.kind != 'U'))
                    throw NDStringUfuncs.VStringNoLoop(name, [target.Meta, value.Meta]);
                DType str = DTypeRegistry.VString.default_descr();
                return NDVStringArithmetic.BinaryOutputDescr(leftVString ? target : str, rightVString ? value : str);
            }
            if (!maximum && target.typecode == NPTypeCode.String && value.typecode == NPTypeCode.String)
            {
                if (target.kind != value.kind)
                    throw new UFuncBinaryResolutionError("add", target, value);
                return null;
            }
            throw NDStringUfuncs.NoLoop(name, target, value);
        }

        private static unsafe void UpdateAtNumeric(NDArray target, NDArray value, NPTypeCode loop,
            bool maximum, ref NDAtIndex selection)
        {
            BinaryOp op = loop == NPTypeCode.Boolean ? BinaryOp.BitwiseOr
                : maximum ? BinaryOp.Maximum : BinaryOp.Add;
            MixedTypeKernel kernel = DirectILKernelGenerator.GetMixedTypeKernel(
                new MixedTypeKernelKey(target.typecode, value.typecode, loop, op, ExecutionPath.SimdFull));
            DirectILKernelGenerator.InnerCastLoop cast = loop == target.typecode ? null
                : DirectILKernelGenerator.TryGetInnerCastKernel(loop, target.typecode)
                  ?? throw new NotSupportedException($"Cannot cast the ufunc result to {target.dtype}.");

            byte* dst = (byte*)target.Address;
            byte* rhs = (byte*)value.Address;
            int dstSize = target.dtypesize;
            int rhsSize = value.dtypesize;
            bool dstAligned = target.Storage.IsDataAligned;
            bool rhsAligned = value.Storage.IsDataAligned;
            byte* leftBuffer = stackalloc byte[16];
            byte* rightBuffer = stackalloc byte[16];
            byte* resultBuffer = stackalloc byte[16];
            long stride = 1, count = 1;
            while (selection.MoveNext(out long targetOffset, out long valueOffset))
            {
                byte* left = dst + targetOffset * dstSize;
                byte* right = rhs + valueOffset * rhsSize;
                if (!dstAligned)
                    Buffer.MemoryCopy(left, leftBuffer, dstSize, dstSize);
                if (!rhsAligned)
                    Buffer.MemoryCopy(right, rightBuffer, rhsSize, rhsSize);
                byte* leftInput = dstAligned ? left : leftBuffer;
                byte* rightInput = rhsAligned ? right : rightBuffer;
                kernel(leftInput, rightInput, cast is null ? leftInput : resultBuffer, &stride, &stride, &count, 1, 1);
                if (cast is not null)
                    cast(resultBuffer, 0, leftInput, 0, 1);
                if (!dstAligned)
                    Buffer.MemoryCopy(leftBuffer, left, dstSize, dstSize);
            }
            GC.KeepAlive(target);
            GC.KeepAlive(value);
        }

        private static unsafe void AddAtFixedText(NDArray target, NDArray value, ref NDAtIndex selection)
        {
            byte* dst = (byte*)target.Address, source = (byte*)value.Address;
            int dstSize = target.dtypesize, sourceSize = value.dtypesize;
            int unit = target.dtype.kind == 'S' ? 1 : sizeof(uint);
            while (selection.MoveNext(out long targetOffset, out long valueOffset))
            {
                byte* left = dst + targetOffset * dstSize;
                byte* right = source + valueOffset * sourceSize;
                int leftLength = FixedTextLength(left, dstSize, unit);
                int available = dstSize - leftLength;
                int toCopy = Math.Min(available, FixedTextLength(right, sourceSize, unit));
                if (toCopy != 0)
                    Buffer.MemoryCopy(right, left + leftLength, available, toCopy);
            }
            GC.KeepAlive(target);
            GC.KeepAlive(value);
        }

        private static unsafe int FixedTextLength(byte* value, int byteLength, int unit)
        {
            int end = byteLength;
            if (unit == 1)
                while (end > 0 && value[end - 1] == 0)
                    end--;
            else
                while (end > 0 && System.Runtime.CompilerServices.Unsafe.ReadUnaligned<uint>(value + end - sizeof(uint)) == 0)
                    end -= sizeof(uint);
            return end;
        }

        private static unsafe void UpdateAtVString(NDArray target, NDArray value, DType loop, BinaryOp operation, ref NDAtIndex selection)
        {
            DType str = DTypeRegistry.VString.default_descr();
            using NDArray leftScalar = target.Storage.IsVString ? null : new NDArray(str, Shape.NewScalar(), fillZeros: true);
            using NDArray rightScalar = value.Storage.IsVString ? null : new NDArray(str, Shape.NewScalar(), fillZeros: true);
            // NumPy writes to a StringDType output cell directly, including a missing cell when its descriptor has no NA object.
            using NDArray resultScalar = target.Storage.IsVString ? null : new NDArray(loop, Shape.NewScalar(), fillZeros: true);
            NDArray left = leftScalar ?? target;
            NDArray right = rightScalar ?? value;
            NDArray result = resultScalar ?? target;
            VStringAllocator leftAllocator = left.Storage.VStringSlice.Allocator;
            VStringAllocator rightAllocator = right.Storage.VStringSlice.Allocator;
            VStringAllocator resultAllocator = result.Storage.VStringSlice.Allocator;
            NDCastInfo castLeft = leftScalar is null ? null : AtTextCast(target, leftScalar);
            NDCastInfo castRight = rightScalar is null ? null : AtTextCast(value, rightScalar);
            NDCastInfo castResult = resultScalar is null ? null : AtTextCast(resultScalar, target);
            VStringWriteContext context = new VStringWriteContext
            {
                InA = leftAllocator,
                InB = rightAllocator,
                Out = resultAllocator,
                Rule = NDVStringCells.RuleOf(loop),
                InPlace = ReferenceEquals(leftAllocator, resultAllocator) || ReferenceEquals(rightAllocator, resultAllocator),
                Name = UfuncName(operation)
            };
            List<VStringAllocator> locks = [leftAllocator, rightAllocator, resultAllocator];
            byte[] defaultText = NDUtf8.Encode(loop.VString.default_string);
            int targetSize = target.dtype.itemsize, valueSize = value.dtype.itemsize;
            byte* targetBase = (byte*)target.Address, valueBase = (byte*)value.Address;
            VStringAllocator.acquire_allocators(locks);
            try
            {
                fixed (byte* defaultPointer = defaultText)
                {
                    context.DefaultText = defaultPointer;
                    context.DefaultSize = defaultText.Length;
                    while (selection.MoveNext(out long targetOffset, out long valueOffset))
                    {
                        byte* targetCell = targetBase + targetOffset * targetSize;
                        byte* valueCell = valueBase + valueOffset * valueSize;
                        byte* leftCell = leftScalar is null ? targetCell : (byte*)leftScalar.Address;
                        byte* rightCell = rightScalar is null ? valueCell : (byte*)rightScalar.Address;
                        byte* resultCell = resultScalar is null ? targetCell : (byte*)resultScalar.Address;

                        castLeft?.Run(targetCell, 0, leftCell, 0, 1);
                        castRight?.Run(valueCell, 0, rightCell, 0, 1);
                        if (operation != BinaryOp.Add)
                            NDVStringArithmetic.MaxMinSlow(leftCell, rightCell, resultCell, context, isMax: operation == BinaryOp.Maximum);
                        else
                            NDVStringArithmetic.AddSlow(leftCell, rightCell, resultCell, context);
                        castResult?.Run(resultCell, 0, targetCell, 0, 1);
                    }
                }
            }
            finally
            {
                VStringAllocator.release_allocators(locks);
                GC.KeepAlive(target);
                GC.KeepAlive(value);
            }
        }

        private static NDCastInfo AtTextCast(NDArray source, NDArray dest)
            => DTypeCasting.GetDTypeTransferFunction(source.Storage.IsDataAligned && dest.Storage.IsDataAligned,
                0, 0, source.dtype, dest.dtype, moveReferences: false, out _,
                source.Storage.IsVString ? source.Storage.VStringSlice.Allocator : null,
                dest.Storage.IsVString ? dest.Storage.VStringSlice.Allocator : null);
    }
}
