using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        internal override unsafe void UpdateAt(NDArray a, object indices, object b, BinaryOp operation, bool logical)
        {
            ValidateAtArray(a);
            NDArray value = PrepareIndexedValue(b);
            TextAtLoop textLoop = logical ? TextAtLoop.None : ResolveTextAt(a, value, operation);
            (DType left, DType right, DType output, NDInnerLoopFunc kernel) = textLoop == TextAtLoop.None
                ? ResolveIndexedBinary(a, value, operation, logical) : default;
            NDArray.PreparedIndex prepared = NDArray.PrepareUfuncAtIndex(a.Shape, indices);
            bool copy = ValidateAtSelection(a, value, prepared);
            NDArray target = copy ? a.copy('A') : a;
            if (textLoop != TextAtLoop.None)
                RunTextAt(target, value, prepared, textLoop);
            else if (kernel is not null || !CanUseIndexedIntegerLoop(operation) ||
                     !TryUpdateAtInteger1D(target, value, prepared, left.typecode, operation))
                RunIndexedAt(target, value, prepared, left, right, output, kernel ?? IndexedNumericKernel(operation, left.typecode),
                    operation, null);
            if (copy)
                UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
        }

        [NDScopedCovered]
        private static NDArray PrepareIndexedValue(object value)
            => value is NDArray operand
                ? NDSubclass.PlainView(NDArray.PythonScalarAsArray(operand))
                : NDArray.asanyarray(value, null, 'K');

        [NDScoped]
        internal override unsafe void UpdateAt(NDArray a, object indices, UnaryOp operation, string name = null)
        {
            ValidateAtArray(a);
            (DType input, DType output, NDInnerLoopFunc kernel) = operation is UnaryOp.Negate or UnaryOp.Abs or UnaryOp.Square
                ? ResolveIndexedUnary(a, operation) : ResolveIndexedUnaryMethods(a.dtype, operation, name ?? UfuncName(operation));
            NDArray.PreparedIndex prepared = NDArray.PrepareUfuncAtIndex(a.Shape, indices);
            bool copy = ValidateAtSelection(a, null, prepared);
            NDArray target = copy ? a.copy('A') : a;
            RunIndexedAt(target, null, prepared, input, null, output, kernel, default, operation);
            if (copy)
                UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
        }

        private static void ValidateAtArray(NDArray array)
        {
            if (array.WasScalarArgument)
                throw new TypeError("first operand must be array");
            if (array is NDMemmap mapped)
                mapped.ThrowIfDisposed();
        }

        private static unsafe (DType Left, DType Right, DType Output, NDInnerLoopFunc Kernel) ResolveIndexedBinary(
            NDArray a, NDArray b, BinaryOp op, bool logical)
        {
            if (IsAdditionalIndexedBinary(op))
                return ResolveAdditionalIndexedBinary(a, b, op);
            if (logical)
            {
                ValidateIndexedLogical(a.dtype, 0);
                ValidateIndexedLogical(b.dtype, 1);
                return (DType.Boolean, DType.Boolean, DType.Boolean, IndexedBooleanKernel(op));
            }

            string name = UfuncName(op);
            if (IsTemporal(a.dtype) || IsTemporal(b.dtype))
                return ResolveIndexedTemporal(a.dtype, b.dtype, op);
            if (NDStringUfuncs.IsVString(a) || NDStringUfuncs.IsVString(b))
                throw NDStringUfuncs.VStringNoLoop(name, [a.dtype.Meta, b.dtype.Meta]);
            if (NDStringUfuncs.IsText(a) || NDStringUfuncs.IsText(b))
            {
                if (op is BinaryOp.Subtract or BinaryOp.Minimum or BinaryOp.FMax or BinaryOp.FMin or BinaryOp.Multiply)
                    throw NDStringUfuncs.NoLoop(name, a.dtype, b.dtype);
                throw IndexedSafeLoopError(name);
            }
            if (a.typecode == NPTypeCode.Void || b.typecode == NPTypeCode.Void)
                throw op is BinaryOp.Subtract or BinaryOp.Minimum or BinaryOp.FMax or BinaryOp.FMin
                    ? NDStringUfuncs.NoLoop(name, a.dtype, b.dtype) : IndexedSafeLoopError(name);

            NPTypeCode type = ResolveAtLoop(a, b);
            if (op is BinaryOp.BitwiseAnd or BinaryOp.BitwiseOr or BinaryOp.BitwiseXor &&
                !(type == NPTypeCode.Boolean || type == NPTypeCode.Char || type.IsInteger()))
                throw IndexedSafeLoopError(name);
            if (op == BinaryOp.Subtract && type == NPTypeCode.Boolean)
                throw new TypeError("numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.");
            if (op == BinaryOp.Divide && (type == NPTypeCode.Boolean || type == NPTypeCode.Char || type.IsInteger()))
                type = NPTypeCode.Double;
            if (op == BinaryOp.Mod)
            {
                if (type == NPTypeCode.Boolean)
                    type = NPTypeCode.SByte;
                else if (type is NPTypeCode.Complex64 or NPTypeCode.Complex)
                    throw IndexedSafeLoopError(name);
            }

            DType loop = DType.From(type);
            bool ignoreNaN = op is BinaryOp.FMax or BinaryOp.FMin;
            NDInnerLoopFunc kernel = type switch
            {
                NPTypeCode.Boolean => IndexedBooleanKernel(op),
                NPTypeCode.Complex64 => IndexedComplex64Kernel(op),
                NPTypeCode.Single when ignoreNaN => IndexedFloatExtremum<float>(op),
                NPTypeCode.Double when ignoreNaN => IndexedFloatExtremum<double>(op),
                NPTypeCode.Half when op == BinaryOp.Multiply => IndexedFloatMultiply<Half>,
                NPTypeCode.Single when op == BinaryOp.Multiply => IndexedFloatMultiply<float>,
                NPTypeCode.Double when op == BinaryOp.Multiply => IndexedFloatMultiply<double>,
                _ => null
            };
            return (loop, loop, loop, kernel);
        }

        private static unsafe (DType Input, DType Output, NDInnerLoopFunc Kernel) ResolveIndexedUnary(NDArray a, UnaryOp op)
        {
            NPTypeCode type = a.typecode;
            string name = UfuncName(op);
            if (NDStringUfuncs.IsVString(a))
                throw NDStringUfuncs.VStringNoLoop(name, [a.dtype.Meta]);
            if (NDStringUfuncs.IsText(a) || type == NPTypeCode.DateTime64 && op != UnaryOp.Square)
            {
                if (op != UnaryOp.Square)
                    throw new UFuncNoLoopError(name, 1, a.dtype.Meta);
                throw IndexedSafeLoopError(name);
            }
            if (type == NPTypeCode.Void && op != UnaryOp.Square)
                throw NDStringUfuncs.NoLoop(name, a.dtype);
            if (type == NPTypeCode.Void || IsTemporal(a.dtype) && op == UnaryOp.Square)
                throw IndexedSafeLoopError(name);
            if (type == NPTypeCode.Boolean && op == UnaryOp.Negate)
                throw new TypeError("The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.");

            if (type == NPTypeCode.TimeDelta64)
                return (a.dtype, a.dtype, op == UnaryOp.Abs
                    ? static (p, _, _, _) => *(long*)p[1] = *(long*)p[0] < 0 ? unchecked(-*(long*)p[0]) : *(long*)p[0]
                    : static (p, _, _, _) => *(long*)p[1] = unchecked(-*(long*)p[0]));

            if (type == NPTypeCode.Boolean && op == UnaryOp.Abs)
                return (DType.Boolean, DType.Boolean, static (p, _, _, _) => *(byte*)p[1] = (byte)(*(byte*)p[0] != 0 ? 1 : 0));
            if (type == NPTypeCode.Boolean)
                type = NPTypeCode.SByte; // square's smallest loop; the store converts its result back to bool.

            if (type == NPTypeCode.Complex64)
            {
                NDInnerLoopFunc loop = op switch
                {
                    UnaryOp.Negate => static (p, _, _, _) => *(Complex64*)p[1] = NDComplexMath.Negate64(*(Complex64*)p[0]),
                    UnaryOp.Abs => static (p, _, _, _) => *(float*)p[1] = NDComplexMath.Abs64(*(Complex64*)p[0]),
                    _ => static (p, _, _, _) => *(Complex64*)p[1] = NDComplexMath.Multiply64Scalar(*(Complex64*)p[0], *(Complex64*)p[0])
                };
                return (DType.From(type), DType.From(op == UnaryOp.Abs ? NPTypeCode.Single : type), loop);
            }

            NPTypeCode resultType = type == NPTypeCode.Complex && op == UnaryOp.Abs ? NPTypeCode.Double : type;
            UnaryKernel unary = DirectILKernelGenerator.GetUnaryKernel(new UnaryKernelKey(type, resultType, op, true));
            return (DType.From(type), DType.From(resultType), (p, _, _, _) => unary(p[0], p[1], null, null, 1, 1));
        }

        private static void ValidateIndexedLogical(DType dtype, int index)
        {
            DType fieldType = dtype;
            while (fieldType.RecordLayout is { } record)
            {
                if (record.Ordered.Length != 1)
                    throw new TypeError(FormattableString.Invariant(
                        $"Iterator operand {index} dtype could not be cast from {NDPyObject.Repr(dtype)} to dtype('bool') according to the rule 'unsafe'"));
                fieldType = record.Ordered[0].DType;
            }
        }

        private static TypeError IndexedSafeLoopError(string name)
            => new($"ufunc '{name}' not supported for the input types, and the inputs could not " +
                "be safely coerced to any supported types according to the casting rule ''safe''");

        private static bool CanUseIndexedIntegerLoop(BinaryOp operation)
            => operation is BinaryOp.Subtract or BinaryOp.Multiply or BinaryOp.Minimum or BinaryOp.FMin or BinaryOp.FMax
                or BinaryOp.BitwiseAnd or BinaryOp.BitwiseOr or BinaryOp.BitwiseXor;

        private static unsafe NDInnerLoopFunc IndexedNumericKernel(BinaryOp op, NPTypeCode type)
        {
            MixedTypeKernel kernel = DirectILKernelGenerator.GetMixedTypeKernel(
                new MixedTypeKernelKey(type, type, type, op, ExecutionPath.SimdFull));
            return (p, _, _, _) => kernel(p[0], p[1], p[2], null, null, null, 1, 1);
        }

        private static unsafe void IndexedFloatMultiply<T>(void** p, long* strides, long count, void* context)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            T a = *(T*)p[0], b = *(T*)p[1];
            // The indexed multiply loop quiets and retains the first NaN.
            *(T*)p[2] = T.IsNaN(a) ? a + a : T.IsNaN(b) ? b + b : a * b;
        }

        private static unsafe NDInnerLoopFunc IndexedFloatExtremum<T>(BinaryOp op)
            where T : unmanaged, IFloatingPointIeee754<T>
            => op == BinaryOp.FMax
                ? static (p, _, _, _) => *(T*)p[2] = NumPyMinMaxReduce.FMaxLane<T>.S(*(T*)p[0], *(T*)p[1])
                : static (p, _, _, _) => *(T*)p[2] = NumPyMinMaxReduce.FMinLane<T>.S(*(T*)p[0], *(T*)p[1]);

        private static unsafe NDInnerLoopFunc IndexedBooleanKernel(BinaryOp op) => op switch
        {
            BinaryOp.Multiply or BinaryOp.Minimum or BinaryOp.FMin or BinaryOp.BitwiseAnd => static (p, _, _, _) =>
                *(byte*)p[2] = (byte)(*(byte*)p[0] != 0 && *(byte*)p[1] != 0 ? 1 : 0),
            BinaryOp.BitwiseXor => static (p, _, _, _) =>
                *(byte*)p[2] = (byte)((*(byte*)p[0] != 0) ^ (*(byte*)p[1] != 0) ? 1 : 0),
            _ => static (p, _, _, _) => *(byte*)p[2] = (byte)(*(byte*)p[0] != 0 || *(byte*)p[1] != 0 ? 1 : 0)
        };

        private static unsafe NDInnerLoopFunc IndexedComplex64Kernel(BinaryOp op) => op switch
        {
            BinaryOp.Subtract => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Subtract64(*(Complex64*)p[0], *(Complex64*)p[1]),
            BinaryOp.Multiply => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Multiply64Scalar(*(Complex64*)p[0], *(Complex64*)p[1]),
            BinaryOp.Divide => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Divide64(*(Complex64*)p[0], *(Complex64*)p[1]),
            BinaryOp.Minimum => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Extremum64(*(Complex64*)p[0], *(Complex64*)p[1], false, false),
            BinaryOp.FMax => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Extremum64(*(Complex64*)p[0], *(Complex64*)p[1], true, true),
            BinaryOp.FMin => static (p, _, _, _) => *(Complex64*)p[2] = NDComplexMath.Extremum64(*(Complex64*)p[0], *(Complex64*)p[1], false, true),
            _ => throw new ArgumentOutOfRangeException(nameof(op))
        };

        private static unsafe void RunIndexedAt(NDArray target, NDArray value, NDArray.PreparedIndex prepared,
            DType left, DType right, DType output, NDInnerLoopFunc kernel, BinaryOp binaryOp, UnaryOp? unaryOp,
            bool comparison = false, bool unalignedText = false)
        {
            if (value is not null && IsAdditionalIndexedBinary(binaryOp) && target.dtype == left && left == output &&
                value.dtype == right && (FloatingPointErrors.Active?.Needed ?? FloatingPointStatus.None) == FloatingPointStatus.None &&
                TryRunIndexedBinary1D(target, value, prepared, kernel))
                return;

            int rank = AtIndexRank(prepared);
            Span<long> dims = stackalloc long[rank];
            Span<long> targetStrides = stackalloc long[rank];
            Span<long> valueStrides = stackalloc long[rank];
            Span<long> coordinates = stackalloc long[rank];
            NDAtIndex selection = new(target.Shape, value?.Shape ?? Shape.Scalar, prepared, dims, targetStrides, valueStrides, coordinates);
            if (selection.IsEmpty)
                return;

            // DType transfer functions normalize each selected cell. A converted target must be
            // read and written on each visit so that repeated indices observe the stored value.
            IndexedAtTransfer castLeft = IndexedAtCast(target.dtype, left, GetAtAllocator(target), null);
            IndexedAtTransfer castRight = value is null ? null : IndexedAtCast(value.dtype, right, GetAtAllocator(value), null);
            IndexedAtTransfer castOutput = IndexedAtCast(output, target.dtype, null, GetAtAllocator(target));

            if (!unalignedText && (left.itemsize > 16 || (right?.itemsize ?? 0) > 16 || output.itemsize > 16))
                throw new NotSupportedException("Indexed ufunc loops with reference or wide temporaries are unsupported.");
            byte* leftCell = stackalloc byte[16];
            byte* rightCell = stackalloc byte[16];
            byte* resultCell = stackalloc byte[16];
            void** pointers = stackalloc void*[3];
            long* strides = stackalloc long[3];
            FloatingPointErrors.State errors = FloatingPointErrors.Active;
            FloatingPointStatus needed = errors?.Needed ?? FloatingPointStatus.None;
            FloatingPointErrors.IndexedStatus checkStatus = needed == FloatingPointStatus.None || comparison ? null
                : FloatingPointErrors.IndexedCheck(left, right, target.dtype, binaryOp, unaryOp);
            FloatingPointStatus status = FloatingPointStatus.None;
            bool negativePower = false;

            VStringAllocator leftAllocator = GetAtAllocator(target);
            VStringAllocator rightAllocator = GetAtAllocator(value);
            if (leftAllocator is not null || rightAllocator is not null)
                VStringAllocator.acquire_allocators(leftAllocator ?? rightAllocator, rightAllocator ?? leftAllocator);
            try
            {
                bool binary = value is not null;
                int slot = binary ? 2 : 1;
                byte* lhs = (byte*)target.Address;
                byte* rhs = binary ? (byte*)value.Address : null;
                int lhsSize = target.dtype.itemsize;
                int rhsSize = binary ? value.dtype.itemsize : 0;
                bool alignedLeft = unalignedText || target.Storage.IsDataAligned;
                bool alignedRight = unalignedText || !binary || value.Storage.IsDataAligned;
                strides[0] = left.itemsize;
                strides[1] = right?.itemsize ?? output.itemsize;
                strides[2] = output.itemsize;
                bool directOutput = alignedLeft && castOutput is null && checkStatus is null;
                while (selection.MoveNext(out long targetOffset, out long valueOffset))
                {
                    byte* cell = lhs + targetOffset * lhsSize;
                    pointers[0] = ReadIndexedOperand(cell, leftCell, castLeft, alignedLeft, lhsSize);
                    if (binary)
                        pointers[1] = ReadIndexedOperand(rhs + valueOffset * rhsSize, rightCell, castRight, alignedRight, rhsSize);
                    pointers[slot] = directOutput ? cell : resultCell;
                    kernel(pointers, strides, 1, &negativePower);
                    if (checkStatus is not null && (status & needed) != needed)
                        status |= checkStatus(pointers);
                    if (castOutput is not null)
                        castOutput(resultCell, cell);
                    else if (!directOutput)
                        Buffer.MemoryCopy(resultCell, cell, lhsSize, lhsSize);
                }
            }
            finally
            {
                if (leftAllocator is not null || rightAllocator is not null)
                    VStringAllocator.release_allocators(leftAllocator ?? rightAllocator, rightAllocator ?? leftAllocator);
                GC.KeepAlive(target);
                GC.KeepAlive(value);
            }
            if (negativePower)
                throw new ValueError("Integers to negative integer powers are not allowed.");
            if (status != FloatingPointStatus.None)
                errors.Report(IndexedErrorName(target, value, prepared, selection.HasOneIndexedAxisOrOneValue,
                    left, right, output, binaryOp), status);
        }

        private static string IndexedErrorName(NDArray target, NDArray value, NDArray.PreparedIndex prepared,
            bool singleIndexOrValue, DType left, DType right, DType output, BinaryOp operation)
        {
            // NumPy's single advanced index loop uses the ufunc name. Its general iterator reports "at".
            bool trivial = value is not null && target.ndim == 1 && value.ndim <= 1 &&
                target.Storage.IsDataAligned && value.Storage.IsDataAligned &&
                target.dtype == left && target.dtype == output && value.dtype == right &&
                singleIndexOrValue && (prepared.Flags & NDArray.IndexType.NewAxis) == 0;
            return trivial && (operation == BinaryOp.FloorDivide && left.kind is 'f' or 'i' or 'u' ||
                left.kind == 'f' && operation is BinaryOp.Divide or BinaryOp.Multiply or BinaryOp.Subtract)
                ? UfuncName(operation) : "at";
        }

        private static VStringAllocator GetAtAllocator(NDArray array)
            => array?.Storage.IsVString == true ? array.Storage.VStringSlice.Allocator : null;

        private static unsafe byte* ReadIndexedOperand(byte* cell, byte* buffer, IndexedAtTransfer cast, bool aligned, int size)
        {
            if (cast is not null)
                cast(cell, buffer);
            else if (aligned)
                return cell;
            else
                Buffer.MemoryCopy(cell, buffer, size, size);
            return buffer;
        }

        private unsafe delegate void IndexedAtTransfer(byte* source, byte* destination);

        private static unsafe IndexedAtTransfer IndexedAtCast(DType from, DType to, VStringAllocator srcAllocator, VStringAllocator dstAllocator)
        {
            if (from == to)
                return null;
            // Record fields can be byte-swapped even though standalone storage is native.
            if (!from.isnative && from.RecordLayout is null && to == DType.Boolean)
                return (source, destination) => *destination = from.Meta.nonzero(from, source) ? (byte)1 : (byte)0;
            if (!to.isnative && to.RecordLayout is null && from == DType.Boolean)
            {
                IndexedAtTransfer native = IndexedAtCast(from, to.newbyteorder("="), null, null);
                return (source, destination) =>
                {
                    native(source, destination);
                    to.Meta.copyswapn(to, destination, to.itemsize, null, 0, 1, swap: true);
                };
            }
            if (IsTemporal(from) || IsTemporal(to))
            {
                if (from.Meta == to.Meta)
                    return IndexedTemporalUnitCast(from, to);
                if (IsTemporal(from))
                    from = DType.Int64;
                if (IsTemporal(to))
                    to = DType.Int64;
                if (from == to)
                    return null;
            }
            if (from.typecode == NPTypeCode.Void && to == DType.Boolean)
            {
                if (from.RecordLayout is { } inputRecord)
                {
                    StructuredDTypeLayout.Field field = inputRecord.Ordered[0];
                    IndexedAtTransfer read = IndexedAtCast(field.DType, to, null, null);
                    return read is null
                        ? (source, destination) => *destination = source[field.Offset]
                        : (source, destination) => read(source + field.Offset, destination);
                }
                int size = from.itemsize;
                return (source, destination) => *destination = (byte)(new ReadOnlySpan<byte>(source, size).ContainsAnyExcept((byte)0) ? 1 : 0);
            }
            if (to.typecode == NPTypeCode.Void && from == DType.Boolean)
            {
                if (to.RecordLayout is { } outputRecord)
                {
                    StructuredDTypeLayout.Field field = outputRecord.Ordered[0];
                    IndexedAtTransfer write = IndexedAtCast(from, field.DType, null, null);
                    return write is null
                        ? (source, destination) => destination[field.Offset] = *source
                        : (source, destination) => write(source, destination + field.Offset);
                }
                int size = to.itemsize;
                return (source, destination) =>
                {
                    if (size == 0)
                        return;
                    *destination = *source;
                    new Span<byte>(destination + 1, size - 1).Clear();
                };
            }
            NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(false, 0, 0, from, to, moveReferences: false, out _,
                srcAllocator, dstAllocator);
            return (source, destination) => cast.Run(source, 0, destination, 0, 1);
        }
    }
}
