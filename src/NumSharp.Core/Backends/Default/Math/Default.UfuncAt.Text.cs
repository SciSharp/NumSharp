using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private enum TextAtLoop { None, Minimum, MultiplyText, MultiplyCount }

        private static TextAtLoop ResolveTextAt(NDArray a, NDArray b, BinaryOp operation)
        {
            if (operation == BinaryOp.Minimum && NDStringUfuncs.IsVString(a) && NDStringUfuncs.IsVString(b))
                return TextAtLoop.Minimum;
            if (operation == BinaryOp.Multiply)
            {
                if (NDStringUfuncs.IsText(a) && b.dtype.kind is 'i' or 'u')
                    return TextAtLoop.MultiplyText;
                if (NDStringUfuncs.IsText(b) && a.dtype.kind is 'i' or 'u')
                    return TextAtLoop.MultiplyCount;
            }
            return TextAtLoop.None;
        }

        private static void RunTextAt(NDArray target, NDArray value, NDArray.PreparedIndex prepared, TextAtLoop operation)
        {
            int rank = AtIndexRank(prepared);
            Span<long> dims = stackalloc long[rank];
            Span<long> targetStrides = stackalloc long[rank];
            Span<long> valueStrides = stackalloc long[rank];
            Span<long> coordinates = stackalloc long[rank];
            NDAtIndex selection = new(target.Shape, value.Shape, prepared, dims, targetStrides, valueStrides, coordinates);
            if (selection.IsEmpty)
                return;
            if (operation == TextAtLoop.Minimum)
                UpdateAtVString(target, value, NDVStringArithmetic.BinaryOutputDescr(target.dtype, value.dtype), BinaryOp.Minimum, ref selection);
            else if (operation == TextAtLoop.MultiplyText && !target.Storage.IsVString)
                RepeatAtFixedText(target, value, ref selection);
            else
                RepeatAtVString(target, value, operation == TextAtLoop.MultiplyText, ref selection);
        }

        private static unsafe void RepeatAtFixedText(NDArray target, NDArray value, ref NDAtIndex selection)
        {
            IndexedAtTransfer countCast = IndexedAtCast(value.dtype, DType.Int64, null, null);
            byte* text = (byte*)target.Address, counts = (byte*)value.Address;
            int width = target.dtype.itemsize, countSize = value.dtype.itemsize, unit = target.dtype.kind == 'S' ? 1 : 4;
            while (selection.MoveNext(out long targetOffset, out long valueOffset))
            {
                byte* cell = text + targetOffset * width;
                byte* count = counts + valueOffset * countSize;
                long reps;
                if (countCast is null)
                    reps = Unsafe.ReadUnaligned<long>(count);
                else
                    countCast(count, (byte*)&reps);
                if (ILKernelGenerator.RepeatElement(cell, width, unit, reps, cell, width) != 0)
                    throw new OverflowError("Overflow encountered in string multiply");
            }
            GC.KeepAlive(target);
            GC.KeepAlive(value);
        }

        private static unsafe void RepeatAtVString(NDArray target, NDArray value, bool isTextTarget, ref NDAtIndex selection)
        {
            NDArray input = isTextTarget ? target : value;
            NDArray counts = isTextTarget ? value : target;
            DType descriptor = input.Storage.IsVString ? input.dtype : DTypeRegistry.VString.default_descr();
            using NDArray textBuffer = input.Storage.IsVString ? null : new NDArray(descriptor, Shape.NewScalar(), fillZeros: true);
            using NDArray outputBuffer = isTextTarget ? null : new NDArray(descriptor, Shape.NewScalar(), fillZeros: true);
            NDArray text = textBuffer ?? input;
            NDArray output = outputBuffer ?? target;
            VStringAllocator inputAllocator = text.Storage.VStringSlice.Allocator;
            VStringAllocator outputAllocator = output.Storage.VStringSlice.Allocator;
            NDCastInfo readText = textBuffer is null ? null : AtTextCast(input, textBuffer);
            NDCastInfo writeOutput = outputBuffer is null ? null : AtTextCast(outputBuffer, target);
            bool unsigned = input.Storage.IsVString && counts.typecode == NPTypeCode.UInt64;
            IndexedAtTransfer readCount = IndexedAtCast(counts.dtype, unsigned ? DType.UInt64 : DType.Int64, null, null);
            VStringWriteContext context = new()
            {
                InA = inputAllocator,
                Out = outputAllocator,
                Rule = NDVStringCells.RuleOf(descriptor),
                InPlace = isTextTarget,
                Name = "multiply"
            };

            byte[] defaultText = NDUtf8.Encode(descriptor.VString.default_string);
            byte* dst = (byte*)target.Address, src = (byte*)value.Address;
            int targetSize = target.dtype.itemsize, valueSize = value.dtype.itemsize;
            byte* inputBufferCell = textBuffer is null ? null : (byte*)textBuffer.Address;
            byte* outputBufferCell = outputBuffer is null ? null : (byte*)outputBuffer.Address;
            VStringAllocator.acquire_allocators(inputAllocator, outputAllocator);
            try
            {
                fixed (byte* defaultPointer = defaultText)
                {
                    context.DefaultText = defaultPointer;
                    context.DefaultSize = defaultText.Length;
                    while (selection.MoveNext(out long targetOffset, out long valueOffset))
                    {
                        byte* targetCell = dst + targetOffset * targetSize;
                        byte* valueCell = src + valueOffset * valueSize;
                        byte* textCell = isTextTarget ? targetCell : valueCell;
                        byte* countCell = isTextTarget ? valueCell : targetCell;
                        if (readText is not null)
                        {
                            readText.Run(textCell, 0, inputBufferCell, 0, 1);
                            textCell = inputBufferCell;
                        }
                        long count;
                        countCell = ReadIndexedOperand(countCell, (byte*)&count, readCount, aligned: true, sizeof(long));
                        byte* result = outputBufferCell == null ? targetCell : outputBufferCell;
                        NDVStringArithmetic.MultiplyElement(textCell, countCell, result, context, unsigned);
                        writeOutput?.Run(outputBufferCell, 0, targetCell, 0, 1);
                    }
                }
            }
            finally
            {
                VStringAllocator.release_allocators(inputAllocator, outputAllocator);
                GC.KeepAlive(target);
                GC.KeepAlive(value);
            }
        }
    }
}
