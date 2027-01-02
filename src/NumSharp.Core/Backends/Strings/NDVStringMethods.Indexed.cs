using System;
using System.Buffers.Text;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends.Strings
{
    internal static unsafe partial class NDVStringMethods
    {
        internal static void IndexedProperty(NDArray target, ref NDAtIndex selection, int kind, string name)
        {
            VStringAllocator allocator = target.Storage.VStringSlice.Allocator;
            DType dtype = target.dtype;
            byte[] defaultText = NDUtf8.Encode(dtype.VString.default_string);
            Span<byte> buffer = stackalloc byte[20];
            VStringMethodAux aux = new() { Rule = NDVStringCells.RuleOf(dtype), Flags = PyUnicodeData.BmpTable };
            bool length = kind == NDTextElements.StrLenKind;
            bool lengthError = false;
            byte* origin = (byte*)target.Address;
            VStringAllocator.acquire_allocators(allocator, allocator);
            try
            {
                fixed (byte* def = defaultText)
                {
                    aux.DefaultText = def;
                    aux.DefaultSize = defaultText.Length;
                    while (selection.MoveNext(out long offset, out _))
                    {
                        byte* cell = origin + offset * Cell;
                        // A previous visit may have replaced an arena or heap text in this allocator.
                        aux.ArenaA = allocator.ArenaBase;
                        long value = length ? VLength(cell, &aux) : VIsKind(cell, kind, &aux);
                        if ((VStringMethodError)aux.Status == VStringMethodError.LengthOfNull)
                        {
                            // NumPy continues the indexed loop after recording this error. A failed
                            // visit has no defined length to cast back, so retain the missing cell.
                            lengthError = true;
                            aux.Status = 0;
                            continue;
                        }
                        if (aux.Status != 0)
                            throw Raise((VStringMethodError)aux.Status, name, dtype);

                        ReadOnlySpan<byte> text;
                        if (length)
                        {
                            Utf8Formatter.TryFormat(value, buffer, out int count);
                            text = buffer[..count];
                        }
                        else
                            text = value != 0 ? "True"u8 : "False"u8;
                        fixed (byte* valueBytes = text)
                            if (allocator.pack(cell, valueBytes, text.Length) < 0)
                                throw new MemoryError(length ? "Failed to pack string while converting from python string" :
                                    "Failed to pack string in bool to string cast");
                    }
                }
            }
            finally
            {
                VStringAllocator.release_allocators(allocator, allocator);
                GC.KeepAlive(target);
            }
            if (lengthError)
                throw Raise(VStringMethodError.LengthOfNull, name, dtype);
        }
    }
}
