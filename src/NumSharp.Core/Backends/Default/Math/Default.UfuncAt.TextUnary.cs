using System;
using System.Buffers.Text;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        internal override void UpdateTextAt(NDArray a, object indices, string name)
        {
            ValidateAtArray(a);
            int kind = TextUnaryKind(name);
            ResolveTextUnaryUfuncDTypes(name, kind, new UfuncDTypeOperand(a.dtype), null, default, NPY_CASTING.NPY_UNSAFE_CASTING);
            NDArray.PreparedIndex prepared = NDArray.PrepareUfuncAtIndex(a.Shape, indices);
            bool copy = ValidateAtSelection(a, null, prepared);
            NDArray target = copy ? a.copy('A') : a;
            int rank = AtIndexRank(prepared);
            Span<long> dims = stackalloc long[rank];
            Span<long> targetStrides = stackalloc long[rank];
            Span<long> valueStrides = stackalloc long[rank];
            Span<long> coordinates = stackalloc long[rank];
            NDAtIndex selection = new(target.Shape, Shape.Scalar, prepared, dims, targetStrides, valueStrides, coordinates);
            if (selection.IsEmpty)
                return;

            if (target.Storage.IsVString)
                NDVStringMethods.IndexedProperty(target, ref selection, kind, name);
            else if (target.dtype.kind == 'S')
                UpdateFixedTextAt<byte>(target, ref selection, kind);
            else
                UpdateFixedTextAt<uint>(target, ref selection, kind);

            if (copy)
                UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
        }

        private static unsafe void UpdateFixedTextAt<TUnit>(NDArray target, ref NDAtIndex selection, int kind)
            where TUnit : unmanaged, IEquatable<TUnit>
        {
            int width = target.dtype.itemsize;
            byte* origin = (byte*)target.Address;
            bool length = kind == NDTextElements.StrLenKind;
            bool swap = !target.dtype.isnative && typeof(TUnit) == typeof(uint);
            NDTextElements.KindState state = NDTextElements.NewKindState();
            Span<byte> buffer = stackalloc byte[20];
            byte[] rented = null;
            Span<byte> swapped = !swap ? default : width <= 256 ? stackalloc byte[width] :
                (rented = System.Buffers.ArrayPool<byte>.Shared.Rent(width)).AsSpan(0, width);
            try
            {
                fixed (byte* native = swapped)
                {
                    while (selection.MoveNext(out long offset, out _))
                    {
                        byte* cell = origin + offset * width;
                        if (swap)
                            target.dtype.Meta.copyswapn(target.dtype, native, width, cell, width, 1, swap: true);
                        byte* read = swap ? native : cell;
                        if (length)
                        {
                            Utf8Formatter.TryFormat(NDTextElements.Units<TUnit>(read, width), buffer, out int count);
                            WriteFixedTextAt<TUnit>(cell, width, buffer[..count], swap);
                        }
                        else
                        {
                            bool yes = NDTextElements.IsKind<TUnit>(read, width, kind, &state);
                            WriteFixedTextAt<TUnit>(cell, width, yes ? "True"u8 : "False"u8, swap);
                        }
                    }
                }
            }
            finally
            {
                if (rented is not null)
                    System.Buffers.ArrayPool<byte>.Shared.Return(rented);
                GC.KeepAlive(target);
            }
        }

        private static unsafe void WriteFixedTextAt<TUnit>(byte* cell, int width, ReadOnlySpan<byte> ascii, bool swap)
            where TUnit : unmanaged
        {
            int count = Math.Min(width / sizeof(TUnit), ascii.Length);
            if (sizeof(TUnit) == 1)
                ascii[..count].CopyTo(new Span<byte>(cell, count));
            else
                for (int i = 0; i < count; i++)
                    Unsafe.WriteUnaligned(cell + i * sizeof(uint), swap ? (uint)ascii[i] << 24 : (uint)ascii[i]);
            int used = count * sizeof(TUnit);
            new Span<byte>(cell + used, width - used).Clear();
        }
    }
}
