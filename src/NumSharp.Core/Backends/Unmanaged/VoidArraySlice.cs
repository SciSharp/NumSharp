using System;
using System.Collections;
using System.Runtime.CompilerServices;
using NumSharp.Utilities;

namespace NumSharp.Backends.Unmanaged
{
    internal sealed unsafe class VoidArraySlice : IArraySlice
    {
        internal VoidArraySlice(ArraySlice<byte> bytes, DType descr, long count)
        {
            Bytes = bytes;
            Descr = descr;
            Count = count;
        }

        internal static VoidArraySlice Allocate(DType descr, long count, bool zero)
        {
            long size = checked(count * descr.itemsize);
            ArraySlice<byte> bytes = zero
                ? new ArraySlice<byte>(UnmanagedMemoryBlock<byte>.AllocateZeroed(size))
                : ArraySlice<byte>.Allocate(size);
            return new VoidArraySlice(bytes, descr, count);
        }

        internal ArraySlice<byte> Bytes { get; }
        internal DType Descr { get; }
        public long Count { get; }
        public int ItemLength => Descr.itemsize;
        public long BytesLength => Bytes.Count;
        public NPTypeCode TypeCode => NPTypeCode.Void;
        public void* Address => Bytes.Address;
        public IMemoryBlock MemoryBlock => Bytes.MemoryBlock;

        [NDAnchored]
        public object GetIndex(long index) => Descr.Meta.getitem(Descr, Bytes.Address + index * ItemLength, this);

        [NDAnchored]
        public void SetIndex(long index, object value) => Descr.Meta.setitem(Descr, value, Bytes.Address + index * ItemLength, this);

        public object this[long index]
        {
            get => GetIndex(index);
            set => SetIndex(index, value);
        }

        public T GetIndex<T>(long index) where T : unmanaged
            => throw new NotSupportedException("A void element has no unmanaged scalar type.");

        public void SetIndex<T>(long index, T value) where T : unmanaged => SetIndex(index, (object)value);

        public void Fill(object value)
        {
            for (long i = 0; i < Count; i++)
                SetIndex(i, value);
        }

        public IArraySlice Slice(long start) => Slice(start, Count - start);

        public IArraySlice Slice(long start, long count)
            => new VoidArraySlice(Bytes.Slice(checked(start * ItemLength), checked(count * ItemLength)), Descr, count);

        public IArraySlice Clone() => new VoidArraySlice(Bytes.Clone(), Descr, Count);
        object ICloneable.Clone() => Clone();

        public ArraySlice<T> Clone<T>() where T : unmanaged
        {
            CheckByte<T>();
            ArraySlice<byte> copied = Bytes.Clone();
            return Unsafe.As<ArraySlice<byte>, ArraySlice<T>>(ref copied);
        }

        public UnmanagedSpan<T> AsSpan<T>() where T : unmanaged
        {
            CheckByte<T>();
            return new UnmanagedSpan<T>((T*)Bytes.Address, Bytes.Count);
        }

        public void CopyTo<T>(Span<T> destination)
            => Buffer.MemoryCopy(Bytes.Address, Unsafe.AsPointer(ref destination.GetPinnableReference()),
                (long)destination.Length * Unsafe.SizeOf<T>(), Bytes.Count);

        public void CopyTo<T>(UnmanagedSpan<T> destination) where T : unmanaged
            => Buffer.MemoryCopy(Bytes.Address, Unsafe.AsPointer(ref destination.GetPinnableReference()),
                checked(destination.Length * sizeof(T)), Bytes.Count);

        public ref T GetPinnableReference<T>() where T : unmanaged
        {
            CheckByte<T>();
            return ref Unsafe.AsRef<T>(Bytes.Address);
        }

        private static void CheckByte<T>() where T : unmanaged
        {
            if (typeof(T) != typeof(byte))
                throw new NotSupportedException("A void buffer exposes only raw bytes.");
        }
        public void DangerousFree() => Bytes.DangerousFree();
        public bool TryAddRef() => Bytes.TryAddRef();
        public void Release() => Bytes.Release();
        public void Abandon() => Bytes.Abandon();
        public bool IsReleased => Bytes.IsReleased;
        public bool IsUniquelyReferenced => Bytes.IsUniquelyReferenced;

        public Array ToArray()
        {
            object[] result = new object[checked((int)Count)];
            for (int i = 0; i < result.Length; i++)
                result[i] = GetIndex(i);
            return result;
        }

        public IEnumerator GetEnumerator()
        {
            for (long i = 0; i < Count; i++)
                yield return GetIndex(i);
        }
    }
}
