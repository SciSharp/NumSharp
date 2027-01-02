using System;
using System.Collections;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using NumSharp.Utilities;
#pragma warning disable SA1121 // explicitly using type aliases instead of built-in types
#if BIT64
using nuint = System.UInt64;
#else
using nuint = System.UInt32;
#endif

namespace NumSharp.Backends.Unmanaged
{
    /// <summary>
    ///     <see cref="ArraySlice{T}"/> is similar to <see cref="Span{T}"/> but it can be moved around without having to follow `ref struct` rules.
    /// </summary>
    /// <typeparam name="T">The type that the <see cref="MemoryBlock"/> implements.</typeparam>
    public readonly unsafe struct ArraySlice<T> : IArraySlice, IMemoryBlock<T>, IEnumerable<T> where T : unmanaged
    {
        public static NPTypeCode TypeCode { get; } = InfoOf<T>.NPTypeCode;

        /// <summary>
        ///     The memory block this <see cref="ArraySlice{T}"/> is stored in.
        /// </summary>
        /// <remarks>If <see cref="IsSlice"/> is false then this slice represents the entire MemoryBlock.</remarks>
        public readonly UnmanagedMemoryBlock<T> MemoryBlock;

        public readonly T* Address;
        public readonly void* VoidAddress;

        public readonly long Count;

        /// <summary>
        ///     Is this <see cref="ArraySlice{T}"/> a smaller part/slice of an unmanaged allocation?
        /// </summary>
        public readonly bool IsSlice;


        public int ItemLength
        {
            [MethodImpl(OptimizeAndInline)] get => InfoOf<T>.Size;
        }

        #region Construction

        public ArraySlice(UnmanagedMemoryBlock<T> memoryBlock)
        {
            MemoryBlock = memoryBlock;
            IsSlice = false;
            VoidAddress = Address = MemoryBlock.Address;
            Count = MemoryBlock.Count;
        }

        public ArraySlice(UnmanagedMemoryBlock<T> memoryBlock, Span<T> slice)
        {
            MemoryBlock = memoryBlock;
            IsSlice = true;
            Count = slice.Length;
            VoidAddress = Address = (T*)Unsafe.AsPointer(ref slice.GetPinnableReference());
        }

        /// <summary>
        ///     Creates a sliced <see cref="ArraySlice{T}"/> from an UnmanagedSpan.
        ///     Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        public ArraySlice(UnmanagedMemoryBlock<T> memoryBlock, UnmanagedSpan<T> slice)
        {
            MemoryBlock = memoryBlock;
            IsSlice = true;
            Count = slice.Length;
            VoidAddress = Address = (T*)Unsafe.AsPointer(ref slice.GetPinnableReference());
        }

        /// <summary>
        ///     Creates a sliced <see cref="ArraySlice{T}"/>.
        /// </summary>
        /// <param name="memoryBlock"></param>
        /// <param name="address">The address of the first element</param>
        /// <param name="count">The number of <typeparamref name="T"/> this slice should contain</param>
        public ArraySlice(UnmanagedMemoryBlock<T> memoryBlock, T* address, long count)
        {
            MemoryBlock = memoryBlock;
            IsSlice = true;
            Count = count;
            VoidAddress = Address = address;
#if DEBUG
            if (address + count > memoryBlock.Address + memoryBlock.Count)
                throw new ArgumentOutOfRangeException(nameof(address));

            if (address + count < memoryBlock.Address || address < memoryBlock.Address)
                throw new ArgumentOutOfRangeException(nameof(address));
#endif
        }

        #endregion

        #region Accessing

        /// <param name="index"></param>
        /// <returns></returns>
        object IArraySlice.this[long index]
        {
            get
            {
                Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
                return *(Address + index);
            }
            set
            {
                Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
                *(Address + index) = (T)value;
            }
        }

        /// <param name="index"></param>
        /// <returns></returns>
        public T this[long index]
        {
            [MethodImpl(OptimizeAndInline)]
            get
            {
                Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
                return *(Address + index);
            }
            [MethodImpl(OptimizeAndInline)]
            set
            {
                Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
                *(Address + index) = value;
            }
        }

        [MethodImpl(OptimizeAndInline)]
        public T GetIndex(long index)
        {
            return *(Address + index);
        }

        [MethodImpl(OptimizeAndInline)]
        public void SetIndex(long index, object value)
        {
            Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
            *(Address + index) = (T)value;
        }

        /// <summary>
        /// Backwards-compatible overload accepting int index.
        /// </summary>
        [MethodImpl(OptimizeAndInline)]
        public void SetIndex(int index, T value) => SetIndex((long)index, value);

        #endregion

        [MethodImpl(OptimizeAndInline)]
        public bool Contains(T item)
        {
            bool equals = false;
            var addr = Address;
            var len = Count;
            var eq = EqualityComparer<T>.Default;
            for (long i = 0; i < len; i++)
            {
                if (eq.Equals(addr[i], item))
                {
                    return true;
                }
            }

            return false;
        }

        /// <param name="value"></param>
        [MethodImpl(OptimizeAndInline)]
        public void Fill(T value)
        {
            if (Unsafe.SizeOf<T>() == 1)
            {
                // For single-byte types, we can use InitBlockUnaligned but need to handle large counts
                if (Count > uint.MaxValue)
                {
                    // Fall through to the loop below for very large arrays
                }
                else
                {
                    uint byteLen = (uint)Count;
                    if (byteLen == 0)
                        return;

                    T tmp = value; // Avoid taking address of the "value" argument. It would regress performance of the loop below.
                    Unsafe.InitBlockUnaligned(Address, Unsafe.As<T, byte>(ref tmp), byteLen);
                    return;
                }
            }

            // Use long for loop variable to handle large arrays
            long length = Count;
            if (length == 0)
                return;

            T* addr = Address;

            long i = 0;
            for (; i < (length & ~7L); i += 8)
            {
                *(addr + i) = value;
                *(addr + (i + 1)) = value;
                *(addr + (i + 2)) = value;
                *(addr + (i + 3)) = value;
                *(addr + (i + 4)) = value;
                *(addr + (i + 5)) = value;
                *(addr + (i + 6)) = value;
                *(addr + (i + 7)) = value;
            }

            if (i < (length & ~3L))
            {
                *(addr + i) = value;
                *(addr + (i + 1)) = value;
                *(addr + (i + 2)) = value;
                *(addr + (i + 3)) = value;
                i += 4;
            }

            for (; i < length; i++)
            {
                addr[i] = value;
            }
        }

        /// <param name="start"></param>
        /// <returns></returns>
        [MethodImpl(OptimizeAndInline)]
        public ArraySlice<T> Slice(long start)
        {
            if ((ulong)start > (ulong)Count)
                throw new ArgumentOutOfRangeException(nameof(start));

            return new ArraySlice<T>(MemoryBlock, Address + start, Count - start);
        }

        /// <param name="start"></param>
        /// <param name="length"></param>
        /// <returns></returns>
        [MethodImpl(OptimizeAndInline)]
        public ArraySlice<T> Slice(long start, long length)
        {
            if ((ulong)start > (ulong)Count || (ulong)length > (ulong)(Count - start))
                throw new ArgumentOutOfRangeException(nameof(length));
            return new ArraySlice<T>(MemoryBlock, Address + start, length);
        }


        public bool TryCopyTo(Span<T> destination)
        {
            if ((uint)Count > (uint)destination.Length)
                return false;

            Buffer.MemoryCopy(Address, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, Count * ItemLength);
            return true;
        }

        /// <param name="destination"></param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(Span<T> destination)
        {
            if ((uint)Count <= (uint)destination.Length)
            {
                Buffer.MemoryCopy(Address, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, Count * ItemLength);
            }
            else
            {
                throw new ArgumentException("Destinition was too short.");
            }
        }

        /// <summary>
        ///     Copies the entire array to address.
        /// </summary>
        /// <param name="dst">The address to copy to</param>
        /// <remarks>The destiniton has to be atleast the size of this array, otherwise memory corruption is likely to occur.</remarks>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(IntPtr dst)
        {
            // Using "if (!TryCopyTo(...))" results in two branches: one for the length
            // check, and one for the result of TryCopyTo. Since these checks are equivalent,
            // we can optimize by performing the check once ourselves then calling Memmove directly.

            var bytes = Count * ItemLength;
            Buffer.MemoryCopy(Address, (void*)dst, bytes, bytes);
        }

        /// <summary>
        ///     Copies the entire array to address.
        /// </summary>
        /// <param name="dst">The address to copy to</param>
        /// <remarks>The destiniton has to be atleast the size of this array, otherwise memory corruption is likely to occur.</remarks>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(IntPtr dst, int sourceOffset, int sourceCount)
        {
            // Using "if (!TryCopyTo(...))" results in two branches: one for the length
            // check, and one for the result of TryCopyTo. Since these checks are equivalent,
            // we can optimize by performing the check once ourselves then calling Memmove directly.
            if (sourceOffset < 0)
                throw new ArgumentOutOfRangeException(nameof(sourceOffset));
            if (sourceCount < 0)
                throw new ArgumentOutOfRangeException(nameof(sourceCount));
            if ((ulong)sourceOffset > (ulong)Count || (ulong)sourceCount > (ulong)(Count - sourceOffset))
                throw new ArgumentOutOfRangeException(nameof(sourceCount));

            var bytes = sourceCount * ItemLength;
            Buffer.MemoryCopy(Address + sourceOffset, (void*)dst, bytes, bytes);
        }

        /// <param name="destination"></param>
        /// <param name="sourceOffset">offset of source via count (not bytes)</param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(Span<T> destination, long sourceOffset)
        {
            CopyTo(destination, sourceOffset, Count - sourceOffset);
        }

        /// <param name="destination"></param>
        /// <param name="sourceOffset">offset of source via count (not bytes)</param>
        /// <param name="sourceLength">How many items to copy</param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(Span<T> destination, long sourceOffset, long sourceLength)
        {
            if ((ulong)sourceOffset > (ulong)Count || (ulong)sourceLength > (ulong)(Count - sourceOffset))
                throw new ArgumentOutOfRangeException();
            if ((ulong)sourceLength > (ulong)destination.Length)
                throw new ArgumentException("Destination was too short.");

            Buffer.MemoryCopy(Address + sourceOffset, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, sourceLength * ItemLength);
        }

        /// <summary>
        /// Tries to copy this slice's contents to an UnmanagedSpan destination.
        /// Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        /// <param name="destination">The destination span.</param>
        /// <returns>True if the copy succeeded, false if destination is too short.</returns>
        public bool TryCopyTo(UnmanagedSpan<T> destination)
        {
            if ((ulong)Count > (ulong)destination.Length)
                return false;

            Buffer.MemoryCopy(Address, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, Count * ItemLength);
            return true;
        }

        /// <summary>
        /// Copies this slice's contents to an UnmanagedSpan destination.
        /// Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        /// <param name="destination">The destination span.</param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(UnmanagedSpan<T> destination)
        {
            if ((ulong)Count <= (ulong)destination.Length)
            {
                Buffer.MemoryCopy(Address, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, Count * ItemLength);
            }
            else
            {
                throw new ArgumentException("Destination was too short.");
            }
        }

        /// <summary>
        /// Copies a portion of this slice to an UnmanagedSpan destination.
        /// Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        /// <param name="destination">The destination span.</param>
        /// <param name="sourceOffset">Offset in source (element count, not bytes).</param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(UnmanagedSpan<T> destination, long sourceOffset)
        {
            CopyTo(destination, sourceOffset, Count - sourceOffset);
        }

        /// <summary>
        /// Copies a portion of this slice to an UnmanagedSpan destination.
        /// Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        /// <param name="destination">The destination span.</param>
        /// <param name="sourceOffset">Offset in source (element count, not bytes).</param>
        /// <param name="sourceLength">Number of elements to copy.</param>
        [MethodImpl(OptimizeAndInline)]
        public void CopyTo(UnmanagedSpan<T> destination, long sourceOffset, long sourceLength)
        {
            if ((ulong)sourceOffset > (ulong)Count || (ulong)sourceLength > (ulong)(Count - sourceOffset))
                throw new ArgumentOutOfRangeException();
            if ((ulong)sourceLength > (ulong)destination.Length)
                throw new ArgumentException("Destination was too short.");

            Buffer.MemoryCopy(Address + sourceOffset, Unsafe.AsPointer(ref destination.GetPinnableReference()), destination.Length * ItemLength, sourceLength * ItemLength);
        }

        [EditorBrowsable(EditorBrowsableState.Never)]
        [MethodImpl(Inline)]
        public ref T GetPinnableReference() => ref Unsafe.AsRef<T>(Address);


        [MethodImpl(OptimizeAndInline)]
        public ArraySlice<T> Clone() => new ArraySlice<T>(UnmanagedMemoryBlock<T>.Copy(Address, Count));


        #region Explicit Interfaces

        /// <summary>
        /// Returns an UnmanagedSpan representing this slice's memory.
        /// </summary>
        /// <remarks>Does not perform copy. Supports long indexing for arrays &gt; 2B elements.</remarks>
        unsafe UnmanagedSpan<TSpan> IArraySlice.AsSpan<TSpan>()
        {
            return new UnmanagedSpan<TSpan>(VoidAddress, Count);
        }

        [MethodImpl(OptimizeAndInline)]
        TRet IArraySlice.GetIndex<TRet>(long index)
        {
            Debug.Assert(InfoOf<TRet>.Size == InfoOf<T>.Size);
            return *((TRet*)VoidAddress + index);
        }

        [MethodImpl(OptimizeAndInline)]
        void IArraySlice.SetIndex<TVal>(long index, TVal value)
        {
            Debug.Assert(InfoOf<TVal>.Size == InfoOf<T>.Size);
            Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
            *((TVal*)VoidAddress + index) = value;
        }

        [MethodImpl(OptimizeAndInline)]
        object IArraySlice.GetIndex(long index)
        {
            Debug.Assert(index < Count, "index < Count, Memory corruption expected.");
            return *(Address + index);
        }

        /// <summary>
        ///     Boxes the strided run <c>start + i * stride</c> into <paramref name="destination"/> (see
        ///     <see cref="IArraySlice.GetItems"/>): one boxed <typeparamref name="T"/> per element, the values
        ///     <see cref="UnmanagedStorage.GetAtIndex(long)"/> returns, read straight from this slice's memory.
        /// </summary>
        /// <param name="start">The first element.</param>
        /// <param name="stride">The step in elements (0 repeats an element, negative walks back).</param>
        /// <param name="destination">Receives the boxed values.</param>
        /// <remarks>
        ///     A <see cref="Half"/> is boxed from the value built of its 16-bit pattern, never straight from the pointer:
        ///     .NET 8's tier-0 code reads past the two bytes when it boxes a <see cref="Half"/> from memory, which ends the
        ///     process for an element that ends where mapped memory ends (the reason
        ///     <see cref="UnmanagedStorage.GetAtIndex(long)"/> does the same). The test is a JIT-time constant of each
        ///     instantiation, so every other element type compiles to the plain loop.
        /// </remarks>
        [MethodImpl(Optimize)]
        void IArraySlice.GetItems(long start, long stride, Span<object> destination)
        {
            Debug.Assert(destination.Length == 0 || ((ulong)start < (ulong)Count && (ulong)(start + (destination.Length - 1) * stride) < (ulong)Count),
                "the run lies inside the slice");
            T* p = Address + start;
            if (typeof(T) == typeof(Half))
            {
                for (int i = 0; i < destination.Length; i++, p += stride)
                    destination[i] = BitConverter.UInt16BitsToHalf(*(ushort*)p);
                return;
            }
            for (int i = 0; i < destination.Length; i++, p += stride)
                destination[i] = *p;
        }

        /// <summary>
        ///     The start address of this memory block.
        /// </summary>
        T* IMemoryBlock<T>.Address => Address;

        /// <summary>
        ///     Fills all indexes with <paramref name="value"/>.
        /// </summary>
        /// <param name="value"></param>
        void IArraySlice.Fill(object value) => Fill((T)value);

        /// <summary>
        ///     Perform a slicing on this <see cref="IMemoryBlock"/> without copying data.
        /// </summary>
        /// <param name="start">The index to start from</param>
        /// <remarks>Creates a slice without copying.</remarks>
        IArraySlice IArraySlice.Slice(long start) => Slice(start);

        /// <summary>
        ///     Perform a slicing on this <see cref="IMemoryBlock"/> without copying data.
        /// </summary>
        /// <param name="start">The index to start from</param>
        /// <param name="count">The number of items to slice (not bytes)</param>
        /// <remarks>Creates a slice without copying.</remarks>
        IArraySlice IArraySlice.Slice(long start, long count) => Slice(start, count);

        /// <param name="destination"></param>
        void IArraySlice.CopyTo<T1>(Span<T1> destination)
        {
            var sourceBytes = Count * ItemLength;
            var destinationBytes = destination.Length * InfoOf<T1>.Size;
            if ((ulong)sourceBytes > (ulong)destinationBytes)
                throw new ArgumentException("Destination was too short.");

            Buffer.MemoryCopy(VoidAddress, Unsafe.AsPointer(ref destination.GetPinnableReference()), destinationBytes, sourceBytes);
        }

        /// <summary>
        /// Copies this slice's contents to an UnmanagedSpan destination.
        /// Supports long indexing for arrays &gt; 2B elements.
        /// </summary>
        /// <param name="destination"></param>
        void IArraySlice.CopyTo<T1>(UnmanagedSpan<T1> destination)
        {
            var sourceBytes = Count * ItemLength;
            var destinationBytes = destination.Length * InfoOf<T1>.Size;
            if ((ulong)sourceBytes > (ulong)destinationBytes)
                throw new ArgumentException("Destination was too short.");
            Buffer.MemoryCopy(VoidAddress, Unsafe.AsPointer(ref destination.GetPinnableReference()), destinationBytes, sourceBytes);
        }

        /// <summary>
        ///     Gets pinnable reference of the first item in the memory block storage.
        /// </summary>
        ref T1 IArraySlice.GetPinnableReference<T1>() => ref Unsafe.AsRef<T1>(VoidAddress);

        [MethodImpl(OptimizeAndInline)]
        IArraySlice IArraySlice.Clone() => new ArraySlice<T>(UnmanagedMemoryBlock<T>.Copy(Address, Count));

        ArraySlice<T1> IArraySlice.Clone<T1>()
        {
            var sourceBytes = Count * ItemLength;
            var targetSize = InfoOf<T1>.Size;
            if (sourceBytes % targetSize != 0)
                throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture, $"Cannot reinterpret {sourceBytes} bytes as {typeof(T1).Name} elements."));

            return new ArraySlice<T1>(UnmanagedMemoryBlock<T1>.Copy(VoidAddress, sourceBytes / targetSize));
        }

        object ICloneable.Clone() => new ArraySlice<T>(UnmanagedMemoryBlock<T>.Copy(Address, Count));

        /// <summary>
        ///     The start address of this memory block.
        /// </summary>
        unsafe void* IMemoryBlock.Address
        {
            [MethodImpl(OptimizeAndInline)] get => VoidAddress;
        }

        /// <summary>
        ///     How many items are stored in <see cref="IMemoryBlock.Address"/>?
        /// </summary>
        /// <remarks></remarks>
        long IMemoryBlock.Count
        {
            [MethodImpl(OptimizeAndInline)] get => Count;
        }

        /// <summary>
        ///     The items with length of <see cref="IMemoryBlock.TypeCode"/> are present in <see cref="IMemoryBlock.Address"/>.
        /// </summary>
        /// <remarks>Calculated by <see cref="IMemoryBlock.Count"/>*<see cref="IMemoryBlock.ItemLength"/></remarks>
        long IMemoryBlock.BytesLength
        {
            [MethodImpl(OptimizeAndInline)] get => Count * InfoOf<T>.Size;
        }

        /// <summary>
        ///     The <see cref="NPTypeCode"/> of the type stored inside this memory block.
        /// </summary>
        NPTypeCode IMemoryBlock.TypeCode
        {
            [MethodImpl(OptimizeAndInline)] get => TypeCode;
        }

        IMemoryBlock IArraySlice.MemoryBlock
        {
            [MethodImpl(OptimizeAndInline)] get => MemoryBlock;
        }

        /// <summary>
        ///     Copies this <see cref="IArraySlice"/> contents into a new array.
        /// </summary>
        /// <returns></returns>
        Array IArraySlice.ToArray() => ToArray();

        #endregion

        /// <summary>
        ///     Performs dispose on the internal unmanaged memory block.<br></br>
        /// </summary>
        /// <remarks>
        ///     Dangerous because this <see cref="ArraySlice"/> might be a <see cref="IsSlice"/> therefore there might be other slices that point to current <see cref="MemoryBlock"/>.<br></br>
        ///     So releasing the <see cref="MemoryBlock"/> might cause memory corruption elsewhere.<br></br>
        ///     It is best to leave MemoryBlock to GC.
        /// </remarks>
        public void DangerousFree()
        {
            // ReSharper disable once ImpureMethodCallOnReadonlyValueField
            MemoryBlock.Free();
        }

        // ---------------------------------------------------------------
        // ARC: forward to the underlying UnmanagedMemoryBlock.
        // ---------------------------------------------------------------

        [MethodImpl(OptimizeAndInline)]
        public bool TryAddRef() => MemoryBlock.TryAddRef();

        [MethodImpl(OptimizeAndInline)]
        public void Release() => MemoryBlock.Release();

        [MethodImpl(OptimizeAndInline)]
        public void Abandon() => MemoryBlock.Abandon();

        public bool IsReleased => MemoryBlock.IsReleased;

        public bool IsUniquelyReferenced => MemoryBlock.IsUniquelyReferenced;

        /// <inheritdoc/>
        object IArraySlice.Owner => MemoryBlock.Owner;

        /// <summary>
        /// Copies the contents of this span into a new array.  This heap
        /// allocates, so should generally be avoided, however it is sometimes
        /// necessary to bridge the gap with APIs written in terms of arrays.
        /// </summary>
        [MethodImpl(OptimizeAndInline)]
        public T[] ToArray()
        {
            if (Count == 0)
                return Array.Empty<T>();

            var destination = new T[Count];
            var len = Count * ItemLength;
            fixed (T* dst = destination)
                Buffer.MemoryCopy(Address, dst, len, len);
            return destination;
        }

        #region Allocation

        /// <summary>
        ///     Allocate an array filled filled with <paramref name="fill"/>.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <param name="fill">The item to fill the newly allocated memory with.</param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate(long count, T fill)
            => new ArraySlice<T>(new UnmanagedMemoryBlock<T>(count, fill));

        /// <summary>
        ///     Allocate an array filled with default value of <typeparamref name="T"/>.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <param name="fillDefault">Should the newly allocated memory be filled with the default of <typeparamref name="T"/></param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate(long count, bool fillDefault)
            => !fillDefault ? Allocate(count) : new ArraySlice<T>(new UnmanagedMemoryBlock<T>(count, default(T)));

        /// <summary>
        ///     Allocate an array filled with noisy memory.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate(long count)
            => new ArraySlice<T>(new UnmanagedMemoryBlock<T>(count));

        #endregion

        #region Enumerators

        /// <summary>Returns an enumerator that iterates through the collection.</summary>
        /// <returns>An enumerator that can be used to iterate through the collection.</returns>
        public IEnumerator<T> GetEnumerator()
        {
            return _enumerate().GetEnumerator();
        }

        private IEnumerable<T> _enumerate()
        {
            var len = this.Count;
            for (long i = 0; i < len; i++)
            {
                yield return this[i];
            }
        }

        /// <summary>Returns an enumerator that iterates through a collection.</summary>
        /// <returns>An <see cref="T:System.Collections.IEnumerator"></see> object that can be used to iterate through the collection.</returns>
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

        #endregion
    }
}
