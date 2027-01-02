using System;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Backends
{
    public partial class UnmanagedStorage
    {
        #region Shaping

        /// <summary>
        ///     Changes the shape representing this storage.
        /// </summary>
        /// <exception cref="IncorrectShapeException">If shape's size mismatches current shape size.</exception>
        public void Reshape(params long[] dimensions)
        {
            if (dimensions == null || dimensions.Length == 0)
                throw new ArgumentException(nameof(dimensions));

            Reshape(dimensions, false);
        }

        /// <summary>
        ///     Changes the shape representing this storage.
        /// </summary>
        /// <exception cref="IncorrectShapeException">If shape's size mismatches current shape size.</exception>
        /// <exception cref="ArgumentException">If <paramref name="dimensions"/>'s size == 0</exception>
        public void Reshape(long[] dimensions, bool @unsafe)
        {
            if (dimensions == null)
                throw new ArgumentNullException(nameof(dimensions));

            // NumPy behavior: non-contiguous arrays require a copy when reshaping
            // because Shape.Reshape creates standard C-order strides that don't
            // account for the original non-contiguous memory layout
            if (!_shape.IsContiguous)
            {
                // Make a contiguous copy of the data
                var contiguousData = CloneData();
                var cleanShape = _shape.Clean();
                SetInternalArray(contiguousData);
                _shape = cleanShape;
            }

            SetShapeUnsafe(_shape.Reshape(dimensions, @unsafe));
        }

        /// <summary>
        ///     Changes the shape representing this storage.
        /// </summary>
        /// <exception cref="IncorrectShapeException">If shape's size mismatches current shape size.</exception>
        /// <exception cref="ArgumentException">If <paramref name="newShape"/>'s size == 0</exception>
        [MethodImpl(OptimizeAndInline)]
        public void Reshape(Shape newShape, bool @unsafe = false)
        {
            Reshape(ref newShape, @unsafe);
        }

        /// <summary>
        ///     Changes the shape representing this storage.
        /// </summary>
        /// <exception cref="IncorrectShapeException">If shape's size mismatches current shape size.</exception>
        /// <exception cref="ArgumentException">If <paramref name="newShape"/>'s size == 0</exception>
        [MethodImpl(OptimizeAndInline)]
        public void Reshape(ref Shape newShape, bool @unsafe = false)
        {
            // NumPy behavior: non-contiguous arrays require a copy when reshaping
            // because Shape.Reshape creates standard C-order strides that don't
            // account for the original non-contiguous memory layout
            if (!_shape.IsContiguous)
            {
                // Make a contiguous copy of the data
                var contiguousData = CloneData();
                var cleanShape = _shape.Clean();
                SetInternalArray(contiguousData);
                _shape = cleanShape;
            }

            this.SetShapeUnsafe(_shape.Reshape(newShape, @unsafe));
        }

        /// <summary>
        ///     Set the shape of this storage without checking if sizes match.
        /// </summary>
        /// <remarks>Used during broadcasting</remarks>
        protected internal void SetShapeUnsafe(Shape shape)
        {
            SetShapeUnsafe(ref shape);
        }

        /// <summary>
        ///     Set the shape of this storage without checking if sizes match.
        /// </summary>
        /// <remarks>Used during broadcasting. Uses bufferSize (not size) because
        /// broadcast shapes have logical size != physical buffer size.</remarks>
        protected internal void SetShapeUnsafe(ref Shape shape)
        {
            _shape = UsesByteStrides ? WithByteContiguity(shape, ItemBytes) : shape;
            if (UsesByteStrides && WriteProtected && _shape.IsWriteable)
                _shape = _shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);
            // Use bufferSize for Count because broadcast shapes have stride=0 dimensions
            // where logical size (e.g., 5x5=25) exceeds physical buffer (e.g., 5 elements).
            // This ensures ArraySlice bounds checks use the actual buffer capacity.
            Count = UsesByteStrides ? _shape.size : _shape.bufferSize;
            // The incoming shape is usually freshly built (OWNDATA bit clear) — reconcile with this
            // storage's actual ownership so an in-place reshape/setflags does not strip an owner's bit
            // (NumPy: in-place shape/flag mutation never changes OWNDATA).
            OnReshaped();
        }

        protected internal void ExpandDimension(int axis)
        {
            _shape = _shape.ExpandDimension(axis);
            OnReshaped(); // rebuilt shape — keep OWNDATA mirroring this storage's ownership
        }

        #endregion

        #region Resize

        /// <summary>
        ///     NumPy's <c>PyArray_Resize</c> (<c>shape.c</c>), the body of <c>ndarray.resize</c>: <paramref name="self"/>
        ///     takes <paramref name="new_shape"/> in place. A changed byte size reallocates the buffer, copies the surviving
        ///     prefix of the raw memory and zero-fills a grown tail; the same byte size relabels the existing memory. The
        ///     memory order kept is F only for a strictly F-contiguous array.
        /// </summary>
        /// <param name="self">The array resized; its <c>Storage</c> is replaced when the byte size changes.</param>
        /// <param name="new_shape">The new shape: only its dimensions are read. A 0-d shape resizes to a scalar.</param>
        /// <param name="refcheck">Refuse to reallocate a buffer that another array uses (NumPy's reference check). A buffer that was
        ///     shared once is looked at by the garbage collector (<see cref="TryExchange"/>).</param>
        /// <exception cref="IncorrectShapeException"><paramref name="self"/> is not single-segment; a dimension is
        ///     negative (checked up to the first zero dimension, as NumPy); or the byte size changes and
        ///     <paramref name="self"/> does not own its data or, under <paramref name="refcheck"/>, shares it.</exception>
        /// <exception cref="MemoryError">The new element or byte count overflows (NumPy's
        ///     <c>MemoryError</c>).</exception>
        /// <exception cref="OutOfMemoryException">There is no memory for the new buffer.</exception>
        /// <remarks>
        ///     <para>
        ///     The old buffer loses <paramref name="self"/>'s reference here (freed when nothing else holds it); a
        ///     <c>StringDType</c> buffer's surviving cells are duplicated into the new buffer's allocator, never copied as
        ///     raw bytes.
        ///     </para>
        ///     <para>
        ///     This frame never holds the old storage, which would make the garbage collector's answer yes in every unoptimized
        ///     build: what reads it is a method that has returned.
        ///     </para>
        /// </remarks>
        internal static void Resize(NDArray self, Shape new_shape, bool refcheck)
        {
            var (dims, size, order, oldBytes, newBytes) = ResizeTarget(self, new_shape);
            if (oldBytes == newBytes)
            {
                Relabel(self, dims, order);
                return;
            }

            // 3. Reallocation is required. Ownership and reference checks fire ONLY here (a
            //    same-size resize is a pure reshape and skips them, exactly like NumPy).
            ThrowIfNotOwner(self);
            bool counted = refcheck && CountsAnother(self);
            UnmanagedStorage fresh;
            try
            {
                // The new buffer comes before the look: the array needs one while it lets go of its own.
                fresh = Reallocated(self, dims, size, order, oldBytes, newBytes);
            }
            catch (OutOfMemoryException)
            {
                // NumPy looks at the references first, and refuses a shared array whatever size is asked for.
                if (counted && IsUsedByAnotherArray(self))
                    throw IsReferenced();
                throw;
            }

            if (!counted)
                TakeOver(self, fresh);
            else if (!TryExchange(self, fresh))
                throw IsReferenced();
        }

        /// <summary>
        ///     The checks <c>PyArray_Resize_int</c> makes of the array and the shape, and what the resize comes down to.
        /// </summary>
        /// <param name="self">The array.</param>
        /// <param name="new_shape">The requested shape.</param>
        /// <returns>The new dimensions, their element count, the memory order to keep (<c>'C'</c> or <c>'F'</c>), and the bytes of the
        ///     elements before and after.</returns>
        /// <exception cref="IncorrectShapeException">The array is not single-segment, or a dimension before the first zero is
        ///     negative.</exception>
        /// <exception cref="MemoryError">The element or byte count overflows.</exception>
        /// <remarks>The validation is <c>PyArray_Resize_int</c>'s, not the creation guard's: it stops at the first zero dimension, so
        ///     <c>(0, -1)</c> is a legal target.</remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static (long[] Dims, long Size, char Order, long OldBytes, long NewBytes) ResizeTarget(NDArray self, Shape new_shape)
        {
            var shape = self.Shape;

            // 1. Single-segment (contiguous) requirement — always enforced first, exactly like
            //    NumPy's PyArray_ISONESEGMENT gate. 0-d arrays are trivially single-segment.
            if (shape.NDim != 0 && !shape.IsContiguous && !shape.IsFContiguous)
                throw new IncorrectShapeException("resize only works on single-segment arrays");

            // 2. Validate dimensions and compute the new element count. NumPy stops at the first
            //    zero dim (so a negative dim following a zero is NOT reported) and rejects negatives
            //    otherwise, with this exact message (distinct from np.resize's wording).
            var newDims = new_shape.dimensions ?? System.Array.Empty<long>();
            // The descriptor's item size (a StringDType cell is 16 bytes; its cells are moved through the allocators below,
            // never as raw bytes).
            long itemsize = self.Storage.ItemBytes;
            long newSize = 1;
            for (int i = 0; i < newDims.Length; i++)
            {
                if (newDims[i] == 0) { newSize = 0; break; }
                if (newDims[i] < 0)
                    throw new IncorrectShapeException("negative dimensions not allowed");

                // NumPy guards this product with npy_mul_sizes_with_overflow and answers a wrapped
                // one with PyErr_NoMemory — a MemoryError, NOT the ValueError that array CREATION
                // raises for the same arithmetic (probed: a.resize((2**62,2**62)) is MemoryError,
                // np.zeros((2**62,2**62)) is "array is too big"). Without the check the product
                // wraps to a small (often zero) count and the array is relabelled over a buffer
                // that was never allocated for it.
                if (newDims[i] > long.MaxValue / newSize)
                    throw new MemoryError();
                newSize *= newDims[i];
            }

            long oldSize = self.size;
            long oldBytes = oldSize * itemsize;
            if (itemsize > 0 && newSize > long.MaxValue / itemsize)
                throw new MemoryError();
            long newBytes = newSize * itemsize;
            return (newDims, newSize, MemoryOrderOf(shape), oldBytes, newBytes);
        }

        /// <summary>The physical memory layout a resize preserves: F only when strictly F-contiguous (and not C), matching NumPy's
        ///     <c>_array_fill_strides</c>, which keys off the array's current flags. 1-D and 0-d arrays are C.</summary>
        /// <param name="shape">The array's shape, contiguous in one order or the other.</param>
        /// <returns><c>'C'</c> or <c>'F'</c>.</returns>
        private static char MemoryOrderOf(in Shape shape) => shape.IsFContiguous && !shape.IsContiguous ? 'F' : 'C';

        /// <summary>
        ///     4. Same total byte size → reshape in place. Preserves the physical order and any view offset/buffer, so a same-size
        ///     resize of an F-contiguous array (or a single-segment slice) relabels the existing memory just as NumPy does.
        /// </summary>
        /// <param name="self">The array.</param>
        /// <param name="dims">The new dimensions; the shape keeps the array.</param>
        /// <param name="order">The memory order to keep.</param>
        private static void Relabel(NDArray self, long[] dims, char order)
        {
            var shape = self.Shape;
            if (self.Storage.UsesByteStrides)
            {
                int width = self.dtypesize;
                Shape targetBytes = new(dims, Shape.FillByteStrides(dims, width, order == 'F'), shape.offset, shape.bufferSize);
                targetBytes = WithByteContiguity(targetBytes, width).WithFlags(
                    flagsToClear: (ArrayFlags.ALIGNED | ArrayFlags.WRITEABLE) & ~shape.Flags);
                self.Storage.SetShapeUnsafe(ref targetBytes);
                return;
            }
            var strides = order == 'F' ? FortranStrides(dims) : ContiguousStrides(dims);
            var target = new Shape(dims, strides, shape.offset, shape.bufferSize);
            self.Storage.SetShapeUnsafe(ref target);
        }

        /// <summary>
        ///     a. Must own its data — not a slice/reshape/transpose view, and not an externally-based
        ///     array either (a memmap's memory belongs to the file mapping; NumPy's memmap.resize
        ///     refuses with the same text, and reallocating a mapped region would be fatal).
        /// </summary>
        /// <param name="self">The array to be reallocated.</param>
        /// <exception cref="IncorrectShapeException">Its memory is somebody else's.</exception>
        /// <remarks>NumPy checks OWNERSHIP only, not WRITEABLE: a read-only OWNER resizes fine.</remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        internal static void ThrowIfNotOwner(NDArray self)
        {
            if (!self.Storage.OwnsData)
                throw new IncorrectShapeException("cannot resize this array: it does not own its data");
        }

        /// <summary>
        ///     b. Must not be shared with another array (unless the caller opts out via refcheck): NumPy's refusal, for its caller to
        ///     throw.
        /// </summary>
        /// <returns>The exception.</returns>
        internal static IncorrectShapeException IsReferenced()
            => new IncorrectShapeException(
                "cannot resize an array that references or is referenced\n" +
                "by another object in this way.\n" +
                "Use the np.resize function to get a new resized copy or\n" +
                " set refcheck=False to disable this check");

        /// <summary>
        ///     The elements of an array in a new buffer of another size: the surviving prefix of the raw memory, and zeros behind it.
        /// </summary>
        /// <param name="self">The array. It is read and not changed.</param>
        /// <param name="dims">The new dimensions; the shape keeps the array.</param>
        /// <param name="size">Their element count.</param>
        /// <param name="order">The memory order to keep, <c>'C'</c> or <c>'F'</c>.</param>
        /// <param name="oldBytes">The bytes the array's elements take.</param>
        /// <param name="newBytes">The bytes the new ones will.</param>
        /// <returns>The storage, with one reference counted for the array that takes it over.</returns>
        /// <exception cref="OutOfMemoryException">There is no memory for the new buffer.</exception>
        /// <remarks>
        ///     The buffer is allocated by element count and then relabelled, as NumPy mallocs <c>newnbytes</c> before it writes the
        ///     dimensions.
        /// </remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe UnmanagedStorage Reallocated(NDArray self, long[] dims, long size, char order, long oldBytes, long newBytes)
        {
            long itemsize = self.Storage.ItemBytes;

            // Allocate the fresh buffer (uninitialized), copy the surviving prefix of the raw
            // memory (dtype-agnostic — resize operates on the contiguous byte buffer, which is
            // why an F-contiguous grow re-labels the same bytes with the new column-major
            // strides), then zero any grown tail.
            var freshStrides = order == 'F' ? FortranStrides(dims) : ContiguousStrides(dims);

            // Allocate by ELEMENT COUNT and relabel, rather than by the requested dimensions.
            // The validation of ResizeTarget is PyArray_Resize_int's, which is a DIFFERENT loop from the
            // creation-time one AllocationGuard enforces: resize stops at the first zero dim,
            // so `(0, -1)` is a legal resize target while `np.zeros((0, -1))` is not. NumPy has
            // the same split — it mallocs newnbytes and only then writes the dimensions.
            // The DESCRIPTOR allocates: a fixed-width string's width lives on it, not on its storage lane (an S5
            // buffer grows by 5 bytes an element, and the zeroed tail reads b'' / '', NumPy's grown elements).
            var fresh = new NDArray(self.dtype, new Shape(new[] { size }, copy: false), fillZeros: false);

            byte* src = self.Storage.DataAddress;
            byte* dst = fresh.Storage.Address;
            long copyBytes = Math.Min(oldBytes, newBytes);
            // PyArray_ClearBuffer's PyDataType_REFCHK(PyArray_DESCR(self)), which PyArray_Resize calls on the
            // dropped tail: the items of a reference-holding dtype (StringDType) are released through the dtype, and
            // as this reallocation moves the kept items to a new buffer, they are duplicated, never copied as raw bytes.
            if (self.dtype.Meta.HasReferences)
            {
                // A StringDType buffer: the surviving cells are DUPLICATED into the fresh buffer's own allocator (a raw
                // copy would leave arena offsets and heap pointers that only the old allocator can read, and the old
                // buffer's clear loop would free those heap strings). The grown tail stays zero: '' cells, NumPy's
                // zero-filled new elements. The truncated cells' strings are freed with the old buffer. NumPy reallocates
                // the cells and keeps its allocator, so its arena offsets survive; here the copy's arena is compact (the
                // values are the same, the raw cells of tobytes() can differ for strings longer than 15 bytes).
                long cells = copyBytes / itemsize;
                var inAllocator = self.Storage.VStringSlice.Allocator;
                var outAllocator = fresh.Storage.VStringSlice.Allocator;
                Backends.Strings.VStringAllocator.acquire_allocators(inAllocator, outAllocator);
                try
                {
                    Backends.Strings.NDVStringCopy.CopyRun(src, itemsize, dst, itemsize, cells, inAllocator, outAllocator, null);
                }
                catch
                {
                    fresh.Dispose(); // its clear loop frees the strings duplicated so far
                    throw;
                }
                finally
                {
                    Backends.Strings.VStringAllocator.release_allocators(inAllocator, outAllocator);
                }
            }
            else
            {
                if (copyBytes > 0)
                    Buffer.MemoryCopy(src, dst, newBytes, copyBytes);
                if (newBytes > copyBytes)
                    NativeMemory.Clear(dst + copyBytes, (nuint)(newBytes - copyBytes));
            }

            // One reference for the array that takes the storage over; the wrapper's own goes with the wrapper.
            var newStorage = fresh.Storage;
            var freshShape = new Shape(dims, freshStrides, copy: false);
            if (self.Storage.UsesByteStrides && !self.Shape.IsWriteable)
                freshShape = freshShape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);
            newStorage.SetShapeUnsafe(ref freshShape);
            if (fresh.dtype != self.dtype && !self.dtype.isnative)
                newStorage.SetByteOrderForCopy(self.dtype);
            newStorage.BufferOwner.TryAddRef();
            fresh.Dispose();
            return newStorage;
        }

        /// <summary>
        ///     ARC-correct in-place swap: drops the array's reference to its old buffer (freed here when uniquely owned; kept alive for
        ///     any other sharer under refcheck:false), so that the net effect is the array solely owning the new one.
        /// </summary>
        /// <param name="self">The array.</param>
        /// <param name="fresh">Its new storage, with the array's reference counted.</param>
        private static void TakeOver(NDArray self, UnmanagedStorage fresh)
        {
            self.Storage.BufferOwner?.Release();
            self.Storage = fresh;
        }

        /// <summary>Row-major (C-order) strides for <paramref name="dims"/>.</summary>
        private static long[] ContiguousStrides(long[] dims)
        {
            var strides = new long[dims.Length];
            long acc = 1;
            for (int i = dims.Length - 1; i >= 0; i--)
            {
                strides[i] = acc;
                acc *= dims[i];
            }
            return strides;
        }

        /// <summary>Column-major (F-order) strides for <paramref name="dims"/>.</summary>
        private static long[] FortranStrides(long[] dims)
        {
            var strides = new long[dims.Length];
            long acc = 1;
            for (int i = 0; i < dims.Length; i++)
            {
                strides[i] = acc;
                acc *= dims[i];
            }
            return strides;
        }

        #endregion
    }
}
