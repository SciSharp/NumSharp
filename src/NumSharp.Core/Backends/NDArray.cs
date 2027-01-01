/*
 * NumSharp
 * Copyright (C) 2018 Haiping Chen
 * 
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the Apache License 2.0 as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the Apache License 2.0
 * along with this program.  If not, see <http://www.apache.org/licenses/LICENSE-2.0/>.
 */

//TODO! Complete all TODOs return(?:.*;|;)[\n\r]{1,2}[\t\s]+//

using System;
using System.Collections;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;
using NumSharp.Generic;
using NumSharp.Utilities;

namespace NumSharp
{
    /// <summary>
    ///     An array object represents a multidimensional, homogeneous array of fixed-size items.<br></br>
    ///     An associated data-type object describes the format of each element in the array (its byte-order,<br></br>
    ///     how many bytes it occupies in memory, whether it is an integer, a floating point number, or something else, etc.)
    /// </summary>
    /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html</remarks>
    [DebuggerTypeProxy(nameof(NDArrayDebuggerProxy))]
    [SuppressMessage("ReSharper", "ParameterHidesMember")]
    [ModuleName("ndarray")]
    public partial class NDArray : IIndex, ICloneable, IEnumerable, IDisposable
    {
        protected TensorEngine tensorEngine;

        // ---------------------------------------------------------------
        // Atomic Reference Counting (ARC) lifecycle
        //
        // Every NDArray ctor holds exactly one logical reference on the
        // underlying MemoryBlock (taken in InitializeArc, called from
        // every concrete ctor). Dispose drops it. Multiple Disposes are
        // idempotent.
        //
        // An array has NO finalizer. The safety net for the "user forgot"
        // case is the memory block's own: it frees the buffer once nothing
        // reaches it, whatever the count says. A finalizer here had nothing
        // to free (it only gave the count back), and it was the dearest part
        // of a view: .NET registers a finalizable object under a lock, one
        // per process, so eight threads making views made half as many in
        // all as one, and a dropped view cost five times as much as now.
        // What it means: the reference of an array that was dropped without
        // Dispose stays counted. The buffer is then freed by a collection,
        // not by the Dispose of the last array that is still in use, and
        // resize(refcheck) has to ask the collector whether the dropped one
        // is there (UnmanagedStorage.References.cs).
        //
        // _disposed is int (not byte) because Interlocked.Exchange's
        // narrowest overload is int. Disposal is gated by a single CAS
        // so concurrent Dispose calls don't double-Release.
        // ---------------------------------------------------------------
        private int _disposed;

        // Ambient-scope back-pointer: the NDScope currently responsible for reclaiming this
        // array (null when untracked or yielded to the caller). Written by NDScope.Track /
        // Returns / Detach on the constructing thread only; makes Returns O(1) and makes
        // yielding an untracked array (an input passthrough, a caller's @out) a provable no-op.
        // Borrowed: the scope owns (tracks) this array, not the other way round.
        [NDBorrowed] internal NDScope TrackingScope;
        internal int TrackingIndex;

        /// <summary>
        ///     <c>true</c> if <see cref="Dispose"/> has been called on this
        ///     <see cref="NDArray"/>. Views and shared storage may still be
        ///     alive; this flag only reflects the local instance.
        /// </summary>
        public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

        /// <summary>
        ///     Called from every concrete ctor after <see cref="Storage"/>
        ///     is assigned. Bumps the refcount on the underlying buffer so
        ///     this NDArray's reference is tracked.
        /// </summary>
        /// <remarks>
        ///     Returns silently when <see cref="Storage"/> or its inner
        ///     <c>IArraySlice</c> is null — that state belongs to
        ///     mid-construction NDArrays which finish wiring up via
        ///     <see cref="UnmanagedStorage.Allocate(Shape, Type)"/> shortly
        ///     after; the eventual TryAddRef call from that path completes
        ///     the bookkeeping.
        /// </remarks>
        private void InitializeArc()
        {
            NDScope.Track(this);   // ambient-scope registration (a thread-static read when no scope is open)
            IArraySlice arr = Storage?.BufferOwner;
            if (arr is null) return;
            arr.TryAddRef();
        }

        /// <summary>
        ///     Releases this <see cref="NDArray"/>'s reference to the
        ///     underlying unmanaged buffer. When the last reference is
        ///     released the buffer is freed synchronously on the calling
        ///     thread; views that still hold references keep working.
        ///
        ///     Safe to call multiple times — second and subsequent calls
        ///     are no-ops.
        /// </summary>
        /// <remarks>
        ///     Optional: the buffer of arrays that are simply dropped is freed by a garbage collection, once neither an array nor a
        ///     view nor anything else reaches it. Two things gain by disposing the views too, because a dropped array's reference stays
        ///     counted: the buffer is freed here and now only when no view of it was dropped before, and
        ///     <see cref="resize(Shape, bool)"/>, which refuses while another array uses the buffer, does not have to run a
        ///     collection to find out.
        /// </remarks>
        public void Dispose()
        {
            // Idempotent: only the first call performs the Release.
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            Storage?.BufferOwner?.Release();
            if (this is NDMemmap mapped)
                mapped.ReleaseRestoredMapping();
            // For a subclass that has a finalizer: this class has none.
            GC.SuppressFinalize(this);
        }

        /// <summary>
        /// Gets the array owning the memory, or <c>null</c> if this array owns its data.
        /// </summary>
        /// <value>
        /// An <see cref="NDArray"/> wrapping the base storage for views, or <c>null</c> for arrays
        /// that own their data (e.g., created via <c>np.arange</c>, <c>np.zeros</c>, or <c>copy()</c>).
        /// </value>
        /// <remarks>
        /// <para>
        /// <b>NumPy Compatibility:</b> This property mirrors NumPy's <c>ndarray.base</c> attribute.
        /// All views chain to the ultimate owner (not intermediate views).
        /// </para>
        /// <para>
        /// <b>Example:</b>
        /// <code>
        /// var a = np.arange(10);    // a.@base == null (owns data)
        /// var b = a["2:5"];         // b.@base.Storage == a.Storage (view)
        /// var c = b["1:2"];         // c.@base.Storage == a.Storage (chains to original!)
        /// var d = a.copy();         // d.@base == null (copy owns data)
        /// var e = a.reshape(2, 5);  // e.@base.Storage == a.Storage (view)
        /// </code>
        /// </para>
        /// <para>
        /// <b>View Detection:</b> Use <c>arr.@base != null</c> or <c>arr.Storage.IsView</c> to
        /// detect if an array is a view. Note that <c>arr.@base != null</c> may trigger NDArray's
        /// operator overloading for element-wise comparison. Prefer <c>arr.Storage.IsView</c> for
        /// simple boolean checks.
        /// </para>
        /// <para>
        /// <b>Semantic Difference from NumPy:</b> In NumPy, <c>c.base is a</c> returns <c>True</c>
        /// (object identity). In NumSharp, <c>c.@base</c> creates a new wrapper each call, so
        /// <c>ReferenceEquals(c.@base, a)</c> is <c>false</c>. However, the underlying storage
        /// is the same: <c>c.@base.Storage == a.Storage</c> is <c>true</c>.
        /// </para>
        /// <para>
        /// <b>Memory Safety:</b> The underlying memory is kept alive by the shared Disposer
        /// in the MemoryBlock, not by this property. Views remain valid even if the original
        /// array reference is garbage collected.
        /// </para>
        /// </remarks>
        /// <seealso href="https://numpy.org/doc/stable/reference/generated/numpy.ndarray.base.html"/>
        /// <seealso cref="UnmanagedStorage.BaseStorage"/>
        /// <seealso cref="UnmanagedStorage.IsView"/>
        public NDArray? @base => Storage._baseStorage is { } bs ? new NDArray(bs) : null;

        #region Constructors

        /// <summary>
        ///     Creates a new <see cref="NDArray"/> with this storage.
        /// </summary>
        /// <param name="storage">The storage, used as it is (not copied, not aliased): the array reads and writes it.</param>
        /// <remarks>
        ///     The array binds the storage's engine (<see cref="UnmanagedStorage.Engine"/>, which a view's storage takes from
        ///     its source), or <see cref="NumSharp.TensorEngine.Default"/> when the storage has none (a storage built
        ///     directly over a buffer), and writes it back into the storage.
        /// </remarks>
        public NDArray(UnmanagedStorage storage)
        {
            Storage = storage;
            tensorEngine = storage.Engine ?? TensorEngine.Default;
            Storage.Engine = tensorEngine;
            InitializeArc();
        }

        // A view built over this array's storage keeps a memmap's file metadata. An explicit ndarray
        // conversion supplies subok:false and takes its own reference on the very same storage.
        [NDAnchored]
        internal NDArray WrapStorageView(UnmanagedStorage storage, bool subok = true)
        {
            if (this is NDMemmap mapped)
            {
                mapped.ThrowIfDisposed();
                if (subok)
                    return mapped.WrapView(storage);
            }
            if (subok && this is NDRecArray { } records)
                return new NDRecArray(storage) { IsPlainVoidView = records.IsPlainVoidView };
            return new NDArray(storage) { TensorEngine = TensorEngine };
        }

        // An allocated subclass result takes the new buffer and drops any metadata for a mapped file.
        internal NDArray TakeDetachedResult(NDArray result)
        {
            if (ReferenceEquals(this, result) || result is NDRecArray or NDMemmap)
                return result;
            if (this is NDRecArray records)
            {
                using (result)
                    return new NDRecArray(result.Storage) { IsPlainVoidView = records.IsPlainVoidView }.MarkExplicitZeroDimArray();
            }
            if (this is NDMemmap)
            {
                using (result)
                    return new NDMemmap(result.Storage, mapping: null);
            }
            return result;
        }

        /// <summary>
        ///     Creates a new <see cref="NDArray"/> with this storage.
        /// </summary>
        /// <param name="storage">The storage whose buffer the array views (through an alias, so the storage keeps its own
        ///     shape).</param>
        /// <param name="shape">The shape to set for this NDArray, does not perform checks.</param>
        /// <remarks>Doesn't copy. Does not perform checks for <paramref name="shape"/>. Binds the storage's engine, or
        ///     <see cref="NumSharp.TensorEngine.Default"/> when it has none.</remarks>
        protected internal NDArray(UnmanagedStorage storage, Shape shape)
        {
            Storage = storage.Alias(ref shape);
            tensorEngine = storage.Engine ?? TensorEngine.Default;
            Storage.Engine = tensorEngine;
            InitializeArc();
        }

        /// <summary>
        ///     Creates a new <see cref="NDArray"/> with this storage.
        /// </summary>
        /// <param name="storage">The storage whose buffer the array views (through an alias, so the storage keeps its own
        ///     shape).</param>
        /// <param name="shape">The shape to set for this NDArray, does not perform checks.</param>
        /// <remarks>Doesn't copy. Does not perform checks for <paramref name="shape"/>. Binds the storage's engine, or
        ///     <see cref="NumSharp.TensorEngine.Default"/> when it has none.</remarks>
        protected internal NDArray(UnmanagedStorage storage, ref Shape shape)
        {
            Storage = storage.Alias(ref shape);
            tensorEngine = storage.Engine ?? TensorEngine.Default;
            Storage.Engine = tensorEngine;
            InitializeArc();
        }

        /// <summary>
        ///     Hot-path view ctor: wraps an already-aliased storage whose Engine
        ///     field is known to be set. Skips the standard ctor's
        ///     <c>storage.Engine ?? TensorEngine.Default</c> guard and the
        ///     <c>Storage.Engine = tensorEngine</c> writeback (it's already there).
        ///     Used by <c>np.split</c> sub-array construction where we already own
        ///     the parent's resolved engine.
        /// </summary>
        internal NDArray(UnmanagedStorage aliasedStorage, TensorEngine engine, bool skipEngineResolve)
        {
            Storage = aliasedStorage;
            tensorEngine = engine;
            InitializeArc();
        }

        /// <summary>
        /// Constructor for init data type
        /// internal storage is 1D with 1 element
        /// </summary>
        /// <param name="dtype">
        ///     The dtype DESCRIPTOR of the elements (NumPy's <c>PyArray_NewFromDescr</c>). A C# <see cref="Type"/>,
        ///     an <see cref="NPTypeCode"/> or a NumPy dtype string convert implicitly.
        /// </param>
        /// <param name="engine">The engine of this <see cref="NDArray"/></param>
        /// <remarks>This constructor does not call allocation/></remarks>
        protected internal NDArray(DType dtype, TensorEngine engine)
        {
            tensorEngine = engine;
            Storage = TensorEngine.GetStorage(dtype);
        }

        /// <summary>
        /// Constructor for init data type
        /// internal storage is 1D with 1 element
        /// </summary>
        /// <param name="dtype">
        ///     The dtype DESCRIPTOR of the elements. A C# <see cref="Type"/> (<c>typeof(double)</c>), an
        ///     <see cref="NPTypeCode"/> or a NumPy dtype string (<c>"f8"</c>) convert implicitly — this is the ONE
        ///     dtype-taking constructor family (the former <see cref="NPTypeCode"/> twins were folded into it).
        /// </param>
        /// <remarks>This constructor does not call allocation. The array binds <see cref="NumSharp.TensorEngine.Default"/> as it
        ///     is now: an engine assigned there later does not reach it.</remarks>
        public NDArray(DType dtype) : this(dtype, TensorEngine.Default) { }

        /// <summary>
        ///     Wraps a .NET array as an <see cref="NDArray"/> — the C# port of NumPy's
        ///     <c>np.ndarray(shape, buffer=values, order=order)</c>. The element type of <paramref name="values"/> is the
        ///     dtype, and <paramref name="shape"/> contributes its DIMENSIONS only: the array lays <paramref name="values"/>
        ///     out densely in <paramref name="order"/>, whatever strides or offset the shape carried.
        /// </summary>
        /// <param name="values">
        ///     The elements, read in the order <paramref name="order"/> lays them out. A one-dimensional array is wrapped in
        ///     place, without a copy, so writes through the result reach it. A multi-dimensional or jagged array is first
        ///     flattened, row by row, into a new one-dimensional array.
        /// </param>
        /// <param name="shape">
        ///     The dimensions of the result, like NumPy's <c>shape</c> argument. Only <see cref="Shape.Dimensions"/> is read:
        ///     the shape of a view (<c>x.Shape</c> of <c>a[::4]</c>, <c>a[::-1]</c>, <c>a.T</c> or a broadcast) gives the
        ///     same array as a fresh shape of the same dimensions. <c>default</c> (an uninitialized <see cref="Shape"/>) uses
        ///     the dimensions of <paramref name="values"/> itself.
        /// </param>
        /// <param name="order">
        ///     <c>'C'</c> (the default) lays the values out row-major and <c>'F'</c> column-major, for every number of
        ///     dimensions. <c>'A'</c> and <c>'K'</c> mean <c>'C'</c> here, as in NumPy's <c>ndarray</c>; lowercase is
        ///     accepted.
        /// </param>
        /// <exception cref="NullReferenceException"><paramref name="values"/> is null (its element type is read first).</exception>
        /// <exception cref="ValueError"><paramref name="order"/> is not one of <c>'C'</c>, <c>'F'</c>, <c>'A'</c>, <c>'K'</c>
        ///     in either case (NumPy's text: <c>order must be one of 'C', 'F', 'A', or 'K' (got 'X')</c>).</exception>
        /// <exception cref="TypeError"><paramref name="values"/> holds fewer elements than <paramref name="shape"/> needs
        ///     (NumPy's <c>buffer is too small for requested array</c>). A larger array is fine: the result views its first
        ///     elements, as NumPy reads a prefix of a larger buffer.</exception>
        /// <exception cref="ValueError">A dimension is negative (other than the lone <c>-1</c>, which takes every element), or
        ///     the byte count overflows.</exception>
        /// <remarks>
        ///     <para>
        ///     <b>Why dimensions only.</b> NumPy's <c>array_new</c> computes the strides for <c>shape</c> itself
        ///     (<c>_array_fill_strides</c>), so the port <c>new NDArray(values, x.Shape)</c> of
        ///     <c>np.ndarray(x.shape, buffer=values)</c> must not install a view's layout over the caller's buffer. It used
        ///     to: for <c>x = arange(20)["::4"]</c> element i was read at i * 4 of a 5-element array, past its end; a reversed
        ///     view's shape read the values backwards, a transposed view's in F order, and a broadcast view's repeated row 0
        ///     and made the result read-only. <see cref="Shape.ForWrappedBuffer"/> is the rule.
        ///     </para>
        ///     <para>
        ///     Internal code that must install a specific layout over a fresh buffer (a KEEPORDER result) builds the storage
        ///     with <c>new UnmanagedStorage(slice, shape)</c> instead, which trusts its layout as NumPy's C API does.
        ///     </para>
        /// </remarks>
        public NDArray(Array values, Shape shape = default, char order = 'C') : this(values.GetType().GetElementType())
        {
            // NumPy validates `order` while it parses the arguments, before it looks at the buffer.
            char physical = OrderResolver.ResolveBufferOrder(order);

            if (shape.IsEmpty)
                shape = Shape.ExtractShape(values);

            // Only the dimensions reach the buffer: with 'F' the (row-major flattened) values are read column-major, as
            // NumPy's ndarray(buffer=..., order='F') does; any view layout the shape carried is dropped.
            IArraySlice slice = values.ResolveRank() != 1 ? ArraySlice.FromArray(Arrays.Flatten(values), false) : ArraySlice.FromArray(values, false);
            slice = WrappedBufferPrefix(slice, ref shape);
            shape = shape.ForWrappedBuffer(physical);

            Storage.Allocate(slice, shape);
            InitializeArc();
        }

        /// <summary>
        ///     Wraps an existing <see cref="IArraySlice"/> as an <see cref="NDArray"/> — the C# port of NumPy's
        ///     <c>np.ndarray(shape, buffer=values, order=order)</c> for NumSharp's own buffers. The slice's element type is the
        ///     dtype, and <paramref name="shape"/> contributes its DIMENSIONS only: the array lays the slice out densely in
        ///     <paramref name="order"/>, whatever strides or offset the shape carried.
        /// </summary>
        /// <param name="values">
        ///     The buffer, wrapped without a copy: the result reads and writes these elements, and shares the slice's memory
        ///     lifetime.
        /// </param>
        /// <param name="shape">
        ///     The dimensions of the result, like NumPy's <c>shape</c> argument. Only <see cref="Shape.Dimensions"/> is read
        ///     (see <see cref="NDArray(Array, Shape, char)"/>). <c>default</c> makes a one-dimensional array of
        ///     <c>values.Count</c> elements.
        /// </param>
        /// <param name="order">
        ///     <c>'C'</c> (the default) lays the slice out row-major and <c>'F'</c> column-major, for every number of
        ///     dimensions. <c>'A'</c> and <c>'K'</c> mean <c>'C'</c>, as in NumPy's <c>ndarray</c>; lowercase is accepted.
        /// </param>
        /// <exception cref="NullReferenceException"><paramref name="values"/> is null (its type code is read first).</exception>
        /// <exception cref="ValueError"><paramref name="order"/> is not one of <c>'C'</c>, <c>'F'</c>, <c>'A'</c>, <c>'K'</c>
        ///     in either case.</exception>
        /// <exception cref="TypeError"><paramref name="values"/> holds fewer elements than <paramref name="shape"/> needs
        ///     (NumPy's <c>buffer is too small for requested array</c>). A larger slice is fine: the result views its first
        ///     elements.</exception>
        /// <exception cref="ValueError">A dimension is negative (other than the lone <c>-1</c>), or the byte count
        ///     overflows.</exception>
        /// <remarks>
        ///     This constructor is public API, so it follows NumPy's dimensions-only rule (<see cref="Shape.ForWrappedBuffer"/>).
        ///     To install a specific layout over a fresh buffer, internal code uses <c>new UnmanagedStorage(slice, shape)</c>,
        ///     which trusts its layout.
        /// </remarks>
        public NDArray(IArraySlice values, Shape shape = default, char order = 'C') : this(values.TypeCode)
        {
            // NumPy validates `order` while it parses the arguments, before it looks at the buffer.
            char physical = OrderResolver.ResolveBufferOrder(order);

            if (shape.IsEmpty)
                shape = Shape.Vector(values.Count);

            values = WrappedBufferPrefix(values, ref shape);
            // Only the dimensions reach the buffer; any view layout the shape carried is dropped.
            shape = shape.ForWrappedBuffer(physical);

            Storage.Allocate(values, shape);
            InitializeArc();
        }

        /// <summary>
        ///     NumPy's size rule for a buffer laid out from dimensions (<c>array_new</c>, as
        ///     <see cref="np.ndarray(Shape, DType, object, long, long[], char?)"/> follows it), for the wrap constructors: the
        ///     lone dimension <c>-1</c> takes every element; a buffer with fewer elements than the shape needs is refused;
        ///     a larger one is read from its start.
        /// </summary>
        /// <param name="values">The buffer, in elements of the result's dtype.</param>
        /// <param name="shape">The requested shape; <c>(-1,)</c> is replaced by <c>(values.Count,)</c>.</param>
        /// <returns><paramref name="values"/> itself when it holds exactly the shape's elements, else a prefix of it that
        ///     shares its memory block (and with it its reference counting).</returns>
        /// <exception cref="TypeError">The buffer is too small (NumPy's text).</exception>
        /// <exception cref="ValueError">A negative dimension, or a byte count that overflows (NumPy's texts).</exception>
        /// <remarks>The checks run in NumPy's order: the too-small check uses NumPy's wrapping product, so <c>(2, -3)</c>
        ///     passes it and fails the dimension check, while <c>(-2, -3)</c> over a short buffer is too small.</remarks>
        private static IArraySlice WrappedBufferPrefix(IArraySlice values, ref Shape shape)
        {
            long[] dims = shape.dimensions;
            int itemSize = values.ItemLength;

            if (dims.Length == 1 && dims[0] == -1)
            {
                shape = Shape.Vector(values.Count);
                return values;
            }

            if (values.BytesLength < unchecked(itemSize * Shape.MultiplyListWrapping(dims)))
                throw new TypeError("buffer is too small for requested array");

            AllocationGuard.CheckDimensions(dims, itemSize);

            long size = shape.size;
            return values.Count == size ? values : values.Slice(0, size);
        }

        /// <summary>
        /// Constructor which initialize elements with 0
        /// type and shape are given.
        /// </summary>
        /// <param name="dtype">The dtype descriptor (a <see cref="Type"/>, <see cref="NPTypeCode"/> or NumPy dtype string converts implicitly)</param>
        /// <param name="shape">Shape of NDArray</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, Shape shape) : this(dtype, shape, true) { }

        /// <summary>
        /// Constructor which initialize elements with 0
        /// type, shape, and order are given.
        /// </summary>
        /// <param name="dtype">internal data type</param>
        /// <param name="shape">Shape of NDArray</param>
        /// <param name="order">Memory order. Note: Only C-order is supported, F-order parameter is accepted but ignored.</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, Shape shape, char order) : this(dtype, shape, true) { }

        /// <summary>
        ///     Constructor which initialize elements with length of <paramref name="size"/>
        /// </summary>
        /// <param name="dtype">Internal data type</param>
        /// <param name="size">The size as a single dimension shape</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, int size) : this(dtype, Shape.Vector(size), true) { }

        /// <summary>
        ///     Constructor which initialize elements with length of <paramref name="size"/>
        /// </summary>
        /// <param name="dtype">Internal data type</param>
        /// <param name="size">The size as a single dimension shape</param>
        /// <param name="fillZeros">Should set the values of the new allocation to default(dtype)? otherwise - old memory noise</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, int size, bool fillZeros) : this(dtype, Shape.Vector(size), fillZeros) { }

        /// <summary>
        ///     Constructor which initialize elements with length of <paramref name="size"/> (long for >2GB arrays)
        /// </summary>
        /// <param name="dtype">Internal data type</param>
        /// <param name="size">The size as a single dimension shape</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, long size) : this(dtype, Shape.Vector(size), true) { }

        /// <summary>
        ///     Constructor which initialize elements with length of <paramref name="size"/> (long for >2GB arrays)
        /// </summary>
        /// <param name="dtype">Internal data type</param>
        /// <param name="size">The size as a single dimension shape</param>
        /// <param name="fillZeros">Should set the values of the new allocation to default(dtype)? otherwise - old memory noise</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, long size, bool fillZeros) : this(dtype, Shape.Vector(size), fillZeros) { }

        /// <summary>
        /// Constructor which initialize elements with 0
        /// type and shape are given.
        /// </summary>
        /// <param name="dtype">The dtype descriptor (a <see cref="Type"/>, <see cref="NPTypeCode"/> or NumPy dtype string converts implicitly)</param>
        /// <param name="shape">Shape of NDArray</param>
        /// <param name="fillZeros">Should set the values of the new allocation to default(dtype)? otherwise - old memory noise</param>
        /// <remarks>This constructor calls <see cref="UnmanagedStorage.Allocate(NumSharp.Shape,NumSharp.DType,bool)"/></remarks>
        public NDArray(DType dtype, Shape shape, bool fillZeros) : this(dtype)
        {
            Storage.Allocate(shape, dtype, fillZeros);
            InitializeArc();
        }

        /// <summary>
        ///     The allocation constructor behind <see cref="NumSharp.TensorEngine.NewArray(DType, Shape, bool)"/>: a new array
        ///     bound to <paramref name="engine"/> instead of <see cref="NumSharp.TensorEngine.Default"/>, its storage from that
        ///     engine's <see cref="NumSharp.TensorEngine.GetStorage(DType)"/>.
        /// </summary>
        /// <param name="dtype">The dtype descriptor.</param>
        /// <param name="shape">The dimensions (a view's layout is laid out again in C order, as for every allocation).</param>
        /// <param name="fillZeros">Zero the buffer; false leaves pool noise the caller must overwrite completely.</param>
        /// <param name="engine">The engine the array binds (the engine computing the result it will hold), or <c>null</c>
        ///     for <see cref="NumSharp.TensorEngine.Default"/> as it is now.</param>
        /// <exception cref="ValueError">A dimension is negative, or the byte count overflows.</exception>
        /// <remarks>
        ///     The constructor a custom engine or an array subclass allocates through when the result must compute on a given
        ///     engine. Footgun: <paramref name="fillZeros"/> <c>false</c> hands out whatever bytes the buffer pool held - the
        ///     caller must overwrite every element before anything reads the array.
        /// </remarks>
        public NDArray(DType dtype, Shape shape, bool fillZeros, TensorEngine engine) : this(dtype, engine ?? TensorEngine.Default)
        {
            Storage.Allocate(shape, dtype, fillZeros);
            InitializeArc();
        }

        /// <summary>
        ///     The allocation constructor behind <see cref="ForOverwrite"/>: no zero fill, not even a <c>U</c> array's
        ///     <c>NPY_NEEDS_INIT</c> one.
        /// </summary>
        /// <param name="dtype">The dtype descriptor.</param>
        /// <param name="shape">The dimensions.</param>
        /// <param name="fillZeros">Zero the buffer (false for every caller: <see cref="ForOverwrite"/>).</param>
        /// <param name="overwriteAll">Must be true (the marker that selects this overload).</param>
        /// <param name="engine">The engine the array binds, or null for <see cref="NumSharp.TensorEngine.Default"/>.</param>
        private NDArray(DType dtype, Shape shape, bool fillZeros, bool overwriteAll, TensorEngine engine)
            : this(dtype, engine ?? TensorEngine.Default)
        {
            Storage.Allocate(shape, dtype, fillZeros, overwriteAll);
            InitializeArc();
        }

        /// <summary>
        ///     A new array the caller fills COMPLETELY before anyone reads it (the destination of a copy, a cast, a
        ///     concatenation): like <c>new NDArray(dtype, shape, false)</c>, but a fixed-width <c>U</c> array also skips
        ///     NumPy's <c>NPY_NEEDS_INIT</c> zero fill, a pass the copy would only overwrite. Numeric dtypes are unaffected.
        /// </summary>
        /// <param name="dtype">The dtype descriptor.</param>
        /// <param name="shape">The dimensions (a view's layout is re-laid out in C order, as for every allocation).</param>
        /// <param name="engine">The engine the array binds: an engine member passes itself, so the result it fills stays
        ///     on the engine that computed it; null (the array object's copies) binds
        ///     <see cref="NumSharp.TensorEngine.Default"/>.</param>
        /// <returns>The new array, its bytes undefined until written.</returns>
        /// <exception cref="ValueError">A dimension is negative, or the byte count overflows.</exception>
        /// <remarks>
        ///     Footgun: a caller that can throw after allocating MUST NOT hand the array out (an unwritten <c>U</c> element
        ///     holds pool noise — possibly units no code point maps to); dispose it on the failure path instead.
        /// </remarks>
        internal static NDArray ForOverwrite(DType dtype, Shape shape, TensorEngine engine = null)
            => new NDArray(dtype, shape, false, true, engine);

        private NDArray(IArraySlice array, Shape shape) : this(array.TypeCode)
        {
            Storage.Allocate(array, shape);
            InitializeArc();
        }

        #endregion

        /// <summary>
        ///     The dtype of this array — the dtype DESCRIPTOR (NumPy's <c>ndarray.dtype</c>, a <see cref="DType"/>): the
        ///     canonical instance of the array's dtype class (<c>np.float64</c> for a double array — the same object every
        ///     time, so <c>a.dtype == b.dtype</c> and <c>a.dtype == np.float64</c> are cheap structural compares), or the
        ///     parametric instance an array was created with. It converts implicitly to the CLR element
        ///     <see cref="System.Type"/> (<c>Type t = a.dtype;</c>) and to <see cref="NPTypeCode"/>, and compares equal to a
        ///     <see cref="Type"/> / <see cref="NPTypeCode"/> / dtype string the way NumPy's <c>dtype.__eq__</c> coerces
        ///     (<c>a.dtype == typeof(double)</c>, <c>a.dtype.Equals("f8")</c>). Use <see cref="typecode"/> for the kernel
        ///     discriminator and <c>dtype.type</c> for the element type when a <see cref="System.Type"/> is required by name.
        /// </summary>
        public DType dtype => Storage.Descr;

        /// <summary>
        ///     The <see cref="NPTypeCode"/> of this array.
        /// </summary>
        public NPTypeCode typecode => Storage.TypeCode;

        /// <summary>
        ///     Gets the precomputed <see cref="NPTypeCode"/> of <see cref="dtype"/>.
        /// </summary>
        internal NPTypeCode GetTypeCode
        {
            [MethodImpl(Inline)]
            get => Storage.TypeCode;
        }

        /// <summary>
        ///     Gets the address that this NDArray starts from.
        /// </summary>
        protected internal unsafe void* Address
        {
            [MethodImpl(Inline)]
            get => Storage.Address;
        }

        /// <summary>
        ///     Data length of every dimension (NumPy's <c>ndarray.shape</c>), as a NEW array on every read: NumPy hands out an
        ///     immutable tuple, so writing into the returned array never changes this array. Assigning the property reshapes
        ///     the array IN PLACE — only when the new shape is expressible over the existing memory; see
        ///     <see cref="SetShapeInPlace"/> for the exact rule and the error it raises otherwise.
        /// </summary>
        /// <value>(get) A copy of the dimensions, the caller's to keep or change; a 0-d array returns an empty array.
        ///     (set) The new dimensions, read once (a later change to the caller's array does not reach this array).</value>
        /// <exception cref="AttributeError">(set) The new shape needs a copy (e.g. flattening a transposed
        /// view); NumPy's message verbatim — use <see cref="reshape(long[])"/> to get a copy.</exception>
        /// <exception cref="IncorrectShapeException">(set) The new shape's size differs from the array's.</exception>
        /// <remarks>
        ///     <para>
        ///     <b>Why a copy.</b> Shapes and arrays SHARE dimension arrays (an allocation keeps its caller's shape, an
        ///     elementwise result keeps its input's), so returning the shared array let <c>var d = a.shape; d[0] = 100;</c>
        ///     change <c>a</c> — and every array sharing it — to <c>(100, 4)</c> over 12 elements: the cached size and the
        ///     buffer stayed, so the new rows read past the buffer. Plan <c>docs/plans/view-shape-open-bugs.md</c>, bug 2b.
        ///     </para>
        ///     <para>
        ///     The copy costs one small allocation per read. Code inside NumSharp reads <c>Shape.dimensions</c> instead;
        ///     user code that reads <c>shape</c> in a hot loop should hoist it.
        ///     </para>
        /// </remarks>
        public long[] shape
        {
            get
            {
                // A 0-d array's dimension array has no element to write into, so it can be handed out as is.
                var dims = Storage.Shape.dimensions;
                return dims.Length == 0 ? dims : (long[])dims.Clone();
            }
            set => SetShapeInPlace(new Shape(value));
        }

        /// <summary>
        ///     Dimension count
        /// </summary>
        public int ndim => Storage.Shape.NDim;

        /// <summary>
        ///     Total of elements
        /// </summary>
        public long size => Storage.Shape.Size;

        /// <summary>
        ///     The in-memory element size in bytes that NumSharp's raw element routes copy with (the legacy alias of
        ///     <see cref="itemsize"/> for every numeric and fixed-width string dtype).
        /// </summary>
        /// <exception cref="NotSupportedException">The array holds NEP 55 <c>StringDType</c> text: its elements are 16-byte
        ///     cells that only their own buffer's allocator can read, so no element can be copied as raw bytes and this
        ///     property refuses (read <see cref="itemsize"/> for NumPy's 16).</exception>
        public int dtypesize => Storage.DTypeSize;

        /// <summary>
        ///     Length of one array element in bytes — NumPy's <c>ndarray.itemsize</c>. This is a pure
        ///     property of the <see cref="dtype"/> and is independent of shape, strides, offset or layout,
        ///     so every view of a given dtype (C/F-contiguous, sliced, strided, transposed, negative-stride,
        ///     broadcast, 0-d or empty) reports the same value. Byte-identical to NumPy for the 13 dtypes
        ///     with a NumPy analog (e.g. float64→8, complex128→16, int8/bool→1); the two NumSharp-only
        ///     dtypes report their in-memory element size (Char→2, Decimal→16). Alias of the legacy
        ///     <see cref="dtypesize"/>; the product <see cref="size"/> * <c>itemsize</c> is <see cref="nbytes"/>.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.itemsize.html</remarks>
        public int itemsize => Storage.ItemBytes;

        /// <summary>
        ///     Total bytes consumed by the elements of the array — the LOGICAL element count
        ///     (<see cref="size"/>) times the itemsize (<see cref="dtypesize"/>), matching NumPy's
        ///     <c>PyArray_NBYTES = PyArray_ITEMSIZE * PyArray_SIZE</c>. Because it uses the logical size,
        ///     a broadcast view reports its logical byte size (e.g. a <c>(1000,1000)</c> stride-0 view of
        ///     one int32 reports <c>4000000</c>), not its one-element backing buffer; a 0-d array reports
        ///     one itemsize and an empty array reports 0. Does not include the array object's own overhead.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.nbytes.html</remarks>
        public long nbytes => Storage.Shape.Size * (long)Storage.ItemBytes;

        public char order => Storage.Shape.Order;

        /// <summary>
        ///     The strides of the array, in BYTES per axis — matching NumPy's <c>ndarray.strides</c>
        ///     (<c>PyArray_STRIDES</c>): the number of bytes to step in memory to advance one element
        ///     along each dimension. Equal to the element strides times the <see cref="dtypesize"/>
        ///     (itemsize), so a stride-0 broadcast axis stays 0 and a negative-stride (reversed) view
        ///     stays negative. A 0-d array reports an empty array. A fresh array is returned on each
        ///     access. ELEMENT strides are <see cref="NumSharp.Shape.Strides"/> (also a fresh
        ///     array per read); code inside NumSharp reads the internal <c>Shape.strides</c> field, which
        ///     does not allocate.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html</remarks>
        public long[] strides
        {
            get
            {
                long[] elementStrides = Storage.Shape.strides;
                int itemsize = Storage.StrideUnit;
                var byteStrides = new long[elementStrides.Length];
                for (int i = 0; i < elementStrides.Length; i++)
                    byteStrides[i] = elementStrides[i] * itemsize;
                return byteStrides;
            }
        }

        /// <summary>
        ///     A 1-D iterator over the array.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flat.html</remarks>
        public NDArray flat
        {
            get
            {
                // NumPy's a.flat over a 0-d array yields exactly ONE element with 1-D shape (1,)
                // — np.asarray(a.flat).shape == (1,), matching np.ravel(0-d) — so the raveled
                // image must be a length-1 vector, never the 0-d view itself (oracle-gated by
                // the instance tier's ndarray.flat scalar_0d cells).
                if (Shape.IsScalar)
                    return this.reshape(new Shape(1));
                if (ndim == 1) //because it is already flat, there is no need to clone even if it is already sliced.
                    return new NDArray(Storage);
                // flat's documented contract is the raveled C-order IMAGE — a materialized copy
                // for ANY non-contiguous layout (its ~15 internal consumers walk the buffer
                // linearly). reshape must NOT be used here: it now returns nocopy strided VIEWS
                // for combinable layouts (NumPy reshape parity), which would both write through
                // and break the linear walks.
                if (!Shape.IsContiguous)
                    return Storage.UsesByteStrides ? flatten('C')
                        : new NDArray(new UnmanagedStorage(Storage.CloneData(), Shape.Vector(size))) { TensorEngine = TensorEngine };
                return this.reshape(new Shape(size));
            }
        }

        /// <summary>
        ///     A write-through, C-order flat iterator over the array — the NumSharp analog of NumPy's
        ///     <c>flatiter</c> (the type of NumPy's <c>ndarray.flat</c>). Unlike <see cref="flat"/> (a
        ///     raveled <see cref="NDArray"/> that COPIES for a non-contiguous layout, dropping writes),
        ///     this reads and writes through to the base in logical C-order for every memory layout.
        ///     A fresh iterator is returned on each access (its cursor starts at 0).
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.flatiter.html</remarks>
        public np.FlatIterator flatiter => new np.FlatIterator(this);

        /// <summary>
        ///     The transposed array. <br></br>
        ///     Same as self.transpose().
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html</remarks>
        public NDArray T
        {
            get
            {
                return transpose();
            }
        }

        /// <summary>
        ///     View of the matrix transposed array. <br></br>
        ///     Swaps the two innermost dimensions, i.e. an array of shape <c>(..., M, N)</c> becomes <c>(..., N, M)</c>.<br></br>
        ///     Same as <c>np.matrix_transpose(self)</c> / <c>self.swapaxes(-1, -2)</c>. Requires at least 2 dimensions.
        /// </summary>
        /// <exception cref="System.ArgumentException">If this array has fewer than 2 dimensions.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.mT.html</remarks>
        public NDArray mT
        {
            get
            {
                if (ndim < 2)
                    throw new System.ArgumentException("matrix transpose with ndim < 2 is undefined");
                return TensorEngine.SwapAxes(this, -1, -2);
            }
        }

        /// <summary>
        ///     The device on which this array lives. NumSharp — like NumPy — is single-device and always
        ///     CPU-resident, so this is always the string <c>"cpu"</c>. Exposed for Array-API conformance,
        ///     so code such as <c>xp.zeros(shape, device: x.device)</c> ports from NumPy unchanged.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.device.html</remarks>
        public string device => "cpu";

        /// <summary>
        ///     Array-API device transfer. NumSharp has only the CPU device, so the sole accepted target is
        ///     <c>"cpu"</c>, for which the SAME array is returned with no copy — matching NumPy, which returns
        ///     <c>self</c>. Any other device raises.
        /// </summary>
        /// <param name="device">Target device. Must be <c>"cpu"</c>.</param>
        /// <param name="stream">Accepted for Array-API signature parity; must be <c>null</c> (NumSharp models no streams).</param>
        /// <returns>This array, unchanged.</returns>
        /// <exception cref="ArgumentNullException">If <paramref name="device"/> is <c>null</c> (NumPy raises <c>TypeError</c>).</exception>
        /// <exception cref="ValueError">If <paramref name="stream"/> is non-null (<c>The stream argument in to_device() is not
        ///     supported</c>), or <paramref name="device"/> is not <c>"cpu"</c> (<c>Unsupported device: gpu. Only 'cpu' is
        ///     accepted.</c>): NumPy's ValueError, in that order.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.to_device.html</remarks>
        public NDArray to_device(string device, object stream = null)
        {
            // NumPy parses `device` as a required str first, so a null device is a TypeError before the
            // stream check; then stream, then the device value (conversion_utils.c / array_api_standard.c).
            if (device is null)
                throw new ArgumentNullException(nameof(device), "to_device() argument 1 must be str, not None");
            if (stream != null)
                throw new ValueError("The stream argument in to_device() is not supported");
            // Single quotes around 'cpu' here — the creation-path device= message uses double quotes.
            // The asymmetry is deliberate and matches NumPy 2.x verbatim.
            if (!string.Equals(device, "cpu", StringComparison.Ordinal))
                throw new ValueError($"Unsupported device: {device}. Only 'cpu' is accepted.");
            return this;
        }

        /// <summary>
        ///     The shape representing this <see cref="NDArray"/>. Assigning it reshapes the array IN PLACE to
        ///     the given shape's dimensions (its strides/offset are ignored) under NumPy's
        ///     <c>ndarray.shape</c> setter rule — see <see cref="SetShapeInPlace"/>.
        /// </summary>
        /// <exception cref="AttributeError">(set) The new dimensions need a copy; NumPy's message verbatim.</exception>
        /// <exception cref="IncorrectShapeException">(set) The new shape's size differs from the array's.</exception>
        public Shape Shape
        {
            [MethodImpl(Inline)]
            get => Storage.Shape;
            set => SetShapeInPlace(value);
        }

        /// <summary>
        ///     NumPy's <c>array_shape_set</c> (<c>numpy/_core/src/multiarray/getset.c</c>): reshape this array
        ///     in C order, and — only when that reshape is a VIEW of this array's own data — adopt its
        ///     dimensions and strides in place; otherwise raise. The array never copies itself in place.
        /// </summary>
        /// <remarks>
        ///     <para>This replaces an in-place COPY that <see cref="UnmanagedStorage.Reshape(ref Shape, bool)"/>
        ///     makes for a non-contiguous storage (clone the data, swap the storage's buffer). Done under an
        ///     <see cref="NDArray"/> that swap corrupted the reference counting: every array holds one counted
        ///     reference on <c>Storage.InternalArray</c>, so after the swap <see cref="Dispose"/> released the
        ///     NEW buffer (which never received that reference) while the OLD buffer kept one nobody would ever
        ///     drop — two buffers stranded per assignment until a GC finalized them (the scope audit's read
        ///     gate measured exactly 2). NumPy has no such path: <c>t.shape = (12,)</c> on a transposed view
        ///     is an <see cref="AttributeError"/>, and so it is here.</para>
        ///     <para>The view/copy decision is <see cref="ReshapeCore"/>'s — the same port of NumPy's reshape
        ///     (same-dims alias, contiguous relabel, <c>_attempt_nocopy_reshape</c>, else copy) — and a copy is
        ///     detected the way NumPy detects it, by comparing data pointers. Only the C/F-contiguity flags are
        ///     recomputed (NumPy's <c>PyArray_UpdateFlags(self, C|F)</c>): WRITEABLE and ALIGNED stay this
        ///     array's own, and OWNDATA is reconciled by the storage.</para>
        /// </remarks>
        /// <param name="requested">The requested dimensions (one may be negative = inferred, NumPy's rule).</param>
        /// <exception cref="AttributeError">The reshape cannot be expressed over this array's memory.</exception>
        /// <exception cref="IncorrectShapeException">The requested size differs from this array's size.</exception>
        /// <exception cref="ValueError">More than one unknown (negative) dimension.</exception>
        private unsafe void SetShapeInPlace(Shape requested)
        {
            // The uninitialized-shape sentinel owns no buffer — there is nothing to view or copy, so it keeps
            // the plain relabel (the same route ReshapeCore itself takes for it).
            if (Shape.IsEmpty)
            {
                Storage.Reshape(ref requested);
                return;
            }

            // The reshape result is only consulted, never returned: disposing it drops its counted reference
            // (a view) or frees the internal copy (the copy path), so either branch leaves the pool balanced.
            using var reshaped = ReshapeCore(requested, 'C');

            byte* mine = Storage.DataAddress;
            byte* theirs = reshaped.Storage.DataAddress;
            if (mine != theirs)
                throw new AttributeError("Incompatible shape for in-place modification. Use " +
                                         "`.reshape()` to make a copy with the desired shape.");

            // Keep this array's own WRITEABLE/ALIGNED bits (the alias may have defaulted them); the new Shape's
            // constructor already computed C/F contiguity for the new dims/strides.
            const ArrayFlags Kept = ArrayFlags.WRITEABLE | ArrayFlags.ALIGNED;
            var own = (ArrayFlags)Storage.Shape._flags & Kept;
            var adopted = reshaped.Shape.WithFlags(flagsToSet: own, flagsToClear: Kept & ~own);
            Storage.SetShapeUnsafe(ref adopted);
        }

        /// <summary>
        /// The internal storage that stores data for this <see cref="NDArray"/>.
        /// </summary>
        protected internal UnmanagedStorage Storage;

        /// <summary>
        ///     The engine this array computes on: np.* functions given this array as their operand call this engine's
        ///     members, and the arrays they return bind it too (an engine binds its results to itself, a view its source's
        ///     engine).
        /// </summary>
        /// <value>The engine the array bound when it was created (<see cref="NumSharp.TensorEngine.Default"/> unless an engine
        ///     created it or it views another array), or the engine assigned since; never null. An array that bound no engine
        ///     resolves to <see cref="NumSharp.TensorEngine.Default"/> as it is at the read.</value>
        /// <remarks>
        ///     Assigning moves this array, and the storage object it holds, to another engine; assigning null binds
        ///     <see cref="NumSharp.TensorEngine.Default"/> as it is now. Arrays that view the same buffer through storages of
        ///     their own (other views, the base array) keep their engines.
        /// </remarks>
        public TensorEngine TensorEngine
        {
            [DebuggerStepThrough] get => tensorEngine ?? Storage.Engine ?? TensorEngine.Default;
            set
            {
                // null means "the default": the same rule TensorEngine.Linalg / Fft follow, instead of keeping whatever
                // engine the storage last saw.
                tensorEngine = value ?? TensorEngine.Default;
                Storage.Engine = tensorEngine;
            }
        }

        /// <summary>
        /// Shortcut for access internal elements
        /// </summary>
        /// <typeparam name="T"></typeparam>
        /// <returns></returns>
        public ArraySlice<T> Data<T>() where T : unmanaged
        {
            return Storage.GetData<T>();
        }

        /// <summary>
        ///     The storage's internal array (<see cref="Backends.UnmanagedStorage.InternalArray"/>): the slice that holds
        ///     this array's elements, read through <see cref="Shape"/> (a view shares its owner's slice).
        /// </summary>
        protected internal IArraySlice Array
        {
            [MethodImpl(Inline)]
            get => Storage.InternalArray;
        }

        public ArraySlice<T> CloneData<T>() where T : unmanaged => Storage.CloneData<T>();

        public IArraySlice CloneData() => Storage.CloneData();

        /// <summary>
        ///     Copy of the array, cast to a specified type and memory layout: NumPy's
        ///     <c>a.astype(dtype, order='K', casting='unsafe', subok=True, copy=True)</c>.
        /// </summary>
        /// <param name="dtype">
        ///     The dtype to cast this array to — one descriptor parameter, like NumPy's <c>dtype</c>: a C# <see cref="Type"/>
        ///     (<c>typeof(float)</c>), an <see cref="NPTypeCode"/>, a NumPy dtype string (<c>"f4"</c>, <c>"float32"</c>) or a
        ///     <see cref="DType"/> (<c>np.float32</c>, <c>other.dtype</c>) all convert implicitly. Null is NumPy's
        ///     <c>astype(None)</c>: the default dtype, float64 (a float64 array with <paramref name="copy"/> false comes back
        ///     itself).
        /// </param>
        /// <param name="order">
        ///     Controls the memory layout: 'C' (row-major), 'F' (column-major),
        ///     'A' - 'F' if source is F-contiguous (and not C-contiguous) else 'C',
        ///     'K' (default) - preserve the source layout.
        /// </param>
        /// <param name="casting">
        ///     NumPy's cast-rule gate ('no' / 'equiv' / 'safe' / 'same_kind' / 'unsafe', and NumPy 2.4's 'same_value').
        ///     Default 'unsafe' (matches NumPy's astype default) — any conversion is permitted.
        ///     A stricter rule raises <see cref="InvalidCastException"/> (NumPy's TypeError analogue)
        ///     when the source dtype cannot cast to <paramref name="dtype"/> under that rule.
        /// </param>
        /// <param name="copy">By default, astype always returns a newly allocated array. If this is set to false and the dtype
        ///     (and the order) requirement is already satisfied, the input array itself is returned instead of a copy; when a
        ///     conversion is needed a new array is still allocated and the input is never modified (NumPy semantics).</param>
        /// <returns>An <see cref="NDArray"/> of given <paramref name="dtype"/> with the requested layout.</returns>
        /// <exception cref="NotSupportedException">The descriptor's class has no storage lane, or
        ///     <paramref name="casting"/> is 'same_value' for a numeric cast between two storage
        ///     types (NumSharp has no value-checking cast loop yet; a cast within one storage type changes no value and runs).</exception>
        /// <exception cref="ValueError">An unknown <paramref name="order"/> (<c>order must be one of 'C', 'F', 'A', or 'K' (got
        ///     '…')</c>), then an unknown <paramref name="casting"/> name (<c>casting must be one of 'no', 'equiv', 'safe',
        ///     'same_kind', 'unsafe', 'same_value' (got '…')</c>): NumPy's argument parsing, before anything else.</exception>
        /// <exception cref="InvalidCastException">The cast is not allowed under <paramref name="casting"/>.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.astype.html
        ///     <para>One signature in NumPy's keyword order (API-parity batch 3, 2026-11-11): it replaces the former
        ///     <c>astype(dtype, copy)</c> / <c>astype(dtype, copy, order, casting)</c> pair, so <c>a.astype(t, 'F')</c> reads as
        ///     in NumPy and a <c>copy</c> is written <c>copy: false</c> (a bool in the order slot does not compile).
        ///     <c>subok</c> stays out (the parity plan's exclusion).</para>
        /// </remarks>
        [SuppressMessage("ReSharper", "ParameterHidesMember")]
        public NDArray astype(DType dtype, char order = 'K', string casting = "unsafe", bool copy = true)
            => TakeDetachedResult(CastTo(dtype, order, casting, copy));

        private NDArray CastTo(DType dtype, char order, string casting, bool copy)
        {
            // NumPy's astype(None): PyArray_DescrConverter reads None as the default descriptor, float64 (the same rule
            // np.dtype(None) follows), so a null dtype is a cast to float64, not an error.
            dtype ??= np.DefaultTypeDescr;
            if (this.dtype.Meta is DatetimeDTypeMeta || dtype.Meta is DatetimeDTypeMeta)
                return Backends.Temporal.TemporalCasting.AsType(this, dtype, order, casting, copy);
            if (typecode == NPTypeCode.Void || dtype.typecode == NPTypeCode.Void)
            {
                char recordOrder = OrderResolver.Resolve(order, Shape);
                NPY_CASTING recordCasting = DTypeCasting.ParseCastingSameValue(casting, out _);
                if (!DTypeCasting.CanCastTypeTo(this.dtype, dtype, recordCasting))
                    throw DTypeCasting.InvalidCastError(this.dtype, dtype, recordCasting, scalar: ndim == 0);
                if (!copy && this.dtype == dtype &&
                    (order is 'K' or 'k' || (recordOrder == 'F' ? Shape.IsFContiguous : Shape.IsContiguous)))
                    return this;
                return NDIter.CopyAs(dtype, this, order, TensorEngine);
            }
            // A fixed-width string carries its width on the DESCRIPTOR (<U5), which the type-code cast below cannot
            // express: a string array or a string target takes NumPy's array_astype over descriptors (adapt an unsized
            // 'U' / 'S' to the array, the copy=False view shortcut, the casting rule, then the string copy route).
            if (typecode == NPTypeCode.String || dtype.Meta is StringDTypeMeta || dtype.Meta is VStringDTypeMeta)
                return Backends.Strings.NDStringCasting.AsType(this, dtype, copy, order, casting);
            var typeCode = dtype.GetTypeCode(); // a descriptor-only class raises its own descriptive "no storage yet"
            // npy_parse_arguments runs astype's converters in its parameter order - the order converter, then astype's
            // casting converter (which also takes NumPy 2.4's 'same_value') - before every other step: an unknown name
            // raises even for a cast that needs nothing (the same dtype under copy=False).
            OrderResolver.Resolve(order, Shape);
            var rule = DTypeCasting.ParseCastingSameValue(casting, out bool sameValue);
            // 'same_value' casts through NumPy 2.4's value-checking loops (every element must survive the cast unchanged).
            // NumSharp's numeric casts have no such check yet; a cast to the same storage type changes no value, so only
            // that one is allowed.
            if (sameValue && typeCode != GetTypeCode)
                throw new NotSupportedException(
                    $"casting='{DTypeCasting.SameValueName}' from {this.dtype.ToString(true)} to {dtype.ToString(true)}: NumSharp's " +
                    "numeric casts have no value-checking loop yet (NumPy 2.4's 'could not cast' checks).");
            ValidateAstypeCasting(typeCode, rule);
            var casted = TensorEngine.Cast(this, dtype.type, copy);
            // The cast works by storage lane, so a NEW result reports the lane's own class: a lane-sharing target
            // (astype(np.longdouble), Windows' astype(np.intc)) labels it with the requested class, as NumPy's does. When
            // copy=False hands back this very array (NumPy: the dtypes are equivalent, no copy), it keeps its own class.
            if (!ReferenceEquals(casted, this))
                casted.Storage.AdoptLaneSharingDescr(dtype);
            // 'K' (astype's default) is fully handled by Cast's KEEPORDER allocation — including
            // the neither-contiguous sorted-stride-perm layouts (3-D transpose, broadcast) that a
            // binary C/F resolve cannot express; re-imposing the collapsed order here would both
            // undo that layout and force a copy out of a satisfied `copy: false` call.
            if (order == 'K' || order == 'k')
                return casted;
            char physical = OrderResolver.Resolve(order, this.Shape);
            var laidOut = RelayoutAstype(casted, physical);
            // Laid out again: the cast's result was this call's own and is dead. Never this array, which copy=False hands back.
            if (!ReferenceEquals(laidOut, casted) && !ReferenceEquals(casted, this))
                casted.Dispose();
            return laidOut;
        }

        /// <summary>
        ///     Force the cast result into the astype-requested physical layout. NumPy's
        ///     <c>astype(order=…)</c> ALWAYS honours the order — <c>order='C'</c> on an F-contiguous
        ///     source produces a C-contiguous result, and <c>order='F'</c> on a C-contiguous source an
        ///     F-contiguous one (probed on 2.4.2). <see cref="Backends.TensorEngine.Cast"/> preserves the
        ///     source layout (a same-dtype copy of an F array stays F), so the requested order must be
        ///     re-imposed here — previously only the 'F' half existed, so <c>F.astype(t, order:'C')</c>
        ///     silently kept F. Both orders coincide for ndim ≤ 1, so no re-layout is needed there.
        /// </summary>
        /// <param name="casted">The cast's result.</param>
        /// <param name="physical">The order asked for, resolved to <c>'C'</c> or <c>'F'</c>.</param>
        /// <returns><paramref name="casted"/> itself when it already has that order, else a new copy that has it; the caller
        ///     disposes the one it does not hand out.</returns>
        private static NDArray RelayoutAstype(NDArray casted, char physical)
        {
            // Guard the empty sentinel (`new NDArray(typecode)`, null dimensions) and 0-/1-D shapes
            // by reading the raw dimensions field — Shape.NDim/IsContiguous NRE on a null-dims shape,
            // and both C and F coincide for ndim ≤ 1, so no re-layout is possible or needed there.
            var dims = casted.Shape.dimensions;
            if (dims is null || dims.Length <= 1)
                return casted;
            if (physical == 'F' && !casted.Shape.IsFContiguous)
                return casted.copy('F');
            if (physical == 'C' && !casted.Shape.IsContiguous)
                return casted.copy('C');
            return casted;
        }

        /// <summary>
        ///     NumPy astype casting gate: default 'unsafe' allows any conversion; a stricter rule
        ///     raises <see cref="InvalidCastException"/> (NumPy's TypeError analogue) when the cast
        ///     is not permitted. Same exception type and message shape as <see cref="np.copyto"/>.
        ///     Internal so a subclass member that must run NumPy's steps in order (the casting rule, then its
        ///     <c>__array_finalize__</c>, then the cast — <see cref="NDCharArray.astype(DType, bool, char, string)"/>) can
        ///     check the rule before it allocates anything.
        /// </summary>
        /// <param name="toType">The numeric type code of the target.</param>
        /// <param name="casting">The casting rule, already parsed by astype's converter
        ///     (<see cref="DTypeCasting.ParseCastingSameValue"/>, which runs first, as NumPy's argument parsing does).</param>
        /// <exception cref="InvalidCastException">The cast from this array's type is not allowed under the rule
        ///     (<c>Cannot cast array data from dtype('…') to dtype('…') according to the rule '…'</c>, and <c>Cannot cast scalar
        ///     from …</c> for a 0-d array: NumPy's <c>npy_set_invalid_cast_error</c>, told whether the source is 0-d).</exception>
        [SuppressMessage("ReSharper", "ParameterHidesMember")]
        internal void ValidateAstypeCasting(NPTypeCode toType, Backends.Iteration.NPY_CASTING casting)
        {
            // 'unsafe' (astype's default) short-circuits — every conversion is allowed, no work.
            if (casting == Backends.Iteration.NPY_CASTING.NPY_UNSAFE_CASTING)
                return;
            NPTypeCode fromType = this.GetTypeCode;
            if (fromType == toType)
                return;
            // PyArray_CanCastTypeTo, np.can_cast's engine, encodes NumPy's cast table (bit-exact vs 2.4.2, verified across
            // all 15 dtypes). Both callers pass the level ParseCastingSameValue parsed, always one of the five rules
            // ('same_value' and the default come back as 'unsafe', which returned above), so the name the error text
            // quotes is the caller's.
            string rule = DTypeCasting.CastingToString(casting);
            if (!DTypeCasting.CanCastTypeTo(DType.From(fromType), DType.From(toType), casting))
                throw new InvalidCastException(
                    $"Cannot cast {(ndim == 0 ? "scalar" : "array data")} from dtype('{fromType.AsNumpyDtypeName()}') " +
                    $"to dtype('{toType.AsNumpyDtypeName()}') according to the rule '{rule}'");
        }

        /// <summary>
        /// Clone the whole NDArray
        /// internal storage is also cloned into 2nd memory area
        /// </summary>
        /// <returns>Cloned NDArray</returns>
        object ICloneable.Clone() => Clone();

        /// <summary>
        /// Clone the whole NDArray
        /// internal storage is also cloned into 2nd memory area
        /// </summary>
        /// <returns>Cloned NDArray</returns>
        public virtual NDArray Clone() => Storage.UsesByteStrides
            ? copy('K') : new NDArray(Storage.Clone()) { TensorEngine = TensorEngine };

        /// <summary>
        /// Returns an enumerator that iterates along the first axis.
        /// </summary>
        /// <remarks>
        /// NumPy-compatible iteration behavior:
        /// - 0-D arrays (scalars): throws TypeError
        /// - 1-D arrays: yields scalar elements (a fixed-width string array yields <see cref="string"/> for <c>U</c> and
        ///   <c>byte[]</c> for <c>S</c>, trailing NULs stripped — NumPy's <c>np.str_</c> / <c>np.bytes_</c> scalars)
        /// - N-D arrays (N > 1): yields (N-1)-D NDArray slices along first axis
        /// </remarks>
        public IEnumerator GetEnumerator()
        {
            if (Shape.IsEmpty)
                return _empty().GetEnumerator();

            // 0-D scalar: not iterable (matches NumPy)
            if (ndim == 0)
                throw new TypeError("iteration over a 0-d array");

            // An empty trailing axis still contributes one empty slice per first-axis index.
            if (ndim > 1)
                return _iterSlices().GetEnumerator();
            if (Shape.size == 0)
                return _empty().GetEnumerator();

            // 1-D arrays: iterate over scalar elements.
            // Materialize via Storage.ToArray<T>() which already handles contig,
            // sliced, and strided layouts (Buffer.MemoryCopy fast path or
            // coordinate walk as appropriate). Foreach over a flat T[] avoids
            // per-element iterator/delegate overhead and lets the JIT inline.
            switch (GetTypeCode)
            {
                case NPTypeCode.Boolean: return _iter1D<bool>().GetEnumerator();
                case NPTypeCode.Byte: return _iter1D<byte>().GetEnumerator();
                case NPTypeCode.SByte: return _iter1D<sbyte>().GetEnumerator();
                case NPTypeCode.Int16: return _iter1D<short>().GetEnumerator();
                case NPTypeCode.UInt16: return _iter1D<ushort>().GetEnumerator();
                case NPTypeCode.Int32: return _iter1D<int>().GetEnumerator();
                case NPTypeCode.UInt32: return _iter1D<uint>().GetEnumerator();
                case NPTypeCode.Int64: return _iter1D<long>().GetEnumerator();
                case NPTypeCode.UInt64: return _iter1D<ulong>().GetEnumerator();
                case NPTypeCode.Char: return _iter1D<char>().GetEnumerator();
                case NPTypeCode.Half: return _iter1D<Half>().GetEnumerator();
                case NPTypeCode.Double: return _iter1D<double>().GetEnumerator();
                case NPTypeCode.Single: return _iter1D<float>().GetEnumerator();
                case NPTypeCode.Decimal: return _iter1D<decimal>().GetEnumerator();
                case NPTypeCode.Complex: return _iter1D<System.Numerics.Complex>().GetEnumerator();
                case NPTypeCode.Void: return _iterSlices().GetEnumerator();
                // Text: each element decoded on demand in logical order (a string element has no unmanaged T to copy out).
                case NPTypeCode.String: return _iterStrings().GetEnumerator();
                default:
                    throw new NotSupportedException();
            }

            IEnumerable _empty()
            {
                yield break;
            }

            // A fixed-width string vector: Storage.GetAtIndex reads element i through the shape's strides and decodes it
            // (string for U, byte[] for S), so strided / reversed / broadcast vectors iterate in logical order too.
            IEnumerable _iterStrings()
            {
                long n = this.size;
                for (long i = 0; i < n; i++)
                    yield return Storage.GetAtIndex(i);
            }

            IEnumerable _iterSlices()
            {
                // Iterate over slices along first axis
                // For a (3, 4, 5) array, yields 3 slices of shape (4, 5)
                long length = this.Shape.dimensions[0];
                for (long i = 0; i < length; i++)
                {
                    yield return this[i];
                }
            }

            System.Collections.Generic.IEnumerable<T> _iter1D<T>() where T : unmanaged
            {
                var flat = Storage.ToArray<T>();
                foreach (var v in flat)
                    yield return v;
            }
        }

        /// <summary>NumPy's text when a view would reinterpret a buffer that holds references (<c>_view_is_safe</c>).</summary>
        internal const string ViewOfReferencesText = "Cannot change data-type for array of references.";

        /// <summary>
        ///     New view of array with the same data.
        /// </summary>
        /// <param name="dtype">
        ///     Data-type descriptor of the returned view, e.g., float32 or int16. The default, None, results in the view having the same data-type as a.
        ///     This argument can also be specified as an ndarray sub-class, which then specifies the type of the returned object (this is equivalent to setting the type parameter).
        /// </param>
        /// <returns>A view sharing this array's memory, its bytes read as <paramref name="dtype"/>.</returns>
        /// <exception cref="ValueError">NumPy's itemsize errors: a 0-d array changing size, a non-contiguous last axis, a
        ///     smaller dtype that does not divide the old itemsize (an unsized <c>'U'</c>/<c>'S'</c> never does), a larger one
        ///     that does not divide the last axis' byte length.</exception>
        /// <exception cref="NotSupportedException">A view in a non-native byte order (<c>'&gt;i4'</c> on a little-endian
        ///     host, any non-native numeric or string descriptor: NumPy reads such bytes byte-swapped, NumSharp stores every
        ///     dtype natively — decode them into a native copy with <c>np.frombuffer(a.tobytes(), '&gt;i4')</c>), raised once
        ///     NumPy's itemsize checks pass (a view NumPy itself refuses raises its <see cref="ValueError"/>); or a dtype
        ///     without storage (<c>datetime64</c> before Stage C).</exception>
        /// <exception cref="TypeError">A view from or to a NEP 55 <c>StringDType</c> descriptor other than this array's own
        ///     descriptor object — an equal but separate instance such as a fresh <c>np.dtype("T")</c> included, as NumPy 2.5
        ///     refuses it (NumPy's <c>Cannot change data-type for array of references.</c>).</exception>
        /// <remarks>
        ///     https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html
        ///     <para>A fixed-width string carries its width on the DESCRIPTOR, so a view from or to a string dtype reinterprets
        ///     by descriptor (<see cref="UnmanagedStorage.AliasAsDescr"/>): <c>U3 → U1</c>, <c>U1 → uint32</c>,
        ///     <c>uint8 → S2</c>.</para>
        /// </remarks>
        [NewSubtype("this")]
        public NDArray view(DType dtype = null)
            => ViewCore(dtype, subok: true);

        private NDArray ViewCore(DType dtype, bool subok)
        {
            if (dtype is null)
                return WrapStorageView(Storage.Alias(), subok);
            // numpy._core._internal._view_is_safe (NumPy 2.5): `if _is_view_safe_cast(oldtype, newtype): return`, else a dtype
            // that holds references (StringDType's hasobject) refuses the view. For StringDType the cast is a view only
            // between descriptors that SHARE AN ALLOCATOR (stringdtype_to_stringdtype_resolve_descriptors), i.e. through the
            // array's own descriptor object: an equal but separate instance (a fresh np.dtype("T"), StringDType()) is
            // refused, where NumPy 2.4 compared by equality. NumSharp keeps the allocator on the buffer and shares one
            // descriptor object among the arrays built from it (NumPy finalizes a new instance per array), so a view
            // through ANOTHER array's descriptor that is this same object is allowed here, where NumPy refuses it.
            if (Storage.IsVString || dtype.Meta is VStringDTypeMeta)
            {
                if (ReferenceEquals(dtype, this.dtype))
                    return WrapStorageView(Storage.Alias(), subok);
                throw new TypeError(ViewOfReferencesText);
            }
            // The descriptor route also takes a NON-NATIVE numeric descriptor ('>i4' on a little-endian host): NumPy reads the
            // bytes byte-swapped through it, and NumSharp stores every dtype natively, so AliasAsDescr runs NumPy's itemsize
            // checks and then refuses it with NotSupportedException, as it refuses a non-native string view. Its lane alone
            // (int32) used to give a native alias that read 258 where NumPy reads 33619968 (parity QA-38). A one-byte
            // descriptor is always native ('|').
            if (typecode is NPTypeCode.String or NPTypeCode.Void || dtype.Meta is StringDTypeMeta or VoidDTypeMeta || !dtype.isnative)
                return WrapStorageView(Storage.AliasAsDescr(dtype), subok);
            if (dtype.GetTypeCode() == Storage.TypeCode)
            {
                // The same lane: the view is an alias, and it takes the requested class when that is a lane-sharing one
                // (a.view(np.longdouble) of a float64 array is 'g', and the 'g' array's view(np.float64) is float64). The
                // alias is a new storage object, so labelling it leaves this array's dtype alone.
                var alias = Storage.Alias();
                if (dtype.Meta is DatetimeDTypeMeta)
                    alias.SetLaneDescr(dtype);
                else if (dtype.Meta is LegacyBuiltinDTypeMeta builtin && !ReferenceEquals(builtin, Storage.Descr?.Meta))
                    alias.SetLaneDescr(builtin.singleton);
                return WrapStorageView(alias, subok);
            }
            // AliasAs reinterprets bytes without conversion (like NumPy's view)
            var reinterpreted = Storage.AliasAs(dtype.GetTypeCode());
            reinterpreted.AdoptLaneSharingDescr(dtype);
            return WrapStorageView(reinterpreted, subok);
        }

        /// <summary>
        ///     NumPy's <c>a.view(type)</c> with one argument: an ARRAY CLASS (<c>typeof(NDArray)</c>,
        ///     <c>typeof(NDCharArray)</c>, <c>typeof(NDMatrix)</c>) is the <c>type</c> argument, any other CLR type is the
        ///     dtype it names (<c>a.view(typeof(float))</c>) — NumPy's rule that a type given as the dtype is the
        ///     <c>type</c> when it is an ndarray subclass.
        /// </summary>
        /// <param name="type">An array class, a CLR element type, or <c>null</c> (a view of the same class and dtype).</param>
        /// <returns>A view sharing this array's memory, of the class asked for; <see cref="NDArray"/> is its static type
        ///     (cast it to reach the class's members, no copy is made).</returns>
        /// <exception cref="ValueError">The class's finalize rule refuses this array's dtype
        ///     (<c>np.arange(3).view(typeof(NDCharArray))</c>: <c>Can only create a chararray from string data.</c>; a matrix
        ///     of more than two axes longer than 1), or one of NumPy's itemsize errors for a dtype.</exception>
        /// <exception cref="NotSupportedException">An array class with no NumPy counterpart (<c>NDArray&lt;T&gt;</c>), or a
        ///     CLR type that names no dtype.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html</remarks>
        public NDArray view(Type type)
        {
            if (type is null)
                return view((DType)null);
            return typeof(NDArray).IsAssignableFrom(type) ? view(null, type) : view((DType)type);
        }

        /// <summary>
        ///     NumPy's <c>a.view(dtype, type)</c>: a new view of this array as the array class <paramref name="type"/>, its
        ///     bytes read as <paramref name="dtype"/>. NumPy builds the subclass object with the CURRENT dtype — its
        ///     <c>__array_finalize__</c> sees that one — and changes the dtype afterwards, so
        ///     <c>s.view(np.int32, chararray)</c> of an <c>S4</c> array is an int32 chararray while
        ///     <c>np.arange(2).view("S8", chararray)</c> raises.
        /// </summary>
        /// <param name="dtype">The dtype to read the bytes as, or <c>null</c> to keep this array's.</param>
        /// <param name="type">The array class: <c>typeof(NDArray)</c> (a plain view, also of a chararray or a matrix),
        ///     <c>typeof(NDCharArray)</c> or <c>typeof(NDMatrix)</c>; <c>null</c> is the same as <see cref="view(DType)"/>.</param>
        /// <returns>A view sharing this array's memory, of the class asked for (the static type is <see cref="NDArray"/>).</returns>
        /// <exception cref="ValueError"><paramref name="type"/> is not an array class (NumPy's <c>Type must be a sub-type of
        ///     ndarray type</c>), the class's finalize rule refuses this array's CURRENT dtype, or one of NumPy's itemsize
        ///     errors for <paramref name="dtype"/>.</exception>
        /// <exception cref="IncorrectShapeException">A matrix view of more than two axes where one has extent 0.</exception>
        /// <exception cref="NotSupportedException">An array class with no NumPy counterpart (<c>NDArray&lt;T&gt;</c>).</exception>
        /// <exception cref="TypeError">A view to or from a <c>StringDType</c> descriptor that is not equal to this array's.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html</remarks>
        public NDArray view(DType dtype, Type type)
        {
            if (type is null)
                return view(dtype);
            // array_view's type argument: PyType_IsSubtype(type, &PyArray_Type), else this ValueError.
            if (!typeof(NDArray).IsAssignableFrom(type))
                throw new ValueError("Type must be a sub-type of ndarray type");
            if (type == typeof(NDArray))
                return this is NDMemmap or NDRecArray ? ViewCore(dtype, subok: false).MarkExplicitZeroDimArray() : view(dtype);
            if (type == typeof(NDMemmap))
            {
                if (this is NDMemmap)
                    return ViewCore(dtype, subok: true);
                using NDArray plain = ViewCore(dtype, subok: false);
                return new NDMemmap(plain.Storage, null);
            }
            if (type == typeof(NDCharArray))
            {
                // PyArray_View builds the subclass object over the CURRENT descriptor (chararray's __array_finalize__ reads
                // that one) and assigns the new dtype afterwards. The plain view's wrapper is released once the chararray
                // holds its own counted reference on the storage it takes over.
                NDCharArray.Finalize(this.dtype);
                using var plain = view(dtype);
                return NDCharArray.TakeOver(plain, this).MarkExplicitZeroDimArray();
            }
            if (type == typeof(NDMatrix))
            {
                // matrix's __array_finalize__ folds the shape onto two axes; the plain view's wrapper is released once the
                // matrix aliases its storage.
                using var plain = view(dtype);
                return NDMatrix.ViewOf(plain);
            }
            throw new NotSupportedException(
                $"view(type) supports the NumPy array classes NDArray (ndarray), NDCharArray (numpy.char.chararray) and NDMatrix " +
                $"(numpy.matrix); {type} has no NumPy counterpart. Use view<T>() or AsGeneric<T>() for a typed array.");
        }

        /// <summary>
        ///     New view of array with the same data.
        /// </summary>
        /// <param name="dtype">
        ///     Data-type descriptor of the returned view, e.g., float32 or int16. The default, None, results in the view having the same data-type as a.
        ///     This argument can also be specified as an ndarray sub-class, which then specifies the type of the returned object (this is equivalent to setting the type parameter).
        /// </param>
        /// <typeparam name="T">The element type the bytes are read as (the view's dtype).</typeparam>
        /// <returns>The typed view (shares memory with this array; keeps its buffer alive while it lives).</returns>
        /// <exception cref="ValueError">NumPy's itemsize errors: a 0-d array whose itemsize changes, a dtype of a different
        ///     size over a non-contiguous last axis, a smaller dtype that does not divide the old itemsize, or a larger dtype
        ///     that does not divide the last axis' byte length.</exception>
        /// <exception cref="InvalidOperationException">A view whose byte offset or outer byte stride is not a whole number of
        ///     new elements (NumSharp keeps strides in elements; NumPy, in bytes, allows it).</exception>
        /// <exception cref="TypeError">This array holds NEP 55 <c>StringDType</c> text (<c>Cannot change data-type for array of
        ///     references.</c>).</exception>
        /// <remarks>
        ///     https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html
        ///     <para>
        ///     Built as the typed array directly over the alias storage <see cref="view(DType)"/> would wrap: going through
        ///     <c>view(typeof(T)).AsGeneric&lt;T&gt;()</c> made a SECOND NDArray over that storage, leaving the first — a
        ///     counted reference on this array's buffer — to the finalizer.
        ///     </para>
        /// </remarks>
        public NDArray<T> view<T>() where T : unmanaged
            => Storage.IsVString
                // _view_is_safe: a StringDType buffer holds references; no numeric dtype may read its cells.
                ? throw new TypeError(ViewOfReferencesText)
                : new NDArray<T>(typecode == NPTypeCode.String
                // A string array's element width is its descriptor's, not a CLR type's: reinterpret by descriptor.
                ? Storage.AliasAsDescr(InfoOf<T>.NPTypeCode)
                : Storage.AliasAs(InfoOf<T>.NPTypeCode)) { TensorEngine = TensorEngine };

        #region Getters

        /// <summary>
        ///     Get all NDArray slices at that specific dimension.
        /// </summary>
        /// <param name="axis">Zero-based dimension index on which axis and forward of it to select data., e.g. dimensions=1, shape is (2,2,3,3), returned shape = 4 times of (3,3)</param>
        /// <remarks>Does not perform copy.</remarks>
        /// <example>
        /// <code>
        ///     var nd = np.arange(27).reshape(3,1,3,3);<br></br>
        ///     var ret = nd.GetNDArrays(1);<br></br>
        ///     Assert.IsTrue(ret.All(n=>n.Shape == new Shape(3,3));<br></br>
        ///     Assert.IsTrue(ret.Length == 3);<br></br><br></br>
        ///     var nd = np.arange(27).reshape(3,1,3,3);<br></br>
        ///     
        ///     var ret = nd.GetNDArrays(0);<br></br>
        ///     Assert.IsTrue(ret.All(n=>n.Shape == new Shape(1,3,3));<br></br>
        ///     Assert.IsTrue(ret.Length == 3);<br></br>
        /// </code>
        /// </example>
        [SuppressMessage("ReSharper", "LoopCanBeConvertedToQuery")]
        public NDArray[] GetNDArrays(int axis = 0)
        {
            axis += 1; //axis is 0-based, we need 1 based (aka count)
            if (axis <= 0 || axis > Shape.dimensions.Length)
                throw new ArgumentOutOfRangeException(nameof(axis));

            //get all the dimensions involved till the axis
            var dims = Storage.Shape.dimensions;
            long[] selectDimensions = new long[axis];
            for (int i = 0; i < axis; i++)
                selectDimensions[i] = dims[i];

            //compute len
            long len = 1;
            foreach (var i in selectDimensions)
                len = len * i;

            var ret = new NDArray[len];
            var iter = new ValueCoordinatesIncrementor(selectDimensions);
            var index = iter.Index; //heap the pointer to that array.
            for (long i = 0; i < ret.Length; i++)
            {
                ret[i] = new NDArray(Storage.GetData(index)) { TensorEngine = TensorEngine };
                iter.Next();
            }

            return ret;
        }

        /// <summary>
        ///     Gets the internal storage and converts it to <typeparamref name="T"/> if necessary.
        /// </summary>
        /// <typeparam name="T">The returned type.</typeparam>
        /// <returns>An array of type <typeparamref name="T"/></returns>
        public ArraySlice<T> GetData<T>() where T : unmanaged => Storage.GetData<T>();

        /// <summary>
        ///     Get reference to internal data storage
        /// </summary>
        /// <returns>reference to internal storage as System.Array</returns>
        public IArraySlice GetData() => Storage.GetData();

        /// <summary>
        ///     Gets a NDArray at the single element addressed by the coordinate
        ///     <paramref name="indices"/> (one index per axis).
        /// </summary>
        /// <param name="indices">The coordinates to the wanted value</param>
        /// <remarks>
        ///     Does not copy, returns a memory slice. This is the COORDINATE-ACCESS
        ///     replacement for the old <c>nd[new int[]{…}]</c> behavior: a raw
        ///     <c>int[]</c> as an index is now FANCY indexing (NumPy parity, selects
        ///     rows), so use <c>nd.GetData(coords)</c> for the former element access.
        /// </remarks>
        public NDArray GetData(int[] indices) => new NDArray(Storage.GetData(indices)) { TensorEngine = TensorEngine };

        /// <summary>
        ///     Gets a NDArray at the single element addressed by the coordinate
        ///     <paramref name="indices"/> (one index per axis).
        /// </summary>
        /// <param name="indices">The coordinates to the wanted value</param>
        /// <remarks>
        ///     Does not copy, returns a memory slice. This is the COORDINATE-ACCESS
        ///     replacement for the old <c>nd[new long[]{…}]</c> behavior: a raw
        ///     <c>long[]</c> as an index is now FANCY indexing (NumPy parity, selects
        ///     rows), so use <c>nd.GetData(coords)</c> for the former element access.
        /// </remarks>
        public NDArray GetData(long[] indices) => new NDArray(Storage.GetData(indices)) { TensorEngine = TensorEngine };

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="bool"/>: the stored value in a bool
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="bool"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public bool GetBoolean(int[] indices) => Storage.GetBoolean(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="byte"/>: the stored value in a
        ///     uint8 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="byte"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public byte GetByte(int[] indices) => Storage.GetByte(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="char"/>: the stored value in a char
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="char"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public char GetChar(int[] indices) => Storage.GetChar(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="decimal"/>: the stored value in a
        ///     decimal array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="decimal"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public decimal GetDecimal(int[] indices) => Storage.GetDecimal(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="double"/>: the stored value in a
        ///     float64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="double"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public double GetDouble(int[] indices) => Storage.GetDouble(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="short"/>: the stored value in a
        ///     int16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="short"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public short GetInt16(int[] indices) => Storage.GetInt16(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="int"/>: the stored value in a int32
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="int"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public int GetInt32(int[] indices) => Storage.GetInt32(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="long"/>: the stored value in a
        ///     int64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="long"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public long GetInt64(int[] indices) => Storage.GetInt64(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="float"/>: the stored value in a
        ///     float32 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="float"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public float GetSingle(int[] indices) => Storage.GetSingle(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="ushort"/>: the stored value in a
        ///     uint16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="ushort"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public ushort GetUInt16(int[] indices) => Storage.GetUInt16(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="uint"/>: the stored value in a
        ///     uint32 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="uint"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public uint GetUInt32(int[] indices) => Storage.GetUInt32(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="ulong"/>: the stored value in a
        ///     uint64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="ulong"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public ulong GetUInt64(int[] indices) => Storage.GetUInt64(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="sbyte"/>: the stored value in a
        ///     int8 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="sbyte"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public sbyte GetSByte(int[] indices) => Storage.GetSByte(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="Half"/>: the stored value in a
        ///     float16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="Half"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public Half GetHalf(int[] indices) => Storage.GetHalf(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="System.Numerics.Complex"/>: the
        ///     stored value in a complex128 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any
        ///     other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="System.Numerics.Complex"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public System.Numerics.Complex GetComplex(int[] indices) => Storage.GetComplex(indices);

        #region Typed Getters (long[] overloads for int64 indexing)

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="bool"/>: the stored value in a bool
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="bool"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public bool GetBoolean(params long[] indices) => Storage.GetBoolean(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="byte"/>: the stored value in a
        ///     uint8 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="byte"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public byte GetByte(params long[] indices) => Storage.GetByte(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="char"/>: the stored value in a char
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="char"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public char GetChar(params long[] indices) => Storage.GetChar(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="decimal"/>: the stored value in a
        ///     decimal array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="decimal"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public decimal GetDecimal(params long[] indices) => Storage.GetDecimal(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="double"/>: the stored value in a
        ///     float64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="double"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public double GetDouble(params long[] indices) => Storage.GetDouble(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="short"/>: the stored value in a
        ///     int16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="short"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public short GetInt16(params long[] indices) => Storage.GetInt16(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="int"/>: the stored value in a int32
        ///     array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="int"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public int GetInt32(params long[] indices) => Storage.GetInt32(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="long"/>: the stored value in a
        ///     int64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="long"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public long GetInt64(params long[] indices) => Storage.GetInt64(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="float"/>: the stored value in a
        ///     float32 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="float"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public float GetSingle(params long[] indices) => Storage.GetSingle(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="ushort"/>: the stored value in a
        ///     uint16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="ushort"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public ushort GetUInt16(params long[] indices) => Storage.GetUInt16(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="uint"/>: the stored value in a
        ///     uint32 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="uint"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public uint GetUInt32(params long[] indices) => Storage.GetUInt32(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="ulong"/>: the stored value in a
        ///     uint64 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="ulong"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public ulong GetUInt64(params long[] indices) => Storage.GetUInt64(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="sbyte"/>: the stored value in a
        ///     int8 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="sbyte"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public sbyte GetSByte(params long[] indices) => Storage.GetSByte(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="Half"/>: the stored value in a
        ///     float16 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any other
        ///     dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="Half"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public Half GetHalf(params long[] indices) => Storage.GetHalf(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as a <see cref="System.Numerics.Complex"/>: the
        ///     stored value in a complex128 array, NumPy's cast of it (the cast <c>astype</c> runs) in an array of any
        ///     other dtype.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as a <see cref="System.Numerics.Complex"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public System.Numerics.Complex GetComplex(params long[] indices) => Storage.GetComplex(indices);

        #endregion

        /// <summary>Reads the element at <paramref name="indices"/> boxed as the dtype's own CLR type (a text element
        ///     as its decoded C# value), after NumPy's coordinate check.</summary>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element, boxed.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public object GetValue(int[] indices) => Storage.GetValue(indices);

        /// <summary>Reads the element at <paramref name="indices"/> boxed as the dtype's own CLR type (a text element
        ///     as its decoded C# value), after NumPy's coordinate check.</summary>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element, boxed.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public object GetValue(params long[] indices) => Storage.GetValue(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as <typeparamref name="T"/>: the stored value for
        ///     the dtype's own type, NumPy's cast of it (the cast <c>astype</c> runs) for any other
        ///     <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The type to read the element as.</typeparam>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out read their first element.</param>
        /// <returns>The element as <typeparamref name="T"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public T GetValue<T>(int[] indices) where T : unmanaged => Storage.GetValue<T>(indices);

        /// <summary>Reads the element at <paramref name="indices"/> as <typeparamref name="T"/>: the stored value for
        ///     the dtype's own type, NumPy's cast of it (the cast <c>astype</c> runs) for any other
        ///     <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The type to read the element as.</typeparam>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out read their first element.</param>
        /// <returns>The element as <typeparamref name="T"/>.</returns>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is read).</exception>
        [MethodImpl(Inline)]
        public T GetValue<T>(params long[] indices) where T : unmanaged => Storage.GetValue<T>(indices);

        /// <summary>Reads the element at logical flat index <paramref name="index"/> boxed as the dtype's own CLR type,
        ///     after NumPy's flat-index check (<c>a.item(i)</c>).</summary>
        /// <param name="index">The flat index (C order); a negative one counts from the end of the array.</param>
        /// <returns>The element, boxed.</returns>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing
        ///     outside the array is read).</exception>
        [MethodImpl(Inline)]
        public object GetAtIndex(long index) => Storage.GetAtIndex(index);

        /// <summary>Reads the element at logical flat index <paramref name="index"/> as <typeparamref name="T"/>: the
        ///     stored value for the dtype's own type, NumPy's cast of it for any other
        ///     <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The type to read the element as.</typeparam>
        /// <param name="index">The flat index (C order); a negative one counts from the end of the array.</param>
        /// <returns>The element as <typeparamref name="T"/>.</returns>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing
        ///     outside the array is read).</exception>
        [MethodImpl(Inline)]
        public T GetAtIndex<T>(long index) where T : unmanaged => Storage.GetAtIndex<T>(index);

        #endregion

        #region Setters

        /// <summary>
        ///     Set a <see cref="IArraySlice"/> at given <see cref="indices"/>.
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The </param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(IArraySlice value, int[] indices)
        {
            Storage.SetData(value, indices);
        }

        /// <summary>
        ///     Set a <see cref="IArraySlice"/> at given <see cref="indices"/> (long version).
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The indices (long version)</param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(IArraySlice value, params long[] indices)
        {
            Storage.SetData(value, indices);
        }

        /// <summary>
        ///     Set a <see cref="NDArray"/> at given <see cref="indices"/>.
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The </param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(NDArray value, int[] indices)
        {
            Storage.SetData(value, indices);
        }

        /// <summary>
        ///     Set a <see cref="NDArray"/> at given <see cref="indices"/> (long version).
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The indices (long version)</param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(NDArray value, params long[] indices)
        {
            Storage.SetData(value, indices);
        }

        /// <summary>
        ///      Set a <see cref="NDArray"/>, <see cref="IArraySlice"/>, <see cref="Array"/> or a scalar value at given <see cref="indices"/>.
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The </param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(object value, int[] indices)
        {
            Storage.SetData(value, indices);
        }

        /// <summary>Stores one boxed element at <paramref name="indices"/>; the value must be the dtype's exact CLR
        ///     type (an unboxing, never a conversion; the generic overload converts), <c>null</c> is Python's
        ///     <c>None</c>.</summary>
        /// <param name="value">The element, boxed as the dtype's exact type, or <c>null</c>.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        public void SetValue(object value, int[] indices)
        {
            Storage.SetValue(value, indices);
        }

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is for the dtype's own type,
        ///     cast to the dtype with NumPy's cast (the cast <c>astype</c> runs) for any other
        ///     <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        public void SetValue<T>(T value, int[] indices) where T : unmanaged
        {
            Storage.SetValue<T>(value, indices);
        }

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is for the dtype's own type,
        ///     cast to the dtype with NumPy's cast (the cast <c>astype</c> runs) for any other
        ///     <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        public void SetValue<T>(T value, params long[] indices) where T : unmanaged
        {
            Storage.SetValue<T>(value, indices);
        }

        /// <summary>Stores one boxed element at <paramref name="indices"/>; the value must be the dtype's exact CLR
        ///     type (an unboxing, never a conversion; the generic overload converts), <c>null</c> is Python's
        ///     <c>None</c>.</summary>
        /// <param name="value">The element, boxed as the dtype's exact type, or <c>null</c>.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        public void SetValue(object value, params long[] indices)
        {
            Storage.SetValue(value, indices);
        }

        /// <summary>
        ///     Replaces this array's data buffer with <paramref name="values"/>, switching the storage dtype to
        ///     <paramref name="dtype"/> (casting <paramref name="values"/> first when their element type differs).
        ///     The shape is unchanged — keeping it consistent with the new buffer's length is the caller's job.
        /// </summary>
        /// <param name="values">The new data source (wrapped, not copied, unless a cast is needed).</param>
        /// <param name="dtype">The dtype this storage switches to and the type <paramref name="values"/> is cast to.</param>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> is null.</exception>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/> is not a NumSharp storage type.</exception>
        /// <remarks>This array's counted reference moves from the old buffer to the new one (see
        /// <see cref="MoveArcReference"/>) — the old buffer is freed if this array was its last owner.</remarks>
        // ReSharper disable once ParameterHidesMember
        public void ReplaceData(Array values, Type dtype)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(values, dtype);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Replaces this array's data buffer with <paramref name="values"/>, cast to this array's current
        ///     dtype when their element type differs. The shape is unchanged (an uninitialized array takes the
        ///     vector shape of <paramref name="values"/>).
        /// </summary>
        /// <param name="values">The new data source (wrapped, not copied, unless a cast is needed).</param>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> is null.</exception>
        /// <remarks>This array's counted reference moves from the old buffer to the new one (see
        /// <see cref="MoveArcReference"/>) — the old buffer is freed if this array was its last owner.</remarks>
        public void ReplaceData(Array values)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(values);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Makes this array share <paramref name="nd"/>'s data — its buffer, shape and dtype. A sliced
        ///     <paramref name="nd"/> contributes a contiguous COPY of its window instead.
        /// </summary>
        /// <param name="nd">The array whose data this array adopts.</param>
        /// <exception cref="ArgumentNullException"><paramref name="nd"/> is null.</exception>
        /// <exception cref="NotSupportedException"><paramref name="nd"/>'s dtype is not a NumSharp storage type.</exception>
        /// <remarks>
        ///     This array takes its OWN counted reference on the adopted buffer and releases the one it held on
        ///     its old buffer (<see cref="MoveArcReference"/>). Before that, the storage swap left the reference
        ///     on the old buffer — stranding it until a GC — while <see cref="Dispose"/> released a reference on
        ///     the adopted buffer that belonged to <paramref name="nd"/>'s owners: enough of those and the shared
        ///     buffer was freed under a live <paramref name="nd"/>.
        /// </remarks>
        public void ReplaceData(NDArray nd)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(nd);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Replaces this array's data buffer with <paramref name="values"/>, switching the storage dtype to
        ///     <paramref name="typeCode"/> (casting <paramref name="values"/> first when their element type differs).
        ///     The shape is unchanged.
        /// </summary>
        /// <param name="values">The new data source (wrapped, not copied, unless a cast is needed).</param>
        /// <param name="typeCode">The dtype this storage switches to.</param>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> is null.</exception>
        /// <exception cref="NotSupportedException"><paramref name="typeCode"/> is not a NumSharp storage type.</exception>
        /// <remarks>This array's counted reference moves from the old buffer to the new one (see
        /// <see cref="MoveArcReference"/>).</remarks>
        public void ReplaceData(Array values, NPTypeCode typeCode)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(values, typeCode);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Replaces this array's data buffer with the unmanaged slice <paramref name="values"/> (no copy),
        ///     switching the storage dtype to <paramref name="dtype"/>. The shape is unchanged.
        /// </summary>
        /// <param name="values">The new data source; this array takes a counted reference on it.</param>
        /// <param name="dtype">The dtype this storage switches to (must match the slice's element type).</param>
        /// <exception cref="InvalidCastException"><paramref name="values"/> is not a slice of <paramref name="dtype"/>.</exception>
        /// <remarks>This array's counted reference moves from the old buffer to <paramref name="values"/> (see
        /// <see cref="MoveArcReference"/>) — a bare slice (e.g. from <see cref="CloneData()"/>) is thereby owned
        /// by this array and freed with it.</remarks>
        public void ReplaceData(IArraySlice values, Type dtype)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(values, dtype);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Replaces this array's data buffer with the unmanaged slice <paramref name="values"/> (no copy) of
        ///     this array's current dtype. The shape is unchanged (an uninitialized array takes the slice's
        ///     vector shape).
        /// </summary>
        /// <param name="values">The new data source; this array takes a counted reference on it.</param>
        /// <exception cref="InvalidCastException"><paramref name="values"/> is not a slice of this array's dtype.</exception>
        /// <remarks>This array's counted reference moves from the old buffer to <paramref name="values"/> (see
        /// <see cref="MoveArcReference"/>).</remarks>
        public void ReplaceData(IArraySlice values)
        {
            var previous = Storage.InternalArray;
            Storage.ReplaceData(values);
            MoveArcReference(previous);
        }

        /// <summary>
        ///     Re-points this array's counted (ARC) reference after its storage swapped buffers: take one on the
        ///     NEW <c>Storage.InternalArray</c>, then release the one held on <paramref name="previous"/>.
        /// </summary>
        /// <remarks>
        ///     <para>Every array holds exactly one counted reference on <c>Storage.InternalArray</c> (taken at
        ///     construction, dropped by <see cref="Dispose"/>), so a storage-level buffer swap must move it, or
        ///     the old buffer stays referenced forever (a leak until the GC finalizes it) and Dispose releases a
        ///     reference on the new buffer this array never took (a use-after-free once that count reaches 0).</para>
        ///     <para>AddRef happens BEFORE the release so a swap onto the same block nets out without the count
        ///     ever touching zero. A disposed array holds no reference and is left alone. A bare
        ///     <see cref="IArraySlice"/> starts at zero references, so this array becomes its owner.</para>
        /// </remarks>
        /// <param name="previous">The buffer this array referenced before the swap (may be null for an
        /// uninitialized array).</param>
        private void MoveArcReference(IArraySlice previous)
        {
            if (IsDisposed)
                return;
            var current = Storage.InternalArray;
            current?.TryAddRef();
            previous?.Release();
        }

        /// <summary>Stores one boxed element at logical flat index <paramref name="index"/>; the value must be the
        ///     dtype's exact CLR type (an unboxing, never a conversion), <c>null</c> is Python's <c>None</c>.</summary>
        /// <param name="obj">The element, boxed as the dtype's exact type, or <c>null</c>.</param>
        /// <param name="index">The flat index (C order); a negative one counts from the end of the array.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing
        ///     outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetAtIndex(object obj, long index) => Storage.SetAtIndex(obj, index);

        /// <summary>Stores <paramref name="value"/> at logical flat index <paramref name="index"/>: as it is for the
        ///     dtype's own type, cast to the dtype with NumPy's cast for any other <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="index">The flat index (C order); a negative one counts from the end of the array.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing
        ///     outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetAtIndex<T>(T value, long index) where T : unmanaged => Storage.SetAtIndex(value, index);

	// %foreach supported_dtypes,supported_dtypes_lowercase%
        // /// <summary>
        // ///     Sets a #2 at specific coordinates.
        // /// </summary>
        // /// <param name="value">The values to assign</param>
        // /// <param name="indices">The coordinates to set <paramref name="value"/> at.</param>
        // [MethodImpl(Inline)]
        // public void Set#1(#2 value, int[] indices) => Storage.Set#1(value, indices);

    // %
        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a bool array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a bool
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetBoolean(bool value, int[] indices) => Storage.SetBoolean(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint8 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint8
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetByte(byte value, int[] indices) => Storage.SetByte(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt16(short value, int[] indices) => Storage.SetInt16(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt16(ushort value, int[] indices) => Storage.SetUInt16(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt32(int value, int[] indices) => Storage.SetInt32(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt32(int value, params long[] indices) => Storage.SetInt32(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt32(uint value, int[] indices) => Storage.SetUInt32(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt64(long value, int[] indices) => Storage.SetInt64(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt64(long value, params long[] indices) => Storage.SetInt64(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt64(ulong value, int[] indices) => Storage.SetUInt64(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a char array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a char
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetChar(char value, int[] indices) => Storage.SetChar(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDouble(double value, int[] indices) => Storage.SetDouble(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDouble(double value, params long[] indices) => Storage.SetDouble(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSingle(float value, int[] indices) => Storage.SetSingle(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a decimal array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a decimal
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDecimal(decimal value, int[] indices) => Storage.SetDecimal(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int8 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int8
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSByte(sbyte value, int[] indices) => Storage.SetSByte(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetHalf(Half value, int[] indices) => Storage.SetHalf(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a complex128 array, cast
        ///     to the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a complex128
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its
        ///     axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetComplex(System.Numerics.Complex value, int[] indices) => Storage.SetComplex(value, indices);

        #region Typed Setters (long[] overloads for int64 indexing)

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a bool array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a bool
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetBoolean(bool value, params long[] indices) => Storage.SetBoolean(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint8 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint8
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetByte(byte value, params long[] indices) => Storage.SetByte(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt16(short value, params long[] indices) => Storage.SetInt16(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt16(ushort value, params long[] indices) => Storage.SetUInt16(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt32(uint value, params long[] indices) => Storage.SetUInt32(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint64 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint64
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt64(ulong value, params long[] indices) => Storage.SetUInt64(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a char array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a char
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetChar(char value, params long[] indices) => Storage.SetChar(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float32 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float32
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSingle(float value, params long[] indices) => Storage.SetSingle(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a decimal array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a decimal
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDecimal(decimal value, params long[] indices) => Storage.SetDecimal(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int8 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int8
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSByte(sbyte value, params long[] indices) => Storage.SetSByte(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float16 array, cast to
        ///     the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float16
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetHalf(Half value, params long[] indices) => Storage.SetHalf(value, indices);

        /// <summary>Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a complex128 array, cast
        ///     to the array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a complex128
        ///     scalar).</summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the
        ///     end of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetComplex(System.Numerics.Complex value, params long[] indices) => Storage.SetComplex(value, indices);

        #endregion

        #endregion

        [NDBorrowed] // the debugger's view of an array it does not own
        private class NDArrayDebuggerProxy
        {
            private readonly NDArray NDArray;

            /// <summary>Initializes a new instance of the <see cref="T:System.Object"></see> class.</summary>
            public NDArrayDebuggerProxy(NDArray ndArray)
            {
                NDArray = ndArray;
            }

            /// <summary>Returns a string that represents the current object.</summary>
            /// <returns>A string that represents the current object.</returns>
            public override string ToString()
            {
                //TODO! make a truncuted to string.
                return NDArray.ToString(false);
            }
        }
    }
}
