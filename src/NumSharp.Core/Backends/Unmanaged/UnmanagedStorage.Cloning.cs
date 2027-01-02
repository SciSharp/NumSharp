using System;
using System.Globalization;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class UnmanagedStorage
    {
        #region Aliasing

        /// <summary>
        /// Creates an alias (view) of this storage that shares the same underlying memory.
        /// </summary>
        /// <returns>
        /// A new <see cref="UnmanagedStorage"/> that shares memory with this storage.
        /// The returned storage's <see cref="_baseStorage"/> points to the ultimate owner.
        /// </returns>
        /// <remarks>
        /// <para>
        /// <b>Memory Sharing:</b> The alias shares the same <see cref="InternalArray"/> and
        /// underlying memory. Modifications through the alias affect the original data.
        /// </para>
        /// <para>
        /// <b>Base Tracking:</b> Sets <c>_baseStorage</c> to chain to the ultimate owner:
        /// <list type="bullet">
        ///   <item>If this storage owns its data: <c>alias._baseStorage = this</c></item>
        ///   <item>If this storage is a view: <c>alias._baseStorage = this._baseStorage</c></item>
        /// </list>
        /// This ensures all views in a chain point to the original owner, not intermediate views.
        /// </para>
        /// </remarks>
        /// <seealso cref="Clone"/>
        public UnmanagedStorage Alias()
        {
            if (UsesByteStrides)
                return ByteStrideView(Descr, _shape);
            var r = new UnmanagedStorage();
            // A fresh view re-reports ALIGNED even when the source was setflags(align: false)-cleared:
            // NumPy recomputes alignment for every new array object from the data pointer, and NumSharp
            // data is always genuinely aligned — the cleared bit belongs to the source array alone.
            r._shape = (_shape._flags & (int)ArrayFlags.ALIGNED) == 0
                ? _shape.WithFlags(flagsToSet: ArrayFlags.ALIGNED)
                : _shape;
            r._typecode = _typecode;
            r._dtype = _dtype;
            r._descr = _descr; // a view shares its base's descriptor (parametric metadata travels with the alias)
            if (InternalArray != null)
                r.SetInternalArray(InternalArray);
            r.Count = _shape.size; //incase shape is sliced
            r._baseStorage = _baseStorage ?? this;
            r.OnReshaped(); // a view never owns its buffer (NumPy: base != NULL ⟹ !OWNDATA)
            r.Engine = Engine;
            return r;
        }

        /// <summary>
        /// Creates an alias (view) of this storage with a different shape.
        /// </summary>
        /// <param name="shape">The shape for the alias. Should be compatible with the storage size (not validated).</param>
        /// <returns>
        /// A new <see cref="UnmanagedStorage"/> that shares memory with this storage but has
        /// the specified shape. The returned storage's <see cref="_baseStorage"/> points to
        /// the ultimate owner.
        /// </returns>
        /// <remarks>
        /// <para>
        /// <b>Memory Sharing:</b> The alias shares the same <see cref="InternalArray"/> and
        /// underlying memory. Modifications through the alias affect the original data.
        /// </para>
        /// <para>
        /// <b>Shape Compatibility:</b> This method does NOT validate that the shape is
        /// compatible with the storage size. Use with caution.
        /// </para>
        /// <para>
        /// <b>Base Tracking:</b> Sets <c>_baseStorage</c> to chain to the ultimate owner.
        /// </para>
        /// </remarks>
        /// <seealso cref="Clone"/>
        public unsafe UnmanagedStorage Alias(Shape shape)
        {
            if (UsesByteStrides)
                return ByteStrideView(Descr, shape);
            var r = new UnmanagedStorage();
            r._typecode = _typecode;
            r._dtype = _dtype;
            r._descr = _descr; // a view shares its base's descriptor (parametric metadata travels with the alias)
            // Hot path: when this storage is already wired (InternalArray + Address
            // set), copy the IArraySlice surface and the typed-slice union directly
            // instead of routing through SetInternalArray's full 15-case typecode
            // dispatch. The union holds the single live lane, so one 64 B struct
            // assignment mirrors the parent's typed slice whatever the dtype.
            if (InternalArray != null)
            {
                r.InternalArray = InternalArray;
                r.Address = Address;
                r._slices = _slices;
            }

            // A view inherits writeability from what it aliases: any view of a read-only array (a
            // broadcast, or an 'r' memmap) must stay read-only — otherwise a write would reach read-only
            // memory (a hard segfault on memory-mapped read-only pages). The externally-built `shape` may
            // have defaulted WRITEABLE back to true (transpose, expand_dims, newaxis all pass one here).
            if (!_shape.IsWriteable && shape.IsWriteable)
                shape = shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);

            // The mirror half of NumPy's inherit-the-writeable-bit rule: a child carved from an
            // ALREADY-broadcast parent whose writeable was re-enabled (ndarray.setflags(write: true))
            // re-inherits that override — the child's computed False came from the broadcastness it
            // INHERITED, not from a fresh protection decision, and the user explicitly opted in on
            // the parent (probed 2.4.2: slice/step/T/squeeze of a setflags-writeable broadcast_to
            // all report writeable=True). A broadcast INTRODUCED over a non-broadcast parent keeps
            // the computed read-only default (np.broadcast_to additionally clears explicitly).
            else if (_shape.IsBroadcasted && _shape.IsWriteable && shape.IsBroadcasted && !shape.IsWriteable)
                shape = shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE);

            // ALIGNED is the opposite: a fresh view re-reports it even when the source (whose shape a
            // caller may pass verbatim, e.g. einsum's identity view) was setflags(align: false)-cleared —
            // NumPy recomputes alignment per new array object, and NumSharp data is always aligned.
            if ((shape._flags & (int)ArrayFlags.ALIGNED) == 0)
                shape = shape.WithFlags(flagsToSet: ArrayFlags.ALIGNED);

            r._shape = shape;
            r.Count = shape.size; //incase shape is sliced
            r._baseStorage = _baseStorage ?? this;
            r.OnReshaped(); // a view never owns its buffer (NumPy: base != NULL ⟹ !OWNDATA)
            r.Engine = Engine;
            return r;
        }


        /// <summary>
        /// Creates an alias (view) of this storage with a different shape (by reference).
        /// </summary>
        /// <param name="shape">The shape for the alias. Should be compatible with the storage size (not validated).</param>
        /// <returns>
        /// A new <see cref="UnmanagedStorage"/> that shares memory with this storage but has
        /// the specified shape. The returned storage's <see cref="_baseStorage"/> points to
        /// the ultimate owner.
        /// </returns>
        /// <remarks>
        /// <para>
        /// <b>Memory Sharing:</b> The alias shares the same <see cref="InternalArray"/> and
        /// underlying memory. Modifications through the alias affect the original data.
        /// </para>
        /// <para>
        /// <b>Shape Compatibility:</b> This method does NOT validate that the shape is
        /// compatible with the storage size. Use with caution.
        /// </para>
        /// <para>
        /// <b>Base Tracking:</b> Sets <c>_baseStorage</c> to chain to the ultimate owner.
        /// </para>
        /// </remarks>
        /// <seealso cref="Clone"/>
        public UnmanagedStorage Alias(ref Shape shape)
        {
            if (UsesByteStrides)
                return ByteStrideView(Descr, shape);
            var r = new UnmanagedStorage();
            // A view inherits writeability from what it aliases, and re-reports ALIGNED (see Alias(Shape));
            // the broadcast-writeable override re-inherits the same way (see Alias(Shape)).
            var aliasShape = (!_shape.IsWriteable && shape.IsWriteable)
                ? shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE)
                : (_shape.IsBroadcasted && _shape.IsWriteable && shape.IsBroadcasted && !shape.IsWriteable)
                    ? shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE)
                    : shape;
            if ((aliasShape._flags & (int)ArrayFlags.ALIGNED) == 0)
                aliasShape = aliasShape.WithFlags(flagsToSet: ArrayFlags.ALIGNED);
            r._shape = aliasShape;
            r._typecode = _typecode;
            r._dtype = _dtype;
            r._descr = _descr; // a view shares its base's descriptor (parametric metadata travels with the alias)
            if (InternalArray != null)
                r.SetInternalArray(InternalArray);
            r.Count = shape.size; //incase shape is sliced
            r._baseStorage = _baseStorage ?? this;
            r.OnReshaped(); // a view never owns its buffer (NumPy: base != NULL ⟹ !OWNDATA)
            r.Engine = Engine;
            return r;
        }

        /// <summary>
        ///     This storage with its leading axes beyond <paramref name="ndim"/> dropped: a view (no copy) over the same
        ///     elements, for an assignment whose source <see cref="Shape.AssignmentBroadcastStrides"/> validated with the
        ///     leading extent-1 axes stripped (the dropped axes then have extent 1, so no element is lost).
        /// </summary>
        /// <param name="ndim">The destination's rank (at most this storage's rank).</param>
        /// <returns>An alias of this storage's buffer over its trailing <paramref name="ndim"/> axes, with this storage's
        ///     offset and buffer size. No counted reference is taken: the caller's array keeps the buffer alive for the
        ///     copy that reads the alias.</returns>
        /// <remarks>The copy iterator (<see cref="NDIter.Copy(UnmanagedStorage, UnmanagedStorage)"/>) broadcasts a source of
        ///     at most the destination's rank, so a view assignment and <c>np.copyto</c> hand it this alias where NumPy's
        ///     <c>PyArray_AssignArray</c> skips the stripped axes.</remarks>
        internal UnmanagedStorage AliasWithoutLeadingAxes(int ndim)
        {
            long[] dims = _shape.dimensions, strides = _shape.strides;
            int skip = dims.Length - ndim;
            var nd = new long[ndim];
            var ns = new long[ndim];
            Array.Copy(dims, skip, nd, 0, ndim);
            Array.Copy(strides, skip, ns, 0, ndim);
            var shape = new Shape(nd, ns, _shape.offset, _shape.bufferSize);
            return Alias(ref shape);
        }

        /// <summary>
        /// Creates an alias (view) of this storage with a different dtype, reinterpreting bytes —
        /// the storage half of NumPy's <c>ndarray.view(dtype)</c>.
        /// </summary>
        /// <typeparam name="T">The new dtype to interpret the bytes as.</typeparam>
        /// <returns>
        /// A new <see cref="UnmanagedStorage"/> that shares memory with this storage but
        /// interprets the bytes as a different type. Shape is adjusted if type sizes differ.
        /// </returns>
        /// <remarks>
        /// <para>
        /// <b>Byte Reinterpretation:</b> This does NOT convert values. It reinterprets the raw
        /// bytes as a different type, like NumPy's view(). For example, viewing float64 as int64
        /// will show the IEEE 754 bit patterns, not converted values.
        /// </para>
        /// <para>
        /// <b>Same itemsize:</b> The dtype tag changes and the shape, strides and offset are kept
        /// verbatim, so ANY layout works (C/F-contiguous, sliced, strided, transposed, negative-stride,
        /// broadcast, 0-d). A read-only source (broadcast) stays read-only.
        /// </para>
        /// <para>
        /// <b>Different itemsize (NumPy 2.x rule):</b> only the LAST axis must be contiguous
        /// (byte-stride == old itemsize) — the whole array need NOT be C-contiguous. That last axis is
        /// resized by the size ratio while every outer axis keeps its byte stride, so
        /// <c>a[::2].view(...)</c> and other outer-strided/offset views are supported, matching NumPy.
        /// Read-only (broadcast) sources stay read-only.
        /// </para>
        /// </remarks>
        /// <exception cref="ValueError">
        /// NumPy's errors with NumPy's texts (<see cref="ReinterpretShape"/>): a 0-d array whose itemsize changes, a
        /// non-contiguous last axis, a smaller dtype that does not divide the old itemsize, a larger one that does not divide
        /// the last axis' byte length.
        /// </exception>
        /// <exception cref="InvalidOperationException">
        /// NumSharp stores strides/offset in ELEMENTS rather than bytes, so the rare strided+offset view whose byte
        /// offset/stride is not a whole multiple of the new itemsize is refused (NumPy, which carries a byte pointer,
        /// would allow it).
        /// </exception>
        public unsafe UnmanagedStorage AliasAs<T>() where T : unmanaged
        {
            if (_dtype == typeof(T))
                return Alias();

            int oldSize = DTypeSize;
            int newSize = sizeof(T);

            // Same itemsize: pure reinterpret. Keep dims/strides/offset (any layout — NumPy allows the
            // same-size view on non-contiguous / broadcast / negative-stride arrays), only the dtype tag
            // changes. The wrap spans the WHOLE backing slice so a strided view that drops elements still
            // addresses every in-bounds coordinate via Shape.offset + strides.
            if (oldSize == newSize)
                return WrapReinterpreted<T>(_shape, InternalArray.Count);

            // Different itemsize — NumPy 2.x view(dtype) rules (ReinterpretShape); the alias spans the whole backing
            // buffer in new-dtype units (floor: a trailing partial element is never addressed).
            var newShape = ReinterpretShape(oldSize, newSize, out long newBufferCount);
            return WrapReinterpreted<T>(newShape, newBufferCount);
        }

        /// <summary>
        ///     The shape of this storage's memory read as elements of <paramref name="newSize"/> bytes instead of
        ///     <paramref name="oldSize"/> — NumPy's <c>array_descr_set</c> (<c>numpy/_core/src/multiarray/getset.c</c>, the
        ///     <c>ndarray.dtype</c> setter behind <c>ndarray.view(dtype)</c>) for a CHANGED itemsize, with its checks in its
        ///     order: a 0-d array cannot change size; the LAST axis must be contiguous (an extent-1 or empty last axis always
        ///     is); a smaller element must divide the old one (an unsized <c>U0</c>/<c>S0</c> target, size 0, never does) and
        ///     multiplies the last axis by the ratio; a larger one must divide the last axis' byte length and divides it.
        ///     Every outer axis keeps its byte stride; the last axis gets stride one element.
        /// </summary>
        /// <param name="oldSize">The current element size in bytes.</param>
        /// <param name="newSize">The new element size in bytes (0 for an unsized string descriptor); not equal to
        ///     <paramref name="oldSize"/>.</param>
        /// <param name="newBufferCount">Receives the backing buffer's length in new elements (rounded down).</param>
        /// <returns>The reinterpreted shape, its strides and offset in NEW elements.</returns>
        /// <exception cref="ValueError">NumPy's texts: <c>Changing the dtype of a 0d array is only supported if the itemsize
        ///     is unchanged</c>; <c>To change to a dtype of a different size, the last axis must be contiguous</c>;
        ///     <c>When changing to a smaller dtype, its size must be a divisor of the size of original dtype</c>;
        ///     <c>When changing to a larger dtype, its size must be a divisor of the total size in bytes of the last axis of the
        ///     array.</c></exception>
        /// <exception cref="InvalidOperationException">The view's byte offset or an outer byte stride is not a whole number
        ///     of new elements. NumSharp stores strides and offsets in ELEMENTS, so such a view (an outer-strided view of
        ///     odd-sized string elements, say) cannot be represented; NumPy, which keeps bytes, allows it.</exception>
        private Shape ReinterpretShape(int oldSize, int newSize, out long newBufferCount)
        {
            var dims = _shape.dimensions;
            if (dims.Length == 0)
                throw new ValueError("Changing the dtype of a 0d array is only supported if the itemsize is unchanged");

            var oldStrides = _shape.strides; // element strides in the OLD dtype
            int last = dims.Length - 1;
            // "resize on last axis only": its byte stride must be the old itemsize (element stride 1), unless the
            // stride is never stepped (an extent-1 last axis) or nothing is addressed at all (an empty array).
            if (dims[last] != 1 && _shape.size != 0 && oldStrides[last] != 1)
                throw new ValueError("To change to a dtype of a different size, the last axis must be contiguous");

            long newLast;
            if (newSize < oldSize)
            {
                if (newSize == 0 || oldSize % newSize != 0)
                    throw new ValueError("When changing to a smaller dtype, its size must be a divisor of the size of original dtype");
                newLast = dims[last] * (oldSize / newSize);
            }
            else
            {
                long lastAxisBytes = dims[last] * oldSize;
                if (lastAxisBytes % newSize != 0)
                    throw new ValueError("When changing to a larger dtype, its size must be a divisor of the total size in bytes of the last axis of the array.");
                newLast = lastAxisBytes / newSize;
            }

            // Reinterpret the outer axes' byte strides and the base offset as new-dtype elements. NumSharp
            // stores these in ELEMENTS (NumPy in bytes), so a value that is not a whole multiple of the new
            // itemsize cannot be represented — refuse it (offset 0 and the common strided cases always divide).
            long byteOffset = _shape.offset * oldSize;
            if (byteOffset % newSize != 0)
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"This view starts {byteOffset} bytes into its buffer, which is not a whole number of {newSize}-byte elements: ") +
                    "NumSharp keeps offsets in elements, so it cannot reinterpret this view as the new dtype (copy it first).");

            var newDims = new long[dims.Length];
            var newStrides = new long[dims.Length];
            for (int i = 0; i < last; i++)
            {
                newDims[i] = dims[i];
                long outerByteStride = oldStrides[i] * oldSize;
                if (outerByteStride % newSize != 0)
                    throw new InvalidOperationException(
                        string.Create(CultureInfo.InvariantCulture, $"Axis {i} of this view steps {outerByteStride} bytes, which is not a whole number of {newSize}-byte elements: ") +
                        "NumSharp keeps strides in elements, so it cannot reinterpret this view as the new dtype (copy it first).");
                newStrides[i] = outerByteStride / newSize;
            }
            newDims[last] = newLast;
            newStrides[last] = 1;
            long newOffset = byteOffset / newSize;

            newBufferCount = InternalArray.BytesLength / newSize;
            return new Shape(newDims, newStrides, newOffset, newBufferCount);
        }

        /// <summary>
        /// Builds a byte-reinterpreting alias: a new storage of dtype <typeparamref name="T"/> over the
        /// SAME memory, carrying <paramref name="shape"/> (dims/strides/offset) and a non-owning slice of
        /// <paramref name="wrapCount"/> new-dtype elements whose reference counting forwards to this storage's
        /// block (<see cref="ArraySlice.WrapShared{T}"/>): an NDArray over the alias holds a counted reference on
        /// the owner's buffer, so disposing the owner while the alias lives does not free it (a plain wrap did —
        /// the alias then read the next same-size allocation). A read-only source stays read-only, and the
        /// ultimate owner is rooted through <c>_baseStorage</c> for the GC.
        /// </summary>
        private unsafe UnmanagedStorage WrapReinterpreted<T>(Shape shape, long wrapCount) where T : unmanaged
        {
            // A view inherits non-writeability: a view of a read-only array (broadcast, 'r' memmap) must
            // stay read-only. The freshly-built strided/same-size shape may have defaulted WRITEABLE back on.
            if (!_shape.IsWriteable && shape.IsWriteable)
                shape = shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);

            // ALIGNED re-reports on the fresh view (the same-itemsize path passes `_shape` verbatim, which
            // may carry a setflags(align: false) clear) — see Alias(Shape).
            if ((shape._flags & (int)ArrayFlags.ALIGNED) == 0)
                shape = shape.WithFlags(flagsToSet: ArrayFlags.ALIGNED);

            // The alias counts its references on THIS storage's block (WrapShared), so disposing the owner while the
            // reinterpreted view lives does not free the buffer under it.
            var newSlice = ArraySlice.WrapShared<T>(InternalArray.Address, wrapCount, InternalArray);
            var r = new UnmanagedStorage();
            r._shape = shape;
            r._typecode = InfoOf<T>.NPTypeCode;
            r._dtype = typeof(T);
            r.SetInternalArray(newSlice);
            r.Count = shape.size;
            r._baseStorage = _baseStorage ?? this;
            r.OnReshaped(); // a view never owns its buffer (NumPy: base != NULL ⟹ !OWNDATA)
            r.Engine = Engine;
            return r;
        }

        /// <summary>
        /// Creates an alias (view) of this storage with a different dtype, reinterpreting bytes.
        /// </summary>
        /// <param name="dtype">The new dtype to interpret the bytes as.</param>
        /// <returns>A view with reinterpreted bytes.</returns>
        public unsafe UnmanagedStorage AliasAs(Type dtype)
        {
            if (dtype == _dtype)
                return Alias();

            var typeCode = dtype.GetTypeCode();
            return AliasAs(typeCode);
        }

        /// <summary>
        /// Creates an alias (view) of this storage with a different dtype, reinterpreting bytes.
        /// </summary>
        /// <param name="typeCode">The new dtype to interpret the bytes as.</param>
        /// <returns>A view with reinterpreted bytes.</returns>
        public unsafe UnmanagedStorage AliasAs(NPTypeCode typeCode)
        {
            if (typeCode == _typecode)
                return Alias();

            // Type switch to call the generic version
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return AliasAs<bool>();
                case NPTypeCode.Byte: return AliasAs<byte>();
                case NPTypeCode.SByte: return AliasAs<sbyte>();
                case NPTypeCode.Int16: return AliasAs<short>();
                case NPTypeCode.UInt16: return AliasAs<ushort>();
                case NPTypeCode.Int32: return AliasAs<int>();
                case NPTypeCode.UInt32: return AliasAs<uint>();
                case NPTypeCode.Int64: return AliasAs<long>();
                case NPTypeCode.UInt64: return AliasAs<ulong>();
                case NPTypeCode.Char: return AliasAs<char>();
                case NPTypeCode.Half: return AliasAs<Half>();
                case NPTypeCode.Single: return AliasAs<float>();
                case NPTypeCode.Double: return AliasAs<double>();
                case NPTypeCode.Decimal: return AliasAs<decimal>();
                case NPTypeCode.Complex64: return AliasAs<Complex64>();
                case NPTypeCode.DateTime64: return AliasAs<DateTime64Value>();
                case NPTypeCode.TimeDelta64: return AliasAs<TimeDelta64Value>();
                case NPTypeCode.Complex: return AliasAs<System.Numerics.Complex>();
                default:
                    throw new NotSupportedException($"Type code {typeCode} is not supported.");
            }
        }

        /// <summary>
        ///     Creates a <see cref="double"/> (float64) VIEW onto one lane — real or imaginary — of a
        ///     <see cref="System.Numerics.Complex"/> storage, reproducing NumPy's <c>a.real</c> / <c>a.imag</c>:
        ///     a strided float64 view that SHARES memory (and writeability) with the Complex base.
        /// </summary>
        /// <param name="imaginary"><c>false</c> selects the real lane, <c>true</c> the imaginary lane.</param>
        /// <returns>
        ///     A float64 <see cref="UnmanagedStorage"/> aliasing this storage's chosen lane. Writes through
        ///     to the Complex base; the base's buffer is kept alive by the lane's counted reference on the base's
        ///     block (<see cref="ArraySlice.WrapShared{T}"/>) — disposing the base while the lane lives does not free
        ///     it — and the base object by <c>_baseStorage</c>.
        /// </returns>
        /// <remarks>
        ///     <para>
        ///     A <see cref="System.Numerics.Complex"/> is two consecutive float64s (real, then imaginary),
        ///     laid out exactly like NumPy's <c>complex128</c>. A lane is therefore a plain strided float64
        ///     view: every Complex element stride is doubled (a Complex spans two float64s) and the base
        ///     offset is doubled, plus one for the imaginary lane. This works for EVERY layout
        ///     (contiguous / F-contiguous / transposed / strided / negative-stride / sliced-offset /
        ///     broadcast), because it operates on the raw contiguous backing buffer and mirrors whatever
        ///     strides/offset the Complex shape carries — the same strided-lane read the FFT driver uses.
        ///     </para>
        ///     <para>
        ///     A lane of a read-only Complex (a broadcast view, or an <c>'r'</c> memmap) stays read-only.
        ///     </para>
        /// </remarks>
        /// <exception cref="InvalidOperationException">If this storage is not a Complex storage.</exception>
        public unsafe UnmanagedStorage AliasComplexLane(bool imaginary)
        {
            if (_typecode is not (NPTypeCode.Complex64 or NPTypeCode.Complex))
                throw new InvalidOperationException(
                    $"AliasComplexLane requires a Complex storage but got {_typecode}.");

            // The backing buffer has two real components per complex element.
            long laneCount = _shape.bufferSize * 2;
            NPTypeCode lane = _typecode == NPTypeCode.Complex64 ? NPTypeCode.Single : NPTypeCode.Double;

            // float64 element strides = Complex element strides * 2 (a Complex is two float64s wide).
            long[] cstr = _shape.strides;
            long[] dstr = new long[cstr.Length];
            for (int i = 0; i < cstr.Length; i++)
                dstr[i] = cstr[i] * 2;

            long laneOffset = _shape.offset * 2 + (imaginary ? 1 : 0);
            Shape laneShape = new Shape(_shape.dimensions, dstr, laneOffset, laneCount);

            // Inherit read-only-ness: a lane of a non-writeable Complex must not become writeable
            // (the internal Shape ctor defaults WRITEABLE on). Same guard as Alias(Shape).
            if (!_shape.IsWriteable && laneShape.IsWriteable)
                laneShape = laneShape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);

            // Non-owning float64 slice over the SAME memory.
            // Counted on the Complex owner's block (WrapShared): disposing the owner while the lane lives keeps the buffer.
            IArraySlice slice = ArraySlice.WrapShared(lane, InternalArray.Address, laneCount, InternalArray);

            UnmanagedStorage r = new UnmanagedStorage();
            r._shape = laneShape;
            r._typecode = lane;
            r._dtype = lane.AsType();
            r.SetInternalArray(slice);
            r.Count = laneShape.size; // logical element count (bufferSize may be larger for a sliced/broadcast view)
            r._baseStorage = _baseStorage ?? this;
            r.OnReshaped(); // a view never owns its buffer (NumPy: base != NULL ⟹ !OWNDATA)
            r.Engine = Engine;
            return r;
        }

        #endregion

        #region Casting

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype.
        /// </summary>
        /// <typeparam name="T">The dtype to convert to</typeparam>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Always copies, If dtype==typeof(T) then a <see cref="Clone"/> is returned.</remarks>
        public UnmanagedStorage Cast<T>() where T : unmanaged
        {
            if (_shape.IsEmpty)
                return new UnmanagedStorage(typeof(T)) { Engine = Engine };

            if (_dtype == typeof(T))
                return Clone();

            // SIMD copy-with-cast via NDIter (materializes logical element order for strided /
            // F-contiguous views and converts in a single pass). Was: CloneData().CastTo<T>().
            return CastViaIterator(InfoOf<T>.NPTypeCode);
        }

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype.
        /// </summary>
        /// <param name="typeCode">The dtype to convert to</param>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Always copies, If dtype==typeof(T) then a <see cref="Clone"/> is returned.</remarks>
        public UnmanagedStorage Cast(NPTypeCode typeCode)
        {
            if (_shape.IsEmpty)
                return new UnmanagedStorage(typeCode) { Engine = Engine };

            if (_typecode == typeCode)
                return Clone();

            // SIMD copy-with-cast via NDIter (materializes logical element order for strided /
            // F-contiguous views and converts in a single pass). Was: CloneData().CastTo(typeCode).
            return CastViaIterator(typeCode);
        }

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype.
        /// </summary>
        /// <param name="dtype">The dtype to convert to</param>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Always copies, If dtype==typeof(T) then a <see cref="Clone"/> is returned.</remarks>
        public UnmanagedStorage Cast(Type dtype)
        {
            return Cast(dtype.GetTypeCode());
        }

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype only if necessary.
        /// </summary>
        /// <typeparam name="T">The dtype to convert to</typeparam>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Copies only if dtypes does not match <typeparamref name="T"/></remarks>
        public UnmanagedStorage CastIfNecessary<T>() where T : unmanaged
        {
            if (_dtype == typeof(T))
                return this;

            if (_shape.IsEmpty)
                return new UnmanagedStorage(typeof(T)) { Engine = Engine };

            // SIMD copy-with-cast via NDIter (materializes logical element order for strided /
            // F-contiguous views and converts in a single pass). Was: CloneData().CastTo<T>().
            return CastViaIterator(InfoOf<T>.NPTypeCode);
        }

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype only if necessary
        /// </summary>
        /// <param name="typeCode">The dtype to convert to</param>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Copies only if dtypes does not match <paramref name="typeCode"/></remarks>
        public UnmanagedStorage CastIfNecessary(NPTypeCode typeCode)
        {
            if (_typecode == typeCode)
                return this;

            if (_shape.IsEmpty)
                return new UnmanagedStorage(typeCode) { Engine = Engine };

            // SIMD copy-with-cast via NDIter (materializes logical element order for strided /
            // F-contiguous views and converts in a single pass). Was: CloneData().CastTo(typeCode).
            return CastViaIterator(typeCode);
        }

        /// <summary>
        ///     Return a casted <see cref="UnmanagedStorage"/> to a specific dtype.
        /// </summary>
        /// <param name="dtype">The dtype to convert to</param>
        /// <returns>A copy of this <see cref="UnmanagedStorage"/> casted to a specific dtype.</returns>
        /// <remarks>Copies only if dtypes does not match <paramref name="typeCode"/></remarks>
        public UnmanagedStorage CastIfNecessary(Type dtype)
        {
            return CastIfNecessary(dtype.GetTypeCode());
        }

        /// <summary>
        ///     SIMD cast of this storage's logical data to <paramref name="typeCode"/> through the
        ///     unified <see cref="NDIter.Copy(UnmanagedStorage, UnmanagedStorage)"/> core, into a
        ///     fresh C-contiguous storage of the same logical dimensions. Replaces the legacy
        ///     per-element <c>CloneData().CastTo</c> scalar loop (same NumPy-faithful values, now
        ///     vectorized and materialized + cast in a single pass). Preserves <see cref="Engine"/>.
        /// </summary>
        private UnmanagedStorage CastViaIterator(NPTypeCode typeCode)
        {
            Shape outShape = _shape.NDim == 0
                ? Shape.NewScalar()
                : new Shape(_shape.dimensions, 'C', copy: false);

            var dst = new UnmanagedStorage(ArraySlice.Allocate(typeCode, outShape.size, false), outShape) { Engine = Engine };
            NDIter.Copy(dst, this);
            return dst;
        }

        /// <summary>
        ///     SIMD cast of a contiguous 1-D <paramref name="value"/> slice to <paramref name="typeCode"/>
        ///     through <see cref="NDIter.Copy(UnmanagedStorage, UnmanagedStorage)"/>. Replaces the legacy
        ///     scalar <c>IMemoryBlock.CastTo</c> loop at the slice level (indexed-assignment cast, typed
        ///     extraction). Returns a fresh owning slice of <paramref name="typeCode"/>.
        /// </summary>
        private static IArraySlice CastSliceViaIterator(IArraySlice value, NPTypeCode typeCode)
        {
            var src = new UnmanagedStorage(value, Shape.Vector(value.Count));
            var dst = new UnmanagedStorage(ArraySlice.Allocate(typeCode, value.Count, false), Shape.Vector(value.Count));
            NDIter.Copy(dst, src);
            return dst.InternalArray;
        }

        #endregion

        #region Cloning

        /// <summary>
        ///     Clone internal storage and return an owning <see cref="IArraySlice"/>
        ///     sized to <c>_shape.size</c> (NOT <c>InternalArray.Count</c>).
        /// </summary>
        /// <returns>
        ///     A freshly-allocated <see cref="IArraySlice"/> whose
        ///     <c>Count == _shape.size</c>. For contiguous shapes the
        ///     elements come from <c>InternalArray[_shape.offset.._shape.offset + _shape.size)</c>
        ///     via <see cref="IArraySlice.Slice(long, long)"/> + Clone; for strided /
        ///     broadcast / transposed shapes they are materialised via <see cref="NDIter.Copy"/>.
        /// </returns>
        /// <remarks>
        ///     Subtle: the C-contig branch must <b>always</b> slice to
        ///     <c>_shape.size</c> when <c>_shape.bufferSize &gt; _shape.size</c>,
        ///     even when <c>offset == 0</c>. A 1-D slice like
        ///     <c>arr[0:4]</c> on a 5-element source has offset 0 yet covers
        ///     only the first 4 elements; a previous version unconditionally
        ///     cloned the entire <c>InternalArray</c> in the <c>offset == 0</c>
        ///     branch, then handed the 5-element clone to <see cref="UnmanagedStorage(IArraySlice, Shape)"/>
        ///     paired with a (4,) shape, tripping
        ///     <see cref="IncorrectShapeException"/>.
        /// </remarks>
        public IArraySlice CloneData()
        {
            // An empty array (any dim == 0) has no elements to copy — return a fresh zero-length
            // buffer of this dtype. This MUST precede the contiguous branch: an empty slice keeps
            // its parent's offset while its own backing IArraySlice.Count has already collapsed to
            // 0, so InternalArray.Slice(offset, 0) below would trip start > Count == 0 and throw
            // (e.g. arr["1:,1:,1:1"].flatten()). NumPy's flatten / ravel / copy of an empty array
            // all yield an empty array.
            if (_shape.size == 0)
                return AllocateLike(0L, false); // a string lane keeps its descriptor (width) on the empty buffer

            // Contiguous shapes can copy directly from memory.
            // Must account for offset AND the size-vs-buffer mismatch — slice
            // to exactly _shape.size starting at _shape.offset so the cloned
            // IArraySlice matches the shape we'll pair it with downstream.
            if (_shape.IsContiguous)
            {
                if (_shape.offset == 0 && _shape.size == InternalArray.Count)
                    return InternalArray.Clone();
                return InternalArray.Slice(_shape.offset, _shape.size).Clone();
            }

            if (_shape.IsScalar && _typecode is not (NPTypeCode.String or NPTypeCode.Void))
                return ArraySlice.Scalar(GetValue(0), _typecode);

            // Scalar-broadcast (all strides 0): every element is the SAME single source value, so
            // materialize with a fast typed fill (1-byte -> InitBlock/memset, wider -> SIMD fill via
            // UnmanagedMemoryBlock<T>.Fill) instead of the general per-element NDIter.Copy walk.
            // Proven 6-8x for the same-type broadcast clone (bcast u8->u8 4M: 0.83->5.69x).
            // Bit-identical (same value in every slot).
            // (A string element is not re-encoded from its decoded value: the general path below copies its raw bytes.)
            if (_shape.IsScalarBroadcast && _typecode is not (NPTypeCode.String or NPTypeCode.Void))
                return ArraySlice.Allocate(InternalArray.TypeCode, _shape.size, GetValue(0));

            //Linear copy of all the sliced items (non-contiguous: broadcast, stepped, transposed).
            var ret = AllocateLike(_shape.size, false);
            var dst = new UnmanagedStorage(ret, _shape.Clean());
            NDIter.Copy(dst, this);

            return ret;
        }

        /// <summary>
        ///     Get all elements from cloned storage as <see cref="ArraySlice{T}"/> and cast if necessary.
        /// </summary>
        /// <typeparam name="T">cloned storgae dtype</typeparam>
        /// <returns>reference to cloned storage and casted (if necessary) as <see cref="ArraySlice{T}"/></returns>
        public ArraySlice<T> CloneData<T>() where T : unmanaged
        {
            if (_typecode == InfoOf<T>.NPTypeCode)
                return (ArraySlice<T>)CloneData();

            // SIMD materialize-and-cast in a single NDIter pass. Was: CloneData() (materialize)
            // followed by the scalar CastTo<T> loop — two passes over the data.
            return (ArraySlice<T>)CastViaIterator(InfoOf<T>.NPTypeCode).InternalArray;
        }

        /// <summary>
        ///     Perform a complete copy of this <see cref="UnmanagedStorage"/> and <see cref="InternalArray"/>.
        /// </summary>
        /// <remarks>If shape is sliced, discards any slicing properties but copies only the sliced data</remarks>
        public UnmanagedStorage Clone()
        {
            if (InternalArray == null)
                return new UnmanagedStorage(_typecode) { Engine = Engine };

            // The clone is a new storage built from the data's lane, so it would report the lane's own class: a
            // lane-sharing descriptor (longdouble, Windows' intc) is carried over explicitly, as NumPy's copy keeps the dtype.
            var clone = CanCloneRawLayout()
                ? new UnmanagedStorage(InternalArray.Clone(), new Shape(_shape)) { Engine = Engine }
                : new UnmanagedStorage(CloneData(), _shape.Clone(true, true, true)) { Engine = Engine };
            clone.AdoptLaneSharingDescr(_descr);
            return clone;
        }

        private bool CanCloneRawLayout()
        {
            if (_shape.IsEmpty || _shape.IsBroadcasted || _shape.offset != 0)
                return false;

            if (_shape.bufferSize > 0 && _shape.bufferSize != _shape.size)
                return false;

            return _shape.IsContiguous || _shape.IsFContiguous;
        }

        object ICloneable.Clone() => Clone();

        #endregion
    }
}
