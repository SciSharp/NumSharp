using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class UnmanagedStorage
    {
        #region Setters

        /// <summary>
        ///     Throws if the underlying shape is not writeable (e.g., broadcast arrays).
        ///     NumPy raises: ValueError: assignment destination is read-only
        /// </summary>
        [MethodImpl(Inline)]
        private void ThrowIfNotWriteable()
        {
            NumSharpException.ThrowIfNotWriteable(_shape);
        }

        /// <summary>
        ///     Performs a set of index without calling <see cref="Shape.TransformOffset(long)"/>.
        /// </summary>
        public void SetAtIndexUnsafe(object value, long index)
        {
            InternalArray.SetIndex(index, value);
        }

        /// <summary>
        ///     Performs a set of index without calling <see cref="Shape.TransformOffset(long)"/>.
        /// </summary>
        public void SetAtIndexUnsafe<T>(T value, long index) where T : unmanaged
        {
            Debug.Assert(typeof(T) == _dtype, $"SetAtIndexUnsafe<{typeof(T).Name}> called on {_dtype.Name} array.");
            unsafe
            {
                *((T*)Address + index) = value;
            }
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at logical flat index <paramref name="index"/> (C order): as it is for the
        ///     dtype's own type, cast to the dtype with NumPy's cast for any other <typeparamref name="T"/>.
        /// </summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="index">The flat index; a negative one counts from the end of the array.</param>
        /// <exception cref="ValueError">The storage is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing is
        ///     written).</exception>
        /// <exception cref="NotSupportedException">The storage has no element type.</exception>
        /// <remarks>
        ///     Before parity QA-12 / QA-33 this stored <c>sizeof(T)</c> raw bytes at an unchecked offset: a double into a
        ///     float32 array overwrote two elements, and its last element four bytes past the buffer, in Release.
        /// </remarks>
        public unsafe void SetAtIndex<T>(T value, long index) where T : unmanaged
        {
            ThrowIfNotWriteable();
            WriteAs(value, FlatStorageOffset(index));
        }

        /// <summary>
        ///     Writes one boxed element at a logical flat index (resolved through the shape's strides and offset). The
        ///     value must be the dtype's exact CLR type — an explicit unboxing, never a conversion — except <c>null</c>,
        ///     which is Python's <c>None</c> and stores what NumPy's setitem stores for it.
        /// </summary>
        /// <param name="value">The element, boxed as this storage's exact type; <c>null</c> is <c>None</c> (NaN for a float
        ///     dtype, <c>nan+nanj</c> for complex, <c>False</c> for bool, <c>'None'</c> or a <c>StringDType</c> NA object for
        ///     text).</param>
        /// <param name="index">The logical flat index (C order); a negative one counts from the end of the array.</param>
        /// <exception cref="ValueError">The storage is read-only (<c>assignment destination is read-only</c>), or <c>None</c>
        ///     into a <c>StringDType(coerce=False)</c> storage.</exception>
        /// <exception cref="TypeError"><c>None</c> into an integer or <c>decimal</c> storage (Python's <c>int(None)</c>).</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError"><paramref name="index"/> is outside the array (NumPy's item texts; nothing is
        ///     written).</exception>
        public unsafe void SetAtIndex(object value, long index)
        {
            ThrowIfNotWriteable();
            StoreBoxedAt(value, FlatStorageOffset(index));
        }

        /// <summary>
        ///     Stores one boxed element at a resolved storage offset: the shared tail of the boxed setters. The value must
        ///     be the dtype's exact CLR type — an explicit unboxing, never a conversion — except <c>null</c>, which is
        ///     Python's <c>None</c> and stores what NumPy's setitem stores for it.
        /// </summary>
        /// <param name="value">The element, boxed as this storage's exact type, or <c>null</c> for <c>None</c>.</param>
        /// <param name="off">The element's offset in the buffer, already checked by the caller.</param>
        /// <exception cref="ValueError"><c>None</c> into a <c>StringDType(coerce=False)</c> storage.</exception>
        /// <exception cref="TypeError"><c>None</c> into an integer or <c>decimal</c> storage (Python's <c>int(None)</c>).</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="NotSupportedException">The storage has no element type.</exception>
        private unsafe void StoreBoxedAt(object value, long off)
        {
            if (UsesByteStrides)
            {
                Descr.Meta.setitem(Descr, value, _address + off, _buffer);
                return;
            }
            if (_typecode == NPTypeCode.Void)
            {
                InternalArray.SetIndex(off, value);
                return;
            }
            // None into a number: its setitem value (ReductionInitial.PackNone), boxed as the exact type the switch below
            // unboxes. A text storage stores None through its own setitem (WriteElement's str(None), StringDType's NA rules).
            if (value is null && _typecode != NPTypeCode.String)
                value = ReductionInitial.BoxNone(_typecode);
            switch (_typecode)
            {
                //Since it is a single assignment, we do not use 'as' casting but rather explicit casting that'll also type-check.
                case NPTypeCode.Boolean:
                    *((bool*)Address + off) = (bool)value;
                    return;
                case NPTypeCode.SByte:
                    *((sbyte*)Address + off) = (sbyte)value;
                    return;
                case NPTypeCode.Byte:
                    *((byte*)Address + off) = (byte)value;
                    return;
                case NPTypeCode.Int16:
                    *((short*)Address + off) = (short)value;
                    return;
                case NPTypeCode.UInt16:
                    *((ushort*)Address + off) = (ushort)value;
                    return;
                case NPTypeCode.Int32:
                    *((int*)Address + off) = (int)value;
                    return;
                case NPTypeCode.UInt32:
                    *((uint*)Address + off) = (uint)value;
                    return;
                case NPTypeCode.Int64:
                    *((long*)Address + off) = (long)value;
                    return;
                case NPTypeCode.UInt64:
                    *((ulong*)Address + off) = (ulong)value;
                    return;
                case NPTypeCode.Char:
                    *((char*)Address + off) = (char)value;
                    return;
                case NPTypeCode.Half:
                    *((Half*)Address + off) = (Half)value;
                    return;
                case NPTypeCode.Double:
                    *((double*)Address + off) = (double)value;
                    return;
                case NPTypeCode.Single:
                    *((float*)Address + off) = (float)value;
                    return;
                case NPTypeCode.Decimal:
                    *((decimal*)Address + off) = (decimal)value;
                    return;
                case NPTypeCode.Complex64:
                    *((Complex64*)Address + off) = (Complex64)value;
                    return;
                case NPTypeCode.DateTime64:
                    *((DateTime64Value*)Address + off) = (DateTime64Value)value;
                    return;
                case NPTypeCode.TimeDelta64:
                    *((TimeDelta64Value*)Address + off) = (TimeDelta64Value)value;
                    return;
                case NPTypeCode.Complex:
                    *((System.Numerics.Complex*)Address + off) = (System.Numerics.Complex)value;
                    return;
                case NPTypeCode.String:
                    // NumPy's STRING_setitem / UNICODE_setitem (encode, truncate to the width, NUL-pad) or stringdtype_setitem
                    // (the NA object, or the value's str() packed into the cell) — whichever layout the slice holds.
                    InternalArray.SetIndex(off, value);
                    return;
                default:
                    throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is for the dtype's own type, cast to the
        ///     dtype with NumPy's cast (the cast <c>astype</c> runs) for any other <typeparamref name="T"/> — NumPy's
        ///     setitem of a scalar of another type.
        /// </summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The storage is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's texts;
        ///     nothing is written).</exception>
        /// <exception cref="NotSupportedException">The storage has no element type.</exception>
        /// <remarks>
        ///     Does not change the storage's dtype. Before parity QA-12 / QA-33 this stored <c>sizeof(T)</c> raw bytes at an
        ///     unchecked offset (a <c>Debug.Assert</c> was the only type test): <c>SetValue(2.5, 0)</c> on a float32 array
        ///     gave <c>[0, 2.0625, …]</c>, the last element wrote past the buffer, and a wrong coordinate wrote into another
        ///     row or outside the array, in Release.
        /// </remarks>
        public unsafe void SetValue<T>(T value, int[] indices) where T : unmanaged
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is for the dtype's own type, cast to the
        ///     dtype with NumPy's cast (the cast <c>astype</c> runs) for any other <typeparamref name="T"/> — NumPy's
        ///     setitem of a scalar of another type.
        /// </summary>
        /// <typeparam name="T">The value's type.</typeparam>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the end
        ///     of its axis, and axes left out address their first element.</param>
        /// <exception cref="ValueError">The storage is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's texts;
        ///     nothing is written).</exception>
        /// <exception cref="NotSupportedException">The storage has no element type.</exception>
        /// <remarks>See <see cref="SetValue{T}(T, int[])"/>.</remarks>
        public unsafe void SetValue<T>(T value, params long[] indices) where T : unmanaged
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores one boxed element at <paramref name="indices"/>. The value must be the dtype's exact CLR type — an
        ///     explicit unboxing, never a conversion — except <c>null</c>, which is Python's <c>None</c> and stores what
        ///     NumPy's setitem stores for it.
        /// </summary>
        /// <param name="value">The element, boxed as this storage's exact type; <c>null</c> is <c>None</c> (NaN for a float
        ///     dtype, <c>nan+nanj</c> for complex, <c>False</c> for bool, <c>'None'</c> or a <c>StringDType</c> NA object for
        ///     text).</param>
        /// <param name="indices">One coordinate per leading axis; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <remarks>Does not change the storage's dtype. The generic <see cref="SetValue{T}(T, int[])"/> converts a value of
        ///     another type; this boxed form does not.</remarks>
        /// <exception cref="ValueError">The storage is read-only, or <c>None</c> into a <c>StringDType(coerce=False)</c>
        ///     storage.</exception>
        /// <exception cref="TypeError"><c>None</c> (a null <paramref name="value"/>) into an integer or <c>decimal</c>
        ///     storage; a float storage stores NaN, complex <c>nan+nanj</c>, bool <c>False</c>.</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's texts;
        ///     nothing is written).</exception>
        public unsafe void SetValue(object value, int[] indices)
        {
            ThrowIfNotWriteable();
            StoreBoxedAt(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores one boxed element at <paramref name="indices"/>. The value must be the dtype's exact CLR type — an
        ///     explicit unboxing, never a conversion — except <c>null</c>, which is Python's <c>None</c> and stores what
        ///     NumPy's setitem stores for it.
        /// </summary>
        /// <param name="value">The element, boxed as this storage's exact type; <c>null</c> is <c>None</c> (NaN for a float
        ///     dtype, <c>nan+nanj</c> for complex, <c>False</c> for bool, <c>'None'</c> or a <c>StringDType</c> NA object for
        ///     text).</param>
        /// <param name="indices">One coordinate per leading axis (long version); a negative coordinate counts from the end
        ///     of its axis, and axes left out address their first element.</param>
        /// <remarks>Does not change the storage's dtype. The generic <see cref="SetValue{T}(T, long[])"/> converts a value of
        ///     another type; this boxed form does not.</remarks>
        /// <exception cref="ValueError">The storage is read-only, or <c>None</c> into a <c>StringDType(coerce=False)</c>
        ///     storage.</exception>
        /// <exception cref="TypeError"><c>None</c> (a null <paramref name="value"/>) into an integer or <c>decimal</c>
        ///     storage; a float storage stores NaN, complex <c>nan+nanj</c>, bool <c>False</c>.</exception>
        /// <exception cref="InvalidCastException">A non-null value that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's texts;
        ///     nothing is written).</exception>
        public unsafe void SetValue(object value, params long[] indices)
        {
            ThrowIfNotWriteable();
            StoreBoxedAt(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Sets the element or sub-array at <paramref name="indices"/> from <paramref name="value"/>: an array-like
        ///     value goes through <see cref="SetData(NDArray, int[])"/>, a boxed scalar is stored at the element the
        ///     coordinates address.
        /// </summary>
        /// <param name="value">An <see cref="NDArray"/>, an <see cref="IArraySlice"/>, a C# array, a boxed scalar of the
        ///     dtype's exact CLR type, or <c>null</c> — Python's <c>None</c>.</param>
        /// <param name="indices">The leading coordinates; a negative coordinate counts from the end of its axis.</param>
        /// <remarks>
        ///     Does not change the storage's dtype. A boxed scalar is unboxed as the dtype's exact type, never converted
        ///     (see <see cref="SetValue(object, int[])"/>).
        /// </remarks>
        /// <exception cref="ValueError">The storage is read-only, or <c>None</c> into a <c>StringDType(coerce=False)</c>
        ///     storage.</exception>
        /// <exception cref="TypeError"><c>None</c> (a null <paramref name="value"/>) into an integer or <c>decimal</c>
        ///     storage, raised after the coordinates' bounds check (<see cref="SetData(NDArray, int[])"/>).</exception>
        /// <exception cref="InvalidCastException">A boxed scalar that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing is written).</exception>
        public void SetData(object value, int[] indices)
        {
            ThrowIfNotWriteable();
            // A text scalar into a string storage is NumPy's setitem of a str / bytes / None: encode, truncate, broadcast.
            if (_typecode == NPTypeCode.String && TrySetTextScalar(value, indices))
                return;
            switch (value)
            {
                case null:
                    // Python's None: the NDArray overload checks the coordinates first, then stores None's setitem value.
                    SetData((NDArray)null, indices);
                    return;
                case NDArray nd:
                    SetData(nd, indices);
                    return;
                case IArraySlice arr:
                    SetData(arr, indices);
                    return;
                case Array array:
                    SetData((NDArray)array, indices);
                    return;
                default:
                    // A scalar: stored at the element the coordinates address (checked like the other element members).
                    // The storage OFFSET goes straight to the store; it used to go through SetAtIndex, which reads its
                    // argument as a logical flat index and transformed it a second time (a wrong element for a view).
                    StoreBoxedAt(value, _shape.GetOffsetChecked(indices));
                    break;
            }
        }

        /// <summary>
        ///     Set a <see cref="NDArray"/> at given <paramref name="indices"/>.
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The </param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted:
        ///     an array is CAST (NumPy's unsafe assignment cast), a C# literal (<see cref="NDArray.WasPythonLiteral"/>) is
        ///     PACKED as the Python scalar it stands for (<see cref="NDArray.PackForStore"/>).
        /// </remarks>
        /// <exception cref="OverflowError">A C# literal out of this dtype's range (NumPy's OverflowError texts).</exception>
        /// <exception cref="ValueError">A float NaN literal into an integer dtype, a sequence into one element, or a value
        ///     that does not broadcast to the selection.</exception>
        /// <exception cref="TypeError">A complex literal into a real dtype; <c>None</c> (a null <paramref name="value"/>)
        ///     into an integer or <c>decimal</c> storage — Python's <c>int(None)</c> text, raised after the coordinates'
        ///     bounds check (<c>a[10] = None</c> on a 4-element array is NumPy's IndexError) and for an empty selection too.
        ///     A null is Python's <c>None</c> everywhere: a float storage stores NaN (NumPy's positive <c>NPY_NAN</c>), complex
        ///     <c>nan+nanj</c>, bool <c>False</c>, a NEP 55 <c>StringDType</c> storage its NA object or <c>'None'</c>, and a
        ///     fixed-width text storage <c>'None'</c>, truncated to its width.</exception>
        /// <exception cref="ValueError"><c>None</c> into a <c>StringDType(coerce=False)</c> storage.</exception>
        public void SetData(NDArray value, int[] indices)
        {
            ThrowIfNotWriteable();
            // A null value is Python's None. A fixed-width text element stores its str() — STRING_setitem / UNICODE_setitem
            // take any object by its str(), so 'None', truncated to the width (TrySetTextScalar packs it into a 0-d array of
            // this class and re-enters with it, where the coordinates are checked). StringDType's setitem stores it in
            // SetDataVString below, and a numeric storage converts it in PackForStore below — both AFTER the coordinates'
            // bounds check, as NumPy's integer-index assignment checks the index before it converts the value.
            if (ReferenceEquals(value, null) && _typecode == NPTypeCode.String && !UsesByteStrides && !IsVString && TrySetTextScalar(null, indices))
                return;

            // Wrap negative coordinates to [0, dim) and bounds-check each axis, exactly as the
            // getter's GetData(int[]) does. WITHOUT this, a negative scalar-index assignment
            // (b[(object)-1] = v / b[-1L] = v) wrote at buffer[-1] — an OUT-OF-BOUNDS WRITE that
            // both silently corrupted adjacent heap memory and left the array unchanged (NumPy
            // assigns the last element). InferNegativeCoordinates also raises NumPy's IndexError
            // for a genuinely out-of-range index.
            indices = Shape.InferNegativeCoordinates(_shape.dimensions, indices);

            if (_typecode == NPTypeCode.String && UsesByteStrides)
            {
                UnmanagedStorage target = GetData(indices);
                if (target.Shape.IsScalar && (value is null || value.ndim == 0))
                {
                    target.StoreBoxedAt(value?.item(), target.Shape.offset);
                    return;
                }
                using NDArray text = value is null ? NDArray.asanyarray("None", Descr, 'K') : null;
                NDArray input = text ?? value;
                Shape.AssignmentBroadcastStrides(target.Shape.dimensions, input.Shape.dimensions, input.Shape.strides,
                    "input array", stripLeadingUnitAxes: true);
                UnmanagedStorage inputStorage = input.Storage;
                CopyByteLayout(target, inputStorage);
                GC.KeepAlive(input);
                return;
            }

            // A StringDType storage takes NumPy's StringDType setitem (NDArray.PackForVStringStore, SetDataVString).
            if (IsVString)
            {
                SetDataVString(value, indices);
                return;
            }

            // A C# literal (NDArray.WasPythonLiteral) is NumPy's Python scalar: PyArray_Pack stores it with NumPy's range
            // checks (a[0] = 1000 on int8 raises "Python integer 1000 out of bounds for int8"; a 0-d ARRAY of 1000 would be
            // cast to -24). The pack runs after the index's bounds check above and before any write, an empty selection
            // included (a[5:] = 1000 raises), as NumPy's integer-index and view assignments do. The packed 0-d is an
            // ordinary value of this dtype from here on. An integer index and a view assignment reach the element through
            // PyArray_Pack itself, so a C# Half / char value (a NumPy scalar) is int()-converted into a signed integer
            // here too (a[0] = (Half)300 on int8 raises), where the fancy routes cast it. A null (None) is converted here
            // the same way: NaN / nan+nanj / False, or int()'s TypeError for an integer storage.
            var packed = NDArray.PackForStore(value, _typecode, pyArrayPackRoute: true);
            if (!ReferenceEquals(packed, value))
            {
                try
                {
                    SetData(packed, indices);
                }
                finally
                {
                    packed.Dispose();
                }

                return;
            }

            // Strings take their own assignment (NumPy's string setitem / copy rules); the numeric fast paths below
            // convert through Converts.ChangeType and raw CopyTo, which have no text semantics.
            if ((_typecode == NPTypeCode.String || value.typecode == NPTypeCode.String) && !value.Storage.UsesByteStrides)
            {
                SetDataString(value, indices);
                return;
            }

            var valueshape = value.Shape;
            bool valueIsScalary = valueshape.IsScalar || valueshape.NDim == 1 && valueshape.size == 1;

            //incase lhs or rhs are broadcasted or sliced (noncontagious)
            if (UsesByteStrides || value.Storage.UsesByteStrides || _shape.IsBroadcasted || _shape.IsSliced || valueshape.IsBroadcasted || valueshape.IsSliced)
            {
                var targetView = GetData(indices);
                // NumPy's view assignment is PyArray_AssignArray: the value's leading extent-1 axes beyond the region's
                // rank are stripped, then the value must broadcast to the region, or NumPy's broadcast_strides text is
                // raised with the STRIPPED shape ("could not broadcast input array from shape (3,) into shape (3,2)" for
                // a[:, 1:3] = [7, 8, 9]). It is checked before anything is written. The copy iterator's own broadcast
                // raised np.broadcast_to's IncorrectShapeException text here, and refused a value with leading extent-1
                // axes beyond the region's rank, which NumPy assigns (a[:, ::2] = ones((1, 1, 3))).
                Shape.AssignmentBroadcastStrides(targetView.Shape.dimensions, valueshape.dimensions, valueshape.strides,
                    "input array", stripLeadingUnitAxes: true);
                // An EMPTY target region (a basic slice/newaxis/ellipsis that selects 0 elements,
                // e.g. a[:, 1:1] = v or a[None, :0:3, 2] = v) assigns nothing once the value broadcasts to it (a
                // scalar/size-1 value always does; (2,) into (3,0) raised above), so it is a no-op. The copy iterator
                // indexes the first element of each operand and faults on a 0-size view
                // (CreateCopyState), so handle the empty target here instead.
                if (targetView.Shape.size == 0)
                    return;
                // The copy iterator broadcasts a source of at most the region's rank: a value validated with stripped
                // axes is copied through its view without them.
                var source = valueshape.NDim > targetView.Shape.NDim
                    ? value.Storage.AliasWithoutLeadingAxes(targetView.Shape.NDim)
                    : value.Storage;
                NDIter.Copy(targetView, source); //we use lhs stop because rhs is scalar which will fill all values of lhs
                return;
            }

            //by now value and this are contagious
            //////////////////////////////////////
            
            //incase it is 1 value assigned to all
            if (valueIsScalary && indices.Length != _shape.NDim)
            {
                GetData(indices).InternalArray.Fill(Converts.ChangeType(value.GetAtIndex(0), _typecode));
                //NDIter.Copy(GetData(indices), value.Storage); //we use lhs stop because rhs is scalar which will fill all values of lhs
                return;
            }

            //incase its a scalar to scalar assignment
            if (indices.Length == _shape.NDim)
            {
                // The coordinate consumes EVERY axis, so the target is a single element (shape ()).
                // NumPy requires a 0-d / scalar value there: a 1+-D array — even size 1, e.g.
                // a[3] = np.array([78]) or m[0,2] = np.array([94]) — raises "setting an array
                // element with a sequence.", it is NOT silently unwrapped to its first element.
                // (The looser `valueIsScalary`, which also accepts a (1,) array, is correct only
                // for the sub-array broadcast branch above, NOT for a single-element target.)
                if (!valueshape.IsScalar)
                    throw new ValueError("setting an array element with a sequence.");

                SetValue(Converts.ChangeType(value.GetAtIndex(0), _typecode), indices);
                return;
            }

            //regular case
            var (subShape, offset) = _shape.GetSubshape(indices);

            // PyArray_AssignArray's rule (see the strided branch above), checked before anything is written: the value's
            // leading extent-1 axes beyond the region's rank are stripped, then it must broadcast to the region, and the
            // error prints the STRIPPED shape (a[1:2] = [[7, 8]] on a 1-D array: "from shape (2,) into shape (1,)"; the
            // value's own shape was printed). This also decides an EMPTY source or region: an empty array into a
            // NON-empty region cannot broadcast, and both being empty is NOT automatically a no-op either — NumPy still
            // requires the value to BROADCAST to the target region, so (0,), (0,0) and (2,0) into (0,3) all raise, while
            // (0,3), (1,3), (3,), (0,1) and () are genuine no-ops (e.g. np.pad on an array with an empty axis does
            // `padded[originalSlice] = array`, both size 0). Probed against NumPy 2.4.2.
            Shape.AssignmentBroadcastStrides(subShape.dimensions, valueshape.dimensions, valueshape.strides,
                "input array", stripLeadingUnitAxes: true);
            if (subShape.size == 0)
                return;

            //if (!value.Storage.Shape.IsScalar && np.squeeze(subShape) != np.squeeze(value.Storage.Shape))
            //    throw new IncorrectShapeException($"Can't SetData to a from a shape of {value.Shape} to target shape {subShape}, the shape the coordinates point to mismatch the size of rhs (value)");

            // NumPy assignment lets the SOURCE carry more dims than the target when the extra
            // LEADING dims are size 1 (they are squeezed away) — e.g. a (1,1,3,3) value into a
            // (1,3,3) region. Drop those leading ones toward the target rank before broadcasting.
            var vForBc = value;
            if (valueshape.NDim > subShape.NDim)
            {
                int drop = valueshape.NDim - subShape.NDim;
                bool leadingOnes = true;
                for (int i = 0; i < drop; i++)
                    if (valueshape.dimensions[i] != 1) { leadingOnes = false; break; }
                if (leadingOnes)
                {
                    var ndims = new long[subShape.NDim];
                    for (int i = 0; i < ndims.Length; i++)
                        ndims[i] = valueshape.dimensions[drop + i];
                    vForBc = value.reshape(new Shape(ndims, copy: false));
                }
                // else: unreachable — a leading non-1 dim beyond the region's rank was refused by the rule above.
            }
            // The stripped view counts a reference on the value's buffer, and is this call's own: released on return.
            using NDArray stripped = ReferenceEquals(vForBc, value) ? null : vForBc;

            // Fast path: the (squeezed) value exactly fills the region in C-order.
            if (vForBc.Shape.size == subShape.size && vForBc.Shape.dimensions.SequenceEqual(subShape.dimensions))
            {
                //by now this ndarray is not broadcasted nor sliced
                // CastIfNecessary hands back the value's OWN storage when the dtypes agree and a FRESH cast
                // storage otherwise (a cross-dtype write, e.g. a float64 row into an int32 array). The fresh
                // one is a bare UnmanagedStorage — never wrapped in an NDArray, so no NDScope tracks it and
                // nothing ever took a counted reference on its pooled block — which stranded one buffer per
                // cross-dtype sub-array assignment until a GC. It is released below, after the copy.
                var source = value.Storage.CastIfNecessary(_typecode);
                try
                {
                    unsafe
                    {
                        //ReSharper disable once RedundantCast
                        //this must be a void* so it'll go through a typed switch.
                        source.CopyTo((void*)(this.Address + (this.InternalArray.ItemLength * offset)));
                    }
                }
                finally
                {
                    if (!ReferenceEquals(source, value.Storage))
                    {
                        // The NDIter overlap-temp idiom: the bare block sits at refcount 0, so a lone Release()
                        // would be a no-op stray. Take the one owning reference the cast storage implicitly
                        // holds, then drop it — 0 → 1 → 0 frees the block straight back to the pool.
                        var castBlock = source.InternalArray;
                        if (castBlock is not null)
                        {
                            castBlock.TryAddRef();
                            castBlock.Release();
                        }
                    }
                }
                return;
            }

            // Otherwise the value must BROADCAST to the target region (NumPy). The old check
            // only tested divisibility (subShape.size % valueshape.size), which let an
            // incompatible smaller value through and then copied it PARTIALLY — e.g.
            // a[0] = [1,2] into a (4,) row wrote [1,2,_,_]. NumPy raises a ValueError here, which the rule above raised
            // with NumPy's text, so the (stripped) value is known to broadcast: broadcast_to only builds the stride-0 view.
            // np.broadcast_to's body for an array source. The view counts a reference on the value's buffer: it is released here,
            // or the caller's own Dispose of the value would not free it.
            using NDArray broadcasted = NDArray.broadcast_to(vForBc, subShape);

            // A valid broadcast that needs stretching (value smaller than the region, or a
            // different but compatible rank) -> copy through the iterator, which honours the
            // stride-0 broadcast dimensions instead of a flat partial memcpy.
            NDIter.Copy(GetData(indices), broadcasted.Storage);
        }

        /// <summary>
        ///     Set a <see cref="IArraySlice"/> at given <paramref name="indices"/>.
        /// </summary>
        /// <param name="value">The value to set</param>
        /// <param name="indices">The </param>
        /// <remarks>
        ///     Does not change internal storage data type.<br></br>
        ///     If <paramref name="value"/> does not match <see cref="DType"/>, <paramref name="value"/> will be converted.
        /// </remarks>
        public void SetData(IArraySlice value, int[] indices)
        {
            ThrowIfNotWriteable();
            if (value == null)
                throw new ArgumentNullException(nameof(value));

            //casting is resolved inside
            var lhs = GetData(indices);

            if (lhs.Count % value.Count != 0)
                throw new IncorrectShapeException("shape mismatch: objects cannot be broadcast to a single shape");

            if (this._shape.IsBroadcasted || _shape.IsSliced || lhs.Count != value.Count) //if broadcast required
            {
                NDIter.Copy(lhs, new UnmanagedStorage(value, value.Count == this.Count ? _shape.Clean(): Shape.Vector(value.Count)));
                return;
            }

            //by now this ndarray is not broadcasted nor sliced

            //this must be a void* so it'll go through a typed switch.
            (value.TypeCode == _typecode ? value : CastSliceViaIterator(value, _typecode))
                .CopyTo(lhs.InternalArray);
        }

        /// <summary>
        ///     Set a value at given <paramref name="indices"/> (long version).
        /// </summary>
        /// <param name="value">An <see cref="NDArray"/>, an <see cref="IArraySlice"/>, a C# array, a boxed scalar, or
        ///     <c>null</c> — Python's <c>None</c> (see <see cref="SetData(NDArray, int[])"/>).</param>
        /// <param name="indices">The leading coordinates.</param>
        /// <exception cref="ValueError">The storage is read-only, or <c>None</c> into a <c>StringDType(coerce=False)</c>
        ///     storage.</exception>
        /// <exception cref="TypeError"><c>None</c> into an integer or <c>decimal</c> storage.</exception>
        /// <exception cref="InvalidCastException">A boxed scalar that is not the dtype's exact CLR type.</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing is written).</exception>
        public void SetData(object value, params long[] indices)
        {
            ThrowIfNotWriteable();
            if (_typecode == NPTypeCode.String)
            {
                var intIndices = new int[indices.Length];
                for (int i = 0; i < indices.Length; i++)
                    intIndices[i] = checked((int)indices[i]);
                if (TrySetTextScalar(value, intIndices))
                    return;
            }
            switch (value)
            {
                case null:
                    // Python's None: the NDArray overload checks the coordinates first, then stores None's setitem value.
                    SetData((NDArray)null, indices);
                    return;
                case NDArray nd:
                    SetData(nd, indices);
                    return;
                case IArraySlice arr:
                    SetData(arr, indices);
                    return;
                case Array array:
                    SetData((NDArray)array, indices);
                    return;
                default:
                    // A scalar: stored at the element the coordinates address (checked like the other element members).
                    // The storage OFFSET goes straight to the store; it used to go through SetAtIndex, which reads its
                    // argument as a logical flat index and transformed it a second time (a wrong element for a view).
                    StoreBoxedAt(value, _shape.GetOffsetChecked(indices));
                    break;
            }
        }

        /// <summary>
        ///     Set a <see cref="NDArray"/> at given <paramref name="indices"/> (long version).
        /// </summary>
        /// <param name="value">The value; null is Python's <c>None</c>: a float storage stores NaN, complex <c>nan+nanj</c>,
        ///     bool <c>False</c>, a NEP 55 <c>StringDType</c> storage its NA object or <c>'None'</c>, a fixed-width one
        ///     <c>'None'</c>, truncated; an integer storage raises <c>int(None)</c>'s TypeError.</param>
        /// <param name="indices">The leading coordinates.</param>
        /// <exception cref="OverflowException">A coordinate outside the <c>int</c> range.</exception>
        /// <exception cref="Exception">The <see cref="SetData(NDArray, int[])"/> overload's errors.</exception>
        public void SetData(NDArray value, params long[] indices)
        {
            // Delegate to the int[] overload so the SAME semantics apply: a scalar broadcasts
            // across the WHOLE selected sub-array (a[0] = v fills row 0, not just a[0,0]), a
            // smaller value broadcasts/tiles, and a value that cannot broadcast raises NumPy's
            // ValueError. This overload previously wrote only the FIRST element for a scalar and
            // linear-copied a larger/smaller value WITHOUT validation — reachable via the
            // object[] single-int setter (b[(object)0] = v) and the long[] coordinate shim.
            // A null value is Python's None: the int[] overload stores it after the index's bounds check, so an out-of-range
            // index still reports NumPy's IndexError first.
            var intIndices = new int[indices.Length];
            for (int i = 0; i < indices.Length; i++)
                intIndices[i] = checked((int)indices[i]);
            SetData(value, intIndices);
        }

        /// <summary>
        ///     Set a <see cref="IArraySlice"/> at given <paramref name="indices"/> (long version).
        /// </summary>
        public void SetData(IArraySlice value, params long[] indices)
        {
            ThrowIfNotWriteable();
            if (value == null)
                throw new ArgumentNullException(nameof(value));

            //casting is resolved inside
            var lhs = GetData(indices);

            if (lhs.Count % value.Count != 0)
                throw new IncorrectShapeException("shape mismatch: objects cannot be broadcast to a single shape");

            if (this._shape.IsBroadcasted || _shape.IsSliced || lhs.Count != value.Count) //if broadcast required
            {
                NDIter.Copy(lhs, new UnmanagedStorage(value, value.Count == this.Count ? _shape.Clean(): Shape.Vector(value.Count)));
                return;
            }

            //by now this ndarray is not broadcasted nor sliced

            //this must be a void* so it'll go through a typed switch.
            (value.TypeCode == _typecode ? value : CastSliceViaIterator(value, _typecode))
                .CopyTo(lhs.InternalArray);
        }

        #region Typed Setters

	// %foreach supported_dtypes,supported_dtypes_lowercase%
        // /// <summary>
        // ///     Sets a #2 at specific coordinates.
        // /// </summary>
        // /// <param name="value">The values to assign</param>
        // /// <param name="indices">The coordinates to set <paramref name="value"/> at.</param>
        // [MethodImpl(Inline)]
        // public void Set#1(#2 value, int[] indices)         
        // {
            // unsafe {
                // *((#2*)Address + _shape.GetOffset(indices)) = value;
            // }
        // }

    // %
        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a bool array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a bool scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetBoolean(bool value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint8 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint8 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetByte(byte value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt16(short value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt16(ushort value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt32(int value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt32(uint value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt64(long value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt64(ulong value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a char array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a char scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetChar(char value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDouble(double value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDouble(double value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSingle(float value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a decimal array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a decimal scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDecimal(decimal value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int8 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int8 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSByte(sbyte value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetHalf(Half value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a complex128 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a complex128 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates; a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetComplex(System.Numerics.Complex value, int[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        #region Typed Setters (long[] overloads)

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a bool array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a bool scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetBoolean(bool value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint8 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint8 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetByte(byte value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt16(short value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt16(ushort value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt32(int value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt32(uint value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetInt64(long value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a uint64 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a uint64 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetUInt64(ulong value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a char array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a char scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetChar(char value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float32 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float32 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSingle(float value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a decimal array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a decimal scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetDecimal(decimal value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a int8 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a int8 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetSByte(sbyte value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a float16 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a float16 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetHalf(Half value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        /// <summary>
        ///     Stores <paramref name="value"/> at <paramref name="indices"/>: as it is in a complex128 array, cast to the
        ///     array's dtype with NumPy's cast in an array of any other dtype (NumPy's setitem of a complex128 scalar).
        /// </summary>
        /// <param name="value">The value to store.</param>
        /// <param name="indices">The element's coordinates (long version); a negative coordinate counts from the end of its axis, and
        ///     axes left out address their first element.</param>
        /// <exception cref="ValueError">The array is read-only (<c>assignment destination is read-only</c>).</exception>
        /// <exception cref="IndexError">A coordinate outside its axis, or more coordinates than dimensions (NumPy's
        ///     texts; nothing outside the array is written).</exception>
        [MethodImpl(Inline)]
        public void SetComplex(System.Numerics.Complex value, params long[] indices)
        {
            ThrowIfNotWriteable();
            WriteAs(value, _shape.GetOffsetChecked(indices));
        }

        #endregion

        #endregion

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <remarks>Copies values only if <paramref name="values"/> type does not match <see cref="DType"/> and doesn't change shape.</remarks>
        [MethodImpl(Inline)]
        public void ReplaceData(Array values)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            SetInternalArray(_ChangeTypeOfArray(values, _dtype));

            if (_shape.IsEmpty)
            {
                _shape = new Shape(values.Length);
                OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            }
        }

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <remarks>Does not copy values and doesn't change shape.</remarks>
        public void ReplaceData(IArraySlice values)
        {
            SetInternalArray(values);

            if (_shape.IsEmpty)
            {
                _shape = Shape.Vector(values.Count);
                OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            }
        }

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <param name="dtype"></param>
        /// <remarks>Does not copy values and doesn't change shape.</remarks>
        public void ReplaceData(IArraySlice values, Type dtype)
        {
            SetInternalArray(values);

            if (_shape.IsEmpty)
            {
                _shape = Shape.Vector(values.Count);
                OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            }
        }

        /// <summary>
        /// Set an Array to internal storage, cast it to new dtype and change dtype  
        /// </summary>
        /// <param name="values"></param>
        /// <param name="dtype"></param>
        /// <remarks>Does not copy values unless cast in necessary and doesn't change shape.</remarks>
        public void ReplaceData(Array values, Type dtype)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            if (dtype == null)
                throw new ArgumentNullException(nameof(dtype));

            var changedArray = _ChangeTypeOfArray(values, dtype);
            //first try to convert to dtype only then we apply changes.
            _dtype = dtype;
            _typecode = _dtype.GetTypeCode();
            _descr = null; // re-resolved lazily from the new lane
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{dtype.Name} as a dtype is not supported.");
            SetInternalArray(changedArray);
        }

        /// <summary>
        ///     Set an Array to internal storage, cast it to new dtype and if necessary change dtype  
        /// </summary>
        /// <param name="values"></param>
        /// <param name="typeCode"></param>
        /// <remarks>Does not copy values unless cast is necessary and doesn't change shape.</remarks>
        public void ReplaceData(Array values, NPTypeCode typeCode)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            if (typeCode == NPTypeCode.Empty)
                throw new ArgumentNullException(nameof(typeCode));

            var dtype = typeCode.AsType();
            var changedArray = _ChangeTypeOfArray(values, dtype);
            //first try to convert to dtype only then we apply changes.
            _dtype = dtype;
            _typecode = _dtype.GetTypeCode();
            _descr = null; // re-resolved lazily from the new lane
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{dtype.Name} as a dtype is not supported.");
            SetInternalArray(changedArray);
        }

        /// <summary>
        ///     Sets <paramref name="nd"/> as the internal data storage and changes the internal storage data type to <paramref name="nd"/> type.
        /// </summary>
        /// <param name="nd"></param>
        /// <remarks>Does not copy values and does change shape and dtype.</remarks>
        public void ReplaceData(NDArray nd)
        {
            if (nd is null)
                throw new ArgumentNullException(nameof(nd));

            //first try to convert to dtype only then we apply changes.
            _shape = new Shape(nd.Shape.dimensions, copy: false);
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            _dtype = nd.Storage.DType;
            _typecode = nd.GetTypeCode;
            _descr = nd.Storage._descr; // carry an explicit (parametric) descriptor; a builtin re-resolves lazily
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{_dtype.Name} as a dtype is not supported.");

            //todo! what if nd is sliced

            SetInternalArray(nd.Shape.IsSliced ? nd.Storage.CloneData() : nd.Array);
        }

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Copies values only if <paramref name="values"/> type does not match <see cref="DType"/> and doesn't change shape. Doesn't check if shape size matches.</remarks>
        [MethodImpl(Inline)]
        public void ReplaceData(Array values, Shape shape)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(_ChangeTypeOfArray(values, _dtype));
        }

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Does not copy values and doesn't change shape. Doesn't check if shape size matches.</remarks>
        public void ReplaceData(IArraySlice values, Shape shape)
        {
            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(values);
        }

        /// <summary>
        ///     Sets <paramref name="values"/> as the internal data source and changes the internal storage data type to <paramref name="values"/> type.
        /// </summary>
        /// <param name="values"></param>
        /// <param name="dtype"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Does not copy values and doesn't change shape. Doesn't check if shape size matches.</remarks>
        public void ReplaceData(IArraySlice values, Type dtype, Shape shape)
        {
            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(values);
        }

        /// <summary>
        /// Set an Array to internal storage, cast it to new dtype and change dtype  
        /// </summary>
        /// <param name="values"></param>
        /// <param name="dtype"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Does not copy values unless cast in necessary and doesn't change shape. Doesn't check if shape size matches.</remarks>
        public void ReplaceData(Array values, Type dtype, Shape shape)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            if (dtype == null)
                throw new ArgumentNullException(nameof(dtype));

            var changedArray = _ChangeTypeOfArray(values, dtype);
            //first try to convert to dtype only then we apply changes.
            _dtype = dtype;
            _typecode = _dtype.GetTypeCode();
            _descr = null; // re-resolved lazily from the new lane
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{dtype.Name} as a dtype is not supported.");
            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(changedArray);
        }

        /// <summary>
        ///     Set an Array to internal storage, cast it to new dtype and if necessary change dtype  
        /// </summary>
        /// <param name="values"></param>
        /// <param name="typeCode"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Does not copy values unless cast is necessary and doesn't change shape. Doesn't check if shape size matches.</remarks>
        public void ReplaceData(Array values, NPTypeCode typeCode, Shape shape)
        {
            if (values == null)
                throw new ArgumentNullException(nameof(values));

            if (typeCode == NPTypeCode.Empty)
                throw new ArgumentNullException(nameof(typeCode));

            var dtype = typeCode.AsType();
            var changedArray = _ChangeTypeOfArray(values, dtype);
            //first try to convert to dtype only then we apply changes.
            _dtype = dtype;
            _typecode = _dtype.GetTypeCode();
            _descr = null; // re-resolved lazily from the new lane
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{dtype.Name} as a dtype is not supported.");
            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(changedArray);
        }

        /// <summary>
        ///     Sets <paramref name="nd"/> as the internal data storage and changes the internal storage data type to <paramref name="nd"/> type.
        /// </summary>
        /// <param name="nd"></param>
        /// <param name="shape">The shape to set in this storage. (without checking if shape matches storage)</param>
        /// <remarks>Does not copy values and does change shape and dtype. Doesn't check if shape size matches.</remarks>
        public void ReplaceData(NDArray nd, Shape shape)
        {
            if (nd is null)
                throw new ArgumentNullException(nameof(nd));

            //first try to convert to dtype only then we apply changes.
            _dtype = nd.Storage.DType;
            _typecode = nd.GetTypeCode;
            _descr = nd.Storage._descr; // carry an explicit (parametric) descriptor; a builtin re-resolves lazily
            if (_typecode == NPTypeCode.Empty)
                throw new NotSupportedException($"{_dtype.Name} as a dtype is not supported.");

            _shape = shape;
            OnReshaped(); // keep OWNDATA mirroring this storage's ownership (fresh shapes carry no bit)
            SetInternalArray(nd.Array);
        }

        #endregion
    }
}
