using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>
        ///     Build a <see cref="FlatIterator"/> over <paramref name="a"/> — the write-through,
        ///     C-order flat iterator that is the analog of NumPy's <c>flatiter</c>
        ///     (<c>a.flat</c>'s type). NumSharp's <see cref="NDArray.flat"/> property already returns
        ///     a raveled <see cref="NDArray"/> and is deeply embedded, so it cannot be reclaimed to
        ///     return this type; the flat iterator lives on the <see cref="NDArray.flatiter"/> accessor
        ///     (and this factory) instead.
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.flatiter.html</remarks>
        public static FlatIterator flat(NDArray a)
        {
            if (a is null)
                throw new ArgumentNullException(nameof(a));
            return new FlatIterator(a);
        }

        /// <summary>
        ///     Typed, allocation-free FLAT iteration — the unboxed, by-reference counterpart of
        ///     <see cref="flat(NDArray)"/> / <see cref="NDArray.flatiter"/>. Yields <c>ref T</c>
        ///     straight into the array's memory in <b>logical C-order</b> (last axis fastest,
        ///     honouring the array's strides — the same order the boxed <see cref="FlatIterator"/>
        ///     walks), so reading costs a dereference and writing goes through to the array for
        ///     EVERY memory layout — transposed, sliced, strided, negative-stride, broadcast.
        ///
        ///     <code>
        ///     var a = np.arange(6).reshape(2, 3).T;   // transposed (non-contiguous) view
        ///
        ///     // read, by reference, in C-order (0 3 1 4 2 5 — same as a.flatiter)
        ///     double total = 0;
        ///     foreach (ref double x in np.flat&lt;double&gt;(a))
        ///         total += x;
        ///
        ///     // write through, in C-order
        ///     foreach (ref double x in np.flat&lt;double&gt;(a, writeable: true))
        ///         x *= 2;
        ///     </code>
        /// </summary>
        /// <typeparam name="T">
        ///     Must be EXACTLY the array's element type — no conversion or casting is performed,
        ///     because a <c>ref</c> cannot convert. A mismatch throws rather than reinterpreting the
        ///     bytes (cast first with <c>a.astype(...)</c>). This is why the typed form cannot do the
        ///     NumPy-style scalar coercion the boxed <see cref="FlatIterator"/>'s setters do.
        /// </typeparam>
        /// <param name="a">The array to iterate over.</param>
        /// <param name="writeable">
        ///     Open the operand <c>readwrite</c> so assignments through the <c>ref</c> reach the
        ///     array. A read-only broadcast view (stride-0) is rejected with NumPy's verbatim
        ///     message. (Like <c>np.nditer&lt;T&gt;</c>, this is a caller contract, not a C#
        ///     read-only guarantee — the iterator is never buffered, so assigning through the
        ///     <c>ref</c> always writes physically.)
        /// </param>
        /// <remarks>
        ///     NumSharp extension: NumPy's <c>flatiter</c> hands back a boxed scalar per element
        ///     because Python has no unboxed generics. This is the same walk with the boxing and the
        ///     per-element view removed. It is exactly <c>np.nditer&lt;T&gt;(a, order: 'C')</c> with a
        ///     C-order default baked in to match <see cref="NDArray.flatiter"/>'s order (the
        ///     order-configurable <see cref="nditer{T}(NDArray, bool, char)"/> defaults instead to
        ///     memory order <c>'K'</c>); it runs on the very same <see cref="NDIterRef"/> engine.
        ///
        ///     <para>
        ///     <b>Empty arrays iterate zero times</b> and a <b>0-d array yields its single element</b>
        ///     — matching the boxed <see cref="FlatIterator"/>, and unlike the boxed <c>np.nditer</c>
        ///     which requires the <c>zerosize_ok</c> flag for an empty operand.
        ///     </para>
        /// </remarks>
        public static FlatRefIter<T> flat<T>(NDArray a, bool writeable = false) where T : unmanaged
            => new FlatRefIter<T>(a, writeable);

        /// <summary>
        ///     A flat, C-order iterator over an <see cref="NDArray"/> — the NumSharp analog of NumPy's
        ///     <c>flatiter</c> (the type of <c>ndarray.flat</c>), obtained from <see cref="NDArray.flatiter"/>
        ///     or <see cref="np.flat(NDArray)"/>.
        ///
        ///     <para>
        ///     Unlike NumSharp's <see cref="NDArray.flat"/> (a raveled <see cref="NDArray"/> that
        ///     materializes a COPY for a non-contiguous array, so writes through it are lost), this
        ///     iterator always reads AND writes THROUGH to the base array in logical C-order, whatever
        ///     the memory layout — matching NumPy's <c>a.flat[i] = v</c> semantics for transposed,
        ///     sliced, strided, negative-stride and broadcast layouts alike. Every element access maps a
        ///     flat C-order index to the base's coordinate and goes through the base's stride-aware
        ///     element accessors, so no per-dtype branching and no buffer materialization occur.
        ///     </para>
        ///
        ///     Surface (probed against NumPy 2.4.2): <see cref="this[long]"/> single-element get (a 0-d
        ///     write-through view, NumSharp's scalar analog) / set; fancy (<c>int[]</c>/<c>long[]</c>/
        ///     <see cref="NDArray"/>) and slice-string (<c>"1:4"</c>, <c>"::2"</c>) get/set; the
        ///     <see cref="index"/> / <see cref="coords"/> cursor, <see cref="Base"/>, <see cref="size"/>,
        ///     <see cref="copy"/> (a fresh 1-D C-order array), and C-order iteration that shares the
        ///     cursor (so a second pass RESUMES, as NumPy's <c>iter(f) is f</c>).
        ///     <para>
        ///     Scalar assignment matches NumPy's weak-scalar bounds check: an OUT-OF-RANGE C# primitive
        ///     (NumSharp's NEP50 analog of a Python int/float) written to an integer element RAISES
        ///     (<c>OverflowException</c>, "Python integer 300 out of bounds for int8") rather than
        ///     wrapping, the truncate-then-check rule for floats included (<c>127.9</c> stores 127,
        ///     <c>128.0</c> raises, NaN/inf raise). A STRONG scalar — an <see cref="NDArray"/>, reached
        ///     through the fancy/slice setters or <c>a.astype</c> — still wraps, exactly as in NumPy
        ///     (which range-checks a Python int but wraps an <c>np.int64</c> scalar).
        ///     </para>
        ///     <para>
        ///     One documented divergence remains (<c>[Misaligned]</c>): <see cref="coords"/> read at the
        ///     EXHAUSTED position (index == size, after a full pass) on a truly non-contiguous array is
        ///     implementation-defined — NumSharp returns the arithmetic continuation, NumPy an internal
        ///     odometer artifact; every IN-RANGE coord (the values read during iteration) is bit-exact.
        ///     </para>
        /// </summary>
        [NDBorrowed] // a cursor over the caller's array — it never owns the base it reads and writes through
        public sealed partial class FlatIterator : IEnumerable<object>
        {
            private readonly NDArray _base;
            private readonly long[] _dims;
            private readonly int _ndim;
            private readonly long _size;
            private long _cursor;

            /// <summary>Walk the borrowed array in C order. A program outside the library calls <c>np.flat(a)</c> or
            ///     <c>a.flatiter</c>, which are NumPy's ways in.</summary>
            /// <param name="a">The array. It is borrowed: assignments through the iterator reach it, and the caller keeps it alive.</param>
            /// <exception cref="ArgumentNullException"><paramref name="a"/> is null.</exception>
            internal FlatIterator(NDArray a)
            {
                _base = a ?? throw new ArgumentNullException(nameof(a));
                _ndim = a.ndim;
                _size = a.size;
                _dims = a.Shape.dimensions;
            }

            /// <summary>The array being iterated (NumPy's <c>flatiter.base</c>). Writes through this iterator hit it.</summary>
            public NDArray Base => _base;

            /// <summary>Total number of elements — the base's size (NumPy's <c>len(a.flat)</c>).</summary>
            public long size => _size;

            /// <summary>The current cursor position as a flat C-order index (NumPy's <c>flatiter.index</c>).</summary>
            public long index => _cursor;

            /// <summary>
            ///     The current cursor as a coordinate tuple (NumPy's <c>flatiter.coords</c>). Matches NumPy
            ///     even past the end: the slowest (leading) axis is NOT wrapped, so on shape <c>(2,3)</c> the
            ///     exhausted cursor <c>index==6</c> reports <c>(2, 0)</c>, not <c>(0, 0)</c>.
            /// </summary>
            public long[] coords => UnravelCoords(_cursor);

            // ---- flat C-order index -> base coordinate (leading axis NOT wrapped, matching NumPy) ----
            internal long[] UnravelCoords(long flat)
            {
                long[] c = new long[_ndim];
                if (_size == 0)
                    return c;
                long rem = flat;
                for (int k = _ndim - 1; k >= 1; k--)
                {
                    long d = _dims[k];
                    c[k] = rem % d;
                    rem /= d;
                }
                if (_ndim > 0)
                    c[0] = rem; // leading axis holds the remainder (may equal dim[0] at the past-end cursor)
                return c;
            }

            private long Normalize(long i)
            {
                long orig = i;
                if (i < 0)
                    i += _size;
                if (i < 0 || i >= _size)
                    throw new IndexError(string.Create(CultureInfo.InvariantCulture, $"index {orig} is out of bounds for size {_size}"));
                return i;
            }

            // Read the element at a logical C-order index. GetAtIndex maps the index through the base's
            // strides (Shape.TransformOffset), so it is correct AND allocation-free for every layout.
            private object GetScalar(long flat) => _base.GetAtIndex(flat);

            /// <summary>
            ///     Writes one value at a logical C-order index — NumPy's <c>iter_ass_subscript</c> for an integer index:
            ///     the read-only check, then <c>PyArray_Pack</c> of the value into the element, any packing failure
            ///     reported as <c>ValueError: Error setting single item of array.</c>
            /// </summary>
            /// <param name="flat">A normalized flat C-order position.</param>
            /// <param name="value">The value: a C# number (a Python or NumPy scalar in the boundary map), a 0-d array, a
            ///     C# literal's 0-d array, or <c>null</c> — Python's <c>None</c> (NaN, <c>nan+nanj</c>, <c>False</c>,
            ///     <c>'None'</c>, a <c>StringDType</c> NA object; an integer dtype's <c>int(None)</c> failure is the same
            ///     "Error setting single item of array." as any other).</param>
            /// <param name="wrapError">Whether the index is integer and rewrites a packing error.</param>
            /// <exception cref="ValueError">The base is read-only ("underlying array is read-only"), or the value cannot be
            ///     packed into the base's dtype — a Python int out of range, a float NaN / infinity into an integer, a
            ///     complex into a real dtype, a sequence — all "Error setting single item of array." as in NumPy, the
            ///     specific error kept as the inner exception.</exception>
            /// <remarks>An exact-dtype value goes straight to the stride-aware <c>SetAtIndex</c> (no packing, no
            ///     allocation — the hot path); <c>SetAtIndex</c> itself never converts.</remarks>
            private unsafe void SetScalar(long flat, object value, bool wrapError = true)
            {
                // NumPy's flatiter assignment names the target "underlying array"
                // (iter_ass_subscript: ValueError "underlying array is read-only") — a DIFFERENT
                // message from the generic setters' "assignment destination is read-only".
                NumSharpException.ThrowIfNotWriteable(_base.Shape, "underlying array");
                // Only a NUMBER of the exact dtype is already the element: an NDArray or a list is not, whatever its
                // element type (comparing its CLR type with the dtype would not even be a dtype question).
                if (NDArray.IsStoreScalar(value) && value.GetType().GetTypeCode() == _base.typecode)
                {
                    _base.SetAtIndex(value, flat);
                    return;
                }

                var tc = _base.typecode;
                if (tc == NPTypeCode.String)
                {
                    // A text element: its own setitem packs the value (S / U: a str encoded and truncated, a number's or
                    // None's str(); StringDType: stringdtype_setitem — the NA object, a str, or a value's str() under
                    // coercion), and any failure is the pack failure NumPy rewords (a non-ASCII str into S, coerce=False's
                    // refusal, a sequence). PyArray_Pack is the same element setter, so no numeric packing applies here.
                    try
                    {
                        _base.SetAtIndex(value, flat);
                    }
                    catch (Exception e) when (wrapError && e is (OverflowError or OverflowException or ValueError or TypeError))
                    {
                        throw new ValueError("Error setting single item of array.", e);
                    }
                    return;
                }

                byte* slot = stackalloc byte[ReductionInitial.SlotBytes];
                try
                {
                    // PyArray_Pack (ReductionInitial.PackStore): a Python int range-checked, a float truncated then
                    // range-checked, a NumPy scalar (Half, char) int()-converted into a SIGNED integer and cast into the
                    // rest, a bool dtype takes the value's truth, a 0-d array cast, None its setitem value (NaN,
                    // nan+nanj, False — or int(None)'s TypeError, which the catch below rewords like every pack error).
                    ReductionInitial.PackStore(value, tc, new Span<byte>(slot, ReductionInitial.SlotBytes));
                }
                catch (Exception e) when (wrapError && e is (OverflowError or OverflowException or ValueError or TypeError))
                {
                    // iter_ass_subscript replaces PyArray_Pack's error with this one text for an integer index.
                    throw new ValueError("Error setting single item of array.", e);
                }

                _base.SetAtIndex(ReductionInitial.Box(new ReadOnlySpan<byte>(slot, ReductionInitial.SlotBytes), tc), flat);
            }

            /// <summary>
            ///     Single-element access at flat C-order index <paramref name="i"/> (NumPy's <c>f[i]</c>).
            ///     Negative indices wrap; out-of-range raises <see cref="IndexError"/>. The getter returns the
            ///     scalar (as NumPy does); the setter writes it through to the base in every memory layout,
            ///     casting to the base dtype with NumPy semantics when needed.
            /// </summary>
            public object this[long i]
            {
                get
                {
                    ResetCursor();
                    return GetScalar(Normalize(i));
                }
                set
                {
                    // iter_ass_subscript checks the base's writeability FIRST, then the index's bounds, then packs.
                    NumSharpException.ThrowIfNotWriteable(_base.Shape, "underlying array");
                    ResetCursor();
                    SetScalar(Normalize(i), value);
                }
            }

            /// <summary>Fancy get/set by a slice string (NumPy's <c>f["1:4"]</c> / <c>f["::2"]</c>). Set writes through;
            ///     the value is converted BEFORE the slice is resolved, as NumPy's <c>iter_ass_subscript</c> does.</summary>
            public NDArray this[string range]
            {
                get
                {
                    ResetCursor();
                    return Gather(ResolveSlice(range));
                }
                set => Scatter(() => ResolveSlice(range), value);
            }

            /// <summary>Fancy get/set by integer indices (NumPy's <c>f[[1,3,5]]</c>). Negatives wrap; set writes through;
            ///     the value is converted BEFORE the indices are bounds-checked (<c>a.flat[[9]] = None</c> on an integer array
            ///     is the TypeError, as in NumPy).</summary>
            public NDArray this[int[] indices]
            {
                get
                {
                    ResetCursor();
                    return Gather(new FlatPositions(WidenIndices(indices)));
                }
                set => Scatter(() => new FlatPositions(WidenIndices(indices)), value, updateCursor: true);
            }

            /// <inheritdoc cref="this[int[]]"/>
            public NDArray this[long[] indices]
            {
                get
                {
                    ResetCursor();
                    return Gather(new FlatPositions(indices));
                }
                set => Scatter(() => new FlatPositions(indices), value, updateCursor: true);
            }

            /// <inheritdoc cref="this[int[]]"/>
            public NDArray this[NDArray indices]
            {
                get
                {
                    CheckIndexArray(indices);
                    if (indices.typecode == NPTypeCode.Boolean && indices.ndim == 0)
                        return indices.GetAtIndex<bool>(0)
                            ? GetArrayScalar(_base, Normalize(_cursor))
                            : Gather(default);
                    if (indices.ndim == 0)
                    {
                        long position = ReadIndexScalar(indices);
                        ResetCursor();
                        return GetArrayScalar(_base, Normalize(position));
                    }
                    ResetCursor();
                    FlatPositions positions = ReadIndexPositions(indices);
                    Shape shape = indices.typecode == NPTypeCode.Boolean
                        ? Shape.Vector(positions.Count)
                        : new Shape(indices.Shape.dimensions, copy: false);
                    return Gather(positions, shape).PyArray_Return();
                }
                set
                {
                    ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                    NumSharpException.ThrowIfNotWriteable(_base.Shape, "underlying array");
                    CheckIndexArray(indices);
                    if (indices.ndim == 0)
                    {
                        if (value is not null)
                            ObjectDisposedException.ThrowIf(value.IsDisposed, value);
                        if (indices.typecode == NPTypeCode.Boolean)
                        {
                            if (indices.GetAtIndex<bool>(0))
                            {
                                if (_base.typecode == NPTypeCode.Boolean && value is not null && value.size == 1)
                                {
                                    _base.SetAtIndex((bool)value, Normalize(_cursor));
                                    return;
                                }
                                if (value is not null && value.ndim != 0)
                                    throw new ValueError(_base.typecode == NPTypeCode.String
                                        ? "setting an array element with a sequence"
                                        : "setting an array element with a sequence.");
                                SetScalar(Normalize(_cursor), value, wrapError: false);
                            }
                        }
                        else
                        {
                            long position = ReadIndexScalar(indices);
                            ResetCursor();
                            SetScalar(Normalize(position), value);
                        }
                        return;
                    }

                    Scatter(null, value, indexArray: indices);
                }
            }

            [NDAnchored]
            private unsafe NDArray GetArrayScalar(NDArray source, long index)
            {
                ObjectDisposedException.ThrowIf(source.IsDisposed, source);
                DType dtype = source.dtype;
                if (dtype.RecordLayout is not null)
                {
                    long[] coordinates = UnravelCoords(index);
                    Slice[] slices = new Slice[coordinates.Length];
                    for (int i = 0; i < slices.Length; i++)
                        slices[i] = Slice.Index(coordinates[i]);
                    UnmanagedStorage view = source.Storage.GetView(slices);
                    return source is NDRecArray ? new NDRecord(view) : NDArray.PyArray_Scalar(view);
                }
                if (source.typecode == NPTypeCode.String)
                {
                    object value = source.GetAtIndex(index);
                    return UnmanagedStorage.FromAnyScalar(value, dtype.Meta.HasReferences ? dtype : null).PyArray_Return();
                }
                if (source.typecode == NPTypeCode.Boolean)
                    return NDArray.Scalar(*FlatAddress(source.Storage, index) != 0).PyArray_Return();
                return Gather(new FlatPositions(index, 0, 1), Shape.Scalar).PyArray_Return();
            }

            // A slice is an arithmetic progression. Keep its three numbers instead of materializing its indices.
            private readonly struct FlatPositions
            {
                private readonly long[] _indices;
                private readonly long _start;
                private readonly long _step;
                public long Count { get; }

                public FlatPositions(long[] indices)
                {
                    _indices = indices;
                    Count = indices.LongLength;
                }

                public FlatPositions(long start, long step, long count)
                {
                    _start = start;
                    _step = step;
                    Count = count;
                }

                public long this[long i] => _indices is null ? _start + i * _step : _indices[i];
            }

            private FlatPositions ResolveSlice(string range)
            {
                Slice[] slices = Slice.ParseSlices(range);
                if (slices.Length == 1 && !slices[0].IsNewAxis)
                {
                    Slice slice = slices[0].IsEllipsis ? Slice.All : slices[0];
                    if (slice.IsIndex)
                        return new FlatPositions(slice.Start.GetValueOrDefault(), 0, 1);

                    SliceDef def = slice.ToSliceDef(_size);
                    return new FlatPositions(def.Start, def.Step, def.Count);
                }

                // The legacy string spelling also accepts multi-term ndarray syntax.
                using NDArray all = arange(_size);
                using NDArray positions = all[range];
                long[] result = new long[positions.size];
                for (long i = 0; i < result.LongLength; i++)
                    result[i] = positions.GetAtIndex<long>(i);
                return new FlatPositions(result);
            }

            private static long[] WidenIndices(int[] indices)
            {
                long[] values = new long[indices.Length];
                for (int i = 0; i < values.Length; i++)
                    values[i] = indices[i];
                return values;
            }

            private void CheckIndexArray(NDArray indices)
            {
                ObjectDisposedException.ThrowIf(indices.IsDisposed, indices);
                if (indices.typecode == NPTypeCode.Boolean)
                {
                    if (indices.ndim > 1)
                        throw new IndexError(string.Create(CultureInfo.InvariantCulture,
                            $"too many indices for flat iterator: flat iterator is 1-dimensional, but {indices.ndim} were indexed"));
                    if (indices.ndim == 1 && indices.size != _size && indices.size != 0)
                        throw new IndexError(string.Create(CultureInfo.InvariantCulture,
                            $"boolean index did not match indexed flat iterator along axis 0; size of axis is {_size} but size of corresponding boolean axis is {indices.size}"));
                }
                else if (indices.dtype.kind is not ('i' or 'u'))
                {
                    throw new IndexError("arrays used as indices must be of integer (or boolean) type");
                }
            }

            private static long ReadIndexScalar(NDArray index)
            {
                if (index.dtype.kind != 'u')
                    return index.GetAtIndex<long>(0);
                ulong position = index.GetAtIndex<ulong>(0);
                if (position > long.MaxValue)
                    throw new OverflowError("int too big to convert");
                return (long)position;
            }

            private static FlatPositions ReadIndexPositions(NDArray indices)
            {
                if (indices.typecode != NPTypeCode.Boolean)
                {
                    using NDArray converted = indices.typecode == NPTypeCode.Int64 ? null : indices.astype(np.int64);
                    return new FlatPositions((converted ?? indices).ToArray<long>());
                }

                long count = 0;
                for (long i = 0; i < indices.size; i++)
                    if (indices.GetAtIndex<bool>(i))
                        count++;
                long[] positions = new long[count];
                long written = 0;
                for (long i = 0; i < indices.size; i++)
                    if (indices.GetAtIndex<bool>(i))
                        positions[written++] = i;
                return new FlatPositions(positions);
            }

            /// <summary>
            ///     The elements at <paramref name="positions"/> as a new 1-D array (NumPy's <c>iter_subscript</c> result for a
            ///     slice or an index array), of the base's class: a <see cref="NDCharArray"/> base gives a chararray, as NumPy
            ///     allocates the result with <c>Py_TYPE(self-&gt;ao)</c>.
            /// </summary>
            /// <param name="positions">The flat C-order positions, checked as they are accessed.</param>
            /// <param name="shape">The index array's shape, when the selection came from integer indices.</param>
            /// <returns>A new array that owns its data.</returns>
            /// <exception cref="ValueError">A chararray base holds data that is not string data (the subclass's finalize rule,
            ///     checked before anything is allocated).</exception>
            private NDArray Gather(FlatPositions positions, Shape? shape = null)
            {
                ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                // The class of the iterator's ARRAY decides, at run time, as Py_TYPE does: a chararray's finalize rule runs
                // where NumPy allocates the result, before any element is read.
                NDCharArray chars = _base as NDCharArray;
                if (chars is not null)
                    NDCharArray.Finalize(_base.dtype);
                DType dtype = _base.dtype;
                Shape outputShape = shape ?? Shape.Vector(positions.Count);
                NDArray result = dtype.Meta.HasReferences ? new NDArray(dtype, outputShape) : NDArray.ForOverwrite(dtype, outputShape);
                bool release = true;
                try
                {
                    if (outputShape.NDim != 0 && result.dtype != dtype && !result.Storage.UsesByteStrides)
                        result.Storage.SetByteOrderForCopy(dtype);
                    GatherElements(_base, result, positions);
                    if (chars is null)
                    {
                        release = false;
                        return result;
                    }
                    return NDCharArray.TakeOver(result, chars);
                }
                finally
                {
                    if (release)
                        result.Dispose();
                }
            }

            /// <summary>
            ///     Writes <paramref name="values"/> (cast once to the base dtype, STRONG-scalar semantics — it wraps
            ///     rather than range-checks) into the given flat positions, through the base's strides; a
            ///     short right-hand side repeats to fill the selection.
            /// </summary>
            /// <param name="resolvePositions">Resolves the validated flat C-order positions (<see cref="ResolveSlice"/> /
            /// <see cref="ReadIndexPositions"/>) — called AFTER the value's conversion, NumPy's order: its
            /// <c>iter_ass_subscript</c> converts the value at <c>skip:</c> before it reads the slice or the index array, so a
            /// value's error wins over an out-of-bounds index (<c>a.flat[[9]] = None</c> on an integer array is the
            /// TypeError).</param>
            /// <param name="values">The caller's values. An empty array writes no elements.
            /// <c>null</c> is Python's <c>None</c> (one value, <see cref="NDArray.NoneForStore"/>).</param>
            /// <param name="updateCursor">Whether an integer fancy index should reposition the cursor as it writes.</param>
            /// <exception cref="ValueError">The base is read-only ("underlying array is read-only", raised even
            /// for zero positions, like NumPy's <c>iter_ass_subscript</c>).</exception>
            /// <exception cref="TypeError"><paramref name="values"/> is null and the base is an integer (or
            /// <c>decimal</c>) array: <c>int(None)</c>'s own text, raised even for zero positions.</exception>
            /// <exception cref="IndexError">A position is out of bounds (raised by <paramref name="resolvePositions"/>).</exception>
            private void Scatter(Func<FlatPositions> resolvePositions, NDArray values, bool updateCursor = false, NDArray indexArray = null)
            {
                ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                if (values is not null)
                    ObjectDisposedException.ThrowIf(values.IsDisposed, values);
                // Raised at ENTRY like NumPy's iter_ass_subscript — even a zero-length fancy set on a
                // read-only base refuses.
                NumSharpException.ThrowIfNotWriteable(_base.Shape, "underlying array");

                // A C# literal (NDArray.WasPythonLiteral) is NumPy's Python scalar: iter_ass_subscript converts the value
                // with PyArray_FromAny(val, dtype, FORCECAST), which packs a Python scalar with PyArray_Pack's range checks
                // (a.flat[1:3] = 1000 on int8 raises "Python integer 1000 out of bounds for int8", even for zero
                // positions). An ndarray value is cast below. A null is Python's None, converted the same way into the
                // base's descriptor (its own errors, NOT reworded: only the integer index rewords them).
                ResetCursor();
                NDArray packed = NDArray.PackForStore(values, _base.dtype, pyArrayPackRoute: false);
                try
                {
                    if (packed.size == 0)
                        return;
                    // PyArray_FromAny borrows a same-dtype RHS, so an overlapping assignment
                    // reads through each earlier write in iterator order.
                    using NDArray casted = packed.dtype.Equals(_base.dtype) ? null : packed.astype(_base.dtype);
                    NDArray source = casted ?? packed;
                    if (indexArray is null)
                        ScatterElements(source, _base, resolvePositions(), updateCursor);
                    else
                    {
                        bool mask = indexArray.typecode == NPTypeCode.Boolean;
                        using NDArray convertedIndices = mask || indexArray.typecode == NPTypeCode.Int64 && indexArray.dtype.isnative
                            ? null : indexArray.astype(np.int64);
                        ScatterIndexed(source, _base, convertedIndices ?? indexArray, mask);
                    }
                }
                finally
                {
                    if (!ReferenceEquals(packed, values))
                        packed.Dispose();
                }
            }

            [NDAnchored]
            private void GatherElements(NDArray source, NDArray target, FlatPositions positions)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                for (long i = 0; i < positions.Count; i++)
                    CopyFlatElement(input, Normalize(positions[i]), output, i, mode);
            }

            [NDAnchored]
            private void ScatterElements(NDArray source, NDArray target, FlatPositions positions, bool updateCursor)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                long valueIndex = 0;
                long valueCount = source.size;
                for (long i = 0; i < positions.Count; i++)
                {
                    long position = Normalize(positions[i]);
                    CopyFlatElement(input, valueIndex, output, position, mode);
                    if (updateCursor)
                        _cursor = position;
                    if (++valueIndex == valueCount)
                        valueIndex = 0;
                }
            }

            [NDAnchored]
            private void ScatterIndexed(NDArray source, NDArray target, NDArray indices, bool mask)
            {
                UnmanagedStorage input = source.Storage;
                UnmanagedStorage output = target.Storage;
                FlatCopyMode mode = GetFlatCopyMode(input, output);
                long count = indices.size;
                long valueCount = source.size;
                long valueIndex = 0;
                for (long index = 0; index < count; index++)
                {
                    // NumPy reads each mask or native index after the previous write, even when it aliases the target.
                    if (mask && !indices.GetAtIndex<bool>(index))
                        continue;
                    long position = mask ? index : Normalize(indices.GetAtIndex<long>(index));
                    CopyFlatElement(input, valueIndex, output, position, mode);
                    if (!mask)
                        _cursor = position;
                    if (++valueIndex == valueCount)
                        valueIndex = 0;
                }
            }

            private enum FlatCopyMode { Raw, Swap, Convert }

            private static FlatCopyMode GetFlatCopyMode(UnmanagedStorage source, UnmanagedStorage target)
            {
                DType input = source.Descr;
                DType output = target.Descr;
                if (input.Meta.HasReferences)
                    return FlatCopyMode.Convert;
                if (source.ItemBytes != target.ItemBytes)
                    return FlatCopyMode.Convert;
                if (input == output)
                    return FlatCopyMode.Raw;
                if (input.isnative != output.isnative && input.newbyteorder("S") == output)
                    return FlatCopyMode.Swap;
                return FlatCopyMode.Convert;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static unsafe void CopyFlatElement(UnmanagedStorage source, long from, UnmanagedStorage target, long to, FlatCopyMode mode)
            {
                if (mode == FlatCopyMode.Convert)
                {
                    target.SetAtIndex(source.GetAtIndex(from), to);
                    return;
                }

                int width = source.ItemBytes;
                if (width == 0)
                    return;
                byte* input = FlatAddress(source, from);
                byte* output = FlatAddress(target, to);
                if (mode == FlatCopyMode.Swap)
                    source.Descr.Meta.copyswapn(source.Descr, output, width, input, width, 1, swap: true);
                else
                    new ReadOnlySpan<byte>(input, width).CopyTo(new Span<byte>(output, width));
            }

            private static unsafe byte* FlatAddress(UnmanagedStorage storage, long index)
                => storage.UsesByteStrides
                    ? storage.BufferAddress + storage.Shape.TransformOffsetChecked(index, storage.ItemBytes)
                    : storage.BufferAddress + storage.Shape.TransformOffsetChecked(index) * storage.ItemBytes;

            /// <summary>A fresh 1-D C-order COPY of the base (NumPy's <c>f.copy()</c>): an array of the base's class, so a
            ///     chararray base gives a chararray (NumPy's <c>PyArray_Flatten</c> allocates with the base's type).</summary>
            /// <returns>A new 1-D array that owns its data.</returns>
            /// <exception cref="ValueError">A chararray base holds data that is not string data.</exception>
            public NDArray copy() => _base is NDCharArray chars ? chars.flatten() : _base.flatten();

            /// <summary>
            ///     A typed, allocation-free, by-reference view of this same flat iteration — the
            ///     unboxed counterpart of iterating this <see cref="FlatIterator"/>. Yields
            ///     <c>ref T</c> in logical C-order (the same order this object walks), writing
            ///     through to <see cref="Base"/> for every layout:
            ///
            ///     <code>
            ///     foreach (ref double x in a.flatiter.AsTyped&lt;double&gt;(writeable: true))
            ///         x *= 2;
            ///     </code>
            ///
            ///     <para>
            ///     The by-reference spelling <c>a.flatiter&lt;T&gt;</c> is impossible in C# — a
            ///     generic method cannot share a name with the <see cref="NDArray.flatiter"/>
            ///     property — so the typed flat iterator is reached through this method (or the
            ///     equivalent static <see cref="np.flat{T}(NDArray, bool)"/>). <typeparamref name="T"/>
            ///     must be the array's EXACT element type; a <c>ref</c> cannot convert, so a mismatch
            ///     throws rather than reinterpreting the bytes. Unlike the boxed cursor, the typed
            ///     one holds no state and does not share this object's <see cref="index"/>/<see cref="coords"/>
            ///     cursor — each <c>foreach</c> starts from the beginning.
            ///     </para>
            /// </summary>
            /// <param name="writeable">Open the base <c>readwrite</c>; a read-only broadcast view is refused.</param>
            public FlatRefIter<T> AsTyped<T>(bool writeable = false) where T : unmanaged
                => new FlatRefIter<T>(_base, writeable);

            /// <summary>Return the current element and advance the cursor (NumPy's <c>next(f)</c>).</summary>
            public object next()
            {
                if (!TryReadNext(out object element))
                    throw new StopIteration();
                return element;
            }

            /// <summary>
            ///     C-order iteration over every element. Shares the <see cref="index"/>/<see cref="coords"/>
            ///     cursor (as NumPy's <c>iter(f) is f</c>), so a second enumeration RESUMES where the first
            ///     stopped rather than restarting.
            /// </summary>
            public IEnumerator<object> GetEnumerator()
            {
                while (TryReadNext(out object element))
                    yield return element;
            }

            IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
        }

        /// <summary>
        ///     The <c>foreach</c>-able returned by <see cref="np.flat{T}(NDArray, bool)"/> and
        ///     <see cref="FlatIterator.AsTyped{T}(bool)"/> — the typed, unboxed, by-reference flat
        ///     iterator. Yields <c>ref T</c> in <b>logical C-order</b> (matching <see cref="NDArray.flatiter"/>),
        ///     write-through for every memory layout.
        ///
        ///     <para>
        ///     <b>It is exactly a C-order <see cref="NDRefIter{T}"/>.</b> This type reuses
        ///     <see cref="NDRefIter{T}.Enumerator"/> verbatim — the same <see cref="NDIterRef"/>
        ///     cursor that <c>np.nditer&lt;T&gt;</c> drives — pinned to <c>NPY_CORDER</c>. It exists as
        ///     its own type only so the flat contract (always C-order, never memory order) is stated
        ///     in the type rather than left to a parameter default; there is no separate iteration
        ///     logic. Everything documented on <see cref="NDRefIter{T}"/> — why the enumerator is a
        ///     <c>ref struct</c>, that this value holds no unmanaged state while the enumerator does,
        ///     that <c>foreach</c> disposes it and re-enumeration restarts — applies identically.
        ///     </para>
        /// </summary>
        /// <typeparam name="T">The array's exact element type.</typeparam>
        [NDBorrowed] // an enumerable over the caller's operand; each GetEnumerator builds (and foreach disposes) its own NDIterRef
        public readonly struct FlatRefIter<T> where T : unmanaged
        {
            private readonly NDArray _op;
            private readonly bool _writeable;

            /// <summary>Walk elements of the exact type <typeparamref name="T"/> in C order. A program outside the library calls
            ///     <c>np.flat&lt;T&gt;(a)</c>, which reads only unless it is told otherwise.</summary>
            /// <param name="op">The array, borrowed for the walk.</param>
            /// <param name="writeable">Whether the references may be written through.</param>
            /// <exception cref="ArgumentNullException"><paramref name="op"/> is null.</exception>
            /// <exception cref="ArgumentException"><paramref name="op"/> holds another type than <typeparamref name="T"/> (a reference
            ///     cannot convert), or it is read-only and <paramref name="writeable"/> is set.</exception>
            internal FlatRefIter(NDArray op, bool writeable)
            {
                Backends.Iteration.TypedIterHelpers.Validate<T>(op, writeable, nameof(op));
                _op = op;
                _writeable = writeable;
            }

            /// <summary>
            ///     Builds a fresh C-order iterator; <c>foreach</c> disposes it for you. Reuses
            ///     <see cref="NDRefIter{T}.Enumerator"/> so the walk is byte-for-byte the one
            ///     <c>np.nditer&lt;T&gt;(op, order: 'C')</c> produces.
            /// </summary>
            public NDRefIter<T>.Enumerator GetEnumerator()
                => new NDRefIter<T>.Enumerator(_op, _writeable, Backends.Iteration.NPY_ORDER.NPY_CORDER);
        }
    }
}
