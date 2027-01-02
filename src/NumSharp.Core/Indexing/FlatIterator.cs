using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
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

                NPTypeCode tc = _base.typecode;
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

            /// <summary>The number of elements in the array, independent of the iterator position.</summary>
            public long __len__() => _size;

            /// <summary>
            /// Returns the whole flat array. A C-contiguous input gives a view with the original writeability.
            /// Other layouts give a read-only C-order copy.
            /// </summary>
            /// <remarks>NumPy's flat iterator ignores its dtype and copy arguments at this protocol boundary.</remarks>
            public NDArray __array__(DType dtype = null, bool? copy = null)
            {
                ObjectDisposedException.ThrowIf(_base.IsDisposed, _base);
                using NDSubclass.PlainLease plain = NDSubclass.LeasePlainView(_base);
                if (_base.Shape.IsContiguous)
                    return plain.Array.ravel();

                NDArray result = plain.Array.flatten();
                result.setflags(write: false);
                return result;
            }

            /// <summary>Compares every element of the flattened array for equality.</summary>
            public NDArray __eq__(object other) => CompareFlat(ComparisonOp.Equal, other);

            /// <summary>Compares every element of the flattened array for inequality.</summary>
            public NDArray __ne__(object other) => CompareFlat(ComparisonOp.NotEqual, other);

            /// <summary>Applies less-than to the flattened array.</summary>
            public NDArray __lt__(object other) => CompareFlat(ComparisonOp.Less, other);

            /// <summary>Applies less-than-or-equal to the flattened array.</summary>
            public NDArray __le__(object other) => CompareFlat(ComparisonOp.LessEqual, other);

            /// <summary>Applies greater-than to the flattened array.</summary>
            public NDArray __gt__(object other) => CompareFlat(ComparisonOp.Greater, other);

            /// <summary>Applies greater-than-or-equal to the flattened array.</summary>
            public NDArray __ge__(object other) => CompareFlat(ComparisonOp.GreaterEqual, other);

            private NDArray CompareFlat(ComparisonOp operation, object other)
            {
                using NDArray left = __array__();
                using NDArray flatRight = other is FlatIterator iterator ? iterator.__array__() : null;
                object right = flatRight is null ? other : flatRight;

                return operation switch
                {
                    ComparisonOp.Equal => left == right,
                    ComparisonOp.NotEqual => left != right,
                    ComparisonOp.Less => left < right,
                    ComparisonOp.LessEqual => left <= right,
                    ComparisonOp.Greater => left > right,
                    _ => left >= right,
                };
            }

            internal void ResetCursor() => _cursor = 0;

            internal bool TryReadNext(out object element)
            {
                if (_cursor >= _size)
                {
                    element = null;
                    return false;
                }

                element = GetScalar(_cursor);
                _cursor++;
                return true;
            }
        }
    }
}
