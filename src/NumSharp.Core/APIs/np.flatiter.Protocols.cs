using System;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public sealed partial class FlatIterator
        {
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
