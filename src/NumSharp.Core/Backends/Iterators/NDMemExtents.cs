using System;

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     Where some arrays lie in memory, for a call that has to know of each of its <c>out=</c> whether another array of the call shares
    ///     memory with it. It names the few whose bytes meet those of an array; only of them <see cref="NDMemOverlap"/> has to be asked.
    /// </summary>
    /// <remarks>
    ///     A training step writes hundreds of arrays in place, and to ask the solver about every pair of them takes longer than the
    ///     arithmetic of the small ones. This sorts them once. Immutable, and right for as long as the arrays keep their memory.
    /// </remarks>
    internal sealed class NDMemExtents
    {
        private readonly int _count;          // of arrays that have an element
        private readonly int[] _array;        // which array, in the order of the first bytes
        private readonly ulong[] _first;      // its first byte
        private readonly ulong[] _behind;     // the byte behind its last one
        private readonly ulong[] _furthest;   // the largest of those up to here: no array before this one reaches further

        /// <summary>Looks the arrays up.</summary>
        /// <param name="arrays">The arrays. A null entry is none, and one without elements has no memory to share.</param>
        /// <exception cref="ArgumentNullException"><paramref name="arrays"/> is null.</exception>
        internal NDMemExtents(NDArray[] arrays)
        {
            if (arrays is null)
                throw new ArgumentNullException(nameof(arrays));
            _array = new int[arrays.Length];
            _first = new ulong[arrays.Length];
            var behind = new ulong[arrays.Length];
            for (int i = 0; i < arrays.Length; i++)
            {
                if (arrays[i] is null)
                    continue;
                NDMemOverlap.GetMemoryExtents(arrays[i], out _first[_count], out behind[i]);
                if (_first[_count] != behind[i])
                    _array[_count++] = i;
            }

            Array.Sort(_first, _array, 0, _count);
            _behind = new ulong[_count];
            _furthest = new ulong[_count];
            ulong furthest = 0;
            for (int k = 0; k < _count; k++)
                _furthest[k] = furthest = Math.Max(furthest, _behind[k] = behind[_array[k]]);
        }

        /// <summary>The arrays whose bytes meet those of another one.</summary>
        /// <param name="array">The array; it may be one of them, and is then named too.</param>
        /// <returns>Their places in the list this was made of, in no order that means anything. All others share no memory with it; whether
        ///     one of these does is for <see cref="NDMemOverlap.SolveMayShareMemory"/> to say: the even elements of a row meet the odd
        ///     ones, and share nothing.</returns>
        /// <exception cref="NullReferenceException"><paramref name="array"/> is null.</exception>
        internal Neighbours Near(NDArray array)
        {
            NDMemOverlap.GetMemoryExtents(array, out ulong first, out ulong behind);
            if (first == behind)
                return new Neighbours(this, first, 0);
            // How many begin before its end: the rest is out.
            int low = 0, high = _count;
            while (low < high)
            {
                int middle = (low + high) / 2;
                if (_first[middle] < behind)
                    low = middle + 1;
                else
                    high = middle;
            }

            return new Neighbours(this, first, low);
        }

        /// <summary>Goes through the arrays that <see cref="Near"/> found. A struct: the question is asked for every array of a call.</summary>
        internal struct Neighbours
        {
            private readonly NDMemExtents _all;
            private readonly ulong _from;
            private int _k;

            /// <summary>Starts behind the last array that begins early enough.</summary>
            /// <param name="all">The arrays.</param>
            /// <param name="from">The first byte of the one that is asked about.</param>
            /// <param name="k">How many begin before its end.</param>
            internal Neighbours(NDMemExtents all, ulong from, int k)
            {
                _all = all;
                _from = from;
                _k = k;
            }

            /// <summary>The place of the array.</summary>
            public readonly int Current => _all._array[_k];

            /// <summary>This, for <c>foreach</c>.</summary>
            /// <returns>A copy that has not moved.</returns>
            public readonly Neighbours GetEnumerator() => this;

            /// <summary>Goes to the next one.</summary>
            /// <returns>False when there is none.</returns>
            public bool MoveNext()
            {
                // Where nothing up to here reaches the array's first byte, nothing before does.
                while (--_k >= 0 && _all._furthest[_k] > _from)
                    if (_all._behind[_k] > _from)
                        return true;
                return false;
            }
        }
    }
}
