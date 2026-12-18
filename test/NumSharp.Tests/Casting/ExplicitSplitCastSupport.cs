using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using NumSharp.Backends.Unmanaged;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The shared half of the split-cast tests: the 11 operators as typed lambdas, readers that walk a jagged or
    ///     rectangular result into its pieces in C order without going through the operators, the refusal texts the
    ///     operators must produce, and the buffer's reference count (what proves the intermediate levels were released).
    /// </summary>
    internal static class ExplicitSplitCastSupport
    {
        /// <summary>
        ///     The 11 split operators - <c>(NDArray[])nd</c> ... <c>(NDArray[][][][][][])nd</c> and <c>(NDArray[,])nd</c> ...
        ///     <c>(NDArray[,,,,,])nd</c> - each with its C# spelling, how many leading axes it splits and its layout, called
        ///     through a typed lambda so every test binds the real operator.
        /// </summary>
        internal static readonly (string Spelling, int Levels, bool Rectangular, Func<NDArray, Array> Cast)[] SplitCasts =
        {
            ("NDArray[]", 1, false, nd => (NDArray[])nd),
            ("NDArray[][]", 2, false, nd => (NDArray[][])nd),
            ("NDArray[][][]", 3, false, nd => (NDArray[][][])nd),
            ("NDArray[][][][]", 4, false, nd => (NDArray[][][][])nd),
            ("NDArray[][][][][]", 5, false, nd => (NDArray[][][][][])nd),
            ("NDArray[][][][][][]", 6, false, nd => (NDArray[][][][][][])nd),
            ("NDArray[,]", 2, true, nd => (NDArray[,])nd),
            ("NDArray[,,]", 3, true, nd => (NDArray[,,])nd),
            ("NDArray[,,,]", 4, true, nd => (NDArray[,,,])nd),
            ("NDArray[,,,,]", 5, true, nd => (NDArray[,,,,])nd),
            ("NDArray[,,,,,]", 6, true, nd => (NDArray[,,,,,])nd),
        };

        /// <summary>The exact CLR type a split operator returns: nested <c>NDArray[]</c> levels, or one rank-N array.</summary>
        /// <param name="levels">How many leading axes the operator splits.</param>
        /// <param name="rectangular">Whether it is a rectangular form.</param>
        /// <returns>The type (<c>NDArray[][]</c>, <c>NDArray[,,]</c>, ...).</returns>
        internal static Type SplitType(int levels, bool rectangular)
        {
            if (rectangular)
                return typeof(NDArray).MakeArrayType(levels);
            Type type = typeof(NDArray);
            for (int d = 0; d < levels; d++)
                type = type.MakeArrayType();
            return type;
        }

        /// <summary>
        ///     A split result's pieces in C order of their indices, each with its index tuple - read with
        ///     <see cref="Array.GetValue(long[])"/> and plain array walks, never through the operators.
        /// </summary>
        /// <param name="result">A split operator's result (not null).</param>
        /// <param name="levels">How many levels it holds.</param>
        /// <param name="rectangular">Whether it is one rank-<paramref name="levels"/> array.</param>
        /// <returns>(index, piece) pairs; an empty level contributes none.</returns>
        /// <exception cref="InvalidCastException">An element is not an NDArray (or a nested level not an array).</exception>
        internal static List<(long[] Index, NDArray Piece)> Pieces(Array result, int levels, bool rectangular)
        {
            var pieces = new List<(long[], NDArray)>();
            if (rectangular)
            {
                long[] lengths = Enumerable.Range(0, result.Rank).Select(d => result.GetLongLength(d)).ToArray();
                long total = lengths.Aggregate(1L, (a, b) => a * b);
                var index = new long[result.Rank];
                for (long flat = 0; flat < total; flat++)
                {
                    // The flat C-order position as an index tuple: the last axis varies fastest.
                    long rest = flat;
                    for (int d = result.Rank - 1; d >= 0; d--)
                    {
                        index[d] = rest % lengths[d];
                        rest /= lengths[d];
                    }
                    pieces.Add(((long[])index.Clone(), (NDArray)result.GetValue(index)));
                }
                return pieces;
            }

            void Walk(Array level, int depth, long[] prefix)
            {
                for (int i = 0; i < level.Length; i++)
                {
                    long[] at = prefix.Append(i).ToArray();
                    object child = level.GetValue(i);
                    if (depth == 1)
                        pieces.Add((at, (NDArray)child));
                    else
                        Walk((Array)child, depth - 1, at);
                }
            }
            Walk(result, levels, System.Array.Empty<long>());
            return pieces;
        }

        /// <summary>
        ///     The lengths a split result shows per level: every axis's length for a rectangular result, the first
        ///     element's chain for a nested one (whose walk ends at the first empty level). The nested levels' siblings are
        ///     checked to be equally long by <see cref="Pieces"/>' count against the product of these.
        /// </summary>
        /// <param name="result">The result.</param>
        /// <param name="levels">How many levels it holds.</param>
        /// <param name="rectangular">Whether it is one rank-<paramref name="levels"/> array.</param>
        /// <returns>The lengths.</returns>
        internal static long[] Lengths(Array result, int levels, bool rectangular)
        {
            if (rectangular)
                return Enumerable.Range(0, levels).Select(d => result.GetLongLength(d)).ToArray();
            var lengths = new List<long>();
            Array level = result;
            for (int d = 0; d < levels; d++)
            {
                lengths.Add(level.Length);
                if (level.Length == 0 || d == levels - 1)
                    break;
                level = (Array)level.GetValue(0);
            }
            return lengths.ToArray();
        }

        /// <summary>The refusal text of a split deeper than the array (the operators' SplitRankMessage, written out).</summary>
        /// <param name="nd">The array.</param>
        /// <param name="spelling">The target's C# spelling.</param>
        /// <param name="levels">How many axes the target splits.</param>
        /// <returns>The exact message.</returns>
        internal static string RankRefusal(NDArray nd, string spelling, int levels)
            => nd.ndim == 0
                ? $"Cannot convert a 0-D array to {spelling}: it splits an array along its leading axis, and a 0-d array has none (NumPy: iteration over a 0-d array); read its element with a scalar cast or item() instead."
                : string.Create(CultureInfo.InvariantCulture,
                    $"Cannot convert a {nd.ndim}-D array of shape {Tuple(nd.Shape.dimensions)} to {spelling}, which splits {levels} leading axes: the array has {nd.ndim}; use a cast of at most {nd.ndim} level{(nd.ndim == 1 ? "" : "s")}.");

        /// <summary>
        ///     The live reference count of the buffer an array's storage holds - the ARC count every NDArray over it adds
        ///     one to - read by reflection, as the ARC lifecycle tests read it.
        /// </summary>
        /// <param name="nd">An array (its storage's internal block is read).</param>
        /// <returns>The count; -1 once released.</returns>
        internal static long BufferReferences(NDArray nd)
        {
            IArraySlice slice = nd.Storage.InternalArray;
            object block = slice.MemoryBlock;
            object disposer = block.GetType().GetField("_disposer", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(block)!;
            return (long)disposer.GetType().GetField("_refCount", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(disposer)!;
        }
    }
}
