using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Generic;
using static NumSharp.Tests.Casting.ExplicitCastStateSupport;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;
using static NumSharp.Tests.Casting.ExplicitSplitCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     NDArray's 11 split casts - <c>(NDArray[])nd</c> ... <c>(NDArray[][][][][][])nd</c> and <c>(NDArray[,])nd</c> ...
    ///     <c>(NDArray[,,,,,])nd</c> - NumPy's <c>list(arr)</c> nested along the leading axes (np.unstack at every level),
    ///     the owner's choice of 2026-12-18: VIEWS, not copies. Every state of every dtype against the indexing oracle (each
    ///     piece holds exactly the elements of its index, in the shape below the split, sharing the array's memory, with its
    ///     writeability), writes going both ways, the full split's 0-d views, the rectangular grid against the jagged split,
    ///     the refusals with their exact texts, null, disposal (refused; pieces outlive the array; the intermediate levels
    ///     released), empty axes, the subclasses (matrix rows, chararray rows and stripped elements, typed arrays), the stack
    ///     back, the capacity refusals of huge broadcasts, and a cast to an array of a subclass.
    /// </summary>
    [TestClass]
    public class ExplicitSplitCastTests
    {
        /// <summary>The lengths a nested result shows for <paramref name="dims"/>: its walk ends at the first empty level.</summary>
        /// <param name="dims">The split axes' lengths.</param>
        /// <returns>The lengths down to (and including) the first zero.</returns>
        private static long[] EmptyEnds(long[] dims)
        {
            int zero = System.Array.IndexOf(dims, 0L);
            return zero < 0 ? dims : dims.Take(zero + 1).ToArray();
        }

        /// <summary>
        ///     Checks every split operator on one plain (non-subclass) state against the indexing oracle: refused with the
        ///     rank text when it splits more axes than the state has; otherwise the exact result type, the split axes' lengths,
        ///     one piece per index in C order, each a plain NDArray VIEW (OWNDATA false, sharing the state's memory) of the
        ///     state's dtype and writeability, in the shape below the split, holding exactly the elements the
        ///     <c>item(i)</c> oracle reads at its index; and the state unchanged afterwards.
        /// </summary>
        /// <param name="label">The state's name, for failure texts.</param>
        /// <param name="state">The state (not a matrix or a chararray: their pieces follow NumPy's own iteration).</param>
        /// <returns>How many operators were checked.</returns>
        /// <exception cref="AssertFailedException">A split refuses, shapes, reads or aliases differently, or changes the state.</exception>
        private static int CheckSplits(string label, NDArray state)
        {
            string flags = FlagsOf(state);
            object[] items = Items(state);
            long[] dims = state.shape;
            int checkedCasts = 0;
            foreach (var (spelling, levels, rectangular, cast) in SplitCasts)
            {
                string at = $"{label} ({state.dtype}) as {spelling}";
                if (levels > state.ndim)
                {
                    new Action(() => cast(state)).Should().Throw<InvalidCastException>(at).Which.Message
                        .Should().Be(RankRefusal(state, spelling, levels), at);
                    checkedCasts++;
                    continue;
                }

                Array result = cast(state);
                result.GetType().Should().Be(SplitType(levels, rectangular), at);
                long[] outer = dims.Take(levels).ToArray();
                Lengths(result, levels, rectangular).Should().Equal(rectangular ? outer : EmptyEnds(outer), at);
                long[] inner = dims.Skip(levels).ToArray();
                long sub = inner.Aggregate(1L, (a, b) => a * b);
                var pieces = Pieces(result, levels, rectangular);
                pieces.Should().HaveCount((int)outer.Aggregate(1L, (a, b) => a * b), at);
                for (int p = 0; p < pieces.Count; p++)
                {
                    var (index, piece) = pieces[p];
                    string where = $"{at} at {Tuple(index)}";
                    piece.GetType().Should().Be(typeof(NDArray), $"{where}: a plain array's piece is a plain NDArray");
                    piece.shape.Should().Equal(inner, where);
                    piece.dtype.ToString().Should().Be(state.dtype.ToString(), where);
                    piece.flags.owndata.Should().BeFalse($"{where} is a view");
                    piece.flags.writeable.Should().Be(state.flags.writeable, $"{where} keeps the array's writeability");
                    // The oracle: the piece at C-order position p holds the state's elements p*sub .. (p+1)*sub.
                    ShouldBitEqual(Items(piece), items.Skip((int)(p * sub)).Take((int)sub).ToArray(), where);
                    if (sub > 0)
                        np.shares_memory(piece, state).Should().BeTrue($"{where} shares the array's memory");
                }
                checkedCasts++;
            }
            FlagsOf(state).Should().Be(flags, $"{label}: no split changes the array's flags, shape, strides or offset");
            ShouldBitEqual(Items(state), items, $"{label}: no split changes the elements");
            return checkedCasts;
        }

        /// <summary>
        ///     Every number state of every dtype (owned, offset slices, F order, transposes, steps, negative strides, a
        ///     column, a tail ending on the buffer's last element, broadcasts, read-only, 0-d, empty along every axis, a wrap
        ///     of a managed buffer, misaligned, reinterpretations, complex parts, <c>NDArray&lt;T&gt;</c>) through all 11
        ///     split operators against the indexing oracle.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A split of a state differs from the oracle.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.Byte)]
        [DataRow(NPTypeCode.SByte)]
        [DataRow(NPTypeCode.Int16)]
        [DataRow(NPTypeCode.UInt16)]
        [DataRow(NPTypeCode.Int32)]
        [DataRow(NPTypeCode.UInt32)]
        [DataRow(NPTypeCode.Int64)]
        [DataRow(NPTypeCode.UInt64)]
        [DataRow(NPTypeCode.Char)]
        [DataRow(NPTypeCode.Half)]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        [DataRow(NPTypeCode.Decimal)]
        [DataRow(NPTypeCode.Complex)]
        public void EveryNumberState_EverySplit_IsItsIndexedViews(NPTypeCode dtype)
        {
            int states = 0, casts = 0;
            foreach (var (name, state) in NumberStates(dtype))
            {
                // A matrix's pieces follow NumPy's matrix iteration (1 x N rows): MatrixSplit_KeepsNumPysRowMatrices.
                if (state is NDMatrix)
                    continue;
                casts += CheckSplits(name, state);
                states++;
            }
            // 40 for the one-byte dtypes (no misaligned wrap), more for the wider ones.
            states.Should().BeGreaterThanOrEqualTo(40, "the catalog covers every state");
            casts.Should().Be(states * SplitCasts.Length);
        }

        /// <summary>
        ///     Every text state (str, bytes, StringDType in the number states' layouts) through all 11 split operators: text
        ///     pieces are views of the text cells like any other dtype's.
        /// </summary>
        /// <param name="kind">The text kind: U, S or T.</param>
        /// <exception cref="AssertFailedException">A split of a text state differs from the oracle.</exception>
        [TestMethod]
        [DataRow("U")]
        [DataRow("S")]
        [DataRow("T")]
        public void EveryTextState_EverySplit_IsItsIndexedViews(string kind)
        {
            int states = 0;
            foreach (var (name, state) in TextStates(kind))
            {
                // A chararray's pieces follow NumPy's chararray iteration: CharArraySplit_* below.
                if (state is NDCharArray)
                    continue;
                CheckSplits(name, state);
                states++;
            }
            states.Should().BeGreaterThan(15);
        }

        /// <summary>
        ///     The pieces are views both ways, at every depth and in both layouts: a write into a piece reaches the array,
        ///     and a write into the array shows through the piece - rows, the middle level and the full split's 0-d views.
        /// </summary>
        /// <exception cref="AssertFailedException">A piece is a copy.</exception>
        [TestMethod]
        public void Pieces_AreViews_WritesGoBothWays()
        {
            var nd = np.arange(24).reshape(2, 3, 4);
            var rows = (NDArray[])nd;
            rows[1][2, 3] = 900L;
            ((long)nd[1, 2, 3]).Should().Be(900L, "a write into a row reaches the array");
            nd[0, 1, 2] = 901L;
            ((long)rows[0][1, 2]).Should().Be(901L, "a write into the array shows through the row");

            var middle = (NDArray[][])nd;
            middle[0][2][1] = 902L;
            ((long)nd[0, 2, 1]).Should().Be(902L);
            var grid = (NDArray[,])nd;
            grid[1, 0][3] = 903L;
            ((long)nd[1, 0, 3]).Should().Be(903L);
            nd[1, 1, 1] = 904L;
            ((long)grid[1, 1][1]).Should().Be(904L);
            ((long)middle[1][1][1]).Should().Be(904L);

            var cells = (NDArray[][][])nd;
            cells[1][2][0].SetAtIndex(905L, 0);
            ((long)nd[1, 2, 0]).Should().Be(905L, "a full split's 0-d piece is a writeable view");
            var cube = (NDArray[,,])nd;
            nd[0, 0, 0] = 906L;
            ((long)cube[0, 0, 0]).Should().Be(906L);
            cube[0, 0, 0].flags.writeable.Should().BeTrue();
        }

        /// <summary>
        ///     At every rank from 1 to 6 the full split (as many levels as axes) ends in 0-d views, one per element, each
        ///     holding the element <c>item(i)</c> reads - jagged and rectangular alike.
        /// </summary>
        /// <exception cref="AssertFailedException">A full split's piece is not the element's 0-d view.</exception>
        [TestMethod]
        public void FullSplit_EndsInZeroDViews_AtEveryRank()
        {
            for (int rank = 1; rank <= 6; rank++)
            {
                long[] dims = DimsFor(rank);
                var nd = np.arange(Size(dims)).reshape(dims);
                foreach (var (spelling, levels, rectangular, cast) in SplitCasts.Where(s => s.Levels == rank))
                {
                    var pieces = Pieces(cast(nd), levels, rectangular);
                    pieces.Should().HaveCount(Size(dims), spelling);
                    for (int p = 0; p < pieces.Count; p++)
                    {
                        pieces[p].Piece.ndim.Should().Be(0, spelling);
                        pieces[p].Piece.flags.owndata.Should().BeFalse(spelling);
                        ((long)pieces[p].Piece).Should().Be((long)nd.item(p), $"{spelling} at {Tuple(pieces[p].Index)}");
                    }
                }
            }
        }

        /// <summary>
        ///     The rectangular form is the jagged split in one .NET array: <c>((NDArray[,,])nd)[i, j, k]</c> holds the same
        ///     elements, in the same shape, over the same memory as <c>((NDArray[][][])nd)[i][j][k]</c>, for every rank 2-6.
        /// </summary>
        /// <exception cref="AssertFailedException">A grid cell differs from its jagged twin.</exception>
        [TestMethod]
        public void RectangularGrid_IsTheJaggedSplit_InOneArray()
        {
            var nd = np.arange(2 * 3 * 2 * 2 * 2 * 2 * 3).reshape(2, 3, 2, 2, 2, 2, 3);
            for (int levels = 2; levels <= 6; levels++)
            {
                var jagged = SplitCasts.Single(s => s.Levels == levels && !s.Rectangular);
                var grid = SplitCasts.Single(s => s.Levels == levels && s.Rectangular);
                var nested = Pieces(jagged.Cast(nd), levels, false);
                var cells = Pieces(grid.Cast(nd), levels, true);
                cells.Should().HaveCount(nested.Count, grid.Spelling);
                for (int p = 0; p < cells.Count; p++)
                {
                    cells[p].Index.Should().Equal(nested[p].Index, grid.Spelling);
                    cells[p].Piece.shape.Should().Equal(nested[p].Piece.shape, grid.Spelling);
                    cells[p].Piece.ToArray<long>().Should().Equal(nested[p].Piece.ToArray<long>(), grid.Spelling);
                    np.shares_memory(cells[p].Piece, nested[p].Piece).Should().BeTrue($"{grid.Spelling} cell {Tuple(cells[p].Index)} is the same view");
                }
            }
        }

        /// <summary>
        ///     The refusals of a split deeper than the array, with their exact texts: a 0-d array has no axis to split
        ///     (NumPy's <c>iteration over a 0-d array</c>), and every operator refuses an array with fewer axes than it
        ///     splits - naming the rank, the shape and the deepest split allowed.
        /// </summary>
        /// <exception cref="AssertFailedException">A split deeper than the array is not refused, or with another text.</exception>
        [TestMethod]
        public void SplitDeeperThanTheArray_IsRefused_WithItsRankText()
        {
            new Action(() => _ = (NDArray[])np.array(5)).Should().Throw<InvalidCastException>().Which.Message.Should().Be(
                "Cannot convert a 0-D array to NDArray[]: it splits an array along its leading axis, and a 0-d array has none (NumPy: iteration over a 0-d array); read its element with a scalar cast or item() instead.");
            new Action(() => _ = (NDArray[][][])np.arange(6).reshape(2, 3)).Should().Throw<InvalidCastException>().Which.Message.Should().Be(
                "Cannot convert a 2-D array of shape (2, 3) to NDArray[][][], which splits 3 leading axes: the array has 2; use a cast of at most 2 levels.");
            new Action(() => _ = (NDArray[,])np.arange(3)).Should().Throw<InvalidCastException>().Which.Message.Should().Be(
                "Cannot convert a 1-D array of shape (3,) to NDArray[,], which splits 2 leading axes: the array has 1; use a cast of at most 1 level.");
            foreach (var (spelling, levels, rectangular, cast) in SplitCasts)
            {
                var shallow = np.zeros(new Shape(Enumerable.Repeat(2L, levels - 1).ToArray()));
                new Action(() => cast(shallow)).Should().Throw<InvalidCastException>(spelling).Which.Message
                    .Should().Be(RankRefusal(shallow, spelling, levels), spelling);
            }
        }

        /// <summary>A null array splits to null through every operator, as every other cast converts null to null.</summary>
        /// <exception cref="AssertFailedException">A null array throws or gives a non-null result.</exception>
        [TestMethod]
        public void NullArray_SplitsToNull()
        {
            foreach (var (spelling, _, _, cast) in SplitCasts)
                cast(null).Should().BeNull(spelling);
        }

        /// <summary>
        ///     A disposed array is refused by every split before a piece is built (its buffer may already be another
        ///     array's); the pieces of a live array keep working after the array's <c>Dispose()</c> (each holds its own
        ///     reference to the buffer); and disposing a piece leaves its siblings and the array intact.
        /// </summary>
        /// <exception cref="AssertFailedException">A disposed array is split, or a piece loses its buffer with another array.</exception>
        [TestMethod]
        public void Disposal_RefusesTheArray_PiecesOutliveIt()
        {
            foreach (var (spelling, levels, _, cast) in SplitCasts)
            {
                var disposed = np.zeros(new Shape(Enumerable.Repeat(2L, levels).ToArray()));
                disposed.Dispose();
                new Action(() => cast(disposed)).Should().Throw<ObjectDisposedException>(spelling)
                    .WithMessage("Cannot cast a disposed NDArray: its buffer may already belong to another array.*");
            }

            var owner = np.arange(6).reshape(2, 3);
            var rows = (NDArray[])owner;
            var cells = (NDArray[,])owner;
            owner.Dispose();
            rows[1].ToArray<long>().Should().Equal(3L, 4L, 5L);
            ((long)cells[1, 2]).Should().Be(5L);

            var live = np.arange(6).reshape(2, 3);
            var pieces = (NDArray[])live;
            pieces[0].Dispose();
            pieces[1].ToArray<long>().Should().Equal(3L, 4L, 5L);
            live.ToArray<long>().Should().Equal(0L, 1L, 2L, 3L, 4L, 5L);
            new Action(() => _ = (NDArray[])pieces[0]).Should().Throw<ObjectDisposedException>("a disposed piece is a disposed array");
        }

        /// <summary>
        ///     Only the pieces hold the buffer: a split adds exactly one reference per piece (the intermediate levels it
        ///     built on the way were released, not left to the finalizer), and disposing the pieces returns the count to the
        ///     array's own one.
        /// </summary>
        /// <exception cref="AssertFailedException">An intermediate level still holds a reference.</exception>
        [TestMethod]
        public void IntermediateLevels_AreReleased_OnlyThePiecesHoldTheBuffer()
        {
            foreach (var (spelling, levels, rectangular, cast) in SplitCasts)
            {
                long[] dims = new long[] { 2, 3, 2, 2, 2, 2, 2 }.Take(levels + 1).ToArray();
                var nd = np.zeros(new Shape(dims));
                BufferReferences(nd).Should().Be(1, $"{spelling}: a fresh array is its buffer's one reference");
                var pieces = Pieces(cast(nd), levels, rectangular);
                BufferReferences(nd).Should().Be(1 + pieces.Count, $"{spelling}: one reference per piece, none for the levels between");
                foreach (var (_, piece) in pieces)
                    piece.Dispose();
                BufferReferences(nd).Should().Be(1, $"{spelling}: the pieces held the only other references");
            }
        }

        /// <summary>
        ///     An empty split axis empties the levels below it: a nested result's walk ends at the empty level (its siblings
        ///     are empty arrays), a rectangular one keeps every length, the ones past the empty axis taken from the shape; an
        ///     empty axis below the split gives empty pieces.
        /// </summary>
        /// <exception cref="AssertFailedException">An empty axis gives other lengths or pieces.</exception>
        [TestMethod]
        public void EmptyAxes_GiveEmptyLevels()
        {
            var first = np.zeros(new Shape(0, 3, 2));
            ((NDArray[])first).Should().BeEmpty();
            ((NDArray[][])first).Should().BeEmpty();
            var grid = (NDArray[,,])first;
            new[] { grid.GetLength(0), grid.GetLength(1), grid.GetLength(2) }.Should().Equal(0, 3, 2);

            var middle = np.zeros(new Shape(2, 0, 3));
            var nested = (NDArray[][][])middle;
            nested.Should().HaveCount(2);
            nested[0].Should().BeEmpty();
            nested[1].Should().BeEmpty();
            var cube = (NDArray[,,])middle;
            new[] { cube.GetLength(0), cube.GetLength(1), cube.GetLength(2) }.Should().Equal(2, 0, 3);

            var last = np.zeros(new Shape(2, 3, 0));
            var rows = (NDArray[][])last;
            rows.Should().HaveCount(2);
            rows[1].Should().HaveCount(3);
            rows[1][2].shape.Should().Equal(0L);
            rows[1][2].flags.owndata.Should().BeFalse("an empty piece is still a view");
        }

        /// <summary>
        ///     A numpy.matrix splits as NumPy iterates it: every piece is a 1 x N matrix view (a matrix stays 2-D), so the
        ///     rows of <c>(NDArray[])m</c> are matrices, the second level holds one piece per row - the row itself again, as
        ///     NumPy's <c>[list(r) for r in m]</c> - in both layouts, and a third level is refused (a matrix has two axes).
        /// </summary>
        /// <exception cref="AssertFailedException">A matrix splits otherwise.</exception>
        [TestMethod]
        public void MatrixSplit_KeepsNumPysRowMatrices()
        {
            var m = np.asmatrix(np.arange(6).reshape(2, 3));
            var rows = (NDArray[])m;
            rows.Should().HaveCount(2);
            foreach (var row in rows)
            {
                row.Should().BeOfType<NDMatrix>();
                row.shape.Should().Equal(1L, 3L);
                row.flags.owndata.Should().BeFalse();
            }
            rows[1][0, 2] = 99L;
            ((long)m[1, 2]).Should().Be(99L, "a matrix row is a view");

            var nested = (NDArray[][])m;
            nested.Select(level => level.Length).Should().Equal(1, 1);
            nested[1][0].Should().BeOfType<NDMatrix>();
            nested[1][0].ToArray<long>().Should().Equal(3L, 4L, 99L);
            var grid = (NDArray[,])m;
            new[] { grid.GetLength(0), grid.GetLength(1) }.Should().Equal(2, 1);
            grid[0, 0].ToArray<long>().Should().Equal(0L, 1L, 2L);
            new Action(() => _ = (NDArray[][][])m).Should().Throw<InvalidCastException>()
                .Which.Message.Should().Be(RankRefusal(m, "NDArray[][][]", 3));
        }

        /// <summary>
        ///     A chararray splits as NumPy iterates it: the rows of a 2-D chararray are chararray views, and the pieces of a
        ///     1-d chararray - its elements - come with the trailing whitespace stripped, as read-only 0-d copies (NumPy
        ///     yields <c>str</c> values there: the one place a split copies).
        /// </summary>
        /// <exception cref="AssertFailedException">A chararray splits otherwise.</exception>
        [TestMethod]
        public void CharArraySplit_RowsStayCharArrays_ElementsAreStrippedCopies()
        {
            foreach (bool unicode in new[] { true, false })
            {
                var chars = np.@char.array(new[] { "ab ", "c", "d ", "ef" }, unicode: unicode).reshape(2, 2);
                var rows = (NDArray[])chars;
                rows[0].Should().BeOfType<NDCharArray>($"unicode {unicode}");
                rows[0].flags.owndata.Should().BeFalse($"unicode {unicode}: a chararray row is a view");
                np.shares_memory(rows[0], chars).Should().BeTrue();

                var cells = (NDArray[][])chars;
                cells[0][0].ndim.Should().Be(0);
                cells[0][0].flags.writeable.Should().BeFalse($"unicode {unicode}: an element is a read-only stand-in");
                cells[0][0].flags.owndata.Should().BeTrue($"unicode {unicode}: an element is a copy");
                object first = cells[0][0].item();
                (first is byte[] bytes ? System.Text.Encoding.ASCII.GetString(bytes) : (string)first).Should().Be("ab", "the trailing space is stripped");

                var flat = (NDArray[])np.@char.array(new[] { "x  ", "y" }, unicode: unicode);
                flat.Should().HaveCount(2);
                object x = flat[0].item();
                (x is byte[] xb ? System.Text.Encoding.ASCII.GetString(xb) : (string)x).Should().Be("x");
            }
        }

        /// <summary>
        ///     A typed <see cref="NDArray{TDType}"/> splits into plain NDArray views (np.unstack's pieces), the same elements
        ///     over the same memory.
        /// </summary>
        /// <exception cref="AssertFailedException">A typed array's pieces are typed, or copies.</exception>
        [TestMethod]
        public void TypedArraySplit_GivesPlainArrayViews()
        {
            NDArray<long> typed = np.arange(6).reshape(2, 3).MakeGeneric<long>();
            var rows = (NDArray[])typed;
            rows[0].GetType().Should().Be(typeof(NDArray));
            rows[1].ToArray<long>().Should().Equal(3L, 4L, 5L);
            np.shares_memory(rows[1], typed).Should().BeTrue();
        }

        /// <summary>
        ///     A broadcast or read-only array gives read-only pieces (a write into one is refused as a write into the array
        ///     is), and the pieces of a broadcast share their stride-0 elements.
        /// </summary>
        /// <exception cref="AssertFailedException">A read-only array's piece accepts a write.</exception>
        [TestMethod]
        public void ReadOnlyArrays_GiveReadOnlyPieces()
        {
            var broadcast = np.broadcast_to(np.arange(3), new Shape(4, 3));
            var rows = (NDArray[])broadcast;
            rows.Should().HaveCount(4);
            rows.Should().OnlyContain(r => !r.flags.writeable);
            new Action(() => rows[2][0] = 7L).Should().Throw<Exception>("a broadcast's row is read-only, as the broadcast is");
            np.shares_memory(rows[0], rows[3]).Should().BeTrue("every row of a broadcast is the same three elements");

            var frozen = np.arange(6).reshape(2, 3);
            frozen.flags.writeable = false;
            ((NDArray[,])frozen)[1, 2].flags.writeable.Should().BeFalse();
        }

        /// <summary>
        ///     The reverse conversion exists: <c>NDArray s = pieces;</c> stacks an <c>NDArray[]</c> back into the array's
        ///     values and shape - as a COPY (NumPy's <c>np.array(list_of_arrays)</c>), sharing nothing with the pieces.
        /// </summary>
        /// <exception cref="AssertFailedException">The stack differs from the array, or aliases it.</exception>
        [TestMethod]
        public void Pieces_StackBack_IntoACopyOfTheArray()
        {
            var nd = np.arange(24).reshape(2, 3, 4);
            NDArray back = (NDArray[])nd;
            back.shape.Should().Equal(2L, 3L, 4L);
            back.ToArray<long>().Should().Equal(nd.ToArray<long>());
            np.shares_memory(back, nd).Should().BeFalse("stacking copies");
        }

        /// <summary>
        ///     The capacity refusals run on the shape before any piece is built: a split axis longer than
        ///     <see cref="int.MaxValue"/> (a stride-0 broadcast of three billion rows over one element) and split axes whose
        ///     product exceeds <see cref="Array.MaxLength"/> (a 50,000 x 50,000 broadcast split two levels deep) are refused
        ///     with InvalidOperationException, instead of allocating views until memory runs out.
        /// </summary>
        /// <exception cref="AssertFailedException">A huge split is attempted or refused otherwise.</exception>
        [TestMethod]
        public void HugeBroadcasts_AreRefused_BeforeAnyPieceIsBuilt()
        {
            var tall = np.broadcast_to(np.zeros(new Shape(1)), new Shape(3_000_000_000L));
            new Action(() => _ = (NDArray[])tall).Should().Throw<InvalidOperationException>().Which.Message.Should().Be(
                "Cannot convert an array of shape (3000000000,) to NDArray[]: axis 0 has length 3000000000, which exceeds int.MaxValue (2147483647); .NET arrays are int-indexed.");

            var square = np.broadcast_to(np.zeros(new Shape(1)), new Shape(50_000, 50_000));
            foreach (var (spelling, split) in new (string, Action)[] { ("NDArray[][]", () => _ = (NDArray[][])square), ("NDArray[,]", () => _ = (NDArray[,])square) })
                split.Should().Throw<InvalidOperationException>(spelling).Which.Message.Should().Be(
                    $"Cannot convert an array of shape (50000, 50000) to {spelling}: its 2 leading axes make more than Array.MaxLength ({System.Array.MaxLength}) sub-arrays, more than this cast can build.");
        }

        /// <summary>
        ///     A cast to an array of a subclass binds the <c>NDArray[]</c> operator through array covariance and fails at
        ///     run time - the result is an <c>NDArray[]</c>, whatever its pieces are - while a cast to an array of an
        ///     interface NDArray implements (<c>IDisposable[]</c>) binds it and succeeds.
        /// </summary>
        /// <exception cref="AssertFailedException">A subclass array cast succeeds, or the interface one fails.</exception>
        [TestMethod]
        public void CastToAnArrayOfASubclass_FailsAtRunTime_AnInterfaceArraySucceeds()
        {
            var nd = np.arange(4).reshape(2, 2);
            new Action(() => _ = (NDMatrix[])nd).Should().Throw<InvalidCastException>()
                .WithMessage("Unable to cast object of type 'NumSharp.NDArray[]' to type 'NumSharp.NDMatrix[]'.");
            new Action(() => _ = (NDMatrix[])np.asmatrix(nd)).Should().Throw<InvalidCastException>("even a matrix's rows come in an NDArray[]");
            var disposables = (IDisposable[])nd;
            disposables.Should().HaveCount(2).And.AllBeOfType<NDArray>();
        }
    }
}
