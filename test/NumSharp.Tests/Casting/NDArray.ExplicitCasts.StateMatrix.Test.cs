using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using static NumSharp.Tests.Casting.ExplicitCastStateSupport;
using static NumSharp.Tests.Casting.ExplicitCastViewSupport;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The explicit casts against every state an NDArray can be in (<see cref="ExplicitCastStateSupport"/>): ownership,
    ///     layout, flags, shape edges, reinterpretations, subclasses, disposal - for the 15 dtypes and the three text kinds,
    ///     the catalog plus a seeded fuzz of random compositions. Every copying cast must read the state's logical elements
    ///     (equal to the same cast of its C-contiguous copy, refusals included, and to the <c>item(i)</c> oracle), in its
    ///     shape; every view must follow the state's own flags; no cast may change the state; and every copying, view or
    ///     split cast of a disposed state must refuse (the scalar casts are exempt, by the owner's decision of 2026-12-18).
    /// </summary>
    [TestClass]
    public class ExplicitCastStateMatrixTests
    {
        /// <summary>Runs one cast, capturing its result or its exception.</summary>
        /// <param name="target">The cast's target type.</param>
        /// <param name="nd">The array.</param>
        /// <returns>The result and null, or null and the exception the operator threw.</returns>
        private static (object Result, Exception Error) Run(Type target, NDArray nd)
        {
            try
            {
                return (Cast(target, nd), null);
            }
            catch (Exception e)
            {
                return (null, e);
            }
        }

        /// <summary>The innermost element type of a target and how many levels down it sits (a rectangular array is one).</summary>
        /// <param name="target">The target type.</param>
        /// <param name="rank">The state's rank, which sets the depth of <c>object[]</c> / <c>List&lt;object&gt;</c>.</param>
        /// <returns>(leaf type, depth).</returns>
        private static (Type Leaf, int Depth) LeafOf(Type target, int rank)
        {
            if (target == typeof(object[]) || target == typeof(List<object>))
                return (typeof(object), System.Math.Max(rank, 1));
            int depth = 0;
            Type t = target;
            while (true)
            {
                if (t.IsArray)
                {
                    depth++;
                    t = t.GetElementType()!;
                }
                else if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(List<>))
                {
                    depth++;
                    t = t.GetGenericArguments()[0];
                }
                else
                    return (t, depth);
            }
        }

        /// <summary>
        ///     Checks every copying cast of one state: refused exactly as the cast of its contiguous copy, or equal to it bit
        ///     for bit; for a target of the state's own element type equal to the <c>item(i)</c> oracle; nested in the state's
        ///     shape; and the state unchanged afterwards, even after the results were written to.
        /// </summary>
        /// <param name="label">The state's name, for failure texts.</param>
        /// <param name="state">The state.</param>
        /// <returns>How many casts were checked.</returns>
        /// <exception cref="AssertFailedException">A cast reads, shapes, refuses or mutates differently.</exception>
        private static int CheckCopyingCasts(string label, NDArray state)
        {
            string flags = FlagsOf(state);
            object[] items = Items(state);
            using var copy = state.copy();
            long[] dims = state.ndim == 0 ? new long[] { 1 } : state.shape;
            int checkedCasts = 0;
            foreach (var target in CopyTargets(state))
            {
                string at = $"{label} ({state.dtype}) as {target}";
                var (result, error) = Run(target, state);
                var (expected, expectedError) = Run(target, copy);
                if (expectedError is not null)
                {
                    // Layout blindness covers refusals too: the same exception and text as for the contiguous copy.
                    error.Should().NotBeNull($"{at} must refuse as its contiguous copy does ({expectedError.Message})");
                    error.GetType().Should().Be(expectedError.GetType(), at);
                    error.Message.Should().Be(expectedError.Message, at);
                    checkedCasts++;
                    continue;
                }
                error.Should().BeNull($"{at} threw {error?.GetType().Name}: {error?.Message}");
                DeepDifference(result, expected).Should().BeNull(at);

                var (leaf, depth) = LeafOf(target, state.ndim);
                // The oracle: wherever the target holds the elements as item() returns them, they are item()'s, bit for bit.
                bool sameElements = leaf == typeof(object) || (items.Length > 0 && items[0]?.GetType() == leaf);
                bool byteStrings = leaf == typeof(byte) && state.typecode == NPTypeCode.String;
                if (sameElements && !byteStrings)
                    ShouldBitEqual(Leaves(result, depth), items, at);
                // The shape: lengths per level for nested results (whose walk ends at the first empty level), every axis's
                // length for a rectangular one (which keeps the lengths past an empty axis).
                if (!byteStrings && leaf != typeof(object))
                {
                    bool rectangular = result is Array { Rank: > 1 };
                    long[] shape = result is IList list && result is not Array ? ListShape(list, depth) : ShapeOf((Array)result);
                    shape.Should().Equal(rectangular ? dims : EmptyEnds(dims), at);
                }
                // A copy owns its memory: writing into it leaves the state as it was.
                Scribble(result);
                checkedCasts++;
            }
            FlagsOf(state).Should().Be(flags, $"{label}: no cast changes the array's flags, shape, strides or offset");
            ShouldBitEqual(Items(state), items, $"{label}: no cast (nor a write into its result) changes the elements");
            return checkedCasts;
        }

        /// <summary>The lengths a nested result shows for <paramref name="dims"/>: its walk ends at the first empty level.</summary>
        /// <param name="dims">The array's lengths.</param>
        /// <returns>The lengths down to (and including) the first zero.</returns>
        private static long[] EmptyEnds(long[] dims)
        {
            int zero = Array.IndexOf(dims, 0L);
            return zero < 0 ? dims : dims.Take(zero + 1).ToArray();
        }

        /// <summary>
        ///     Writes a value no state holds (77, <c>'z'</c>, <c>"scribble"</c>, ...) into a result's first leaf element, to
        ///     prove the result shares no memory with the array it came from.
        /// </summary>
        /// <param name="result">A cast result.</param>
        private static void Scribble(object result)
        {
            switch (result)
            {
                case Array { Rank: > 1 } grid when grid.Length > 0:
                    grid.SetValue(ScribbleValue(grid.GetType().GetElementType()!), new long[grid.Rank]);
                    break;
                case Array { Length: > 0 } vector when vector.GetValue(0) is Array inner:
                    Scribble(inner);
                    break;
                case Array { Length: > 0 } vector:
                    vector.SetValue(ScribbleValue(vector.GetType().GetElementType()!), 0);
                    break;
                case IList { Count: > 0 } list when list[0] is IList innerList:
                    Scribble(innerList);
                    break;
                case IList { Count: > 0 } list:
                    list[0] = ScribbleValue(list.GetType().GetGenericArguments()[0]);
                    break;
            }
        }

        /// <summary>
        ///     Checks the four views of one state's own element type against its flags: allowed exactly when the state is
        ///     C-contiguous and (for <c>Span</c> / <c>Memory</c>) writeable - then the view is the buffer itself, every element
        ///     and the length - and refused otherwise with the reason's text; a view of another dtype is always refused.
        /// </summary>
        /// <param name="label">The state's name.</param>
        /// <param name="state">The state (a number dtype).</param>
        /// <returns>How many views were checked.</returns>
        /// <exception cref="AssertFailedException">A view disagrees with the flags.</exception>
        private static int CheckViews(string label, NDArray state)
        {
            object[] items = Items(state);
            int checkedViews = 0;
            foreach (var (code, kind, view) in ViewCasts.Where(v => v.Code == state.typecode))
            {
                string at = $"{label} ({state.dtype}) as {kind}";
                bool writable = !kind.StartsWith("ReadOnly", StringComparison.Ordinal);
                bool allowed = state.flags.c_contiguous && (!writable || state.flags.writeable);
                if (allowed)
                {
                    ViewSeen seen = view(state);
                    seen.Length.Should().Be((int)state.size, at);
                    ShouldBitEqual(seen.Elements, items, at);
                    if (state.size > 0)
                        seen.Address.Should().Be(BufferAddress(state), $"{at} views the buffer itself");
                }
                else
                {
                    string reason = state.flags.c_contiguous ? "Cannot view a read-only array*" : "Cannot view a non-C-contiguous array*";
                    new Action(() => view(state)).Should().Throw<InvalidCastException>(at).WithMessage(reason);
                }
                checkedViews++;
            }
            // Another dtype never views it.
            var other = ViewCasts.First(v => v.Code != state.typecode && v.Kind == "ReadOnlySpan");
            new Action(() => other.View(state)).Should().Throw<InvalidCastException>($"{label} as {other.Kind}<{other.Code}>")
                .WithMessage($"Cannot view an array of dtype {state.dtype} as *");
            return checkedViews + 1;
        }

        /// <summary>
        ///     Every number state of every dtype, every copying cast of its rank (its own element type, a converting one,
        ///     string, <c>object[]</c>, the list families): the logical elements in the state's shape, as for its contiguous
        ///     copy, and the state left as it was.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A state reads, shapes or mutates differently.</exception>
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
        public void EveryNumberState_EveryCopyingCast_ReadsItsLogicalElements(NPTypeCode dtype)
        {
            int states = 0, casts = 0;
            foreach (var (name, state) in NumberStates(dtype))
            {
                casts += CheckCopyingCasts(name, state);
                states++;
            }
            states.Should().BeGreaterThan(40, "the catalog covers every state");
            casts.Should().BeGreaterThan(states * 6);
        }

        /// <summary>
        ///     Every number state of every dtype against the four views of its dtype: allowed exactly when its flags say
        ///     C-contiguous and (for the writable views) writeable, then the buffer itself; refused otherwise.
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A view disagrees with the state's flags.</exception>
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
        public void EveryNumberState_EveryView_FollowsItsFlags(NPTypeCode dtype)
        {
            int views = 0;
            foreach (var (name, state) in NumberStates(dtype))
                views += CheckViews(name, state);
            views.Should().BeGreaterThan(160);
        }

        /// <summary>
        ///     Every text state (str, bytes, StringDType, an <see cref="NDCharArray"/>) and every copying cast of its rank -
        ///     strings, characters, byte strings one level deeper, parsed numbers, <c>object[]</c>, the list families: as for
        ///     its contiguous copy, refusals included (a bytes array is no characters), and the state left as it was.
        /// </summary>
        /// <param name="kind">The text kind: U, S or T.</param>
        /// <exception cref="AssertFailedException">A state reads, shapes or mutates differently.</exception>
        [TestMethod]
        [DataRow("U")]
        [DataRow("S")]
        [DataRow("T")]
        public void EveryTextState_EveryCopyingCast_ReadsItsLogicalElements(string kind)
        {
            int states = 0;
            foreach (var (name, state) in TextStates(kind))
            {
                CheckCopyingCasts(name, state);
                // A view never reads text: no T is a text cell.
                new Action(() => ViewCasts.First(v => v.Code == NPTypeCode.Char && v.Kind == "ReadOnlySpan").View(state))
                    .Should().Throw<InvalidCastException>(name).WithMessage("Cannot view an array of dtype *");
                states++;
            }
            states.Should().BeGreaterThan(15);
        }

        /// <summary>
        ///     A chararray casts as <c>tolist()</c> reads it - the stored text, trailing whitespace kept (NumPy 2.4.2:
        ///     <c>np.char.array(['a ', 'b', ' c ']).tolist()</c> is <c>['a ', 'b', ' c ']</c>) - while its element indexing
        ///     strips (<c>c[0]</c> is <c>'a'</c>).
        /// </summary>
        /// <exception cref="AssertFailedException">A cast strips the stored text.</exception>
        [TestMethod]
        public void CharArray_CastsTheStoredText_TrailingWhitespaceKept()
        {
            foreach (bool unicode in new[] { true, false })
            {
                var chars = np.@char.array(new[] { "a ", "b", " c " }, unicode: unicode);
                chars.Should().BeAssignableTo<NDCharArray>();
                ((string[])chars).Should().Equal(new[] { "a ", "b", " c " }, $"unicode {unicode}");
                ((List<string>)chars).Should().Equal(new[] { "a ", "b", " c " }, $"unicode {unicode}");
            }
            var bytes = np.@char.array(new[] { "x ", "y" }, unicode: false);
            ((byte[][])bytes)[0].Should().Equal((byte)'x', (byte)' ');
        }

        /// <summary>
        ///     A disposed array is refused by every explicit conversion that copies or aliases its elements before its buffer
        ///     is read - the copying casts of every family, the views, the 11 splits, <c>(string)nd</c> and <c>(Array)nd</c> -
        ///     for every number and text state; the buffer may already belong to another array (the owner's decisions of
        ///     2026-12-17 and 2026-12-18). The scalar casts are exempt (ExplicitCastDisposalGuardTests pins that).
        /// </summary>
        /// <param name="dtype">The dtype under test.</param>
        /// <exception cref="AssertFailedException">A cast of a disposed array reads it, or refuses with another exception.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.Int32)]
        [DataRow(NPTypeCode.UInt64)]
        [DataRow(NPTypeCode.Char)]
        [DataRow(NPTypeCode.Half)]
        [DataRow(NPTypeCode.Double)]
        [DataRow(NPTypeCode.Decimal)]
        [DataRow(NPTypeCode.Complex)]
        public void EveryDisposedState_EveryConversion_Refuses(NPTypeCode dtype)
        {
            const string refusal = "Cannot cast a disposed NDArray: its buffer may already belong to another array.*";
            var states = NumberStates(dtype).Concat(TextStates("U")).Concat(TextStates("S")).Concat(TextStates("T"));
            foreach (var (name, state) in states)
            {
                var targets = CopyTargets(state).ToList();
                state.Dispose();
                state.IsDisposed.Should().BeTrue(name);
                foreach (var target in targets)
                {
                    var (_, error) = Run(target, state);
                    error.Should().BeOfType<ObjectDisposedException>($"{name} as {target}").Which.Message.Should().Match(refusal);
                }
                foreach (var (code, kind, view) in ViewCasts.Where(v => v.Code == state.typecode || state.typecode == NPTypeCode.String && v.Code == NPTypeCode.Char))
                    new Action(() => view(state)).Should().Throw<ObjectDisposedException>($"{name} as {kind}<{code}>").WithMessage(refusal);
                new Action(() => _ = (Array)state).Should().Throw<ObjectDisposedException>(name).WithMessage(refusal);
                new Action(() => _ = (string)state).Should().Throw<ObjectDisposedException>(name).WithMessage(refusal);
                // The splits refuse before their own rank check: a 0-d state is refused as disposed, not as 0-d.
                foreach (var (spelling, _, _, cast) in ExplicitSplitCastSupport.SplitCasts)
                    new Action(() => cast(state)).Should().Throw<ObjectDisposedException>($"{name} as {spelling}").WithMessage(refusal);
            }
        }

        /// <summary>
        ///     Disposal is per array, not per buffer: a view of a disposed owner holds its own reference and casts as before
        ///     (copies and views alike), while a disposed view of a live owner is refused like any disposed array; disposing
        ///     twice changes nothing, and a null array still converts to null.
        /// </summary>
        /// <exception cref="AssertFailedException">A view loses its buffer with its owner, or a disposed view is read.</exception>
        [TestMethod]
        public void Disposal_IsPerArray_NotPerBuffer()
        {
            var owner = np.arange(10).astype(NPTypeCode.Int64);
            var view = owner["2:6"];
            owner.Dispose();
            ((long[])view).Should().Equal(2L, 3L, 4L, 5L);
            ((List<long>)view).Should().Equal(2L, 3L, 4L, 5L);
            ((ReadOnlySpan<long>)view).ToArray().Should().Equal(2L, 3L, 4L, 5L);
            ((long)view["0"]).Should().Be(2L);

            var liveOwner = np.arange(4).astype(NPTypeCode.Int64);
            var disposedView = liveOwner["1:3"];
            disposedView.Dispose();
            disposedView.Dispose();
            new Action(() => _ = (long[])disposedView).Should().Throw<ObjectDisposedException>();
            ((long[])liveOwner).Should().Equal(new[] { 0L, 1L, 2L, 3L }, "the owner's own reference is untouched");

            ((long[])(NDArray)null).Should().BeNull();
            ((List<long>)(NDArray)null).Should().BeNull();
            ((Span<long>)(NDArray)null).IsEmpty.Should().BeTrue();
        }

        /// <summary>
        ///     A seeded fuzz of states the catalog does not list: a random dtype (the 15 and the three text kinds), a random
        ///     rank 0-4 with lengths 0-3, then up to three random steps - an axis permutation, a slice with a random step
        ///     (negative included), a broadcast along a new axis, an F-ordered copy, a reversal, the read-only flag - and every
        ///     copying cast and view of the result checked as for the catalog.
        /// </summary>
        /// <exception cref="AssertFailedException">A composed state reads, shapes, views or mutates differently.</exception>
        [TestMethod]
        public void RandomStates_EveryCast_ReadsItsLogicalElements()
        {
            var rng = new System.Random(20261217);   // System's: inside NumSharp.Tests, Random names a namespace
            int cases = 0, casts = 0;
            for (int c = 0; c < 400; c++)
            {
                var (state, recipe) = RandomState(rng);
                casts += CheckCopyingCasts(recipe, state);
                if (state.typecode != NPTypeCode.String)
                    casts += CheckViews(recipe, state);
                cases++;
            }
            cases.Should().Be(400);
            casts.Should().BeGreaterThan(4000);
        }

        /// <summary>Builds one random state and the recipe that made it.</summary>
        /// <param name="rng">The seeded source.</param>
        /// <returns>The state and its recipe text (for failure messages).</returns>
        private static (NDArray State, string Recipe) RandomState(System.Random rng)
        {
            var recipe = new StringBuilder();
            int pick = rng.Next(Dtypes.Length + 3);
            int rank = rng.Next(5);
            long[] dims = Enumerable.Range(0, rank).Select(_ => (long)(rng.Next(8) == 0 ? 0 : 1 + rng.Next(3))).ToArray();
            long size = dims.Aggregate(1L, (a, b) => a * b);
            NDArray state;
            if (pick < Dtypes.Length)
            {
                state = np.arange(size).astype(Dtypes[pick]).reshape(new Shape(dims));
                recipe.Append(Dtypes[pick]);
            }
            else
            {
                string kind = "UST"[pick - Dtypes.Length].ToString();
                string[] texts = Enumerable.Range(0, (int)size).Select(k => (k % 10).ToString(CultureInfo.InvariantCulture)).ToArray();
                NDArray flat = kind == "U" ? np.array(texts, "U1") : kind == "S" ? np.array(texts, "S1")
                    : np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType());
                state = flat.reshape(new Shape(dims));
                recipe.Append(kind);
            }
            recipe.Append(' ').Append(Tuple(dims));
            int steps = rng.Next(4);
            for (int s = 0; s < steps; s++)
            {
                switch (rng.Next(6))
                {
                    case 0 when state.ndim > 1:
                    {
                        int[] axes = Enumerable.Range(0, state.ndim).OrderBy(_ => rng.Next()).ToArray();
                        state = np.transpose(state, axes);
                        recipe.Append(" .transpose(").Append(string.Join(",", axes)).Append(')');
                        break;
                    }
                    case 1 when state.ndim > 0:
                    {
                        int axis = rng.Next(state.ndim);
                        int step = new[] { 1, 2, -1, -2, 3 }[rng.Next(5)];
                        string slice = string.Join(", ", Enumerable.Range(0, state.ndim).Select(d => d == axis ? $"::{step}" : ":"));
                        state = state[slice];
                        recipe.Append(" [").Append(slice).Append(']');
                        break;
                    }
                    case 2 when state.ndim < 4:
                    {
                        long[] wider = new long[] { 2 }.Concat(state.shape).ToArray();
                        state = np.broadcast_to(state, new Shape(wider));
                        recipe.Append(" .broadcast_to(").Append(Tuple(wider)).Append(')');
                        break;
                    }
                    case 3 when state.typecode != NPTypeCode.String:
                        state = np.asfortranarray(state);
                        recipe.Append(" .asfortranarray()");
                        break;
                    case 4 when state.ndim > 0:
                    {
                        string flip = string.Join(", ", Enumerable.Range(0, state.ndim).Select(d => d == 0 ? "::-1" : ":"));
                        state = state[flip];
                        recipe.Append(" [").Append(flip).Append(']');
                        break;
                    }
                    case 5 when state.flags.owndata:
                        state.flags.writeable = false;
                        recipe.Append(" .writeable=false");
                        break;
                }
            }
            return (state, recipe.ToString());
        }
    }
}
