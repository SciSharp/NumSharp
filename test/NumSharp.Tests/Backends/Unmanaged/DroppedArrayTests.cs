using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;
using NumSharp.Tests.Utilities;

namespace NumSharp.Tests.Backends.Unmanaged
{
    /// <summary>
    ///     What the garbage collector does for the arrays nobody disposes, and what every array costs it. An array is ONE
    ///     finalizable object, the owner of its buffer; a view is none. The reference of an array that was dropped stays counted,
    ///     so its buffer is freed when nothing reaches it any more, and by nothing else.
    /// </summary>
    /// <remarks>
    ///     <para>Frame discipline: a local of a frame that has not returned can keep an object alive, so every array that must die
    ///     is made and dropped inside a method that is not inlined and has returned.</para>
    ///     <para>The class runs alone: it reads the collector's own counters, where another test's garbage would count.</para>
    /// </remarks>
    [TestClass]
    [DoNotParallelize]
    public class DroppedArrayTests
    {
        // ----- what an array costs the collector -----------------------------

        /// <summary>
        ///     How many finalizable objects each kind of array registers. The runtime registers one under a lock of its heap, one
        ///     per process with the workstation collector, so this number is what limits making arrays on many threads: a view
        ///     that registered an object made eight threads slower in all than one.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a kind that registers more, or an owner
        ///     that registers nothing (its buffer would leak when it is dropped).</exception>
        /// <remarks>Counted by the runtime after 500 arrays were dropped (<see cref="FinalizersOf"/>), within a tenth for whatever else dies in
        ///     between.</remarks>
        [TestMethod]
        public void FinalizableObjects_AreOnePerOwner_AndNonePerView()
        {
            using var x = np.array(new double[] { 1, 2, 3, 4 });
            using var square = np.arange(6.0).reshape(2, 3);
            using var z = np.array(new[] { new Complex(1, 2), new Complex(3, 4) });
            using var target = np.empty(new Shape(4));
            var bytes = new byte[32];
            var values = new double[] { 1, 2, 3 };
            NDExpr tree = (NDExpr)x * x + 1;

            const int arrays = 500;
            using (new AssertionScope())
            {
                foreach (var (kind, perCall, make) in new (string, int, Func<NDArray>)[]
                         {
                             ("np.empty(8)", 1, () => np.empty(new Shape(8))),
                             ("np.zeros((3, 4))", 1, () => np.zeros(new Shape(3, 4))),
                             ("np.full(8, 7)", 1, () => np.full(new Shape(8), 7.0)),
                             ("np.arange(10)", 1, () => np.arange(10)),
                             ("a 0-d scalar", 1, () => NDArray.Scalar(1.5)),
                             ("x + x", 1, () => x + x),
                             ("x == x, a typed array", 1, () => x == x),
                             ("x.copy()", 1, () => x.copy()),
                             ("x.astype(int32)", 1, () => x.astype(NPTypeCode.Int32)),
                             ("np.evaluate(x * x + 1)", 1, () => np.evaluate(tree)),
                             ("a text array", 1, () => np.array(new[] { "a", "bc" })),
                             ("a C# array, wrapped", 1, () => new NDArray(values)),
                             ("np.frombuffer(bytes)", 1, () => np.frombuffer(bytes, np.float64)),
                             ("x[1:3]", 0, () => x["1:3"]),
                             ("x[::-1]", 0, () => x["::-1"]),
                             ("m.T", 0, () => square.T),
                             ("m.reshape(3, 2)", 0, () => square.reshape(3, 2)),
                             ("np.broadcast_to(x, (5, 4))", 0, () => np.broadcast_to(x, new Shape(5, 4))),
                             ("x.view(int64), another element type", 0, () => x.view(np.int64)),
                             ("np.imag(z)", 0, () => np.imag(z)),
                             ("x.MakeGeneric<double>()", 0, () => x.MakeGeneric<double>()),
                             ("np.asmatrix(m)", 0, () => np.asmatrix(square)),
                             ("np.evaluate(..., out)", 0, () => np.evaluate(tree, @out: target)),
                             ("np.add(x, x, out)", 0, () => np.add(x, x, target)),
                         })
                {
                    make();   // the first call compiles kernels and fills caches, which can register objects of their own
                    int most = perCall * arrays + arrays / 10;
                    FinalizersOf(make, arrays, most).Should().BeInRange(perCall * arrays, most, "of {0} dropped {1}", arrays, kind);
                }
            }
        }

        /// <summary>The finalizable objects that dropped arrays leave behind: <see cref="GCMemoryInfo.FinalizationPendingCount"/> of the full
        ///     collection after them.</summary>
        /// <param name="make">Makes one array.</param>
        /// <param name="count">How many are made and dropped.</param>
        /// <param name="most">The number that is good enough. A larger one is counted again, twice at most: what an earlier test left (a
        ///     compiled kernel dies in several collections) can only add to it.</param>
        /// <returns>The least number.</returns>
        internal static long FinalizersOf(Func<NDArray> make, int count, long most)
        {
            long least = long.MaxValue;
            for (int attempt = 0; attempt < 3 && least > most; attempt++)
            {
                GcQuiescence.CollectFull();
                Drop(make, count);
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true);
                least = System.Math.Min(least, GC.GetGCMemoryInfo(GCKind.FullBlocking).FinalizationPendingCount);
                GC.WaitForPendingFinalizers();
            }

            return least;
        }

        /// <summary>Makes arrays and drops them, in a frame of its own so that no local keeps the last one.</summary>
        /// <param name="make">Makes one array.</param>
        /// <param name="count">How many.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void Drop(Func<NDArray> make, int count)
        {
            for (int i = 0; i < count; i++)
                _ = make();
        }

        // ----- when the memory is given back ---------------------------------

        /// <summary>
        ///     The four ways an owner and its view can end, in both orders: the memory goes back at the last <c>Dispose</c> when
        ///     both are disposed, with a collection when either was dropped, and exactly once in every case.
        /// </summary>
        /// <param name="ownerDisposed">Whether the owner is disposed, or dropped.</param>
        /// <param name="viewDisposed">Whether the view is.</param>
        /// <param name="viewFirst">Whether the view ends first.</param>
        /// <exception cref="Exception">The assertion framework's failure exception when the memory goes back at another moment, or
        ///     not once.</exception>
        [TestMethod]
        [DataRow(true, true, true)]
        [DataRow(true, true, false)]
        [DataRow(true, false, true)]
        [DataRow(true, false, false)]
        [DataRow(false, true, true)]
        [DataRow(false, true, false)]
        [DataRow(false, false, true)]
        [DataRow(false, false, false)]
        public void Memory_GoesBackAtTheLastDispose_OrWithACollection(bool ownerDisposed, bool viewDisposed, bool viewFirst)
        {
            var since = GcQuiescence.Epoch.Capture();
            var freed = new int[1];
            OwnerAndView(ownerDisposed, viewDisposed, viewFirst, freed);
            freed[0].Should().Be(ownerDisposed && viewDisposed ? 1 : 0, "a dropped array's reference stays counted");

            GcQuiescence.CollectSince(since);
            freed[0].Should().Be(1, "nothing reaches the memory any more");
            GcQuiescence.CollectFull();
            freed[0].Should().Be(1, "and it was given back once");
        }

        /// <summary>Makes an owner and a view of it, and ends each as asked.</summary>
        /// <param name="ownerDisposed">Dispose the owner (else drop it).</param>
        /// <param name="viewDisposed">Dispose the view (else drop it).</param>
        /// <param name="viewFirst">End the view before the owner.</param>
        /// <param name="freed">Counts how often the memory was given back.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void OwnerAndView(bool ownerDisposed, bool viewDisposed, bool viewFirst, int[] freed)
        {
            var owner = OverObservedMemory(freed, 4);
            var view = owner["1:3"];
            var first = viewFirst ? view : owner;
            var second = viewFirst ? owner : view;
            if (viewFirst ? viewDisposed : ownerDisposed)
                first.Dispose();
            if (viewFirst ? ownerDisposed : viewDisposed)
                second.Dispose();
        }

        /// <summary>
        ///     An array over native memory that counts how often it was given back: the one signal that tells "freed" without
        ///     holding a reference that would keep it from being freed.
        /// </summary>
        /// <param name="freed">Its first element is raised by each release.</param>
        /// <param name="count">The number of float64 elements, 0, 1, 2, ...</param>
        /// <returns>The array, the memory's only holder.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe NDArray OverObservedMemory(int[] freed, int count)
        {
            IntPtr memory = Marshal.AllocHGlobal(count * sizeof(double));
            for (int i = 0; i < count; i++)
                ((double*)memory)[i] = i;
            var block = new UnmanagedMemoryBlock<double>((double*)memory, count, () =>
            {
                Marshal.FreeHGlobal(memory);
                Interlocked.Increment(ref freed[0]);
            });
            return new NDArray(new ArraySlice<double>(block), Shape.Vector(count));
        }

        /// <summary>
        ///     Ten thousand dropped views of one array leave its count ten thousand too high and nothing else: the array still
        ///     reads, its memory is given back once with the collection after its own end.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a count a collection changed, memory freed
        ///     under the array, or memory that is never given back.</exception>
        [TestMethod]
        public void DroppedViews_StayCounted_AndLeakNothing()
        {
            var freed = new int[1];
            ViewsOfOne(10_000, freed);
            GcQuiescence.CollectFull();
            freed[0].Should().Be(1);
        }

        /// <summary>The body of <see cref="DroppedViews_StayCounted_AndLeakNothing"/>, whose arrays are gone when it returns.</summary>
        /// <param name="views">How many views to make and drop.</param>
        /// <param name="freed">Counts how often the memory was given back.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ViewsOfOne(int views, int[] freed)
        {
            var owner = OverObservedMemory(freed, 4);
            Drop(() => owner["1:3"], views);
            GcQuiescence.CollectFull();
            ArcLifecycleTests.GetRefCount(owner.Storage.InternalArray).Should().Be(views + 1, "a collection changes no count");
            freed[0].Should().Be(0);
            owner.ToArray<double>().Should().Equal(0, 1, 2, 3);

            owner.Dispose();
            freed[0].Should().Be(0, "the views were never disposed: the count says the memory is in use");
        }

        /// <summary>
        ///     A view keeps the memory of an owner that was dropped, however many collections run and whatever is allocated
        ///     meanwhile, on eight threads at once.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a view reads another array's
        ///     values.</exception>
        [TestMethod]
        public void ViewsOfDroppedOwners_KeepTheirValues()
        {
            var wrong = new List<string>();
            Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, thread =>
            {
                for (int i = 0; i < 300; i++)
                {
                    var views = Enumerable.Range(0, 16).Select(k => ViewOfDropped(thread * 1000 + i + k)).ToArray();
                    if (i % 50 == thread)
                        GcQuiescence.CollectYoung();
                    // Buffers of the same size: one that was freed under its view would be handed out here and overwritten.
                    using (np.full(new Shape(10), -1L, np.int64))
                    using (np.full(new Shape(10), -2L, np.int64))
                    {
                        for (int k = 0; k < views.Length; k++)
                        {
                            long start = thread * 1000 + i + k;
                            var read = views[k].ToArray<long>();
                            if (!read.SequenceEqual(new[] { start + 2, start + 5, start + 8 }))
                                lock (wrong)
                                    wrong.Add($"thread {thread}, round {i}, view {k}: {string.Join(", ", read)}");
                        }
                    }
                }
            });
            wrong.Should().BeEmpty();
        }

        /// <summary>A stepped view of ten consecutive integers whose own array is dropped on return.</summary>
        /// <param name="start">The first integer.</param>
        /// <returns>Elements 2, 5 and 8.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static NDArray ViewOfDropped(long start) => np.arange(start, start + 10)["2::3"];

        // ----- what the count still decides ----------------------------------

        /// <summary>
        ///     <c>ndarray.resize</c> refuses while another array counts on the buffer, and a dropped view does until the end of the
        ///     buffer: NumPy's view would be gone, so it would resize. Disposing the view, or <c>refcheck: false</c>, resizes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the check answers differently.</exception>
        /// <remarks>NumPy 2.5.4: <c>a = np.arange(4.); a[1:3]; a.resize(6)</c> gives <c>[0., 1., 2., 3., 0., 0.]</c>; with
        ///     <c>v = a[1:3]</c> alive it raises "cannot resize an array that references or is referenced...". The first reads the
        ///     same here only when the view was disposed: nothing tells a dropped view from one that lives.</remarks>
        [TestMethod]
        [Misaligned]
        public void Resize_CountsADroppedView()
        {
            var a = np.arange(4.0);
            Drop(() => a["1:3"], 1);
            GcQuiescence.CollectFull();
            a.Invoking(x => x.resize(new Shape(6))).Should().Throw<IncorrectShapeException>()
                .WithMessage("cannot resize an array that references or is referenced*set refcheck=False to disable this check");
            a.ToArray<double>().Should().Equal(0, 1, 2, 3);

            a.resize(new Shape(6), refcheck: false);
            a.ToArray<double>().Should().Equal(0, 1, 2, 3, 0, 0);

            var b = np.arange(4.0);
            b["1:3"].Dispose();
            b.resize(new Shape(6));
            b.ToArray<double>().Should().Equal(0, 1, 2, 3, 0, 0);
            a.Dispose();
            b.Dispose();
        }

        /// <summary>
        ///     <see cref="IArraySlice.Abandon"/>, what the finalizer of a holder that took a reference of its own calls (a bridge's
        ///     lease): it lowers the count and frees nothing, not even at zero, and an array made over the slice afterwards counts
        ///     and frees as usual.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a count or a release that differs.</exception>
        [TestMethod]
        public void Abandon_LowersTheCount_AndFreesNothing()
        {
            var freed = new int[1];
            var a = OverObservedMemory(freed, 4);
            var slice = a.Storage.InternalArray;
            slice.TryAddRef().Should().BeTrue();
            slice.Abandon();
            ArcLifecycleTests.GetRefCount(slice).Should().Be(1);

            slice.TryAddRef().Should().BeTrue();
            a.Dispose();
            slice.Abandon();
            ArcLifecycleTests.GetRefCount(slice).Should().Be(0);
            freed[0].Should().Be(0, "a finalizer cannot know that nobody else reads the memory");
            slice.GetIndex<double>(3).Should().Be(3);

            var again = new NDArray(new UnmanagedStorage(slice, Shape.Vector(4)));
            again.ToArray<double>().Should().Equal(0, 1, 2, 3);
            again.Dispose();
            freed[0].Should().Be(1);
        }

        // ----- a subclass that has a finalizer --------------------------------

        /// <summary>An array of a user's class that has a finalizer of its own, which counts itself.</summary>
        private sealed class WithFinalizer : NDArray
        {
            /// <summary>Raised by each finalizer that ran.</summary>
            private readonly int[] _finalized;

            /// <summary>A view of an array that counts its own finalization.</summary>
            /// <param name="of">The array; its storage is aliased.</param>
            /// <param name="finalized">Its first element is raised when the finalizer runs.</param>
            internal WithFinalizer(NDArray of, int[] finalized) : base(of.Storage.Alias()) => _finalized = finalized;

            /// <summary>Counts the finalization.</summary>
            ~WithFinalizer() => Interlocked.Increment(ref _finalized[0]);
        }

        /// <summary>
        ///     A subclass keeps the usual pattern: its finalizer runs for an instance that was dropped and not for one that was
        ///     disposed, though the array class itself has none.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a finalizer ran or did not.</exception>
        [TestMethod]
        public void SubclassFinalizer_RunsUnlessDisposed()
        {
            var finalized = new int[1];
            using var x = np.arange(4.0);
            Make(x, finalized, dispose: true);
            GcQuiescence.CollectFull();
            finalized[0].Should().Be(0, "Dispose suppresses a subclass's finalizer");
            Make(x, finalized, dispose: false);
            GcQuiescence.CollectFull();
            finalized[0].Should().Be(1);
            x.ToArray<double>().Should().Equal(0, 1, 2, 3);

            [MethodImpl(MethodImplOptions.NoInlining)]
            static void Make(NDArray of, int[] finalized, bool dispose)
            {
                var array = new WithFinalizer(of, finalized);
                if (dispose)
                    array.Dispose();
            }
        }
    }
}
