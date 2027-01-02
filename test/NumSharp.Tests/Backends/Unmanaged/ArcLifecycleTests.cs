using System;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Tests.Backends.Unmanaged
{
    /// <summary>
    ///     Tests for the atomic refcounting (ARC) lifecycle on
    ///     <c>UnmanagedMemoryBlock&lt;T&gt;</c> and <see cref="NDArray"/>'s
    ///     <see cref="IDisposable"/> integration. Covers the invariants:
    ///     <list type="bullet">
    ///       <item>Atomic free on final Release (no finalizer queue dependency).</item>
    ///       <item>Idempotent Dispose — multiple calls are safe.</item>
    ///       <item>View safety — disposing a parent doesn't invalidate live views.</item>
    ///       <item>Thread-safety under concurrent AddRef/Release.</item>
    ///       <item>Stray Release self-healing.</item>
    ///       <item>Non-owning wraps never free.</item>
    ///     </list>
    /// </summary>
    [TestClass]
    [DoNotParallelize] // a race test calibrated to run alone: its threads must own the cores to overlap
    public class ArcLifecycleTests
    {
        // ----- helpers ------------------------------------------------------

        /// <summary>The counted references on the buffer behind a slice, read from the block's private state.</summary>
        /// <param name="slice">A storage's slice.</param>
        /// <returns>The count; -1 once the buffer was released.</returns>
        /// <remarks>The count is declared by the disposer's base type: a block that owns its memory has a subclass of it, whose
        ///     own type does not list a base's private fields.</remarks>
        internal static long GetRefCount(IArraySlice slice)
        {
            object disposer = GetDisposer(slice);
            FieldInfo count = null;
            for (var type = disposer.GetType(); count is null; type = type.BaseType!)
                count = type.GetField("_refCount", BindingFlags.NonPublic | BindingFlags.Instance);
            return (long)count.GetValue(disposer)!;
        }

        /// <summary>
        ///     The block's inner Disposer object — the entity whose own finalizer frees the
        ///     buffer once the whole alias graph is unreachable. A <see cref="WeakReference"/>
        ///     to it is the only way to observe "reclaimed after the last alias died":
        ///     any probe that can still ask <c>IsReleased</c> IS a reachable alias.
        /// </summary>
        /// <param name="slice">A storage's slice.</param>
        /// <returns>The disposer.</returns>
        private static object GetDisposer(IArraySlice slice)
        {
            var mb = slice.MemoryBlock;
            var dispField = mb.GetType()
                .GetField("_disposer", BindingFlags.NonPublic | BindingFlags.Instance);
            return dispField!.GetValue(mb)!;
        }

        // ----- atomic release ------------------------------------------------

        [TestMethod]
        public void SingleNDArray_DisposeFreesAtomically()
        {
            var a = np.arange(100);
            var slice = a.Storage.InternalArray;
            slice.IsReleased.Should().BeFalse();
            GetRefCount(slice).Should().Be(1);

            a.Dispose();

            slice.IsReleased.Should().BeTrue();
            a.IsDisposed.Should().BeTrue();
            GetRefCount(slice).Should().Be(-1);
        }

        [TestMethod]
        public void Dispose_IsIdempotent()
        {
            var a = np.arange(100);
            a.Dispose();
            a.Dispose();
            a.Dispose();
            a.IsDisposed.Should().BeTrue();
        }

        // ----- view safety ---------------------------------------------------

        [TestMethod]
        public void ParentDispose_DoesNotInvalidateView()
        {
            var a = np.arange(20).reshape(4, 5);
            var view = a["1:3"];

            a.Dispose();

            // View must remain readable
            view.Storage.InternalArray.IsReleased.Should().BeFalse();
            long sum = 0;
            for (int i = 0; i < view.shape[0]; i++)
                for (int j = 0; j < view.shape[1]; j++)
                    sum += (int)view[i, j];
            sum.Should().Be(5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14);

            view.Dispose();
        }

        [TestMethod]
        public void ViewDispose_KeepsParentAlive()
        {
            var a = np.arange(20).reshape(4, 5);
            var view = a["1:3"];

            view.Dispose();

            // Parent must remain readable
            a.Storage.InternalArray.IsReleased.Should().BeFalse();
            ((int)a[0, 0]).Should().Be(0);
            ((int)a[3, 4]).Should().Be(19);

            a.Dispose();
        }

        // ----- finalizer safety net ------------------------------------------

        /// <summary>
        ///     Collecting an array that was dropped frees nothing while another alias of its buffer is reachable, and leaves its
        ///     reference counted; the buffer goes with the last alias.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the buffer is freed early, or not after
        ///     the last alias died.</exception>
        [TestMethod]
        public void CollectedArray_NeverFreesUnderALiveAlias()
        {
            // A collected NDArray proves only that THAT wrapper died — it proves
            // nothing about other reachable aliases of the same buffer (the boxed
            // slice held here is exactly such an alias). It therefore has no
            // finalizer: freeing here was the SlicingWithNegativeIndex1
            // use-after-free. The buffer is reclaimed by the block's own finalizer
            // in the GC cycle after the LAST alias dies — proven via a WeakReference
            // to the inner Disposer, since any probe that can still ask IsReleased
            // is itself a reachable alias.
            //
            // Frame discipline: a single-shot test method JITs at tier-0, whose
            // untracked eval-stack temps root everything they ever held until
            // method end — so the slice box must NEVER appear on THIS frame's
            // stack. Every touch happens inside the NoInlining helper, whose frame
            // dies at return; the alias is dropped there before returning.
            var (weak, holder) = MakeAndDrop();
            var (ndAlive, released, refCount, firstValue, weakDisposer) = ObserveWhileAliasHeld_ThenDropAlias(weak, holder);

            ndAlive.Should().BeFalse("NDArray should be collected after GC");
            released.Should().BeFalse("the slice alias could still read the buffer");
            refCount.Should().Be(1, "an array has no finalizer: the reference of one that was dropped stays counted");
            firstValue.Should().Be(0d, "the aliased buffer stays readable");

            // The alias was dropped inside the helper: the block's own finalizer
            // must now reclaim the buffer, whatever the count says. Young collection
            // first (the Disposer is at most gen 1 here), full ones only if it survived —
            // as strong as the full collection this replaced (GcQuiescence.WaitCollected).
            GcQuiescence.WaitCollected(weakDisposer);

            weakDisposer.IsAlive.Should().BeFalse(
                "once the last alias dies the Disposer finalizes — freeing (and pooling) the buffer");
            GC.KeepAlive(holder);

            [MethodImpl(MethodImplOptions.NoInlining)]
            static (WeakReference weak, IArraySlice[] holder) MakeAndDrop()
            {
                var a = new NDArray(NPTypeCode.Double, new Shape(10_000), fillZeros: true);
                return (new WeakReference(a), new[] { a.Storage.InternalArray });
            }

            [MethodImpl(MethodImplOptions.NoInlining)]
            static (bool ndAlive, bool released, long refCount, double firstValue, WeakReference weakDisposer)
                ObserveWhileAliasHeld_ThenDropAlias(WeakReference weak, IArraySlice[] holder)
            {
                // The wrapper was allocated a moment ago: a young collection finds it, a full
                // one is the fallback if it somehow survived (GcQuiescence.WaitCollected).
                GcQuiescence.WaitCollected(weak);

                var slice = holder[0];
                var result = (weak.IsAlive, slice.IsReleased, GetRefCount(slice),
                    slice.GetIndex<double>(0), new WeakReference(GetDisposer(slice)));
                holder[0] = null;   // drop the last alias before this frame dies
                return result;
            }
        }

        // ----- concurrency ---------------------------------------------------

        [TestMethod]
        public void ConcurrentAddRefRelease_PreservesCount()
        {
            const int threads = 32;
            const int opsPerThread = 1_000;

            var a = np.arange(1_000);
            var slice = a.Storage.InternalArray;
            int addRefFails = 0;

            var tasks = new Task[threads];
            for (int t = 0; t < threads; t++)
            {
                tasks[t] = Task.Run(() =>
                {
                    for (int i = 0; i < opsPerThread; i++)
                    {
                        if (!slice.TryAddRef()) Interlocked.Increment(ref addRefFails);
                        slice.Release();
                    }
                });
            }
            Task.WaitAll(tasks);

            addRefFails.Should().Be(0);
            GetRefCount(slice).Should().Be(1);
            slice.IsReleased.Should().BeFalse();

            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void ParallelDispose_ReleasesExactlyOnce()
        {
            const int threads = 50;
            var a = np.arange(1_000);
            var slice = a.Storage.InternalArray;

            var tasks = new Task[threads];
            for (int t = 0; t < threads; t++)
                tasks[t] = Task.Run(() => a.Dispose());
            Task.WaitAll(tasks);

            a.IsDisposed.Should().BeTrue();
            slice.IsReleased.Should().BeTrue();
            // Even with N parallel disposes, refCount drops to -1 exactly once.
            GetRefCount(slice).Should().Be(-1);
        }

        [TestMethod]
        public void RaceAddRefVsRelease_NeverCorrupts()
        {
            // Adversarial race: thread B tries to AddRef while thread A
            // brings refCount to 0 via Release. The invariant is:
            // "if TryAddRef returned true, the block is NOT released."
            const int iterations = 10_000;
            int corruptions = 0;

            for (int iter = 0; iter < iterations; iter++)
            {
                var a = np.arange(10);
                var slice = a.Storage.InternalArray;
                bool t2Result = false;

                var t1 = Task.Run(() => a.Dispose());
                var t2 = Task.Run(() => t2Result = slice.TryAddRef());
                Task.WaitAll(t1, t2);

                if (t2Result && slice.IsReleased)
                    Interlocked.Increment(ref corruptions);

                if (t2Result) slice.Release();
            }

            corruptions.Should().Be(0);
        }

        // ----- stray release self-healing ------------------------------------

        [TestMethod]
        public void StrayReleases_OnFreedBlock_SelfHeal()
        {
            var a = np.arange(10);
            var slice = a.Storage.InternalArray;
            a.Dispose();
            GetRefCount(slice).Should().Be(-1);

            for (int i = 0; i < 100; i++)
                slice.Release();

            GetRefCount(slice).Should().Be(-1, "stray Releases must self-heal");
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void TryAddRef_OnReleasedBlock_AlwaysFalse()
        {
            var a = np.arange(10);
            var slice = a.Storage.InternalArray;
            a.Dispose();

            for (int i = 0; i < 100; i++)
                slice.TryAddRef().Should().BeFalse();

            GetRefCount(slice).Should().Be(-1);
        }

        // ----- non-owning wraps ----------------------------------------------

        [TestMethod]
        public unsafe void WrapAllocation_IsImmortal()
        {
            var buf = (int*)NativeMemory.Alloc(40);
            try
            {
                var block = new UnmanagedMemoryBlock<int>(buf, 10);
                block.IsReleased.Should().BeFalse();

                block.TryAddRef().Should().BeTrue();
                block.Release();
                block.IsReleased.Should().BeFalse("wraps don't track refcount");

                for (int i = 0; i < 100; i++)
                    block.Release();
                block.IsReleased.Should().BeFalse("Wrap Release is a no-op");
            }
            finally
            {
                NativeMemory.Free(buf);
            }
        }

        [TestMethod]
        public unsafe void WrapAllocation_ConcurrentAccess_IsSafe()
        {
            var buf = (int*)NativeMemory.Alloc(40);
            try
            {
                var block = new UnmanagedMemoryBlock<int>(buf, 10);
                var tasks = new Task[20];
                for (int t = 0; t < tasks.Length; t++)
                {
                    tasks[t] = Task.Run(() =>
                    {
                        for (int i = 0; i < 1_000; i++)
                        {
                            block.TryAddRef();
                            block.Release();
                        }
                    });
                }
                Task.WaitAll(tasks);
                block.IsReleased.Should().BeFalse();
            }
            finally
            {
                NativeMemory.Free(buf);
            }
        }

        // ----- GCHandle (FromArray) ------------------------------------------

        [TestMethod]
        public void GCHandleAllocation_DisposeFreesPin_NotManagedArray()
        {
            int[] data = { 1, 2, 3, 4, 5 };
            var a = new NDArray(data);
            var slice = a.Storage.InternalArray;
            slice.IsReleased.Should().BeFalse();

            a.Dispose();

            slice.IsReleased.Should().BeTrue();
            // Managed array survives — only the pin was released.
            data[0] = 999;
            data[0].Should().Be(999);
        }

        // ----- null-storage safety -------------------------------------------

        [TestMethod]
        public void Dispose_OnTypeOnlyConstructed_NDArray_DoesNotThrow()
        {
            var a = new NDArray(typeof(int));
            a.Storage.InternalArray.Should().BeNull();

            Action act = () => a.Dispose();
            act.Should().NotThrow();
            a.IsDisposed.Should().BeTrue();
        }

        // ----- alloc churn / no memory leak ----------------------------------

        /// <summary>
        ///     Every one of 10k alloc+dispose cycles must release its buffer at <c>Dispose</c>, not
        ///     at some later finalization.
        /// </summary>
        /// <remarks>
        ///     This assertion used to read <c>Process.WorkingSet64</c> and require less than 20 MiB
        ///     of growth. That measured the C allocator's retention policy, not NumSharp's: freed
        ///     unmanaged pages are returned to the allocator's free list, and whether the allocator
        ///     then returns them to the OS differs by platform — Windows trims and reads 0 MiB,
        ///     glibc largely does not. A leak of all 10k buffers (800 MB) and a clean run were
        ///     equally capable of passing or failing it depending on the OS.
        ///
        ///     The refcount is the real signal and it is exact: <c>IsReleased</c> flips the moment
        ///     the last reference drops. Checking it on every cycle turns "roughly how much memory
        ///     is the process holding" into "did this specific buffer get freed, 10,000 times" —
        ///     deterministic, platform-independent, and it fails on the first missed release.
        /// </remarks>
        [TestMethod]
        public void AllocAndDispose_TenThousandTimes_ReleasesEveryBuffer()
        {
            for (int i = 0; i < 10_000; i++)
            {
                var a = new NDArray(NPTypeCode.Double, new Shape(10_000), fillZeros: false);
                var buffer = a.Storage.InternalArray;

                buffer.IsReleased.Should().BeFalse("cycle {0}'s buffer is live before Dispose", i);

                a.Dispose();

                a.IsDisposed.Should().BeTrue("cycle {0} was disposed", i);
                buffer.IsReleased.Should().BeTrue(
                    "cycle {0}'s buffer must be freed AT Dispose, not left to the finalizer", i);
            }
        }

        // ====================================================================
        //   Lessons learned — view chain, dtype coverage, creation paths,
        //   ergonomic patterns, cross-thread behavior.
        // ====================================================================

        // ----- view chains (slice of slice of slice) -------------------------

        [TestMethod]
        public void ViewChain_ThreeLevels_AllShareRefCount()
        {
            // Lesson: every view-creating operation MUST bump refcount via
            // InitializeArc. A three-level chain produces refCount = 4 (owner + 3 views).
            var a = np.arange(100);
            var slice = a.Storage.InternalArray;

            var v1 = a["10:90"];
            var v2 = v1["10:70"];
            var v3 = v2["10:50"];
            GetRefCount(slice).Should().Be(4);

            v1.Dispose();
            v2.Dispose();
            v3.Dispose();
            GetRefCount(slice).Should().Be(1);
            slice.IsReleased.Should().BeFalse();

            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void ViewChain_DisposeOrder_DoesNotMatter()
        {
            // Reverse the dispose order — refcount must still reach 0.
            var a = np.arange(100);
            var slice = a.Storage.InternalArray;
            var v1 = a["10:90"];
            var v2 = v1["10:70"];
            var v3 = v2["10:50"];

            // Dispose owner first, then views in arbitrary order
            a.Dispose();
            slice.IsReleased.Should().BeFalse("3 views still alive");

            v2.Dispose();
            slice.IsReleased.Should().BeFalse("2 views still alive");

            v3.Dispose();
            slice.IsReleased.Should().BeFalse("1 view still alive");

            v1.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- reshape: contig (view) vs non-contig (copy) -------------------

        [TestMethod]
        public void ReshapeContiguous_SharesRefCount()
        {
            // Contig reshape returns a VIEW — must share refcount.
            var a = np.arange(12);
            var slice = a.Storage.InternalArray;

            var b = a.reshape(3, 4);
            GetRefCount(slice).Should().Be(2, "reshape view must add a ref");

            a.Dispose();
            slice.IsReleased.Should().BeFalse("b still alive");

            b.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void ReshapeNonContiguous_AllocatesNewOwningBuffer()
        {
            // Non-contig reshape (e.g. of a transposed array) returns a COPY —
            // the copy has its own MemoryBlock, independent of the parent's
            // MemoryBlock. ReshapeCore disposes its internal copy wrapper
            // eagerly (the returned view holds the ONE remaining counted ref),
            // so the returned NDArray is the sole owner and the last Dispose
            // frees deterministically — no orphan intermediate, no finalizer
            // drain.
            var raw = np.arange(12);
            var a = raw.reshape(3, 4);
            var b = a.T;                  // 4x3 transposed view
            var b_slice = b.Storage.InternalArray;

            // Reshaping the transposed view forces a materialized copy
            var c = b.reshape(12);
            var c_slice = c.Storage.InternalArray;

            object.ReferenceEquals(c_slice, b_slice).Should().BeFalse(
                "non-contig reshape must allocate a new owning buffer");

            // The semantic that matters: disposing parents must NOT affect
            // the copy. Buffers are independent.
            raw.Dispose();
            a.Dispose();
            b.Dispose();
            c_slice.IsReleased.Should().BeFalse("copy is independent of parent chain");
            b_slice.IsReleased.Should().BeTrue("parent chain released — sources gone");

            c.Dispose();
            // c held the ONE counted reference (ReshapeCore disposed its internal copy
            // wrapper eagerly), so this LAST deterministic Dispose frees at refcount 0 —
            // the ARC contract's eager-free path, which an orphan intermediate would
            // block, as its reference would stay counted. (The raw
            // _refCount of a released disposer is a sentinel, so only the release state
            // is asserted — the same shape as ReshapeContiguous_SharesRefCount.)
            c_slice.IsReleased.Should().BeTrue("last counted ref disposed — the copy's buffer frees eagerly");
        }

        // ----- transpose / negative-stride / strided views -------------------

        [TestMethod]
        public void Transpose_ParticipatesInRefCount()
        {
            // Hold every NDArray explicitly. Chained creation
            // (np.arange(N).reshape(...)) pins the intermediate in Debug
            // builds and produces a non-zero "initial" we can't drive to -1.
            var raw = np.arange(12);
            var a = raw.reshape(3, 4);
            var slice = a.Storage.InternalArray;
            var initial = GetRefCount(slice);

            var t = a.T;
            GetRefCount(slice).Should().Be(initial + 1, "transpose view must AddRef");

            t.Dispose();
            GetRefCount(slice).Should().Be(initial);

            a.Dispose();
            raw.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void NegativeStride_ParticipatesInRefCount()
        {
            var a = np.arange(10);
            var slice = a.Storage.InternalArray;
            var rev = a["::-1"];
            GetRefCount(slice).Should().Be(2);

            rev.Dispose();
            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- explicit copy independence ------------------------------------

        [TestMethod]
        public void Copy_AllocatesIndependentBuffer()
        {
            var a = np.arange(100);
            var a_slice = a.Storage.InternalArray;

            var b = a.copy();
            var b_slice = b.Storage.InternalArray;

            object.ReferenceEquals(a_slice, b_slice).Should().BeFalse();
            GetRefCount(a_slice).Should().Be(1);
            GetRefCount(b_slice).Should().Be(1);

            a.Dispose();
            a_slice.IsReleased.Should().BeTrue();
            b_slice.IsReleased.Should().BeFalse("copy is independent");

            b.Dispose();
            b_slice.IsReleased.Should().BeTrue();
        }

        // ----- creation-path coverage ----------------------------------------

        [DataTestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.SByte)]
        [DataRow(NPTypeCode.Byte)]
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
        public void DtypeCoverage_AllParticipateInRefCount(NPTypeCode tc)
        {
            var a = new NDArray(tc, new Shape(100), fillZeros: true);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);
            slice.IsReleased.Should().BeFalse();

            a.Dispose();

            slice.IsReleased.Should().BeTrue();
            GetRefCount(slice).Should().Be(-1);
        }

        [TestMethod]
        public void NpZeros_OwnsRefCount()
        {
            var a = np.zeros(new Shape(50), NPTypeCode.Double);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);
            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void NpOnes_OwnsRefCount()
        {
            var a = np.ones(new Shape(50), NPTypeCode.Double);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);
            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void NpEmpty_OwnsRefCount()
        {
            var a = np.empty(new Shape(50), NPTypeCode.Double);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);
            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void NpArange_OwnsRefCount()
        {
            var a = np.arange(50);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);
            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- ergonomic patterns --------------------------------------------

        [TestMethod]
        public void UsingStatement_ReleasesAtScopeExit()
        {
            // Lesson: NDArray's IDisposable lets users opt into deterministic
            // release via `using` — without forcing it on every call site.
            IArraySlice captured;
            using (var a = np.arange(1000))
            {
                captured = a.Storage.InternalArray;
                GetRefCount(captured).Should().Be(1);
                captured.IsReleased.Should().BeFalse();
            }
            captured.IsReleased.Should().BeTrue("`using` should atomically free at scope exit");
        }

        [TestMethod]
        public void UsingStatement_Nested_FreesInReverseOrder()
        {
            IArraySlice innerSlice = null!;
            IArraySlice outerSlice = null!;
            using (var outer = np.arange(100))
            {
                outerSlice = outer.Storage.InternalArray;
                using (var inner = np.arange(50))
                {
                    innerSlice = inner.Storage.InternalArray;
                    outerSlice.IsReleased.Should().BeFalse();
                    innerSlice.IsReleased.Should().BeFalse();
                }
                innerSlice.IsReleased.Should().BeTrue("inner releases first");
                outerSlice.IsReleased.Should().BeFalse("outer still alive");
            }
            outerSlice.IsReleased.Should().BeTrue();
        }

        // ----- cross-thread disposal -----------------------------------------

        [TestMethod]
        public void CrossThread_Dispose_Works()
        {
            // Allocate on one thread, dispose on another.
            // ARC is thread-safe by construction so this must Just Work.
            NDArray a = null!;
            IArraySlice slice = null!;
            var allocThread = new Thread(() =>
            {
                a = np.arange(1000);
                slice = a.Storage.InternalArray;
            });
            allocThread.Start();
            allocThread.Join();

            GetRefCount(slice).Should().Be(1);

            var disposeThread = new Thread(() => a.Dispose());
            disposeThread.Start();
            disposeThread.Join();

            slice.IsReleased.Should().BeTrue();
            GetRefCount(slice).Should().Be(-1);
        }

        [TestMethod]
        public unsafe void CrossThread_View_ReadsAndDisposes()
        {
            // Use raw address indexing — view[i] would build per-element
            // orphan NDArrays that bump refcount and prevent reaching 0.
            // Use long* because np.arange returns Int64 by default.
            var a = np.arange(100);
            var slice = a.Storage.InternalArray;
            var view = a["10:50"];

            long sum = 0;
            var t = new Thread(() =>
            {
                long* ptr = (long*)view.Storage.Address;
                for (int i = 0; i < view.shape[0]; i++)
                    sum += ptr[i];
                view.Dispose();
            });
            t.Start();
            t.Join();

            sum.Should().Be(10 + 11 + 12 + 13 + 14 + 15 + 16 + 17 + 18 + 19 +
                            20 + 21 + 22 + 23 + 24 + 25 + 26 + 27 + 28 + 29 +
                            30 + 31 + 32 + 33 + 34 + 35 + 36 + 37 + 38 + 39 +
                            40 + 41 + 42 + 43 + 44 + 45 + 46 + 47 + 48 + 49);
            slice.IsReleased.Should().BeFalse("parent still alive");

            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- refcount accumulation -----------------------------------------

        [TestMethod]
        public void ManyAddRefs_AccumulateCorrectly()
        {
            var a = np.arange(10);
            var slice = a.Storage.InternalArray;

            for (int i = 0; i < 1000; i++)
                slice.TryAddRef().Should().BeTrue();
            GetRefCount(slice).Should().Be(1001);

            for (int i = 0; i < 1000; i++)
                slice.Release();
            GetRefCount(slice).Should().Be(1);
            slice.IsReleased.Should().BeFalse();

            a.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- weak reference proves GC eligibility --------------------------

        [TestMethod]
        public void DisposedNDArray_BecomesCollectable()
        {
            // After Dispose, the NDArray itself is also a regular GC candidate.
            // GC.SuppressFinalize was called so it doesn't even enter the
            // finalizer queue.
            static WeakReference MakeAndDispose()
            {
                var a = np.arange(1000);
                a.Dispose();
                return new WeakReference(a);
            }

            var w = MakeAndDispose();
            // Young collection first, full ones only if it survived (GcQuiescence.WaitCollected).
            GcQuiescence.WaitCollected(w);

            w.IsAlive.Should().BeFalse();
        }

        /// <summary>
        ///     An array nobody disposes is collected like any object, in one collection: it has no finalizer that would keep it for
        ///     another.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when it survives, or takes its reference or its
        ///     buffer with it.</exception>
        [TestMethod]
        public void UndisposedNDArray_BecomesCollectable_AndLeavesItsReference()
        {
            static (WeakReference weak, IArraySlice slice) MakeAndDrop()
            {
                var a = new NDArray(NPTypeCode.Double, new Shape(1000), fillZeros: false);
                return (new WeakReference(a), a.Storage.InternalArray);
            }

            var (w, slice) = MakeAndDrop();

            // The wrapper is young: a young collection finds it; full collections only if it
            // survived (GcQuiescence.WaitCollected).
            GcQuiescence.WaitCollected(w);

            w.IsAlive.Should().BeFalse("NDArray should be reclaimed");
            slice.IsReleased.Should().BeFalse(
                "this reachable slice alias can still read the buffer; " +
                "the block's own finalizer frees it only after the alias dies");
            GetRefCount(slice).Should().Be(1, "nothing gives a dropped array's reference back");
        }

        // ----- multi-NDArray same Storage (manual sharing) -------------------

        [TestMethod]
        public void MultipleNDArrays_SameStorageReference_EachBumpsRefCount()
        {
            // Anti-pattern: two NDArrays manually wrapping the same Storage.
            // This SHOULDN'T be common, but if it happens, each ctor must
            // independently bump refcount so disposing one doesn't break the
            // other.
            var a = np.arange(50);
            var slice = a.Storage.InternalArray;
            GetRefCount(slice).Should().Be(1);

            // Manually create another wrapper around the SAME storage
            var alias = new NDArray(a.Storage);
            GetRefCount(slice).Should().Be(2);

            a.Dispose();
            slice.IsReleased.Should().BeFalse("alias still alive");

            alias.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        // ----- bare-storage alias survives its array's collection -------------

        /// <summary>
        ///     The <c>SlicingWithNegativeIndex1</c> macOS-CI use-after-free, made
        ///     deterministic: the <c>np.arange</c> NDArray temp dies immediately while its
        ///     buffer is aliased by a bare <see cref="UnmanagedStorage"/> (which holds no
        ///     counted ARC reference). Collecting the temp must free nothing: a free here
        ///     returned the buffer to the pool under the live alias, so the next same-size
        ///     allocation overwrote it (CI read 0 where 8 was stored).
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the temp survives a collection, or the
        ///     buffer does not.</exception>
        /// <remarks>
        ///     Each iteration collects the temp with a YOUNG collection and proves through a weak
        ///     reference that it is gone in THIS iteration (<see cref="GcQuiescence.WaitCollected(WeakReference, int)"/>:
        ///     full collections only should it have been promoted), so an iteration cannot pass
        ///     vacuously. A full collection per iteration (the original form) marked the whole test-run
        ///     heap — ~95 ms each in a full suite run, 19 s for this loop.
        /// </remarks>
        [TestMethod]
        public void AliasedBaseBuffer_SurvivesTheCollectionOfItsLastNDArray()
        {
            [MethodImpl(MethodImplOptions.NoInlining)]
            static (UnmanagedStorage storage, WeakReference temp) Make()
            {
                var temp = np.arange(10);
                return (new UnmanagedStorage(temp.GetData(), new Shape(1, 10)), new WeakReference(temp));
            }

            for (int i = 0; i < 200; i++)
            {
                var (a, temp) = Make();
                GcQuiescence.WaitCollected(temp).Should().BeTrue("iteration {0}: nothing reaches the arange temp", i);
                a.InternalArray.IsReleased.Should().BeFalse(
                    "iteration {0}: the aliased base buffer must survive the arange temp", i);
                // A same-size allocation would steal a wrongly-pooled buffer and
                // overwrite it — while the alias is reachable it gets fresh memory.
                using var thief = np.full(new Shape(10), 7777L, np.int64);
                // The view is 0-d, so its element is read without coordinates (two would be "too many indices").
                a.GetView(":, 1:").GetView("-1, -2").GetValue<long>().Should().Be(8L,
                    "iteration {0}: the alias must still read the arange data", i);
            }
        }

        // ----- byte-reinterpreting aliases -----------------------------------
        //
        // A complex array's real / imaginary lane (np.real, np.imag, .real, .imag), view(dtype) and getfield carve
        // a NEW slice of another element type over the owner's memory. It used to be a plain non-owning wrap, which
        // counted the alias NDArray's reference on an immortal marker: disposing the owner returned its buffer to the
        // pool while the alias still read it, so the alias showed the NEXT same-size allocation. That is how
        // np.linalg.eigvals' real result (a lane view of the complex result its [NDScoped] wrapper disposes) and
        // numpy.polynomial's {p}roots read another call's eigenvalues. The alias now forwards its reference counting
        // to the owner's block (ArraySlice.WrapShared), exactly as an ordinary view shares the owner's slice.

        /// <summary>The byte-reinterpreting aliases, each built over a fresh owner: (name, owner, alias, alias values).</summary>
        private static (string name, NDArray owner, NDArray alias, double[] want)[] ReinterpretingAliases()
        {
            NDArray Z() => np.array(new[] { new System.Numerics.Complex(1, 2), new System.Numerics.Complex(3, 4) });
            NDArray F() => np.array(new[] { 1.5, 2.5, 3.5, 4.5 });
            var z1 = Z(); var z2 = Z(); var z3 = Z(); var z4 = Z(); var z5 = Z(); var f1 = F(); var f2 = F(); var f3 = F();
            return new[]
            {
                ("np.real", z1, np.real(z1), new[] { 1.0, 3.0 }),
                ("np.imag", z2, np.imag(z2), new[] { 2.0, 4.0 }),
                ("ndarray.real", z3, z3.real, new[] { 1.0, 3.0 }),
                ("ndarray.imag", z4, z4.imag, new[] { 2.0, 4.0 }),
                ("view(float64) of complex128", z5, z5.view(np.float64), new[] { 1.0, 2.0, 3.0, 4.0 }),
                ("view(int64) of float64", f1, f1.view(np.int64), new[] { 1.5, 2.5, 3.5, 4.5 }.Select(v => (double)BitConverter.DoubleToInt64Bits(v)).ToArray()),
                ("view(uint8) of float64", f2, f2.view(np.uint8), BitConverter.GetBytes(1.5).Concat(BitConverter.GetBytes(2.5)).Concat(BitConverter.GetBytes(3.5)).Concat(BitConverter.GetBytes(4.5)).Select(b => (double)b).ToArray()),
                ("getfield(float32, 4)", f3, f3.getfield(np.float32, 4), new[] { 1.5, 2.5, 3.5, 4.5 }.Select(v => (double)BitConverter.Int32BitsToSingle((int)(BitConverter.DoubleToInt64Bits(v) >> 32))).ToArray()),
            };
        }

        /// <summary>An alias's values, read element by element in logical order as doubles (exact for every dtype here).</summary>
        private static double[] Values(NDArray a) => Enumerable.Range(0, (int)a.size).Select(i => Convert.ToDouble(a.GetAtIndex(i))).ToArray();

        [TestMethod]
        public void ReinterpretingAlias_SurvivesItsOwnersDispose()
        {
            foreach (var (name, owner, alias, want) in ReinterpretingAliases())
            {
                var ownerSlice = owner.Storage.InternalArray;
                long bytes = owner.size * owner.dtypesize;
                owner.Dispose();
                ownerSlice.IsReleased.Should().BeFalse($"{name}: the alias still holds a counted reference on the owner's buffer");
                // A same-size allocation (pool reuse is by exact byte size) would land on a wrongly freed buffer.
                using (var thief1 = np.full(new Shape(bytes), (byte)0xAB))
                using (var thief2 = np.full(new Shape(bytes / 8), -12345.0))
                    Values(alias).Should().Equal(want, $"{name}: the alias must still read the owner's data");
                alias.Dispose();
                ownerSlice.IsReleased.Should().BeTrue($"{name}: the alias held the last reference");
                GetRefCount(ownerSlice).Should().Be(-1, $"{name}: freed exactly once");
            }
        }

        [TestMethod]
        public void ReinterpretingAlias_CountsOnTheOwnersBlock_InEitherDisposeOrder()
        {
            var z = np.array(new[] { new System.Numerics.Complex(1, 2), new System.Numerics.Complex(3, 4) });
            var slice = z.Storage.InternalArray;
            var re = np.real(z);
            var im = np.imag(z);
            GetRefCount(slice).Should().Be(3, "the owner and both lanes are counted on the owner's block");
            re.Dispose();
            GetRefCount(slice).Should().Be(2);
            z.Dispose();
            GetRefCount(slice).Should().Be(1);
            slice.IsReleased.Should().BeFalse();
            Values(im).Should().Equal(2.0, 4.0);
            im.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void ReinterpretingAlias_OfAnAlias_ForwardsToTheBlockThatOwnsTheMemory()
        {
            var z = np.array(new[] { new System.Numerics.Complex(1.5, -2.5), new System.Numerics.Complex(3.5, 4.5) });
            var slice = z.Storage.InternalArray;
            var lane = np.real(z);
            var bits = lane.view(np.int64);       // an alias of an alias: the chain reaches z's block
            lane.Dispose();
            z.Dispose();
            slice.IsReleased.Should().BeFalse("the int64 view of the lane still references z's buffer");
            using (var thief = np.full(new Shape(4), -1.0))
                bits.GetInt64(1).Should().Be(BitConverter.DoubleToInt64Bits(3.5));
            bits.Dispose();
            slice.IsReleased.Should().BeTrue();
        }

        [TestMethod]
        public void ReinterpretingAlias_ResizeRefcheck_SeesTheAlias()
        {
            // NumPy: z.real references z's data, so z.resize(...) refuses until it is gone (refcheck=True).
            var z = np.zeros(new Shape(2), np.complex128);
            var re = z.real;
            z.Invoking(a => a.resize(new Shape(4))).Should().Throw<Exception>()
                .WithMessage("cannot resize an array that references or is referenced*");
            re.Dispose();
            z.resize(new Shape(4));
            z.size.Should().Be(4);
            z.Dispose();
        }
    }
}
