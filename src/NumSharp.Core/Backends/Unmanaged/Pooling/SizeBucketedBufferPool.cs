using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;

namespace NumSharp.Backends.Unmanaged.Pooling
{
    /// <summary>
    ///     Thread-safe pool of recently-freed unmanaged buffers, bucketed by
    ///     exact byte size. Acts as a tcache-like front for
    ///     <see cref="NativeMemory.Alloc(nuint)"/> /
    ///     <see cref="NativeMemory.Free(void*)"/>: a successful Take is just
    ///     a pop from a per-size bucket. A failed
    ///     Take falls through to NativeMemory.Alloc.
    ///
    ///     WHY THIS EXISTS
    ///     ---------------
    ///     Profiling NumSharp's binary-op pipeline shows ~500 µs of every
    ///     1024×1024 float32 `a + b` is spent on first-touch overhead of the
    ///     fresh output buffer — page-faulting each cache line on first write
    ///     plus the kernel-mode cost of <see cref="NativeMemory.Alloc"/>
    ///     reaching out to the OS for a fresh chunk. NumPy hides the same
    ///     cost via glibc tcache reuse: a buffer freed by the previous op is
    ///     handed back warm to the next call. This pool replicates that
    ///     behaviour at the NumSharp layer.
    ///
    ///     GC PACING — the promptness gap vs NumPy (Wave 2.5)
    ///     --------------------------------------------------
    ///     NumPy frees a dropped temporary the INSTANT its refcount hits zero,
    ///     so the very next allocation reuses the same warm block. NumSharp's
    ///     dropped-but-undisposed <c>NDArray</c> returns its buffer only via
    ///     the block Disposer's FINALIZER, which runs only after a GC collects
    ///     the wrapper graph. In a tight allocating loop the managed garbage
    ///     per op is tiny (~a few hundred bytes), so gen-0 collections are
    ///     thousands of calls apart — the pool starves and every call pays a
    ///     cold <c>NativeMemory.Alloc</c> plus first-touch page faults
    ///     (measured: 1K float32 unary 16% hit-rate; 100K ~35 µs/op of soft
    ///     faults — 7× the kernel's own time).
    ///
    ///     A miss or low bucket requests a blocking, non-compacting gen-0
    ///     collection after a window of net growth in buffers still in use.
    ///     Check BEFORE charging the new buffer. Its owner does not exist
    ///     yet, so even one very large request cannot collect its own wrapper.
    ///     A caller disposing one result before requesting the next therefore
    ///     adds no pressure to this window. Dropped wrappers still accumulate
    ///     until a collection queues their finalizers and refills the buckets.
    ///     Opt-out: <c>NUMSHARP_POOL_GC_PACING=0</c>; window:
    ///     <c>NUMSHARP_POOL_GC_PACING_MB</c> (default 16).
    ///
    ///     GC PRESSURE — coarse chunks, not per-call (Wave 2.5)
    ///     ----------------------------------------------------
    ///     Wave 2.4 registered <see cref="GC.AddMemoryPressure"/> on every
    ///     Take and removed it on every Return. Two measured pathologies:
    ///     the Add/Remove pair costs ~55 ns per op, and the churn drove the
    ///     GC into CONSTANT full gen-2 collections in allocating loops
    ///     (100K float32 unary: a full GC every ~24 calls — ~12 µs/op of GC
    ///     time; every collection observed was gen 2). Pressure now tracks
    ///     the pool's OUTSTANDING bytes (taken − returned, i.e. what user
    ///     code actually holds) in <see cref="PressureChunkBytes"/> chunks:
    ///     the hot path pays two interlocked adds, and the GC only hears
    ///     about net growth/shrink at 64 MiB granularity — enough for the
    ///     issue #501 protection (a process holding gigabytes of native
    ///     arrays still pushes the GC to collect) without per-op churn.
    ///     Reclamation promptness inside the window is the pacing trigger's
    ///     job, not pressure's.
    ///
    ///     SIZING POLICY
    ///     -------------
    ///     • The window is <see cref="MinPoolableBytes"/> (1 B) to
    ///       <see cref="MaxPoolableBytes"/> (64 MiB) — Wave 2.4 opened both
    ///       ends: the 1000-element float32 result (4000 B) missed the old
    ///       4 KiB floor by 96 bytes, and every 4M-element output (16–32 MiB)
    ///       missed the old 1 MiB cap, paying ~2× in demand-zero page faults
    ///       per call (in-place toggle-verified: P1 contig add 4M 3.37→1.74 ms).
    ///     • At and above the cap there are no per-size buckets. Uninitialized
    ///       blocks can reuse one exact-size slot, shared with fills and matrices.
    ///       Zero-initialized blocks still use the zero allocator.
    ///     • Per-bucket caps are DYNAMIC (Wave 2.5): finalizer-driven returns
    ///       arrive in one burst per collection — up to a whole pacing window
    ///       of buffers at once. The old flat cap of 8 discarded ~95% of each
    ///       burst (measured: 20K-call 1K loop → 3.3K pooled, 16K freed) and
    ///       re-starved the loop. A bucket now holds up to one pacing window
    ///       of bytes: <c>cap = PaceThresholdBytes / size</c>, clamped to
    ///       [<see cref="MaxBuffersPerBucket"/> .. <see cref="MaxBuffersPerDynamicBucket"/>]
    ///       below <see cref="LargeBucketThreshold"/> and to
    ///       [<see cref="MaxBuffersPerLargeBucket"/> .. window] at/above it —
    ///       so per-bucket resident stays ≈ the pacing window (16 MiB default)
    ///       for mid sizes and keeps the old floor of 2 for huge buffers.
    ///     • Bucket key is the EXACT byte count requested (no rounding).
    ///       Same-size repeated allocs are the dominant pattern in element-
    ///       wise ops; rounding to power-of-2 would waste memory and break
    ///       exact-fit reuse for typical workloads (e.g. 4 MiB float32 1K×1K).
    ///
    ///     CORRECTNESS
    ///     -----------
    ///     • Stored buffers are NOT zero-filled. Callers that need zeroed
    ///       memory must zero on Take (the same contract NativeMemory.Alloc
    ///       has).
    ///     • Buffer ownership transfers fully on Take: the pool no longer
    ///       references the pointer, so subsequent Return calls aren't
    ///       at risk of double-pop.
    ///     • Return is best-effort: when the bucket is full or the size
    ///       falls outside the pool's window the pointer is freed
    ///       immediately via <see cref="NativeMemory.Free"/>.
    ///     • Return must be given the size the buffer was taken with: the
    ///       size selects the bucket AND tells whether the buffer has an
    ///       alignment header (see ALIGNMENT).
    ///
    ///     ALIGNMENT (2026-10-10)
    ///     ----------------------
    ///     A buffer of <see cref="AlignedMinBytes"/> (one page) or more
    ///     starts on a <see cref="BufferAlignment"/>-byte boundary, whether it
    ///     is fresh, zeroed, reused from a bucket or outside the pooled
    ///     window. The C allocator aligns to 16 bytes, so half of all
    ///     buffers used to start in the middle of a 32-byte vector, where
    ///     every second vector load or store of a SIMD kernel crosses a
    ///     cache line. A kernel can align ONE of its streams with a scalar
    ///     prefix; only the allocator can align all of them. Measured on
    ///     the comparison benchmark (two arrays of 100,000 elements, the
    ///     result fresh): float64 20.0 -> 15.1 us, float32 10.6 -> 8.5,
    ///     int32 11.4 -> 9.4, int16 6.4 -> 5.7; 82 of 614 cells at that size
    ///     ran 10 percent or more faster, and the cells at 1,000 and at
    ///     10,000,000 elements did not move. The cost is
    ///     <see cref="AlignedOverheadBytes"/> (80) bytes a buffer.
    ///     The boundary is a cache line, NOT a page: buffers that all start
    ///     at one page offset put every stream of a many-operand kernel in
    ///     the same cache set at each step.
    /// </summary>
    public static unsafe class SizeBucketedBufferPool
    {
        /// <summary>
        ///     Minimum allocation size to pool (bytes). Wave 2.4 lowered this
        ///     from 4096 to 1: the small-N hot path (e.g. a 1000-element
        ///     float32 ufunc result = 4000 bytes) sat just under the old
        ///     threshold and paid a fresh NativeMemory.Alloc + GC memory
        ///     pressure pair on EVERY call. Tiny buckets cost almost nothing
        ///     resident and a pool hit skips the cold alloc entirely.
        /// </summary>
        public const long MinPoolableBytes = 1;

        /// <summary>
        ///     Maximum allocation size to pool (bytes). Wave 2.4 raised this
        ///     from 1 MiB to 64 MiB: the dominant benchmark/e2e shapes (4M
        ///     elements = 16 MiB float32 / 32 MiB float64 outputs) all missed
        ///     the old cap and paid ~0.3–0.4 ms of first-touch page faults per
        ///     call — the "allocator tax" residual on every measured e2e
        ///     strided row. NumPy gets the same reuse for free from glibc's
        ///     arena caching. Resident growth is bounded by the per-bucket cap.
        /// </summary>
        public const long MaxPoolableBytes = 64L * 1024 * 1024;

        // On Windows the 8 MiB fill followed by a read favored cached stores. At 40 MB streaming
        // won both. On the Linux Xeon cached stores won even at 160 MB (docs/plans/creation-fill.md).
        internal static readonly long StreamingFillBytes = EnvVars.StreamingFillMB switch
        {
            <= 0 => long.MaxValue,
            int mb => mb * (1L << 20)
        };

        // Uninitialized blocks, scalar fills and dense square matrices share one slot. Raising MaxPoolableBytes would
        // keep multiple large blocks for EVERY distinct size and change the cost model of zeros/tri.
        internal static readonly long MaxFilledBytes = Math.Min(
            Math.Clamp(EnvVars.FillCacheMB, 0, 256) * (1L << 20),
            GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 16);

        private static readonly object FillLock = new();
        private static IntPtr _filled;
        private static long _lastFillBytes;

        // Uninitialized blocks can accept arbitrary contents. Matrices request zero
        // backing on a miss so cold callers only need to touch nonzero entries.
        internal static IntPtr TakeFilled(long bytes)
        {
            var ptr = TryTakeFilled(bytes);
            return ptr != IntPtr.Zero ? ptr : Take(bytes);
        }

        // Matrix kernels can leave most pages untouched on a miss. Recycled storage is
        // always dirty, regardless of the previous owner's dtype or final contents.
        internal static IntPtr TakeMatrix(long bytes, out bool zeroed)
        {
            Debug.Assert(!GuardPagesEnabled && bytes >= OsVirtualMemory.ThresholdBytes && bytes <= MaxFilledBytes);
            var ptr = TryTakeFilled(bytes);
            zeroed = ptr == IntPtr.Zero;
            return zeroed ? TakeZeroed(bytes) : ptr;
        }

        private static IntPtr TryTakeFilled(long bytes)
        {
            IntPtr ptr;
            long previous;
            lock (FillLock)
            {
                ptr = _filled;
                previous = _lastFillBytes;
                _filled = IntPtr.Zero;
            }
            if (ptr == IntPtr.Zero)
                return IntPtr.Zero;
            if (previous != bytes)
            {
                // Evict before allocating the new size, including on allocation failure.
                FreeFresh(ptr, previous);
                return IntPtr.Zero;
            }
            Interlocked.Increment(ref _hits);
            PaceIfStarved();
            AccountTake(bytes);
            return ptr;
        }

        internal static void ReturnFilled(IntPtr ptr, long bytes)
        {
            // A single result only records its size. Park a block after a second matching return.
            // Only the final owner gets here, including when a view outlives the original array.
            AccountReturn(bytes);
            var memory = GC.GetGCMemoryInfo();
            lock (FillLock)
            {
                if (_filled == IntPtr.Zero)
                {
                    if (_lastFillBytes == bytes && memory.MemoryLoadBytes < memory.HighMemoryLoadThresholdBytes)
                    {
                        _filled = ptr;
                        Interlocked.Increment(ref _returns);
                        return;
                    }
                    _lastFillBytes = bytes;
                }
            }
            // Do not let a declined matrix enter an ordinary bucket. Otherwise a
            // series of different eye sizes could retain a large block for each side.
            FreeFresh(ptr, bytes);
            Interlocked.Increment(ref _returnsFreed);
        }

        /// <summary>
        ///     Byte size at and below which a freshly allocated buffer comes back <b>dirty</b>, making a zero fill
        ///     (<c>np.zeros</c>, a zero-filled allocation) a genuine extra write over the whole buffer. Read through
        ///     <see cref="PrefersWriteOnce"/>.
        /// </summary>
        /// <remarks>
        ///     Measured, not guessed. Timing the two strategies for <c>tril</c> across 0.8 MB → 200 MB shows a sharp cliff
        ///     at 64 MiB: at 64 MB write-once takes 6.0 ms vs zeros+blit's 11.0 ms, while at 72 MB it inverts to 18.9 ms vs
        ///     13.5 ms. Past the ordinary bucket window (<see cref="MaxPoolableBytes"/>) a zeroed allocation gets
        ///     fresh pages even if the shared slot holds a dirty block, so only the retained part need be touched;
        ///     below it the memory is recycled and pre-zeroing doubles the traffic. The policy lives beside the window
        ///     because it is a fact about this allocator, not about the functions that consult it (np.tri, np.tril /
        ///     np.triu, the polynomial companion matrices, StringDType's cell arrays).
        /// </remarks>
        internal const long WriteOnceMaxBytes = 64L * 1024 * 1024;

        /// <summary>
        ///     Whether a buffer of <paramref name="totalBytes"/> should be allocated uninitialised and written once by
        ///     its producer (true), or zero-filled by the allocator with only the retained part written after (false).
        ///     The producer that takes the true branch must write or clear every byte itself.
        /// </summary>
        /// <param name="totalBytes">The buffer's size in bytes.</param>
        /// <returns>True up to <see cref="WriteOnceMaxBytes"/>, where a zero fill is an extra pass over recycled memory.</returns>
        internal static bool PrefersWriteOnce(long totalBytes) => totalBytes <= WriteOnceMaxBytes;

        /// <summary>
        ///     FLOOR of the dynamic per-bucket cap below <see cref="LargeBucketThreshold"/>
        ///     (the pre-Wave-2.5 flat cap). The effective cap is
        ///     <c>clamp(PaceThresholdBytes / size, MaxBuffersPerBucket, MaxBuffersPerDynamicBucket)</c>
        ///     — see the SIZING POLICY note on burst-sized buckets.
        /// </summary>
        public const int MaxBuffersPerBucket = 8;

        /// <summary>Ceiling of the dynamic per-bucket cap — bounds tiny-size buckets (entries, not bytes).</summary>
        public const int MaxBuffersPerDynamicBucket = 4096;

        /// <summary>Bucket sizes at/above this use <see cref="MaxBuffersPerLargeBucket"/> as their cap FLOOR.</summary>
        public const long LargeBucketThreshold = 1024L * 1024;

        /// <summary>Per-bucket cap floor for large (≥ 1 MiB) buckets — bounds peak resident memory.</summary>
        public const int MaxBuffersPerLargeBucket = 2;

        /// <summary>
        ///     Granularity of the pool's <see cref="GC.AddMemoryPressure"/> accounting. The pool tells the
        ///     GC about net OUTSTANDING native bytes (taken − returned) in whole chunks of this size, so
        ///     the per-op hot path never calls the pressure APIs (see the GC PRESSURE header note).
        /// </summary>
        public const long PressureChunkBytes = 64L * 1024 * 1024;

        // (Low-water pacing is per-bucket: each Bucket carries its LowWater —
        //  the slack above one pacing window — computed in CapFor.)

        /// <summary>Whether pool-initiated gen-0 pacing is enabled (env <c>NUMSHARP_POOL_GC_PACING</c>, default on).</summary>
        public static readonly bool GcPacingEnabled = EnvVars.PoolGcPacing;

        /// <summary>
        ///     The pacing window in bytes (env <c>NUMSHARP_POOL_GC_PACING_MB</c>, default 16 MiB, clamped
        ///     1..1024 MiB). Controls the net growth needed to request a gen-0 collection and the
        ///     per-bucket warm-set byte budget.
        /// </summary>
        public static readonly long PaceThresholdBytes =
            Math.Clamp(EnvVars.PoolGcPacingMB, 1, 1024) * (1024L * 1024);

        /// <summary>
        ///     Opt-in diagnostic page-heap mode (env <c>NUMSHARP_DEBUG_GUARD_PAGES=1</c>, Windows only).
        ///     When on, every <see cref="Take"/>/<see cref="TakeZeroed"/> hands back a buffer whose
        ///     last byte abuts an inaccessible guard page (<see cref="OsVirtualMemory.AllocGuarded"/>),
        ///     pooling is bypassed, and any one-past-the-end write faults INSTANTLY at the offending
        ///     access — used to localise an indexing out-of-bounds write to the exact case/site.
        ///     Default OFF (the field is read once at startup) so production paths are untouched.
        /// </summary>
        public static readonly bool GuardPagesEnabled =
            OsVirtualMemory.IsSupported && EnvVars.DebugGuardPages;

        /// <summary>
        ///     Byte size from which a buffer is handed out on a <see cref="BufferAlignment"/>-byte boundary: one
        ///     page. A smaller buffer stays in the L1 cache while a kernel works on it, where a vector load that
        ///     crosses a cache line costs nothing that can be measured, and the header of an aligned buffer
        ///     (<see cref="AlignedOverheadBytes"/>) would be a large part of it.
        /// </summary>
        /// <remarks>
        ///     WHY ALIGN AT ALL. The C allocator returns 16-byte aligned blocks, so half of all buffers start in the
        ///     middle of a 32-byte vector and every second vector load or store of a kernel then crosses a cache
        ///     line. Measured on the comparison kernels with the operands in the L2 cache, ns an element, buffer on
        ///     a 64-byte boundary against 16 bytes past one: float64 two arrays 0.141 and 0.250, float32 0.074 and
        ///     0.126, uint8 against a value 0.026 and 0.036. Each array won or lost 20 to 78 percent by its address.
        ///     NumPy's buffers are 16-byte aligned too (measured: <c>ctypes.data % 64</c> is uniform over
        ///     0 / 16 / 32 / 48 up to 800 KB), so this is a place where NumSharp is the faster library by
        ///     construction, not by chance.
        /// </remarks>
        public const long AlignedMinBytes = 4096;

        /// <summary>
        ///     Alignment, in bytes, of every buffer of <see cref="AlignedMinBytes"/> or more: one cache line, which
        ///     is also a whole number of 128-, 256- and 512-bit vectors.
        /// </summary>
        public const int BufferAlignment = 64;

        /// <summary>
        ///     Bytes in front of an aligned buffer that hold what <see cref="FreeFresh"/> needs: the pointer the C
        ///     allocator returned and the size the buffer was requested with.
        /// </summary>
        private const int AlignedHeaderBytes = 16;

        /// <summary>
        ///     Extra bytes one aligned buffer costs: the header and the distance to the next boundary (at most
        ///     <see cref="BufferAlignment"/>). 80 bytes on a buffer of at least 4096: under 2 percent.
        /// </summary>
        public const int AlignedOverheadBytes = BufferAlignment + AlignedHeaderBytes;

        /// <summary>
        ///     A fresh, uninitialised buffer from the C allocator, on a <see cref="BufferAlignment"/>-byte boundary
        ///     from <see cref="AlignedMinBytes"/> bytes up. Free it with <see cref="FreeFresh"/> and the SAME size.
        /// </summary>
        /// <param name="bytes">Byte size requested.</param>
        /// <returns>The buffer.</returns>
        /// <exception cref="OutOfMemoryException">The allocator has no memory for it.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static IntPtr AllocFresh(long bytes)
            => bytes < AlignedMinBytes ? (IntPtr)NativeMemory.Alloc((nuint)bytes) : AllocAligned(bytes, zeroed: false);

        /// <summary>
        ///     A fresh zero-filled buffer from the C allocator (<c>calloc</c>), aligned like <see cref="AllocFresh"/>.
        /// </summary>
        /// <param name="bytes">Byte size requested.</param>
        /// <returns>The buffer, every byte of it zero.</returns>
        /// <exception cref="OutOfMemoryException">The allocator has no memory for it.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static IntPtr AllocFreshZeroed(long bytes)
            => bytes < AlignedMinBytes ? (IntPtr)NativeMemory.AllocZeroed((nuint)bytes) : AllocAligned(bytes, zeroed: true);

        /// <summary>
        ///     Allocates <paramref name="bytes"/> on a <see cref="BufferAlignment"/>-byte boundary: a block that is
        ///     <see cref="AlignedOverheadBytes"/> larger, the first boundary at least a header past its start, and
        ///     the block's own pointer and <paramref name="bytes"/> stored in that header.
        /// </summary>
        /// <param name="bytes">Byte size requested (at least <see cref="AlignedMinBytes"/>).</param>
        /// <param name="zeroed">Take the block from <c>calloc</c>.</param>
        /// <returns>The aligned buffer.</returns>
        /// <exception cref="OutOfMemoryException">The allocator has no memory for it.</exception>
        /// <remarks>
        ///     Why a header and not <see cref="NativeMemory.AlignedAlloc"/>: the zeroed path must stay
        ///     <c>calloc</c>. For a large block the C runtime hands out pages the operating system zeroes when they
        ///     are first written, which is what makes <c>np.zeros</c> of a huge array cost microseconds; there is no
        ///     aligned <c>calloc</c>, and an aligned allocation followed by a clear would touch every page. With the
        ///     header both paths end in the same <see cref="NativeMemory.Free"/>, on every operating system. Writing
        ///     the header touches the block's first page only.
        /// </remarks>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static IntPtr AllocAligned(long bytes, bool zeroed)
        {
            // checked: a size close to the address-space limit must fail as an allocation failure, not wrap.
            nuint total = checked((nuint)bytes + (nuint)AlignedOverheadBytes);
            byte* raw = (byte*)(zeroed ? NativeMemory.AllocZeroed(total) : NativeMemory.Alloc(total));
            byte* aligned = (byte*)(((nuint)raw + (nuint)AlignedHeaderBytes + (nuint)(BufferAlignment - 1)) & ~(nuint)(BufferAlignment - 1));
            ((void**)aligned)[-1] = raw;
            ((long*)aligned)[-2] = bytes;
            return (IntPtr)aligned;
        }

        /// <summary>
        ///     Frees a buffer of <see cref="AllocFresh"/> / <see cref="AllocFreshZeroed"/>.
        /// </summary>
        /// <param name="ptr">The buffer.</param>
        /// <param name="bytes">The size it was requested with. It decides whether the buffer has a header, so a
        ///     size on the other side of <see cref="AlignedMinBytes"/> than the one allocated with frees a wrong
        ///     pointer. Every caller of <see cref="Take"/> returns its buffer with the size it took.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void FreeFresh(IntPtr ptr, long bytes)
        {
            if (bytes < AlignedMinBytes)
            {
                NativeMemory.Free((void*)ptr);
                return;
            }
            byte* aligned = (byte*)ptr;
            Debug.Assert(((long*)aligned)[-2] == bytes, "A pooled buffer was returned with another size than it was taken with.");
            NativeMemory.Free(((void**)aligned)[-1]);
        }

        // Guard-mode bookkeeping: usable pointer -> reserved region base (for FreeGuarded).
        private static readonly ConcurrentDictionary<IntPtr, IntPtr> _guardRegions = new();

        /// <summary>
        ///     One size-class: the buffer stack, its depth (ConcurrentStack lacks an O(1) thread-safe
        ///     Count), the size-derived cap and the low-water mark — one dictionary probe on the hot
        ///     path instead of the former two (separate bucket + depth maps).
        ///
        ///     The cap is one pacing WINDOW of buffers plus ~25% SLACK; <see cref="LowWater"/> is that
        ///     slack. A full bucket drains to exactly the slack right as the window's byte threshold
        ///     trips, so the hit-path pacing check (<c>depth &lt;= LowWater</c> AND threshold reached)
        ///     fires while <see cref="LowWater"/> warm buffers still cover the asynchronous
        ///     finalizer-drain latency — the steady state pays ~zero cold misses. A deterministically
        ///     disposing workload keeps the bucket near its cap, so the depth gate keeps pacing
        ///     entirely off there.
        /// </summary>
        private sealed class Bucket
        {
            // Timely disposal usually alternates a take and a return. Keep the
            // top entry inline so this case allocates no ConcurrentStack node.
            // Depth includes both the slot and the overflow stack.
            private IntPtr _first;
            private readonly ConcurrentStack<IntPtr> _overflow = new();
            public readonly int Cap;
            public readonly int LowWater;
            public int Depth;

            public void Push(IntPtr ptr)
            {
                IntPtr previous = Interlocked.Exchange(ref _first, ptr);
                if (previous != IntPtr.Zero)
                    _overflow.Push(previous);
            }

            public bool TryPop(out IntPtr ptr)
            {
                ptr = Interlocked.Exchange(ref _first, IntPtr.Zero);
                return ptr != IntPtr.Zero || _overflow.TryPop(out ptr);
            }

            public Bucket(long bytes)
            {
                long window = PaceThresholdBytes / Math.Max(1, bytes);
                int slack = (int)Math.Min(Math.Max(2, window / 4), MaxBuffersPerDynamicBucket / 4);
                Cap = CapFor(bytes, window, slack);
                LowWater = slack;
            }
        }

        // Bucket map keyed on exact byte size.
        private static readonly ConcurrentDictionary<long, Bucket> _buckets = new();

        // ---------------------------------------------------------------
        // Pacing + coarse-pressure state (see the class header notes).
        // ---------------------------------------------------------------
        private static long _takenBytesSincePace;   // unreturned growth since the last paced collection, floored at zero
        private static int _paceGate;               // 1 while a paced collection is in flight
        private static long _outstandingBytes;      // taken − returned (≈ native bytes user code holds)
        private static long _registeredPressure;    // what we've told GC.AddMemoryPressure, in whole chunks
        private static long _foreignNetSincePace;   // BookForeign bytes minus ReturnForeign bytes since the last foreign pace, floored at zero
        private static long _foreignOutstanding;    // BookForeign bytes minus ReturnForeign bytes overall (diagnostic)

        // Diagnostic counters — useful for telling whether the pool is
        // doing real work or just adding overhead. Not on a hot path so
        // Interlocked is fine.
        private static long _hits;
        private static long _misses;
        private static long _returns;
        private static long _returnsFreed;
        private static long _zeroedAllocs;
        private static long _pacedCollections;

        /// <summary>How many Take calls served from the pool.</summary>
        public static long Hits => Interlocked.Read(ref _hits);

        /// <summary>How many Take calls fell through to NativeMemory.Alloc.</summary>
        public static long Misses => Interlocked.Read(ref _misses);

        /// <summary>How many Return calls accepted the buffer into the pool.</summary>
        public static long Returns => Interlocked.Read(ref _returns);

        /// <summary>How many Return calls freed the buffer (bucket full / out-of-range).</summary>
        public static long ReturnsFreed => Interlocked.Read(ref _returnsFreed);

        /// <summary>Number of zeroed handouts, including cleared Linux pool hits.</summary>
        public static long ZeroedAllocs => Interlocked.Read(ref _zeroedAllocs);

        /// <summary>How many gen-0 collections the pool has requested (pacing; see the class header).</summary>
        public static long PacedCollections => Interlocked.Read(ref _pacedCollections);

        /// <summary>Reset all counters. Diagnostic only.</summary>
        public static void ResetCounters()
        {
            Interlocked.Exchange(ref _hits, 0);
            Interlocked.Exchange(ref _misses, 0);
            Interlocked.Exchange(ref _returns, 0);
            Interlocked.Exchange(ref _returnsFreed, 0);
            Interlocked.Exchange(ref _zeroedAllocs, 0);
            Interlocked.Exchange(ref _pacedCollections, 0);
        }

        /// <summary>
        ///     Dynamic per-bucket cap: one pacing window of bytes per bucket (so a whole finalizer-burst
        ///     of returns fits) plus the low-water slack, clamped by the entry floors/ceilings — see the
        ///     SIZING POLICY note and <see cref="Bucket"/>.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int CapFor(long bytes, long window, int slack)
        {
            return bytes >= LargeBucketThreshold
                ? (int)Math.Max(MaxBuffersPerLargeBucket, Math.Min(window + slack, MaxBuffersPerDynamicBucket))
                : (int)Math.Clamp(window + slack, MaxBuffersPerBucket, MaxBuffersPerDynamicBucket);
        }

        /// <summary>
        ///     Take a buffer of the given byte size. Returns either a reused
        ///     warm buffer or a fresh allocation; either way the caller owns
        ///     it and must eventually <see cref="Return"/> it with the same byte
        ///     size (never free it directly: from <see cref="AlignedMinBytes"/> up
        ///     the pointer is not the C allocator's own). The memory is NOT
        ///     zeroed.
        /// </summary>
        /// <param name="bytes">Byte size of the buffer. Must be &gt; 0.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static IntPtr Take(long bytes)
        {
            IntPtr ptr;
            if (GuardPagesEnabled && bytes > 0)
            {
                ptr = TakeGuarded(bytes);
            }
            else if (bytes >= MinPoolableBytes && bytes < MaxPoolableBytes &&
                     _buckets.TryGetValue(bytes, out var bucket) && bucket.TryPop(out ptr))
            {
                int depth = Interlocked.Decrement(ref bucket.Depth);
                Interlocked.Increment(ref _hits);
                // Give the finalizer thread time to refill the bucket before it runs dry.
                if (depth <= bucket.LowWater)
                    PaceIfStarved();
            }
            else
            {
                Interlocked.Increment(ref _misses);
                PaceIfStarved();
                ptr = AllocFresh(bytes);
            }

            // Only completed takes can have a wrapper worth collecting on the next miss.
            if (bytes > 0)
                AccountTake(bytes);
            return ptr;
        }

        /// <summary>
        ///     Take a ZERO-INITIALIZED buffer of the given byte size. This is
        ///     the np.zeros / fill-with-default fast path and the analogue of
        ///     NumPy's <c>npy_alloc_cache_zero</c> / <c>PyDataMem_NEW_ZEROED</c>.
        ///
        ///     Demand-zero allocation and bounded reuse
        ///     ----------------------------------------
        ///     <see cref="NativeMemory.AllocZeroed"/> calls the CRT
        ///     <c>calloc</c>. For sufficiently large sizes the CRT/OS can serve the
        ///     request from fresh, copy-on-write zero pages (Windows
        ///     <c>VirtualAlloc</c> / Linux <c>mmap(MAP_ANONYMOUS)</c>): the
        ///     pages are only physically committed and zeroed by the kernel
        ///     lazily, on first write. So zeroing a 10M-element (80 MB) block
        ///     costs ~0.01 ms instead of the ~14 ms an explicit element fill —
        ///     or even a <see cref="NativeMemory.Clear"/> memset (~21 ms) —
        ///     pays to touch every page up front.
        ///
        ///     On Linux, glibc can serve medium sizes from the heap. Reusing and
        ///     clearing an exact-size buffer took 3.8 µs at 200 KB on worker2,
        ///     versus 8.5 µs for calloc. Reuse exact sizes from 512 B through
        ///     1 MiB on Linux and below the VirtualAlloc threshold on Windows.
        ///     Keep calloc on misses and for larger allocations where it can
        ///     supply untouched pages.
        ///
        ///     OWNERSHIP &amp; PRESSURE
        ///     ---------------------
        ///     The caller owns the returned pointer and must eventually
        ///     <see cref="Return"/> it with the same byte size. A calloc'd buffer
        ///     is laid out like one of <see cref="Take"/> (aligned, with the same
        ///     header, from <see cref="AlignedMinBytes"/> up), so Return may pool it
        ///     for later (non-zero) reuse by <see cref="Take"/> or free it.
        ///     Outstanding-byte accounting is
        ///     registered here exactly as <see cref="Take"/> does, so the
        ///     paired <see cref="Return"/> balances it, and the pacing trigger
        ///     keeps dropped np.zeros graphs collected promptly.
        /// </summary>
        /// <param name="bytes">Byte size of the buffer. Must be &gt;= 0.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static IntPtr TakeZeroed(long bytes)
        {
            Interlocked.Increment(ref _zeroedAllocs);
            IntPtr ptr;
            if (GuardPagesEnabled && bytes > 0)
            {
                // Guard pages from VirtualAlloc(MEM_COMMIT) are demand-zero already.
                ptr = TakeGuarded(bytes);
            }
            else
            {
                PaceIfStarved();
                // Same exclusive pop and depth accounting as Take. Keep one
                // zeroed handout in the counters, including on a bucket hit.
                bool reuse = OperatingSystem.IsLinux() && bytes <= 1024 * 1024 ||
                             OperatingSystem.IsWindows() && bytes < OsVirtualMemory.ThresholdBytes;
                if (bytes >= 512 && reuse &&
                    _buckets.TryGetValue(bytes, out var bucket) && bucket.TryPop(out ptr))
                {
                    Interlocked.Decrement(ref bucket.Depth);
                    ClearRecycled((byte*)ptr, (int)bytes);
                }
                else
                    ptr = AllocFreshZeroed(bytes);
            }
            if (bytes > 0)
                AccountTake(bytes);
            return ptr;
        }

        /// <summary>
        /// A returned zero array (for example the imaginary part of a real input) can
        /// still be all zeros. Check every byte of a prefix before skipping its stores.
        /// At the first nonzero block clear that block and everything after it. No
        /// state about the previous owner or its writeability is trusted.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void ClearRecycled(byte* p, int bytes)
        {
            // On worker2 a 200 KB zero buffer took 1.26 µs to check versus 3.58 µs
            // to clear. For small buffers the ordinary memset is already cheap.
            int i = 0;
            if (bytes >= 32 * 1024 && Avx512BW.IsSupported)
            {
                for (; i <= bytes - 256; i += 256)
                {
                    var lo = Vector512.Load(p + i) | Vector512.Load(p + i + 64);
                    var hi = Vector512.Load(p + i + 128) | Vector512.Load(p + i + 192);
                    if ((lo | hi) != Vector512<byte>.Zero) break;
                }
            }
            else if (bytes >= 32 * 1024 && Avx2.IsSupported)
            {
                for (; i <= bytes - 128; i += 128)
                {
                    var lo = Avx2.Or(Avx.LoadVector256(p + i), Avx.LoadVector256(p + i + 32));
                    var hi = Avx2.Or(Avx.LoadVector256(p + i + 64), Avx.LoadVector256(p + i + 96));
                    var bits = Avx2.Or(lo, hi);
                    if (!Avx.TestZ(bits, bits)) break;
                }
            }
            if (i < bytes)
                NativeMemory.Clear(p + i, (nuint)(bytes - i));
        }

        /// <summary>Guard-mode allocation: a page-protected buffer, tracked for <see cref="Return"/>.</summary>
        private static IntPtr TakeGuarded(long bytes)
        {
            var p = OsVirtualMemory.AllocGuarded(bytes, out var region);
            if (p == IntPtr.Zero)   // VirtualAlloc exhausted: fall back so the run continues (Return frees it by size)
                return AllocFresh(bytes);
            _guardRegions[p] = region;
            Interlocked.Increment(ref _misses);
            return p;
        }

        /// <summary>
        ///     Return a buffer to the pool. Caller transfers ownership; do
        ///     NOT touch the pointer after the call.
        ///
        ///     If the size falls outside the pool window or the bucket is
        ///     already at capacity, the buffer is freed via
        ///     <see cref="NativeMemory.Free"/> instead of being kept.
        /// </summary>
        /// <param name="ptr">Pointer obtained from <see cref="Take"/> or <see cref="TakeZeroed"/>. A pointer from
        ///     another allocator must not be returned here: from <see cref="AlignedMinBytes"/> up the pool reads its
        ///     own header in front of the buffer.</param>
        /// <param name="bytes">Size in bytes originally requested. It must be the size passed to the Take call:
        ///     it selects the bucket and tells whether the buffer has an alignment header.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        public static void Return(IntPtr ptr, long bytes)
        {
            if (ptr == IntPtr.Zero) return;

            // Outstanding-byte accounting: the buffer leaves user hands
            // here regardless of whether it parks in the pool or frees.
            if (bytes > 0)
                AccountReturn(bytes);

            if (GuardPagesEnabled && _guardRegions.TryRemove(ptr, out var region))
            {
                OsVirtualMemory.FreeGuarded(region);
                Interlocked.Increment(ref _returnsFreed);
                return;
            }

            if (bytes < MinPoolableBytes || bytes >= MaxPoolableBytes)
            {
                FreeFresh(ptr, bytes);
                Interlocked.Increment(ref _returnsFreed);
                return;
            }

            var bucket = _buckets.GetOrAdd(bytes, static s => new Bucket(s));
            // Increment first; if we go over the cap, undo and free. This is
            // a benign race — slightly more buffers can be in flight than
            // the cap suggests at any moment, but never permanently.
            int newDepth = Interlocked.Increment(ref bucket.Depth);
            if (newDepth > bucket.Cap)
            {
                Interlocked.Decrement(ref bucket.Depth);
                FreeFresh(ptr, bytes);
                Interlocked.Increment(ref _returnsFreed);
                return;
            }

            bucket.Push(ptr);
            Interlocked.Increment(ref _returns);
        }

        /// <summary>
        ///     Drain every pooled buffer immediately (testing / memory pressure).
        ///     Calls <see cref="NativeMemory.Free"/> on each. No pressure
        ///     adjustment — pooled buffers carry none (they are not outstanding).
        /// </summary>
        public static void Clear()
        {
            lock (FillLock)
            {
                if (_filled != IntPtr.Zero)
                    FreeFresh(_filled, _lastFillBytes);
                _filled = IntPtr.Zero;
                _lastFillBytes = 0;
            }
            foreach (var kv in _buckets)
            {
                while (kv.Value.TryPop(out var ptr))
                {
                    FreeFresh(ptr, kv.Key);   // a bucket's key is the size every buffer in it was taken with
                    Interlocked.Decrement(ref kv.Value.Depth);
                }
            }
        }

        // ---------------------------------------------------------------
        // Pacing + coarse-pressure internals.
        // ---------------------------------------------------------------

        /// <summary>
        ///     Hot-path bookkeeping for a hand-out: bumps the pacing window
        ///     counter and the outstanding total, and registers a coarse
        ///     pressure chunk when net outstanding grew past the registered
        ///     amount by a whole chunk (rare → cold helper).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AccountTake(long bytes)
        {
            Interlocked.Add(ref _takenBytesSincePace, bytes);
            long outstanding = Interlocked.Add(ref _outstandingBytes, bytes);
            long registered = Volatile.Read(ref _registeredPressure);
            if (outstanding - registered >= PressureChunkBytes)
                AddPressureChunk(registered);
        }

        /// <summary>
        ///     Accounts native memory allocated OUTSIDE the pool — a <c>StringDType</c> buffer's arena or heap strings
        ///     (<c>VStringAllocator</c>) — the way a hand-out is accounted: the coarse <see cref="PressureChunkBytes"/>
        ///     pressure chunks and the pacing window. Reporting such memory with <see cref="GC.AddMemoryPressure"/> per growth
        ///     drives the GC into the constant gen-2 collections the GC PRESSURE header note describes (measured: 0.6 gen-2
        ///     collections per copy of 100,000 arena strings).
        /// </summary>
        /// <param name="bytes">The bytes allocated (nothing for zero or less).</param>
        /// <remarks>Every call must be matched by <see cref="AccountForeignRelease"/> with the same total when the memory is
        ///     freed.</remarks>
        internal static void AccountForeignAllocation(long bytes)
        {
            if (bytes > 0)
                AccountTake(bytes);
        }

        /// <summary>The release side of <see cref="AccountForeignAllocation"/>.</summary>
        /// <param name="bytes">The bytes freed (nothing for zero or less).</param>
        internal static void AccountForeignRelease(long bytes)
        {
            if (bytes > 0)
                AccountReturn(bytes);
        }

        /// <summary>
        ///     Books native memory that NumSharp keeps alive or hands out but did NOT allocate - an ONNX Runtime tensor a
        ///     caller received from NumSharp, a numpy or ONNX Runtime buffer under a NumSharp view - so the GC hears about
        ///     it the way it hears about NumSharp's own buffers: through the coarse <see cref="PressureChunkBytes"/> chunks,
        ///     and through ONE paced gen-0 collection each time the booked bytes GROW by a pacing window
        ///     (<see cref="PaceThresholdBytes"/>) since the last such collection.
        /// </summary>
        /// <remarks>
        ///     <para><b>Why growth, not volume.</b> A holder that the caller disposes gives its booking back at once, so code
        ///     that disposes what it books never grows the balance and never pays for a collection. A holder dropped
        ///     undisposed keeps its booking until its finalizer runs, which needs a collection the GC would not otherwise
        ///     make (the holder is a few dozen managed bytes): the growth trigger makes that collection after a window's worth
        ///     of dropped bytes, and the finalizers it queues give the bookings back.</para>
        ///     <para><b>Why not <see cref="GC.AddMemoryPressure"/> per holder.</b> The GC counts every addition toward its
        ///     next full collection even after the matching removal, so a loop that books and gives back at once still ran
        ///     45 gen-2 collections per 5,000 views of 602 KB (ONNX Runtime owning views, measured 2026-11-06); booked here,
        ///     none.</para>
        ///     <para><b>Not a hand-out.</b> Unlike <see cref="AccountForeignAllocation"/>, a booking does not count toward the
        ///     pool's own pacing window (net growth in pool hand-outs). A booking given back at once
        ///     is not memory the pool should collect for, and counting it made the next ordinary pool miss pace a collection
        ///     in a loop that disposed every view (caught by the pythonnet bridge's lease test). Only the outstanding total
        ///     and its pressure chunks move.</para>
        ///     <para>The growth test is a heuristic over two interlocked counters: concurrent bookings can move WHICH call
        ///     paces, never whether the books balance.</para>
        ///     <para><b>For a bridge package.</b> Book when your holder (a view, a lease, a wrapper) starts keeping the foreign
        ///     memory alive and give the same count back exactly once when it stops - in <c>Dispose</c> AND in its finalizer,
        ///     guarded so only one of them returns it. Footgun: a booking never given back stays in the outstanding total
        ///     for the life of the process, keeps its pressure chunks registered and makes every later growth window pace a
        ///     collection sooner; a give-back without its booking drives the counters below the truth.</para>
        /// </remarks>
        /// <param name="bytes">The bytes to book (nothing for zero or less). Give exactly this count back with
        ///     <see cref="ReturnForeign"/> when the memory is no longer kept alive by NumSharp.</param>
        public static void BookForeign(long bytes)
        {
            if (bytes <= 0)
                return;
            // AccountTake's outstanding half only (see "Not a hand-out" above): the coarse pressure chunks follow the
            // outstanding total exactly as they do for the pool's own buffers.
            long outstanding = Interlocked.Add(ref _outstandingBytes, bytes);
            long registered = Volatile.Read(ref _registeredPressure);
            if (outstanding - registered >= PressureChunkBytes)
                AddPressureChunk(registered);
            Interlocked.Add(ref _foreignOutstanding, bytes);
            long net = Interlocked.Add(ref _foreignNetSincePace, bytes);
            if (net < bytes)
            {
                // Give-backs since the last pace drove the balance below zero (the finalizers a collection ran returned more
                // than was booked after it): restart the window from this booking, or the next window would be too long.
                Interlocked.Exchange(ref _foreignNetSincePace, bytes);
                net = bytes;
            }
            if (GcPacingEnabled && net >= PaceThresholdBytes)
            {
                Interlocked.Exchange(ref _foreignNetSincePace, 0);
                PaceNow();   // collects the dropped holders; their finalizers give their bookings back
            }
        }

        /// <summary>
        ///     Gives back one <see cref="BookForeign"/> booking. Touches only counters (no lock, no allocation), so it is safe
        ///     from a finalizer thread and from native callbacks.
        /// </summary>
        /// <param name="bytes">The count the matching <see cref="BookForeign"/> booked (nothing for zero or less).</param>
        /// <remarks>Call it once per booking: the counters cannot tell a second give-back from a real one, so a double return
        ///     (a <c>Dispose</c> and a finalizer both returning) leaves the outstanding total below what is really held.</remarks>
        public static void ReturnForeign(long bytes)
        {
            if (bytes <= 0)
                return;
            AccountReturn(bytes, handout: false);   // bookings have their own growth window
            Interlocked.Add(ref _foreignOutstanding, -bytes);
            Interlocked.Add(ref _foreignNetSincePace, -bytes);
        }

        /// <summary>
        ///     The bytes booked with <see cref="BookForeign"/> and not yet given back: what foreign memory NumSharp keeps
        ///     alive or has handed out right now. A diagnostic (and the balance a leak test checks).
        /// </summary>
        internal static long OutstandingForeignBytes => Interlocked.Read(ref _foreignOutstanding);

        /// <summary>Mirror of <see cref="AccountTake"/> for the give-back side (Return / free).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void AccountReturn(long bytes, bool handout = true)
        {
            if (handout)
            {
                // A return can belong to an older window, especially when a pace
                // just queued a batch of finalizers. Never bank negative credit
                // against future allocations. Retry if a concurrent take, return
                // or collection changed the balance beneath us.
                long window = Volatile.Read(ref _takenBytesSincePace);
                while (window > 0)
                {
                    long seen = Interlocked.CompareExchange(ref _takenBytesSincePace,
                        Math.Max(0, window - bytes), window);
                    if (seen == window) break;
                    window = seen;
                }
            }
            long outstanding = Interlocked.Add(ref _outstandingBytes, -bytes);
            long registered = Volatile.Read(ref _registeredPressure);
            // Hysteresis: keep one chunk of slack so a workload oscillating
            // around a chunk boundary doesn't churn Add/Remove pairs.
            if (registered - outstanding >= 2 * PressureChunkBytes)
                RemovePressureChunk(registered);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void AddPressureChunk(long observedRegistered)
        {
            // CAS so exactly one thread registers each chunk transition.
            if (Interlocked.CompareExchange(ref _registeredPressure,
                    observedRegistered + PressureChunkBytes, observedRegistered) == observedRegistered)
                GC.AddMemoryPressure(PressureChunkBytes);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void RemovePressureChunk(long observedRegistered)
        {
            if (observedRegistered >= PressureChunkBytes &&
                Interlocked.CompareExchange(ref _registeredPressure,
                    observedRegistered - PressureChunkBytes, observedRegistered) == observedRegistered)
                GC.RemoveMemoryPressure(PressureChunkBytes);
        }

        /// <summary>
        ///     On a miss or low-water hit, pace only for a window of earlier
        ///     hand-outs still outstanding. A completed return cancels growth
        ///     before the next check. The ordinary path is a volatile read and compare.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PaceIfStarved()
        {
            if (!GcPacingEnabled)
                return;
            if (Volatile.Read(ref _takenBytesSincePace) < PaceThresholdBytes)
                return;
            PaceNow(checkPoolWindow: true);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void PaceNow(bool checkPoolWindow = false)
        {
            if (Interlocked.Exchange(ref _paceGate, 1) != 0)
                return;   // a paced collection is already in flight
            try
            {
                // Recheck under the gate. Another thread may have just paced or
                // returned a buffer. Foreign bookings have their own threshold.
                if (checkPoolWindow && Volatile.Read(ref _takenBytesSincePace) < PaceThresholdBytes)
                    return;
                // Takes racing the collection start a fresh window.
                Interlocked.Exchange(ref _takenBytesSincePace, 0);
                Interlocked.Increment(ref _pacedCollections);
                // Gen 0 suffices: the dropped wrapper graphs were allocated
                // inside the current window, so they are still gen 0. Non-
                // compacting keeps the pause at the ~4-5 µs floor.
                GC.Collect(0, GCCollectionMode.Forced, blocking: true, compacting: false);
            }
            finally
            {
                Volatile.Write(ref _paceGate, 0);
            }
        }
    }
}
