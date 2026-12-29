using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     STATIC pool-bypass gate, complementing the runtime one in UndisposedIntermediateTests:
    ///     the runtime sweep can only see a bypass whose buffer reaches the RESULT (fresh array,
    ///     zero pool traffic) — an internal scratch buffer allocated raw and freed raw inside an
    ///     op is invisible to it by construction. This gate closes that hole at the source level:
    ///     every raw native-allocation call site in NumSharp.Core
    ///     (NativeMemory.Alloc/AllocZeroed/AllocAligned/Realloc, Marshal.AllocHGlobal,
    ///     VirtualAlloc*) must be a known chokepoint. The allowlist pins file → site count, so a
    ///     NEW raw allocation anywhere — a new file, or a new site in an allowed file — fails
    ///     until it is either routed through SizeBucketedBufferPool / StackedMemoryPool or
    ///     consciously added here with a reason.
    ///
    ///     Comment-only mentions are ignored (lines whose first token is a comment marker); the
    ///     scan needs the SOURCE tree, so a bin-only/CI-package run reports Inconclusive rather
    ///     than a false green.
    /// </summary>
    [TestClass]
    public class NativeAllocationChokepointTests
    {
        /// <summary>
        ///     file (relative to src/NumSharp.Core, forward slashes) → exact raw-allocation site
        ///     count at gate landing (2026-08-26). The two pools and the guard-page allocator ARE
        ///     the chokepoints; NDIter's buffered-mode scratch and bincount's counting table are
        ///     internal alloc+free pairs (invisible to the runtime sweep — the reason this gate
        ///     exists) carried as audit debt to route through the pool.
        /// </summary>
        private static readonly Dictionary<string, int> Allowlist = new(StringComparer.Ordinal)
        {
            ["Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs"] = 4,  // the bucketed pool itself
            ["Backends/Unmanaged/Pooling/StackedMemoryPool.cs"] = 1,       // the scalar pool itself
            ["Interop/DLPackInterop.cs"] = 1,                            // one ABI header and shape/stride block. The capsule deleter frees it independently of the shared tensor buffer.
            ["Backends/Unmanaged/Pooling/OsVirtualMemory.cs"] = 5,         // guard-page allocator (env-opt-in, pool-routed)
            ["Backends/Iterators/NDIter.cs"] = 1,                          // audit debt: the state block (header + inline arena, AllocateStateBlock), recycled through the per-thread cache — tightened 2 -> 1 (2026-09-23): 15154b00 folded the separate allocations into that single block
            ["Backends/Iterators/NDIter.State.cs"] = 2,                    // audit debt: iterator state blocks
            ["Backends/Iterators/NDIterBufferManager.cs"] = 3,             // audit debt: buffered-mode chunk buffers
            ["Backends/Default/Sorting/Default.Bincount.cs"] = 1,         // audit debt: privatized counting table (moved with np.bincount's body, 81074517)
            ["Backends/Kernels/Direct/DirectILKernelGenerator.Histogram.cs"] = 1, // audit debt: histogram fused-count privatized accumulators (same pattern as bincount), alloc+free internal in try/finally
            ["Backends/Default/LinearAlgebra/ManagedLu.cs"] = 2,           // audit debt: LU scratch (factor copy + pivot vector), alloc+free per call in try/finally — landed 48b00e00 without this pin
            ["Backends/Default/Sorting/AxisSort.cs"] = 8,                  // audit debt: radix key/temp/histogram + argsort index columns, alloc+free per line in try/finally — UNMANAGED so a line may exceed int.MaxValue (64-bit sort core, ab15b165); the pool is int-capped
            ["Backends/Default/Sorting/AxisPartition.cs"] = 4,             // audit debt: introselect line scratch (+NaN tail) + argpartition index column, alloc+free per line in try/finally — same 64-bit >int.MaxValue reason as AxisSort
            ["Backends/Strings/VStringAllocator.cs"] = 4,                  // NEP 55 StringDType's allocator, a port of NumPy's static_string.c (PyMem_RawMalloc / PyMem_RawRealloc there): the per-buffer arena (one site, TryGrowArena: reallocated to 125 % by an append, to the exact total by a bulk copy's reserve), the heap strings a longer write moves an element to, the copy-out temporary of a same-allocator dup, and the 1-byte static empty text; strings of arbitrary size owned by the cells' memory block and freed by its clear loop — not NDArray buffers, so the pools do not apply
            ["Backends/Strings/NDVStringArithmetic.cs"] = 4,               // StringDType arithmetic (P2.T, 450f930b): two process-lifetime lookup tables (the short-cell text masks; the all-zero cell an empty max / min winner copies) — static readonly pointers the JIT folds into constants, never freed — and the in-place add / multiply temporaries NumPy's own loops allocate (PyMem_RawMalloc), alloc+free in try/finally around one element's pack; text the cells' allocator owns, not NDArray buffers, so the pools do not apply
            ["Backends/Strings/NDVStringCells.cs"] = 3,                    // StringDType cell readers (P2.T, 450f930b): three process-lifetime lookup tables (the text masks by size, the unpacked flag bytes, the static empty text of NumPy's EMPTY_STRING) — static readonly pointers built once and never freed
            ["Backends/Kernels/ILKernelGenerator.Polynomial.ConstPool.cs"] = 2, // numpy.polynomial weak-constant regions: the per-kernel cached table (process lifetime by design — a concurrent kernel call may still hold a superseded table's pointer, geometric growth bounds the retired blocks to 2x, capped at 65536 rows) + a per-call scratch block the NDPolyEval driver frees in its finally; neither is an NDArray buffer, so the pools do not apply
            ["Backends/Strings/NDVStringArithmetic.cs"] = 4,               // StringDType add / multiply (strings phase 2, P2.T): the in-place copy-out temporaries of string_add and string_multiply (NumPy's PyMem_RawMalloc of their in-place branch, where packing may reallocate the arena under the inputs' texts; a text of arbitrary size, alloc+free in try/finally) + two process-lifetime constant tables built once and never freed (the 256-byte cell-mask table, the 16-byte all-zero cell); none is an NDArray buffer, so the pools do not apply
            ["Backends/Strings/NDVStringCells.cs"] = 2,                    // StringDType cell readers (strings phase 2, P2.T): two process-lifetime constant tables built once and never freed (the 384-byte order-compare mask table, the 64-byte unpacked-flag table) — a static readonly pointer is a JIT-time constant the size nibble indexes with no bounds check; not NDArray buffers, so the pools do not apply. Its empty text is the allocator's shared EmptyString (pinned under VStringAllocator.cs)
            ["Backends/Strings/NDStringRepeatReduction.cs"] = 1,          // multiply.reduce of integer counts into a StringDType out (strings phase 2, P2.7): the in-place copy-out temporary of string_multiply (NumPy's PyMem_RawMalloc of its in-place branch, where packing may reallocate the arena that holds the out cell's own text; a text of arbitrary size, alloc+free in try/finally around one cell's pack); not an NDArray buffer, so the pools do not apply
        };

        private static readonly Regex RawAlloc = new(
            @"NativeMemory\s*\.\s*(Alloc|AllocZeroed|AllocAligned|Realloc)\b" +
            @"|Marshal\s*\.\s*AllocHGlobal\b" +
            @"|\bVirtualAlloc\w*\s*\(",
            RegexOptions.Compiled);

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void EveryRawNativeAllocation_IsAKnownChokepoint()
        {
            string core = FindCoreSourceDir();
            if (core == null)
            {
                Assert.Inconclusive("src/NumSharp.Core source tree not found relative to the test " +
                                    "sources — static allocation scan needs a repo checkout.");
                return;
            }

            var found = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var path in Directory.EnumerateFiles(core, "*.cs", SearchOption.AllDirectories))
            {
                int count = 0;
                foreach (var line in File.ReadLines(path))
                {
                    var t = line.TrimStart();
                    if (t.StartsWith("//", StringComparison.Ordinal) ||
                        t.StartsWith("*", StringComparison.Ordinal))
                        continue;   // doc/comment-only mentions are not call sites
                    if (RawAlloc.IsMatch(line))
                        count++;
                }
                if (count > 0)
                    found[Path.GetRelativePath(core, path).Replace('\\', '/')] = count;
            }

            // Non-vacuity: the pools themselves must be visible to the scan.
            Assert.IsTrue(found.ContainsKey("Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs"),
                "scan found no raw allocations even in the pool itself — regex or path regression?");

            var problems = new List<string>();
            foreach (var kv in found)
            {
                if (!Allowlist.TryGetValue(kv.Key, out int allowed))
                    problems.Add($"NEW raw-allocation file: {kv.Key} ({kv.Value} site(s)) — route through " +
                                 "SizeBucketedBufferPool/StackedMemoryPool or allowlist with a reason");
                else if (kv.Value > allowed)
                    problems.Add($"{kv.Key}: {kv.Value} raw-allocation sites, allowlist pins {allowed} — " +
                                 "a new site appeared; route it through a pool or bump the pin with a reason");
            }
            foreach (var kv in Allowlist)
                if (!found.TryGetValue(kv.Key, out int n) || n < kv.Value)
                    Console.WriteLine($"[chokepoint] {kv.Key}: sites dropped below the pinned {kv.Value} — " +
                                      "tighten the allowlist (progress!)");

            if (problems.Count > 0)
                Assert.Fail($"{problems.Count} unexpected raw native-allocation site(s):\n  " +
                            string.Join("\n  ", problems));
        }

        /// <summary>Walk up from this source file to the repo root and return src/NumSharp.Core.</summary>
        private static string FindCoreSourceDir([CallerFilePath] string thisFile = null)
        {
            for (var dir = Path.GetDirectoryName(thisFile); dir != null; dir = Path.GetDirectoryName(dir))
            {
                var candidate = Path.Combine(dir, "src", "NumSharp.Core");
                if (Directory.Exists(candidate))
                    return candidate;
            }
            return null;
        }
    }
}
