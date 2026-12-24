# Ten worker2 performance gaps on journey5

24 December 2026 · DefaultEngine · [Project A results](../journey5-project-a/README.md) · [Project B results](../journey5-project-b/README.md) · [Project C results](../journey5-project-c/README.md) · [Project D results](../journey5-project-d/README.md) · All ten measured

Project A covers **`clip`, `rint`, `negative` and `conjugate`**. The [local and worker1 measurements](../journey5-project-a/README.md) separate large output reuse from SIMD and copy gains. Project B covers **value sorting** and [remeasures SIMD use for all ten](../journey5-project-b/coverage.csv). Project C covers **`log10`, `expm1` and `cbrt`** and [measures the current kernels](../journey5-project-c/summary.csv) against `5391c60e`. Project D covers **`arctan` and `tan`** and [remeasures both](../journey5-project-d/summary.csv) against `1ad0ef80`. The original worker2 observations below remain the baseline for prioritization. Worker2 has a separate dashboard campaign.

The [independent GitHub ranking](github.md) puts `clip` first among these ten at about 2.77 million Python files, followed by `sort` at 736 thousand and `log10` at 517 thousand. Keep `negative` in the first group despite the low count for its explicit name. File search misses unary `-x`.

| Stage | Status | Evidence or next decision |
|---|---|---|
| Freeze the ten | Complete, provisional results | [Paired observations](worker2.csv) from both managed passes of `j5-80707ac4-20261223`. Reconcile flagged rows with the campaign's same-core reruns when available. |
| Rank by GitHub file references | Complete | [Independent usage ranking](github.md) and [all 100 entries](github.csv). |
| Check the current branch | Local preflight complete | [Windows by dtype](windows.csv) at `1823dc52`. The audit and the committed oracle answer different questions. |
| Reproduce on both hosts | Projects A–D measured locally and on worker1 | [.NET 8 and 10 results for A](../journey5-project-a/README.md), [B](../journey5-project-b/README.md), [C](../journey5-project-c/README.md) and [D](../journey5-project-d/README.md). Worker2 stayed on its own campaign. |
| Diagnose, prototype, validate | Projects A–D measured | [Project A timings](../journey5-project-a/timings.csv) and [oracle](../journey5-project-a/oracle.csv). [Project B timings](../journey5-project-b/timings.csv) and [oracle](../journey5-project-b/oracle.csv). [Project C timings](../journey5-project-c/timings.csv), [oracle](../journey5-project-c/oracle.csv) and [remaining gaps](../journey5-project-c/README.md#remaining-gaps). [Project D timings](../journey5-project-d/timings.csv), [oracle](../journey5-project-d/oracle.csv) and [remaining gaps](../journey5-project-d/README.md#remaining-gaps). |
| Return to journey5 | Projects A–D integrated locally | Project C landed directly on journey5 at `9f29b3c4`. Project D followed the float64 merges at `5ca4578e`. |

## 1. Performance ranking

The official run measured the `80707ac4` library with the `7438f8c9` benchmark harness, .NET 10 on Linux and NumPy 2.5.4. The Windows preflight uses `1823dc52`, which includes later kernel changes. There are **144 timed pairs for these ten**, with 86 usable and 39 below 1× on both passes. The [CSV](worker2.csv) retains the 58 exclusions and adds three controls. The original suite exercised only four dtype labels per function.

Rank by the smallest pooled NumPy time divided by NumSharp time among repeatable losses, merging aliases and methods. Each implementation's time is total timed nanoseconds divided by total calls for that implementation, then converted to milliseconds. The last column is the largest **absolute** delay from any eligible case of that function. It can be a different workload from the worst ratio.

| Rank | Function | Worst repeated case | NPY/NS | NumPy lead | Largest delay per call |
|---:|---|---|---:|---:|---:|
| 1 | `expm1` | float32 100K | 0.209× | 4.78× | 12.24 ms · float32 10M |
| 2 | `conjugate` / `conj` | int32 100K | 0.267× | 3.74× | 28.90 ms · float64 10M |
| 3 | `cbrt` | float32 100K | 0.268× | 3.74× | 11.04 ms · float32 10M |
| 4 | `rint` | float64 10M | 0.286× | 3.50× | 36.28 ms · float64 10M |
| 5 | `arctan` | float64 100K | 0.305× | 3.27× | 4.68 ms · float32 10M |
| 6 | `negative` | float64 10M | 0.311× | 3.21× | 34.40 ms · float64 10M |
| 7 | `tan` | float64 1K | 0.316× | 3.17× | 0.66 ms · float32 10M |
| 8 | `log10` | float32 100K | 0.322× | 3.10× | 0.54 ms · float32 10M |
| 9 | `sort` | float64 1K, copy then in-place | 0.339× | 2.95× | 15.78 ms · float64 1M (10M tier) |
| 10 | `clip` | float64 10M | 0.374× | 2.67× | 39.41 ms · float64 10M |

The input sizes in the CSV come from captured NumPy shapes. Both sort variants and the array method for clip use 1M elements at the 10M tier. The function form of clip uses all 10M.

The ranking excludes negligible cases, interference, unsteady timing, JIT activity, known input differences and unsuccessful result checks. A benchmark `close` result is a summary check. It cannot certify parity. Recheck `tan` early. Its float64 10M gap of about 117 ms was unsteady and 100K had interference. If those reproduce, move the work forward.

## 2. First experiment on large outputs

The two passes independently logged Linux process minor page faults. Below, each number is total faults divided by total calls on that side within one pass. All rows are 10 million float64 elements and passed the timing filters.

| Operation | NumSharp faults/call P1 / P2 | NumPy faults/call P1 / P2 | NumPy ms | NumSharp ms |
|---|---:|---:|---:|---:|
| `clip` | 19,534 / 19,534 | 625 / 114 | 23.58 | 62.99 |
| `rint` | 19,534 / 19,534 | 0 / 0 | 14.51 | 50.79 |
| `negative` | 19,534 / 19,533 | 0 / 0 | 15.54 | 49.94 |
| `conj` | 19,534 / 19,536 | 625 / 625 | 23.46 | 52.35 |
| `exp` control | 1 / 1 | 625 / 625 | 27.03 | 22.94 |
| `cbrt` control | 1 / 1 | 114 / 625 | 35.60 | 25.33 |

An 80,000,000-byte output spans about 19,532 ordinary 4 KiB pages. That is close to the measured fault count on four operations, while the controls using the existing overwrite allocator are near one. Minor faults are process counters. They do not identify the allocation site or prove how much time is recoverable.

At the original baseline the [pool](../../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs) stopped ordinary reuse at 64 MiB. The former `NewUnaryResult` allowlist omitted these three unary operations. [TryClipFlat](../../../src/NumSharp.Core/Backends/Default/Math/Default.ClipNDArray.cs) allocated through `NewArray` and already had a large-output streaming-store path. The [shared slot](../journey5-float64-reuse.md) now covers eligible uninitialized buffers. The following items describe the original experiment.

1. On one pinned core pair, alternate a fresh result, a pre-touched disjoint `out=`, an exact in-place alias where legal, and an allocate-and-touch control. Validate identical results. Include a plain copy, already-reused `exp` and `cbrt`, and the existing `positive` control. Measure disposal separately and in the public call.
2. Sweep actual output **bytes** just below, at and above 64 MiB and the configured fill-cache limit. Compare cold, repeated same-size and alternating-size allocations. Keep a previous result and a slice alive to prove buffer ownership. Record minor faults, time, peak resident memory, pool hits and observed vector width. Time a consumer immediately after the producer as well.
3. If the gap follows allocation, prototype only the bounded existing reuse path on fresh dense outputs whose bytes are all written. Test with caching disabled, guard pages on and several concurrent callers. Preserve independent ownership, shape, descriptor and engine. Exclude masked partial writes, borrowed or overlapping destinations, unsafe descriptors and exception paths until separately proven. Avoid a global pool-size change.
4. If hot `out=` still loses, measure the inner loop on the same inputs. Compare ordinary and streaming stores, scalar versus 128/256/512-bit code, tail cost and read-after-write behavior. Gate any width or threshold locally on measurements.

## 3. Kernel experiments in delivery order

Keep NumPy's validation, promotion, output allocation order, mask semantics and overlap handling outside the fast loops. Check the current dispatch before adding an alternative. The references below are the NumPy 2.5.4 source paths under `numpy/_core` in the pinned clone at `a3d0ef1d`.

| Work | First prototype after profiling | Required cases |
|---|---|---|
| 1. `clip` | Compare the existing dense and NDIter paths with allocation held fixed. Specialize loop-invariant scalar bounds only where `src/umath/clip.cpp` takes that path. Reuse vector masks for varying bounds. | `_methods.py::_clip`, no/one/two bounds, reversed bounds, positional and keyword rules, out-of-range weak integers, strong 0-D and broadcast bounds, NaNs in each operand, equal values, complex selection and signed zeros. NumPy 2.5.4 kept −0 for scalar bounds on float64 and chose +0 with equal array bounds in the local probe. |
| 2. `rint` | Verify emitted ties-to-even instructions in the current rounding helper on both runtimes. The branch contains a .NET 8 rounding change since the official timing. Keep buffered promotion separate. | `loops_unary_fp.dispatch.c.src`, half-way neighbours, values above mantissa precision, negative zero, infinities, NaN bits, both complex components, integer promotion and invalid loops. |
| 3. `negative` | Inspect the existing direct integer and float SIMD paths. Benchmark sign-bit XOR where applicable and wrapping subtraction for the currently excluded 64-bit integer lanes. | `loops_unary.dispatch.c.src`, signed minimum, unsigned wrap, bool refusal and explicit float loop, complex component signs, signalling NaNs and sign payloads. |
| 4. `conjugate` | Benchmark same-dtype real copy against the existing identity vector body and the direct scalar loop. Test alternating imaginary sign-bit XOR for complex128. | `loops.c.src` and the complex unary loops, fresh copy even on real inputs, `conj` alias, bool → int8 normalization including noncanonical bytes, out casts and overlaps. |
| 5. `sort` | Isolate copy, key conversion, workspace setup and sorting. Compare a vector compare/exchange network for small ordinary rows with existing radix/counting paths. Keep stable and exceptional cases on their proven paths. | `fromnumeric.sort` and `src/npysort/quicksort.hpp`. Separate `np.sort`, bare in-place and the benchmark's copy-plus-sort. Exercise every axis, `axis=None`, kinds, `stable`, `descending`, invalid combinations, sorted/reverse, equal, few distinct, full range, zero signs, NaN payloads and complex order. Restore fresh inputs before each timed in-place sort. |
| 6. `log10` | Trace [Logarithms](../../../src/NumSharp.Core/Backends/Kernels/Logarithms.cs), the float/double reductions and their repairs. Measure normal positive vectors and the fraction of lanes sent back to scalar. | Near one and powers of ten, zeros, subnormals, negatives, infinities, complex branch cuts. Preserve the host's rounding. |
| 7. `expm1` | Resolve the complex discrepancy below first. For real lanes, profile the [existing small-argument and general loops](../../../src/NumSharp.Core/Backends/Kernels/Exponentials.cs). Compare repairing individual difficult lanes with replaying whole vectors. | Cancellation near zero, ±0, reduction boundaries, overflow/underflow and nonfinite lanes. No blanket substitution of `exp(x) - 1`. |
| 8. `cbrt` | [CubeRoots](../../../src/NumSharp.Core/Backends/Kernels/CubeRoots.cs) already uses vector decomposition, lookup and Halley refinement. Profile gathers and exceptional groups. Try sparse scalar repairs without changing operation order. | Both signs, exact cubes and neighbours, exponent residues modulo three, subnormals, infinities and the complex refusal. Retain host qualification. |
| 9. `arctan` | Check [SingleAngles](../../../src/NumSharp.Core/Backends/Kernels/SingleAngles.cs) and [DoubleAtan2.TryAtan](../../../src/NumSharp.Core/Backends/Kernels/DoubleAtan2.cs). Measure domain splits, narrowing ambiguity and reciprocal reductions. | ±0, ±1 and their neighbours, very large finite inputs, infinities and complex branch cuts near ±i. |
| 10. `tan` | Count argument-reduction fallbacks and scalar repairs in [DoubleTangent](../../../src/NumSharp.Core/Backends/Kernels/DoubleTangent.cs) and `SingleAngles`. Keep a high-precision fallback for difficult quadrants. | Both neighbours of odd multiples of π/2, quadrant boundaries, huge magnitudes, NaN/∞ and signed zero. Reprioritize after the repeat noted above. |

For the five real transcendental functions, NumPy's `src/umath/loops_umath_fp.dispatch.c.src` selects AVX-512 SVML only when the build, CPU, strides and overlap allow it. Record NumPy's actual dispatch on each host. A CPU capability alone does not establish the executed loop. Retain the existing float16 lookup and bounded repeated-value paths where profitable. Record cold setup, warm hits and high-cardinality misses separately.

## 4. Parity and coverage

### What is already measured locally

I built the [SIMD audit](../../../benchmark/layout/simd/README.md) in Release on Windows and selected the ten functions from `matrix.cases()`. Each of .NET 8.0.34 and 10.0.1 ran **3,165 cases** in three modes. The host reported 256-bit AVX2/FMA, 128-bit with AVX disabled, and hardware intrinsics disabled. All six runs returned the same recorded signatures and comparison verdicts, covering 18,990 case executions. This establishes local consistency. It cannot establish AVX-512 coverage or full NumPy parity.

| Reference | Cases per mode | Exact exports | Within the audit's 4 ULP screen | Same exception type | Other value differences | Zero order | Unsupported setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| NumPy 2.5.4, 13 corresponding dtypes | 2,767 | 2,559 | 57 | 106 | 14 | 11 | 20 |
| Char via uint16 | 199 | 195 | 0 | 4 | 0 | 0 | 0 |
| Decimal via float64 for this diagnostic only | 199 | 109 | 9 | 4 | 77 | 0 | 0 |

[Detailed counts and case IDs](windows.csv) cover 150 operation–dtype pairs. The grid checks 13 layouts, then adds boundaries, special values, selected sizes and destinations. Only `negative` has the extended destination matrix here. The audit checks the prepared input's bytes, shape, type, flags, strides and byte order, compares output shape, dtype and exported values, and records result signatures. Equal exception classes do not prove matching messages. An exact export on a proxy is not a native dtype guarantee.

The full Windows Release [FuzzMatrix results by test](oracle.csv) at `1823dc52` were identical on .NET 8 and 10. Each passed **320**, failed **0** and skipped **1**. `RandomApiSoak` requires the nightly fresh-seed corpus. These are baseline tests of the unchanged engine. The broader differential checks below still matter.

Keep these pre-existing differences visible during optimization.

* **`expm1` on complex128.** Replayed all 14 cases outside the screening tolerance. In case 27898, input `0.03125 − 0.25i` gave real part `−0.0003309964560518075` in NumPy and `−0.00033099645605180403` in NumSharp, 64 ULP apart. Finite imaginary components matched. Project C [pins this counterexample](../../../test/NumSharp.Tests.Oracle/Fuzz/UnaryPromotionOracleTests.cs). It now agrees exactly on both machines. The [expanded screen](../journey5-project-c/README.md#remaining-gaps) retains other complex discrepancies.
* **`sort`.** Replayed 11 special-input cases across float16, float32 and float64. Outputs were numerically equal including paired NaNs. Signs differed at zero. Preserve exact stable ties. Compare the default against the matching host's NumPy dispatch and track the existing deterministic zero-order policy explicitly.
* **Other differences.** The 57 close native cases were `expm1` on float32/64 and `arctan` or `tan` on complex128. Inspect them under the operation's real oracle comparator. The 20 setup failures were non-native byte-order views for `negative` and `sort`. The branch refuses such views before dispatch. Test that refusal separately. Decimal uses the independent C# scalar oracle for acceptance.

### Where vector work was observed

The [trace matrix](simd.csv) covers all 1,950 grid entries. Each function has 15 dtypes × 13 layouts on a 33 × 257 fixture with no destination supplied. I ran the repository tracer on separate diagnostic copies. All 3,165 signatures per framework matched the original binaries. The two frameworks gave the same trace classifications for the grid.

| Function | Grid cases with a vector computation | Dense float32 | Dense float64 |
|---|---:|---|---|
| `expm1` | 58 | 256 | Math |
| `conjugate` | 0 | — | — |
| `cbrt` | 30 | — | — |
| `rint` | 81 | 256 | 256 |
| `arctan` | 40 | 256 | Math |
| `negative` | 102 | 256 | 256 |
| `tan` | 40 | 256 | Math |
| `log10` | 31 | 256 | Math |
| `sort` | 108 | 256 | 256 |
| `clip` | 114 | 256 | 256 |

The number 256 is the widest computational vector API observed in bits. Math means a tracked scalar math call without a computational vector event. A dash means neither event was recorded. The CSV preserves raw masks using the [tracer legend](../../../benchmark/layout/simd/README.md). Counts include helpers such as cast or key conversion, plus cases with numeric differences. They are diagnostic only. A trace cannot establish the final machine instruction, vectorize an unsupported dtype or show which path worker2 took.

All 13 float64 layouts reached vector work for `rint`, `negative` and `clip`. No `conjugate` case recorded vector computation. Compare the real identity route first. For `cbrt` and double `tan`, check platform qualification before inferring a missing kernel. [CubeRoots](../../../src/NumSharp.Core/Backends/Kernels/CubeRoots.cs) currently qualifies Linux x64 and [DoubleTangent](../../../src/NumSharp.Core/Backends/Kernels/DoubleTangent.cs) also requires AVX-512F.

### Matrix required before accepting a change

1. **Type resolution.** Sweep Boolean, signed and unsigned 8/16/32/64-bit integers, Char, Half, Single, Double, Decimal and Complex. Check all requested loop dtypes and destination dtypes, legal and refused. The default NumPy probes put bool/int8/uint8 in float16, int16/uint16 in float32 and wider integers in float64 for the five transcendental operations and `rint`. Verify where explicit `dtype=` changes the loop. Check `negative(bool)` and `cbrt(complex128)` refusals and `conjugate(bool)` → int8. Use uint16 only as a Char value reference. Exercise text `S`, `U` and `StringDType` sorting and the appropriate text loop/refusal paths separately.
2. **Views and axes.** Cross every numeric dtype with C and Fortran order, transpose, 3-D/4-D permutations, row padding, positive and negative inner and outer strides, step 2/3 and reversed steps, offset at each lane alignment, zero-stride row/column/scalar broadcasts, read-only, aligned flag cleared and genuinely unaligned buffers. Verify logical origin, output order and byte strides, including singleton axes. Test base ownership and views ending on the last allocated element.
3. **Sizes and values.** Include 0-D, each empty-axis position, singletons and short rows. For each enabled lane count W test W−1/W/W+1 and 2W±1, plus iterator, lookup, pool and streaming-store thresholds. Replay 1K/100K/10M and both short-wide and tall-narrow matrices. Include dtype extrema, noncanonical Boolean bytes, all 65,536 Half encodings for unary loops, signed zero, subnormals, ±∞, distinct quiet/signalling NaN payloads, domain boundaries, random values, and sparse versus dense exceptional lanes.
4. **Destinations.** On each ufunc run omitted, separate, in-place, forward/backward partial overlap, transposed, negative-stride, larger broadcast target, read-only and incompatible `out=`. Combine scalar, broadcast, strided, all-false, all-true and mixed `where=` masks, including mask aliases. Compare identity, untouched sentinels, input mutation, error type, text and writes before failure. Ignore uninitialized masked-off values when no output is supplied. Include method aliases, NDArray operators and affected `np.evaluate` nodes when sharing an emitter.
5. **Coverage strategy.** Exhaust the default dtype × layout grid, loop/cast resolutions on small fixtures, all fast-path guard boundaries and explicit alias/error cases. Use pairwise coverage for remaining interactions plus targeted triples such as different-loop-dtype × overlapping output × mask. Add deterministic differential fuzzing with saved failing seeds. Publish the tested and unsupported cells. No finite suite proves every possible input.

### Performance and integration criteria

* Freeze the baseline and candidate in separate worktrees. Check NumPy first, then both implementations on identical bytes. Compare correctness before timing. Use the branch's [NumPy 2.5.4 pin](../../../numpy-version.txt). Keep any compatibility run against the older 2.4.2 pin separate.
* Use Release .NET 8 and 10 on Windows and worker2, identical CPU pairs and thread limits for each side, warm-up excluded, alternating order and a reversed repeat. Run worker2 only in an available monitored benchmark window. Repeat flagged pairs on the same core. Protect the running official campaign. Keep best warm windows and median diagnostics for development separate from official paired ratios of pooled means.
* Run stock, AVX-512 disabled, 512 preferred when supported, AVX disabled, FMA disabled for sensitive math, and hardware intrinsics disabled. Record actual dispatch, CPU features, width and fallback frequency. Inspect the hot loop with JIT disassembly or the audit tracer, timing only the unmodified binaries. Test AVX2 and AVX-512 explicitly on worker2. Leave other architectures on verified portable paths until tested on their hardware.
* Run focused NumPy-derived unit and oracle cases, `TestCategory=FuzzMatrix`, lifetime and leak checks, and `NUMSHARP_DEBUG_GUARD_PAGES=1` on pointer paths. A new mismatch blocks the affected change. Use strict result bits wherever pinned. Never widen a tolerance to obtain a speedup.
* Report per case NumPy ms, baseline ms, candidate ms, both NPY/NS ratios, baseline/candidate gain and absolute ms saved. Give each dtype equal weight within the function after averaging repeated spellings within size and layout. Keep proxy and refusal cases outside the NumPy performance score. Show all remaining cells below 1×.
* Proposed goals are above 1× per function on worker2 and a reproducible gain on the targeted cases. Investigate any repeatable slowdown over 5% on either host/runtime and narrow or drop a losing path. A function mean above 1× must not conceal a regression in a dtype or layout. Only merge proven changes into local `journey5`.

### Local reproduction

Run from the root of `1823dc52` in a pinned NumPy 2.5.4 environment. Use an empty output directory. The case numbers refer to this revision's matrix. The paired timing data is a separate frozen run.

```powershell
$probe = "benchmark/layout/simd"
$out = "outputs/ten-recheck"
New-Item -ItemType Directory -Path $out
dotnet build "$probe/SimdAudit.csproj" -c Release
@'
from pathlib import Path
import sys
sys.path.insert(0, "benchmark/layout/simd")
from matrix import cases
ops = set("expm1 conjugate cbrt rint arctan negative tan log10 sort clip".split())
ids = [str(i) for i, c in enumerate(cases()) if c.op in ops]
assert len(ids) == 3165
Path("outputs/ten-recheck/ids.txt").write_text(" ".join(ids))
'@ | python -B -
foreach ($v in 8, 10) {
    $dll = "$probe/bin/Release/net$v.0/SimdAudit.dll"
    python -B "$probe/audit.py" "$out/check$v.jsonl" --dll $dll --cpus 2 4 --ids "$out/ids.txt" --modes stock narrow scalar
    dotnet test test/NumSharp.Tests.Oracle -c Release -f "net$v.0" --filter "TestCategory=FuzzMatrix"
}
```

To reproduce [the vector observations](simd.csv), follow the [trace build steps](../../../benchmark/layout/simd/README.md#build) and add `--trace` with the corresponding instrumented DLL to the audit invocation. Use `--modes stock` for that run and a new output filename. Compare the traced results against the original DLL before counting any vector event.

The paired source snapshots and raw Windows logs stay outside Git. The local oracle build used the same previously staged NumPy-compatible Windows OpenBLAS asset as the earlier journey5 tests. The managed audit uses no native backend.
