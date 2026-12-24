# Flat uint32 minimum and maximum at 10M elements

## Goal and baseline

The [previous worker2 selection](journey5-wide-dtypes.md) left two local .NET 8 gaps in flat reductions at 10,000,000 elements. In six fresh processes `np.amin` reached 0.931× NumPy and `np.amax` reached 0.934×. The follow-up compares a fresh build of `journey5` commit `e7d26e0f` with the new kernel on .NET 8 and 10. The worker2 dashboard campaign has its own fixed source revision, so performance here is local.

## Status

| Stage | Status | Evidence |
|---|---|---|
| Inspect the reference and reproduce | Complete | NumPy 2.5.4 and `loops_minmax.dispatch.c.src`. Both public aliases reduce to uint32 scalars. |
| Measure alternatives | Complete | The pointer probe compared unroll factors, independent streams and cache prefetch distances on the same input. |
| Implement and check boundaries | Complete | Public API and direct kernel tests cover views, block boundaries, every partial tail and both absorbing values. |
| Paired timings | Complete | Original input and controls that force every value to be visited. |
| Unit and oracle validation | Passed | Both target frameworks, guard pages, disabled AVX2 and the previous loop. |

## Design

An integer extremum is independent of order. NumPy processes eight vectors per unrolled iteration. For large flat uint32 reductions the engine splits a dense interval into four equal parts and reads two 256-bit vectors from each part per iteration on one thread. A prefetch looks one KiB ahead within each part. The four parts end at a multiple of 64 elements, so the final scalar loop covers zero to 63 elements. Reading the low address first is valid for a reversed unit-stride vector as well as C- and Fortran-contiguous arrays.

Once a block has found zero for a minimum or 4,294,967,295 for a maximum, no later value can change the result. The loop checks once per 4,096 values. The prior fixture repeats 257 values in [0, 31] and its first zero is at index 103. The minimum therefore stops after one block. The maximum reads all 10M values. Separate full scans for both operations use values strictly inside the uint32 range.

The AVX2 path starts at 4,194,304 elements (16 MiB). `NUMSHARP_UINT32_MINMAX_ELEMENTS=0` disables it. A positive override is read at startup with a minimum of 4,096. Non-dense views other than a reversed vector, broadcast inputs, seeded reductions and axis reductions retain their existing paths. The existing reduction prologue handles empty and scalar inputs, output validation, masks and dtype selection.

## Measurements

[Reproduce the comparison](../../benchmark/layout/wide/README.md#flat-uint32-extrema) · [All 48 target rows](journey5-uint32-extrema-trials.csv) · [Size and layout controls](journey5-uint32-extrema-layouts.csv) · [View rechecks](journey5-uint32-extrema-views.csv)

The baseline and candidate (`a1a602e5`) are separate Release builds. The driver loads them in separate contexts in one process, alternates the order of the C# windows and measures NumPy 2.5.4 between them. Both processes use affinity 0x14 on the Windows i9-13900K. The .NET timers run with tiered compilation and ReadyToRun disabled. Each timing window has its own warm-up and call count. The pilot, result check and process communication are outside the timers. Each call includes allocation and disposal of the scalar result.

### 10M elements

Six fresh processes per runtime, 31 rounds per case, alternating which assembly is loaded first. Each time is the median of the six best-window times per call, in milliseconds. Each ratio is the median of six paired ratios, so it can differ from the quotient of the displayed times. Gain is baseline time divided by candidate time. NPY/NS is NumPy time divided by NumSharp time. Wins count trials faster than NumPy. The final column repeats the NPY/NS comparison using median windows.

| .NET | Operation | Input | NumPy ms | Before ms | After ms | Gain | NPY/NS before → after | Wins | Median windows |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | min | Previous | 2.200 | 2.517 | 0.000497 | 5,224.391× | 0.953 → 4,737.103× | 6/6 | 6,494.459× |
| 8 | max | Previous | 2.576 | 2.713 | 2.095 | 1.178× | 0.918 → 1.116× | 5/6 | 1.115× |
| 8 | min | Full scan | 2.772 | 2.676 | 2.393 | 1.172× | 0.973 → 1.239× | 5/6 | 1.297× |
| 8 | max | Full scan | 2.437 | 2.542 | 2.008 | 1.262× | 0.983 → 1.244× | 5/6 | 1.300× |
| 10 | min | Previous | 2.323 | 2.580 | 0.000442 | 5,460.670× | 0.902 → 4,778.766× | 6/6 | 6,419.250× |
| 10 | max | Previous | 2.374 | 2.344 | 2.043 | 1.357× | 0.932 → 1.361× | 5/6 | 1.162× |
| 10 | min | Full scan | 2.280 | 2.491 | 1.715 | 1.576× | 0.906 → 1.387× | 6/6 | 1.318× |
| 10 | max | Full scan | 2.378 | 2.696 | 2.088 | 1.291× | 0.977 → 1.189× | 6/6 | 1.352× |

The previous minimum is a data-dependent early exit. For sustained throughput, use the two full-scan rows per framework. Their 4,093-value input pattern excludes both dtype bounds. The large working set and concurrent activity on the shared PC produce variable times. Individual trials can still fall below 1×.

### More 10M inputs

Four further fresh processes per runtime, 19 rounds each, alternating the loaded order. Offset skips one element. Reverse is a negative unit stride. Fortran is a transposed 1000 by 10000 matrix. Last places the absorbing value at the end of the last stream.

| Layout | Operation | .NET 8 gain | .NET 8 NPY/NS | .NET 10 gain | .NET 10 NPY/NS |
|---|---|---:|---:|---:|---:|
| last | min | 1.274× | 1.245× | 1.196× | 1.127× |
| last | max | 1.257× | 1.340× | 1.151× | 0.992× |
| offset | min | 1.110× | 1.128× | 1.079× | 1.156× |
| offset | max | 1.080× | 1.154× | 1.121× | 1.127× |
| reverse | min | 1.473× | 2.005× | 1.487× | 2.057× |
| reverse | max | 1.599× | 1.993× | 1.369× | 1.982× |
| fortran | min | 1.163× | 1.116× | 1.207× | 1.075× |
| fortran | max | 1.047× | 1.065× | 1.252× | 1.294× |

All eight .NET 8 view and last-element medians exceeded 1× NumPy. On .NET 10, a maximum equal to `uint.MaxValue` at the last element was the sole exception among these rechecks. It improved 1.151× over the previous code and reached 0.992× NumPy.

### Choosing the loop

The [pointer comparison](journey5-uint32-extrema-probe.csv) uses the same buffer for seven variants of a uint32 maximum, in shuffled order for 23 rounds at each size. The reference is a forward loop with four accumulators. `u8` uses eight. The `split` suffix gives the number of independent streams. `pf1024` prefetches one KiB ahead on one stream and `split4pf` prefetches one KiB ahead on each of four streams. At 10M elements, `split4pf` had the fastest median on both runtimes, 1.227× the reference on .NET 8 and 1.168× on .NET 10. At 1M elements it was slightly slower, which motivated keeping the earlier loop for small arrays. These probes measure the scan alone. Only the public API comparisons above include NumPy and result handling.

## Correctness

The focused suite includes contiguous and offset arrays, reversed and stepped slices ending at the buffer boundary, Fortran order, read-only and broadcast views, output shape, initial values, masks, both absorbing values, all 64 tail lengths and the cutoff on both sides. An independent array of 10M uint32 values generated as `np.arange(1, 10000001, dtype=np.uint32) * np.uint32(0x9e3779b1)` gives 1373 and 4294967208.

| Check | .NET 8 | .NET 10 |
|---|---:|---:|
| Unit suite with CI exclusions | 25,498 passed, 9 skipped | 25,504 passed, 9 skipped |
| FuzzMatrix | 320 passed, 1 skipped | 320 passed, 1 skipped |
| Focused tests | 68 passed, 0 skipped | 68 passed, 0 skipped |
| Guard pages | 68 passed, 0 skipped | 68 passed, 0 skipped |
| AVX2 disabled | 68 passed, 0 skipped | 68 passed, 0 skipped |
| New path disabled | 68 passed, 0 skipped | 68 passed, 0 skipped |
| Guard-page replay against NumPy 2.4.2 | 8,635 matched | 8,635 matched |
| Guard-page replay against NumPy 2.5.4 | 8,635 matched | 8,635 matched |

The differential replay checks shape, dtype and the complete result digest. Its 8,635 cases include the 33 uint32 timings and the existing wider edge corpus. Disassembly on both runtimes showed `vpminud`, `vpmaxud` and `prefetcht0` in the new kernel. The optional RandomApiSoak is the oracle skip.
