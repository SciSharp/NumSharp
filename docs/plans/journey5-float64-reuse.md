# Large float64 results on journey5

**2026-12-24.** Branch `perf/journey5-f64-2412` from `1823dc52`. The code, tests and worker1 measurements are in the fork. Worker2 is running a separate dashboard campaign against `80707ac4`. It has not measured this change.

## Where to spend the next hour

The [82-function screen](journey5-float64-priority.csv) starts with the functions having a slow float64 case in the worker2 top 100. Within each function, take the **largest extra milliseconds per call** among cases slower than NumPy in both managed passes. This counts aliases and multiple sizes once. It drops negligible timings, unstable runs, JIT activity, interference, different inputs and failed result checks. The sum is a way to prioritize experiments. It gives every function one call, with no assumption about application frequency. It is neither elapsed time for a program nor a forecast of savings.

| Priority | Investigation | Functions | Worker2 excess ms | Status |
| ---: | --- | ---: | ---: | --- |
| 1 | Large destinations and flat scans | 19 | 578.30 | Implemented and timed on worker1. Recheck on worker2 after the official campaign. |
| 2 | Angles | 5 | 157.74 | [Measured](journey5-float64-waves.md) on worker1 and locally. AVX arctan2 and Linux atan, diagonal angles and repeated values. |
| 3 | FFT | 8 | 125.29 | [Measured](journey5-float64-waves.md) on both hosts. Independent lines batch together. Single transforms remain separate controls. |
| 4 | Hyperbolic functions | 5 | 44.13 | [Measured](journey5-float64-waves.md) on both hosts. Periodic and low-cardinality data benefit. Random inputs remain open. |
| 5 | Sort and set operations | 5 | 40.82 | [Measured](journey5-float64-waves.md) on both hosts. Three-pass high words, AVX partition scans and sorted membership. |
| 6 | Permutation | 1 | 25.61 | Separate copy, random draws and swaps. The 10M tier uses 1M values. |
| 7 | Covariance and correlation | 2 | 7.76 | Check shared centering and dot product costs. |
| 8 | Logs and exponentials | 7 | 1.71 | Check small and medium sizes independently of large output reuse. |
| | Other cases | 30 | 6.77 | See individual timings in the screen. |

The first group accounts for **58.5% of 988.13 ms**. It includes `r_`, `positive`, `clip`, `rint`, `negative`, `flatten`, `fmax`, `maximum`, `conjugate`, `fmin`, `round`, `abs`, `trunc`, `deg2rad`, `floor`, `sign`, `rad2deg`, `nonzero` and `cumsum`. The 25-function experiment also tests `ceil`, `minimum`, `copy`, `concatenate`, `cumprod` and `arctan2`. The last has several routes and stays in the angles group for worker2. Its worker1 improvement came from reuse, with the math unchanged.

## 1. Reuse large buffers at the common allocation point

The 64 MiB boundary falls at 8,388,608 doubles. On worker1 .NET 10, adding **one element** increased the time of `negative` from 13.00 to 35.75 ms. The same operation with a supplied destination stayed at 12.95 and 12.94 ms. This isolates output allocation and first writes. NumPy's Linux allocator requests huge pages in `numpy/_core/src/multiarray/alloc.c` through `indicate_hugepages`. With NumPy's default setting a 10M negative took 17.86 ms with 625 minor faults. Disabling the hint in the Python process took 44.81 ms with 19,532 faults. All reported NumPy comparisons use the default.

| Worker1 .NET 10 negative | Old ms | New ms | Old → new median minor faults |
| --- | ---: | ---: | ---: |
| 8,388,607 | 13.00 | 13.03 | 4 → 4 |
| 8,388,608 | 35.75 | 12.96 | 16,389 → 4 |
| 8,388,609 | 36.91 | 12.96 | 16,389 → 4 |
| 10,000,000 | 43.19 | 15.45 | 19,536 → 4 |

[UnmanagedMemoryBlock<T>](../../src/NumSharp.Core/Backends/Unmanaged/UnmanagedMemoryBlock%601.cs) now checks the existing [shared slot](../../src/NumSharp.Core/Backends/Unmanaged/Pooling/SizeBucketedBufferPool.cs) for uninitialized allocations. This removes the per-operation lists and duplicate dtype switch for ranges and arithmetic. The applicable contract is already part of `TensorEngine.NewArray(..., false)`. The allocation may hold arbitrary bytes. `empty` still makes no promise about contents. A zeroed allocation bypasses this path. Matrices that can exploit fresh zero pages retain their specialized checkout.

- The ordinary per-size bucket limit stays at 64 MiB. There is one shared slot for eligible blocks of matching byte size across dtypes. Reuse starts after a second matching return. A view keeps the block alive. A different eligible request evicts a retained block of another size.
- Retention is capped at the lesser of 256 MiB and 1/16 of the process memory budget. The existing `NUMSHARP_FILL_CACHE_MB` setting can reduce or disable it. Guard pages and high memory load prevent retention. Peak retained capacity has not increased. More workloads may now use that capacity.
- A first call, a run holding the previous result, or alternating sizes can still pay for fresh pages. The experiment releases the output on each call. There is no native API or thread-count change.

## 2. Avoid zeroing flat scan results

[Flat scans](../../src/NumSharp.Core/Backends/Default/Math/Reduction/Default.Reduction.CumAdd.cs) used zeroed storage even when the direct kernel overwrote every prefix. The accumulator is a local in all three schedules, covering same-type, converted and strided inputs. A first prototype changing only uninitialized storage left `cumsum` at 0.99× its old speed. Requesting uninitialized storage for that kernel also brings `cumprod` onto the shared path. The arithmetic, promotion, output order and alias rules are unchanged.

## Results

The [measurements](journey5-float64-reuse.csv) include the controls, repeated runs, medians, checks and fault counts. NPY/NS is NumPy time divided by NumSharp time. The 25 rows each have one 10M-element float64 input case per function. Joins have two such inputs and write 20M elements. The `nonzero` fixture produces 10M int64 indices. Timings are for warmed calls with Release builds.

| Machine | Runtime | Old NPY/NS | New NPY/NS | Geomean gain | Faster than old | Above 1× NumPy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| worker1 | .NET 10 | 0.490× | 1.399× | 2.86× | 25/25 | 25/25 |
| worker1 | .NET 8 | 0.475× | 1.393× | 2.93× | 25/25 | 23/25 |
| Local repeat | .NET 10 | 1.208× | 2.550× | 2.11× | 24/25 | 24/25 |
| Local repeat | .NET 8 | 1.196× | 2.024× | 1.69× | 21/25 | 25/25 |

Worker1's 25 cases won every one of 223 paired rounds per runtime. Comparing medians gave 2.88× on .NET 10 and 2.96× on .NET 8. The two .NET 8 results still below NumPy were `sign` at 0.987× and `arctan2` at 0.995×. Including nine already pooled controls, the 34 unique functions went from 0.612× to 1.324× on .NET 10 and 0.596× to 1.315× on .NET 8.

| Worker1 .NET 10, ordered by total time saved for one call each | Functions | Gain | Saved ms | New NPY/NS |
| --- | ---: | ---: | ---: | ---: |
| Unary operations and clip | 13 | 2.99× | 404.0 | 1.237× |
| Copy, flatten, r_ and concatenate | 4 | 4.10× | 262.5 | 2.033× |
| Maximum, minimum, fmax and fmin | 4 | 2.25× | 113.3 | 1.134× |
| Flat cumsum and cumprod | 2 | 2.92× | 63.9 | 2.283× |
| Arctan2 | 1 | 1.13× | 43.1 | 1.016× |
| Nonzero | 1 | 2.29× | 32.9 | 1.852× |

### Controls and limits

- Across `negative` with offset 3, step 2 ending at the last element, reversed order, Fortran order, scalar broadcast and cleared writeable/aligned flags, worker1 gained 2.25–4.39× on .NET 10 and 2.28–4.46× on .NET 8. The broadcast case finished at 0.994× and 0.991× NumPy respectively. Clearing the aligned flag does not create a byte-misaligned address.
- Disabling the cache on both builds gave 1.004× and 1.003× across negative, rint, copy and cumsum. The 28 small controls at 100K measured 1.006× and 1.011×. Supplied outputs measured 1.001× and 0.998×. Add, multiply, square, arcsin, arccos, arctan, tan, expm1 and sin already had a hit per call and measured 0.998× as a group on each runtime.
- Windows had variable host load. The initial 23-case local run gained 1.73× on .NET 10 and 2.38× on .NET 8. The 25-case repeat retained all misses. Median cache hits were zero on 3/25 and 11/25 cases respectively. All five local slowdowns were in that subset, including `trunc` on .NET 10 and `floor`, `ceil`, `sign` and `conjugate` on .NET 8. All cases with a median hit improved. The local numbers are less stable than worker1's.
- A separate [AVX store experiment](journey5-float64-stores.csv) alternated aligned cached and non-temporal stores over already touched buffers on worker1. At 10M elements streaming gained 1.14× for a two-input maximum loop and only 1.03–1.04× for copy, negative and rint. At 100K it gave 0.50–0.62× without reading the result and 0.41–0.49× with immediate readback. These finite-input loop timings justify a future size-gated experiment on newer CPUs. No streaming-store change is included.

## Test status

Local Release runs used the branch's NumPy 2.5.4 corpus. The [new tests](../../test/NumSharp.Tests/Creation/NumericOverwriteTests.cs) cover an exact-boundary Fortran result from a read-only input, reuse across dtypes, a retained tail view, a zeroed request, a reversed scan and a broadcast product with an odd tail.

| Gate | .NET 8 passed / skipped | .NET 10 passed / skipped |
| --- | ---: | ---: |
| Unit filter excluding OpenBugs and HighMemory | 25,215 / 284 | 25,221 / 284 |
| FuzzMatrix | 307 / 14 | 307 / 14 |
| Focused ownership, allocation and math tests | 118 / 0 | 118 / 0 |
| Same tests with guard pages | 116 / 2 | 116 / 2 |
| Same tests with the shared slot disabled | 118 / 0 | 118 / 0 |

The first .NET 8 unit run had one timing failure. The 1M int32 nonzero check took 35 ms for ten calls against a 32 ms limit. The isolated test and full rerun passed with the same binaries and threshold. The two guard-page skips are alignment checks. The Linux lab ran the A/B output checks. The full suites and oracle ran on Windows.

## Correctness and reproduction

The [large-result probe](../../benchmark/layout/large-results/Program.cs) checks every output element before timing against [NumPy 2.5.4](../../benchmark/layout/large-results/twin.py), including the first allocation and a dirty reuse. A deterministic 65,536-element dyadic period lets the probe check all elements without another 80 MB reference. The cumulative sum adds each complete period's contribution. Each build runs in its own assembly load context within one process. A/B order alternates. The two builds produced matching digests in all 364 comparisons. All 25 target cases matched NumPy bit for bit on these inputs. The `expm1` control retained a pre-existing difference of at most three ULPs on 624,084 of 10M values on both worker1 runtimes. This experiment does not prove every input or dtype.

Worker1 used a Xeon E5-2690 v2 with AVX, without AVX2 or AVX-512, on Linux with .NET 10.0.15 and 8.0.22. The PC used a Core i9-13900K with AVX2 on Windows with .NET 10.0.1 and 8.0.34. Worker2 supports AVX-512. Its math kernels and bandwidth require a separate replay. These microbenchmarks use the best warmed round, while the dashboard uses pooled means.

1. Build the baseline and candidate in separate worktrees in Release. Copy the corresponding `NumSharp.dll` binaries to a scratch directory with distinct names. Use the same target framework for both. Build `benchmark/layout/large-results` in Release.
2. In scratch space, run the Python twin before the C# probe. Both accept one or more `size[,size]:operation[,operation]` lists. The CSV's `op` and `n` columns give the cases. The main, index and extra batches used 9, 9 and 7 rounds respectively. The cache-off checks used 7 rounds and the Windows repeat used 11. NumPy used 7 rounds. Linux pinned both to CPUs 6 and 8, and both programs select mask 0x14 on Windows.
3. Run the cache-off control in a new process with `NUMSHARP_FILL_CACHE_MB=0`. The Python-only `negative_nohuge` control disables the NumPy hint for just that case.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DOTNET_TieredCompilation=0 DOTNET_ReadyToRun=0
cases='10000000:negative,positive,clip,rint,maximum,copy,flatten,cumsum,cumprod,nonzero'
taskset -c 6,8 python "$probe/twin.py" "$cases" > numpy.csv
taskset -c 6,8 dotnet "$probe/bin/Release/net10.0/NumSharp.DotNetRunScript.dll" before.dll,after.dll 9 "$cases" > ab.csv
```
