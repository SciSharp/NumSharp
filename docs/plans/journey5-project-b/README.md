# Project B on journey5

24 December 2026 · DefaultEngine · NumPy 2.5.4 · Windows PC and worker1 Linux · .NET 8 and 10

Project B covers **`np.sort` and `NDArray.sort`** and repeats the SIMD execution audit for [the ten priorities](../journey5-ten-hotspots/README.md). Worker2 stayed out of this work. Its historical ranking identifies the original problem. These measurements belong to the two lab hosts only.

| Work | Status |
|---|---|
| Benchmark current default engine | Complete on both hosts and runtimes. |
| Inspect SIMD and choose kernels | Complete for the ten functions. Changed value sorting only. |
| Verify parity and safety | Baseline and candidate agreed in every compared mode. The NumPy differences are documented below. |
| Confirm performance | Both orders, actual 10M inputs and regression controls recorded. |
| Integrate | Applied to local journey5. No dashboard or remote branch update. |

## Results

NPY/NS is NumPy time divided by NumSharp time. Above 1× favors NumSharp. Gain is old NumSharp time divided by new NumSharp time. Each of the 13 NumPy-native dtypes contributes 39 inputs to the [overall geometric mean](overall.csv). For each dense size the three forms share one vote. The last column counts the individual API calls and therefore counts each dense form separately.

| Host | .NET | NPY/NS before | NPY/NS after | Gain | Median gain | Calls above 1× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC | 8 | 1.86× | 3.52× | 1.89× | 1.90× | 328 → 464 of 585 |
| PC | 10 | 1.99× | 3.74× | 1.88× | 1.87× | 328 → 466 of 585 |
| worker1 | 8 | 2.36× | 4.90× | 2.07× | 2.07× | 430 → 574 of 585 |
| worker1 | 10 | 2.38× | 4.97× | 2.09× | 2.09× | 436 → 574 of 585 |

### The original float64 hotspot

The dashboard method copies a random array before calling `.sort()`. Its 1K input was the reason to prioritize sorting. Times below are microseconds per copy and sort.

| Host | .NET | NumPy µs | Before µs | After µs | Gain | Final NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC | 8 | 6.80 | 7.81 | 7.52 | 1.04× | 0.90× |
| PC | 10 | 7.89 | 9.32 | 7.71 | 1.21× | 1.02× |
| worker1 | 8 | 31.04 | 16.85 | 11.76 | 1.43× | 2.64× |
| worker1 | 10 | 29.34 | 16.95 | 11.25 | 1.51× | 2.61× |

On Windows .NET 8 the main run was below 1×. A [31-round check on a second Windows core pair](hotspot.csv) reversed both the process assignments and the order. An independent [same-process check](same-process.csv) then loaded both engines in separate assembly load contexts and alternated 41 batches of 1,536 calls, reversing the load order in a second run. It timed NumPy in a separate loop. Neither check replaces a main measurement.

| Host | .NET | 31-round NPY/NS | Same process, µs | Gain | Median gain | Same-process NPY/NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PC | 8 | 1.08× | 6.67 → 4.31 | 1.55× | 1.30× | 1.56× |
| PC | 10 | 1.12× | 7.87 → 6.18 | 1.27× | 1.28× | 1.08× |
| worker1 | 8 | 2.49× | 16.67 → 11.12 | 1.50× | 1.49× | 2.35× |
| worker1 | 10 | 2.45× | 16.44 → 11.15 | 1.47× | 1.47× | 2.35× |

Both checks measured faster NumSharp code than the old build in best-time comparisons. The Windows lead over NumPy varies with the run. In particular the .NET 10 same-process median times give 0.92× against NumPy. The 1K Windows case remains close enough to the crossover to keep in the report.

### Which cases improved

Each cell gives the gain over the previous engine, followed by the final NPY/NS. The [suite summaries](summary.csv) also give initial NPY/NS, median-based gains and counts. The 10M check uses ten million actual elements. The dashboard caps this operation at one million in its 10M tier.

| Suite | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| 13 layouts | 1.58× · 3.28× | 1.57× · 3.68× | 1.73× · 4.91× | 1.77× · 5.01× |
| Rows and axes | 2.49× · 1.76× | 2.53× · 1.89× | 2.47× · 2.74× | 2.47× · 2.81× |
| Distributions and sort kinds | 1.52× · 9.59× | 1.49× · 9.59× | 1.96× · 9.49× | 1.95× · 9.52× |
| Dense 1K, 100K, 1M | 1.97× · 6.14× | 1.91× · 6.16× | 2.32× · 9.36× | 2.35× · 9.46× |
| 10M, fresh result | 2.07× · 8.82× | 1.81× · 7.42× | 2.06× · 11.86× | 2.01× · 10.64× |

The [dtype results](dtypes.csv) break down each suite. The table here combines the input groups with equal weight per dtype. Char and Decimal have only a NumSharp before/after comparison. NumPy uses UInt16 and exactly representable dyadic float64 values as checks for them. Neither proxy enters a NumPy score or winner count.

| Dtype | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| bool | 1.21× · 10.75× | 1.34× · 19.80× | 4.12× · 13.77× | 4.15× · 13.83× |
| int8 | 1.44× · 7.33× | 1.47× · 7.32× | 1.45× · 5.31× | 1.47× · 5.44× |
| uint8 | 1.45× · 7.27× | 1.44× · 7.34× | 1.46× · 5.22× | 1.46× · 5.37× |
| int16 | 1.93× · 6.80× | 1.89× · 7.23× | 1.96× · 5.29× | 1.99× · 5.49× |
| uint16 | 1.96× · 7.12× | 1.87× · 7.25× | 1.91× · 5.44× | 1.94× · 5.46× |
| int32 | 2.61× · 1.37× | 2.62× · 1.39× | 2.54× · 5.60× | 2.53× · 5.64× |
| uint32 | 2.14× · 1.40× | 2.09× · 1.41× | 2.09× · 5.73× | 2.11× · 5.78× |
| int64 | 3.69× · 2.43× | 3.48× · 2.40× | 3.39× · 4.91× | 3.41× · 4.95× |
| uint64 | 2.60× · 2.89× | 2.53× · 2.93× | 2.49× · 5.02× | 2.48× · 5.03× |
| float16 | 1.47× · 8.38× | 1.49× · 9.08× | 1.45× · 5.55× | 1.43× · 5.42× |
| float32 | 1.57× · 1.36× | 1.50× · 1.35× | 1.75× · 3.69× | 1.80× · 3.76× |
| float64 | 1.87× · 1.56× | 1.86× · 1.56× | 1.95× · 3.23× | 1.96× · 3.34× |
| complex128 | 1.78× · 1.88× | 1.78× · 1.91× | 1.82× · 1.63× | 1.84× · 1.69× |
| char | 1.44× · proxy | 1.41× · proxy | 1.39× · proxy | 1.42× · proxy |
| decimal | 1.08× · proxy | 1.08× · proxy | 1.08× · proxy | 1.08× · proxy |

### By NDArray state

Here each line is a geometric mean over the 13 comparable dtypes on 33 × 257 inputs. The first number is old/new NumSharp and the second is final NPY/NS. The final three rows use zero-stride views. A constant broadcast along the sort axis can already take the existing copy path.

| Layout | PC .NET 8 | PC .NET 10 | worker1 .NET 8 | worker1 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| C | 1.76× · 2.30× | 1.79× · 2.65× | 2.07× · 3.89× | 2.12× · 3.81× |
| F | 1.75× · 2.36× | 1.74× · 2.41× | 1.74× · 3.29× | 1.79× · 3.34× |
| T | 1.77× · 2.41× | 1.66× · 2.51× | 1.74× · 3.23× | 1.79× · 3.34× |
| offset | 1.81× · 2.34× | 1.79× · 2.65× | 2.03× · 3.75× | 2.08× · 3.73× |
| step | 1.77× · 2.39× | 1.74× · 2.65× | 2.00× · 3.67× | 2.02× · 3.59× |
| reverse | 1.74× · 2.39× | 1.77× · 2.71× | 2.00× · 3.66× | 2.05× · 3.66× |
| outer-reverse | 1.77× · 2.38× | 1.80× · 2.61× | 2.05× · 3.73× | 2.11× · 3.76× |
| readonly | 1.77× · 2.33× | 1.74× · 2.66× | 2.10× · 3.92× | 2.13× · 3.84× |
| align-off | 1.83× · 2.42× | 1.76× · 2.67× | 2.09× · 3.79× | 2.13× · 3.85× |
| unaligned | 1.75× · 2.27× | 1.76× · 2.69× | 2.07× · 3.86× | 2.13× · 3.83× |
| row | 1.22× · 10.41× | 1.23× · 12.42× | 1.22× · 8.46× | 1.26× · 9.20× |
| column | 1.01× · 11.88× | 1.00× · 14.35× | 1.12× · 21.70× | 1.10× · 23.18× |
| scalar-broadcast | 0.99× · 7.57× | 1.00× · 8.45× | 0.99× · 11.94× | 1.01× · 13.18× |

## What changed

- **8–64 values.** [SortNetwork](../../../src/NumSharp.Core/Backends/Default/Sorting/SortNetwork.cs) merges sorted four-lane runs by comparing and exchanging keys. SSE4.1 or AdvSimd handles reversible UInt32 keys. Int64 and UInt64 first prove every key fits in a single UInt32 interval. AVX can sort four ordinary doubles even when AVX2 is absent. Padding stays in private storage, clear of any saved NaNs, the next row and the end of a view.
- **Compact integers.** After the smaller histogram misses, [the value kernels](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.Values.cs) check a 4,096-key interval. From 128 through 4,095 values two stable six-bit passes save scanning thousands of empty bins. Longer lines use a histogram. A late range miss leaves the input untouched. Large UInt16 rows use the old direct 65,536-bin histogram. In the [earlier trial](pilot-integer.csv), the extra range check on 1M UInt16 cost time on Windows. That trial used `e03f6d32` against the same baseline, 37 rounds in each order on CPUs 2 and 4. It has no weight in the results above.
- **Floating keys.** [The prefix sort](../../../src/NumSharp.Core/Backends/Default/Sorting/AxisSort.FloatPrefix.cs) orders medium float32 and float64 rows in two byte passes if their exponents fit. It resolves every prefix collision with all the remaining bits. A miss uses the existing radix sort. The prefix path covers 128–4,096 float32 and 121–4,096 float64 keys. Binary16 uses the bitwise sign transform and SIMD widening. NaNs and negative zeros take their existing exceptional paths.
- **Ordered and repeated values.** Boolean counts have a 128-bit path and preserve noncanonical bytes. Ordered integer and floating runs can use 128- or 256-bit scans in both directions. UInt64 retains the scalar scan on 128-bit machines. Reversing floating runs needs a strictly decreasing order to protect ties.
- **Complex128 and Decimal.** With ordinary real values and exclusively positive-zero imaginary components, the complex sort can write values from reversible real keys without sorting indices. Other components retain the full lexicographic and exceptional handling. Ordered Decimals can skip sorting or reverse only after ruling out equal values with different representations. Signed zero and scale are observable.
- **Views and workspace.** The existing axis driver, KEEPORDER copy, flat C traversal and lazily rented workspace remain in place. Short keys use bounded stack storage. Strided reads and writes use the actual byte stride. `argsort` keeps its index ordering. Text uses its existing separate implementation and was covered in the focused tests.

## SIMD evidence

The [ten-function audit](simd.csv) has 1,950 calls per machine and framework. Each function has 15 dtype codes × 13 layouts. [Coverage by function](coverage.csv) and [the short-row trace](row-simd.csv) compare frozen assemblies. Counts below agreed between .NET 8 and 10.

| Host | Sort grid before → after | Rows and axes before → after |
| --- | ---: | ---: |
| PC | 108 → 119 of 195 | 73 → 169 of 210 |
| worker1 | 14 → 110 of 195 | 0 → 166 of 210 |

The tracer records executed computational vector API calls, including helper code and conversions. Transfer-only calls have separate bits. A zero count says the probe saw no computational vector call. It cannot rule out an optimized runtime copy or automatically generated machine instructions. Complex and Decimal gains come from algorithm changes. The hosts exercised SSE4.1, AVX and AVX2, including worker1's AVX double path without AVX2. Neither host exercised Arm or AVX-512. The unchanged signatures of all ten operations establish consistency with the baseline. Only sorting received new kernels and the extended parity checks in this project.

## Remaining slow cases and repeat measurements

The [individual calls below NumPy](below-numpy.csv) include 262 of the 2,340 comparable timing rows. The primary samples stay in all aggregates. A call can improve over the previous implementation and still trail NumPy.

| Host | .NET | Below 1× | Lowest ratio case | NPY/NS |
| --- | ---: | ---: | ---: | ---: |
| PC | 8 | 121 / 585 | complex128 7x11x129 permuted sort | 0.24× |
| PC | 10 | 119 / 585 | complex128 129x32 offset inplace | 0.24× |
| worker1 | 8 | 11 / 585 | complex128 128x64 C sort | 0.29× |
| worker1 | 10 | 11 / 585 | complex128 512x16 C sort | 0.31× |

We selected a case for a [longer retiming](rechecks.csv) if both orders gained less than 0.95× or one was below 0.80× and their product below 0.88. Of 59 selected cases, 3 were below 0.95× in both longer orders. Each longer run used 13 rounds with a 4 ms target. A [final control](controls.csv) also reversed the positions of the two .NET processes. It included cases that still tripped the selection rule or fell below 0.95× on the geometric mean or median-based gain, plus 10M cases below that threshold on either measure. The controls used 31 rounds with an 8 ms target, or seven rounds for 10M. Of 30 controls, 4 were below 0.95× in both orders.

| Control | Order 1 gain | Order 2 gain | Median gain | Final NPY/NS |
| --- | ---: | ---: | ---: | ---: |
| PC .NET 8, float16 33x257 column sort random default | 0.87× | 0.92× | 0.98× | 87.53× |
| PC .NET 8, bool 33x257 T sort random default | 0.89× | 0.89× | 1.00× | 10.40× |
| PC .NET 8, int8 16384 C sort sorted default | 0.83× | 0.82× | 0.92× | 89.91× |
| PC .NET 10, int16 10000000 C sort random default | 0.94× | 0.94× | 1.11× | 33.51× |

I repeated exactly these four controls on Windows CPUs 2 and 4 with the same inputs, round counts and reversed process roles. The [second core pair](other-cores.csv) gave gains of 1.06×, 1.10×, 1.12× and 1.06× in table order. None reproduced the loss in both orders. The float16 column uses the existing zero-stride repeat path. The flat Boolean case uses the long 256-bit count. Sorted int8 still takes the increasing scan. The 10M Int16 input can use the new interval histogram and its median on the original pair also favored the candidate. The results vary by CPU pair, so the four original observations remain in the report. No worker1 control lost more than 5% in both orders.

The largest unresolved group is short Complex128 rows. They account for ten of the eleven worker1 calls below 1× per runtime. The other is the permuted Boolean input. Windows also has losses on short and strided integer and floating-point inputs. The new kernels do not make every shape faster than NumPy.

## Correctness

The [differential checks](parity.csv) use the version pinned by journey5. Every case ran first in NumPy, then against the candidate and the previous engine. Windows compared the normal runtime, AVX disabled and all hardware intrinsics disabled. Worker1 compared normal and scalar. Windows ran the same fixtures with guard pages enabled. The Linux pool ignores that switch. See the separate Linux memory check below. The summary checks logical input hashes, dtypes, output bytes, shapes, strides, C/F contiguity, ownership, writeability and alignment. Singleton and empty input axes allow equivalent strides. Fresh calls check that the input stayed unchanged. In-place calls check destination identity.

| Per host and runtime | NumPy-native | Char and Decimal | Total |
| --- | ---: | ---: | ---: |
| Exact value and layout | 3532 | 532 | 4064 |
| Exact exception type and text | 91 | 14 | 105 |
| AxisError with .NET parameter suffix | 52 | 8 | 60 |
| Default ±0 tie order matches stable NumPy | 12 | 0 | 12 |
| Non-native view rejected at construction | 10 | 0 | 10 |

Across 4,251 cases per configuration, no candidate result differed from the baseline or another CPU mode. The 12 default float32/float64 cases differ from the local NumPy default only in the order of equal signed zeros. They match stable NumPy byte for byte. The 60 axis errors include the same .NET parameter detail as before. Non-native views are a setup limitation. The corresponding ten decoded copies matched. These exceptions stay visible in the table and do not contribute to timings.

The comparison includes zero-dimensional, empty, singleton and higher-rank inputs, negative and flat axes, invalid axes and kinds, C and F order, transposes, permutations, offsets, stepped, reversed and padded views, read-only and unaligned storage, row, column and scalar broadcasts, and combined flag variations. It covers default, stable, descending, stable descending and named sorts. The 280 extra integer cases put keys at the endpoints of each interval or outside it in the last position, on both sides of the 128 and 4,096 thresholds. The complex wide-data fixture uses uniform imaginary components so the two systems start with identical bytes. An earlier normal transform produced small platform-dependent differences in the inputs.

[Unit tests](../../../test/NumSharp.Tests/Sorting/SortNetworkTests.cs) cover padded tails, last-element views, negative steps, sentinel values, late misses, tied prefixes, NaN payloads, zero signs, complex secondary keys and Decimal representations. [New FuzzMatrix cases](../../../test/NumSharp.Tests.Oracle/Fuzz/SortNetworkOracleTests.cs) compare NumPy byte digests for every length 8–64, all 65,536 Half encodings in stable order and all 256 Boolean storage bytes.

[Full FuzzMatrix by test](oracle.csv) and [focused runs](tests.csv) use the final uninstrumented libraries. No test failed. The two retry results are recorded separately.

| Host | .NET | FuzzMatrix passed / skipped | Focused passed / skipped | Sorting oracle normal / scalar | Network unit tests scalar |
|---|---:|---:|---:|---:|---:|
| PC | 8 | 327 / 1 | 498 / 0 | 5 / 5 | 7 |
| PC | 10 | 327 / 1 | 498 / 0 | 5 / 5 | 7 |
| worker1 | 8 | 288 / 40 | 497 / 1 | 5 / 5 | 7 |
| worker1 | 10 | 286 / 42 | 497 / 1 | 5 / 5 | 7 |

Worker1 .NET 10 could not detect the deliberately broken control during two lifetime tests in the full run. Both passed in isolation. `Lifetime` detected the control 36 times in 40 and checked 361 cases. `LifetimeScaled_EveryOpKey` detected it 34 times in 40 and exercised 1,822 scaled cases. The other 40 skips match Linux .NET 8. They include the nightly random soak, host-dependent math and backend fixtures, and a static source scan that relies on a build path. Windows skipped only the nightly soak.

The focused set covers sorting, unique, strings and three tests for the intervening hyperbolic changes. The Windows reserved-page string fixture accounts for its single Linux skip. The five sorting oracle tests ran on all four combinations, both with and without hardware intrinsics.

The integration build `b8ba346c` adds the concurrent journey5 UInt32 min/max update at `7c42269d`. No sorting source changed from the measured revision. On each framework Windows passed 502 focused tests and six oracle checks. Worker1 passed 501 focused tests with the same Windows-only skip and all five sort oracle checks. The integration rows in [tests.csv](tests.csv) are separate from the full replays on `c176f90a`.

### Memory-boundary checks

Windows ran the focused tests and differential cases with the pool's guard pages. For Linux x64, the [standalone probe](../../../benchmark/layout/simd/SortGuard/Program.cs) places borrowed memory at either end of a writable range bounded by two inaccessible pages. It runs steps +1, −1, +2 and −2, both stability settings and 69 lengths per dtype. Each placement checks the fresh result and that the original bytes have not changed. It then sorts in place and reads the backing bytes directly, including gaps between elements. [All 66,240 placements](linux-guards.csv) passed on worker1 across 15 dtypes, two runtimes and hardware and scalar modes. Only the probe uses Linux mapping APIs.

## Timing and reproducibility

- Release `9a78ab9f` → `c176f90a`. This baseline already has the separate high-word float64 improvement. The candidate also incorporates the intervening journey5 hyperbolic work through `385f09ab`. Both machines loaded identical Core DLLs for each revision and framework, verified by SHA-256. [Build hashes](builds.csv) and [replay commands](../../../benchmark/layout/simd/README.md#project-b-value-sorts).
- PC Intel Core i9-13900K on Windows, CPUs 10 and 12, .NET 8.0.34 and 10.0.1. Worker1 Intel Xeon E5-2690 v2 on Linux, CPUs 4 and 7, .NET 8.0.34 and 10.0.15. The benchmark pinned Python and both uninstrumented .NET processes to the same two CPUs, with one numerical thread and tiering and ReadyToRun disabled. The local and worker1 lab did not use the dashboard interference monitor. Other checks ran concurrently. Treat small per-case differences cautiously.
- [All 2,700 timings](timings.csv) retain full inputs by hash, layout, flags, strides, shape, sort kind, form, milliseconds and gains. The 13-layout matrix uses 33 × 257. The row suite tests lengths 8, 16, 31, 32, 64, 128 and 512, mutations on views and different axes. The distribution suite includes wide keys, sorted, reversed, constant and few-valued data. Dense arrays use the benchmark distributions with seed 42. A separate 10M run uses the same generator.
- The harness checks outputs before timing, rotates side order across rounds and excludes calibration. For the regular suites, each primary time is the geometric mean of the best per-call times from two opposite orders of seven rounds each, targeting 2 ms per batch. The 10M set has one order of three rounds. The harness times ordinary result creation and disposal. It restores the unsorted array outside each timed in-place call. Tracing, validation, input generation, the in-place reset and file transfers are outside the clock.
- `CFOWA` denotes C-contiguous, F-contiguous, own data, writeable and aligned. Strides are bytes. Unaligned and alignment-flag-off inputs are distinct. A proxy in the CSV is a cross-check for a .NET-specific type. Use the true Decimal oracle and bit-preservation tests for its representation.
