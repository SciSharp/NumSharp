# Project D on journey5

24 December 2026 · DefaultEngine · NumPy 2.5.4 · [Ten-function plan](../journey5-ten-hotspots/README.md)

**Implemented and measured.** The combined gain for `arctan` and `tan` was **2.05–2.22×**. NumSharp beat NumPy in **1,554 of 1,560** primary cases, up from 1,309. The six misses all cleared 1× in both sets of follow-ups. The original scores retain those misses. Several additional workloads still favor NumPy.

Both hosts ran the same [frozen Release assemblies](builds.csv) for baseline `1ad0ef80` and Project D `5ca4578e`. The baseline includes the float64 trig and exponential/logarithm merges that arrived during the project. We rebuilt and remeasured after each merge. The earlier exploratory timings do not contribute to these scores. Worker2 and the published dashboard were outside this project.

## Before and after

Each entry gives the geometric mean of NumPy time divided by NumSharp time before and after, then **old NumSharp time divided by new NumSharp time**. Higher is better for both ratios.

| Host | .NET | `arctan` | `tan` | Combined |
|---|---:|---:|---:|---:|
| Windows | 8 | 7.95 → 15.43 **1.94×** | 8.30 → 19.34 **2.33×** | 8.12 → 17.28 **2.13×** |
| Windows | 10 | 8.17 → 16.45 **2.01×** | 8.52 → 20.56 **2.41×** | 8.34 → 18.39 **2.20×** |
| worker1 | 8 | 6.83 → 13.63 **2.00×** | 6.72 → 14.20 **2.11×** | 6.77 → 13.91 **2.05×** |
| worker1 | 10 | 6.66 → 14.20 **2.13×** | 6.53 → 15.09 **2.31×** | 6.59 → 14.64 **2.22×** |

[Overall](overall.csv) · [Functions](summary.csv) · [Dtypes](dtypes.csv) · [Layouts](layouts.csv) · [Suites](suites.csv) · [Milliseconds and ratios for every timed case](timings.csv)

The main score weights each of 13 NumPy dtypes equally for each function at two dense sizes (1K and 100K) and 13 layouts of 33 × 257. That gives 195 cases per function, host and runtime. Many integers fit a small table. The complex inputs in this set have zero imaginary parts. Broadcast views can reuse an entire result row. Use the separate full-range and repeated-value measurements for inputs with different distributions. Char and Decimal are reported separately using uint16 and float64 proxies.

### Float32 at 100K

The [same-process check](same-process.csv) alternated the frozen engines over identical inputs for 41 rounds per load order. Times are milliseconds per call, using the geometric mean of the best times across AB and BA. The NumPy twin runs on the same CPU pair.

| Host | .NET | `arctan` ms | Gain | `tan` ms | Gain |
|---|---:|---:|---:|---:|---:|
| Windows | 8 | 0.168 → 0.165 | 1.02× | 0.135 → 0.133 | 1.02× |
| Windows | 10 | 0.162 → 0.165 | 0.98× | 0.133 → 0.125 | 1.07× |
| worker1 | 8 | 1.336 → 0.778 | 1.72× | 1.306 → 0.660 | 1.98× |
| worker1 | 10 | 1.338 → 0.709 | 1.89× | 1.306 → 0.572 | 2.28× |

### Which inputs benefited

| Gain across both functions | Windows 8 | Windows 10 | worker1 8 | worker1 10 |
|---|---:|---:|---:|---:|
| Boolean | 2.74× | 5.43× | 2.19× | 3.62× |
| Signed and unsigned 8-bit | 1.08× | 1.09× | 1.10× | 1.11× |
| Signed and unsigned 16-bit | 6.91× | 6.40× | 5.15× | 5.14× |
| Signed and unsigned 32-bit | 3.18× | 3.07× | 3.48× | 3.55× |
| Signed and unsigned 64-bit | 3.07× | 3.01× | 2.96× | 3.32× |
| Float16 | 1.00× | 0.98× | 1.00× | 1.01× |
| Float32 | 1.01× | 1.02× | 1.53× | 1.75× |
| Float64 | 1.00× | 1.00× | 0.92× | 1.03× |
| Complex128 on the real axis | 1.25× | 1.28× | 1.10× | 1.09× |
| Separate full-range and mixed suite | 1.91× | 2.00× | 1.76× | 1.92× |
| Separate repeated-value suite | 1.11× | 1.15× | 1.14× | 1.21× |
| Separate 10M controls | 0.97× | 0.97× | 1.15× | 1.10× |

The mixed suite uses full-width integer bits, reals in [−8, 8] and complex inputs with nonzero imaginary parts. It covers a dense vector, a reversed stepped view, a 3-D permutation and a 4-D Fortran array. Eight worker1 complex `tan` cases failed the **baseline** four-ULP screen and now match NumPy exactly. The [exclusion list](exclusions.csv) keeps them out of paired timings. The [separate 10M runs](large-controls.csv) cover int32, float16, float32 and float64 in both orders.

## Implementation and SIMD

* [SingleAngles](../../../src/NumSharp.Core/Backends/Kernels/SingleAngles.cs) now evaluates four float32 inputs using AVX on compatible Linux x64 hosts without AVX2 or FMA. The tangent reduction uses a split π/2 constant and a blend for the odd quadrants. The inverse tangent uses the existing reduced polynomial. Ambiguous rounding, exceptions and lanes outside [−8, 8] go back to scalar math. Windows keeps its AVX2 path even on repeated float32 values, where a trial cache was slower.
* [DenseUnaryLookup](../../../src/NumSharp.Core/Backends/Kernels/DenseUnaryLookup.cs) selects the correct binary16 bits for any Boolean byte and reads four independent byte or sbyte keys at a time. Compact 16-bit inputs use a table spanning −2048 to 2047. A high-cardinality call of at least 65,536 elements can build the full word table. The compact table for wider integers spans −1024 to 2047. For `arctan`, 64-bit integers with magnitude at least 2⁵⁵ round to signed π/2. A vector range check handles the saturated prefix and small keys still use ordinary math.
* [Complex math](../../../src/NumSharp.Core/Utilities/NDComplexMath.cs) preserves signed imaginary zero on the real axis. The repeated-coordinate path remembers real and imaginary factors independently. It uses full input bits as keys, abandons the cache on frequent misses and lets the regular iterator handle exceptional values. The [broadcast iterator](../../../src/NumSharp.Core/Backends/Iterators/NDIter.Execution.Custom.cs) can apply this to the single distinct row before copying. Worker1 repeated complex `tan` rows gained 1.61× and 1.58× in the final controls.
* [Instrumented traces](simd.csv) saw vector operations in 38 → 56 of 195 calls per function on Windows and 10 → 26 on worker1 on each runtime. [Coverage](coverage.csv) records any observed vector operation within a call. It does not establish that every transcendental calculation was vectorized. Table reuse and broadcast copying also account for gains.

## Parity and oracle

The [14,880 checks](parity.csv) cover both functions, 15 NumSharp type codes, both hosts and both frameworks. Each row also ran with intrinsics disabled, plus AVX disabled on Windows. Those result signatures agreed. The 13,016 rows with a native NumPy dtype yielded **10,428 byte matches**, **356 within four ULP**, **2,152 matching errors** and **80 unsupported byte-order setups**. Only complex inputs needed an allowance for finite rounding. There were no native numerical failures. The non-native byte-order views are rejected before execution. The corresponding decoded inputs are separate cases.

* The harness checks input bytes and flags, shape, strides, output type and layout, mutation, destination identity, exception text, finite signs, signed zero and nonfinite classes. It includes C and Fortran arrays, transposes, 3-D permutations, 4-D arrays, positive and negative strides, offsets, read-only views, flag-cleared and physically unaligned inputs, row, column and scalar broadcasts, empty axes, scalars, singletons, masks, overlapping or aliased outputs, explicit dtypes, vector tails, tiny values, poles, complex branch cuts and all 65,536 half encodings.
* Of the remaining rows, 944 use a uint16 proxy for Char and 920 use float64 for Decimal. The latter includes 780 results beyond the float64 comparison limit. The Decimal conversion rounds differently. The [unit tests](../../../test/NumSharp.Tests/Math/TangentKernelTests.cs) separately check all Char codes and repeated and reversed Decimal inputs against the actual scalar conversions. Neither proxy contributes to the headline ratios.
* The [exhaustive float32 sweep](float32-exhaustive.csv) covered both signs of every representable float32 in [−8, 8] and an extra block crossing each cutoff. All **17,449,353,216** results matched host `MathF` bits across the four runs. This checks the vector implementation against the scalar one. The NumPy comparison is independent.
* Windows used guard pages for the parity matrix and focused tests. On worker1, [9,600 protected placements](linux-guards.csv) passed with read-only sources at both boundaries of a mapping, strides ±1 and ±2, with and without hardware intrinsics. Another 5,760 checks repeated those views over three broadcast rows. The tests include a late miss after large integer keys and repeated complex coordinates.

### Why complex tangent needs two reference sets

On Linux x64, the NumPy wheel calls glibc `ctan`, whose rounding and special values differ from Windows. For example, `tan(+∞ − 0i)` retains a negative imaginary zero on worker1, while Windows has an imaginary NaN. The first attempted Linux fix failed the Windows-derived portable corpus. Replaying the same ten complex tangent inputs in both NumPy installations confirmed **300 differing components out of 998**. The [comparison](ctan-hosts.csv) records input hashes, strides, offsets and both sets of output hashes.

The [reference generator](../../../test/oracle/gen_ctan_linux.py) uses only NumPy and the existing inputs. For those ten cases on Linux x64 the [replay](../../../test/NumSharp.Tests.Oracle/Fuzz/FuzzCorpusTests.cs) reads [Linux expected bytes](../../../test/NumSharp.Tests.Oracle/Fuzz/ctan.linux-x64.json). Missing IDs fail. The original Windows fixtures, comparator and tolerances remain intact. The strict rerun also exposed an incorrect NaN sign, now covered by [new oracle cases](../../../test/NumSharp.Tests.Oracle/Fuzz/TangentOracleTests.cs).

Windows result signatures stayed unchanged. On worker1 **266** changed to exact NumPy bytes, all complex `tan` results including explicit complex casts. Previously 248 were close, ten differed in nonfinite components and eight exceeded four ULP.

| Host | .NET | Focused unit pass / skip | Focused oracle pass / skip per mode | Full FuzzMatrix pass / skip / fail |
|---|---:|---:|---:|---:|
| Windows | 8 | 165 / 0 | 33 / 0 | 336 / 1 / 0 |
| Windows | 10 | 165 / 0 | 33 / 0 | 336 / 1 / 0 |
| worker1 | 8 | 163 / 2 | 32 / 1 | 297 / 40 / 0 |
| worker1 | 10 | 163 / 2 | 32 / 1 | 297 / 40 / 0 |

[Run counts](tests.csv) · [Every FuzzMatrix test](oracle.csv)

Focused unit counts include the separate Char and Decimal test. The focused oracle ran in hardware and scalar modes. Windows skipped the opt-in random soak. Worker1 also skips host-specific tests, including Windows math and BLAS references. No full-gate retries were needed on the final builds.

With hardware intrinsics disabled, the focused unit suite passed 162 cases, skipped two and failed `NDEvaluateRouteTests.RandomExpressions_GiveTheirStatementsValues` once per host and runtime. Baseline and candidate both counted 139 expressions where the test requires more than 180. Hardware-enabled runs passed this test. Its assertion is unchanged.

## Remaining gaps

1. **Float64 on worker1.** The six primary misses were .NET 8 `tan` on C, F, transpose, read-only, alignment flag cleared and physically unaligned inputs. The original NPY/NS ratios were 0.78–0.92×. The [longer reruns](rechecks.csv) measured 1.25–1.31×, and [controls](controls.csv) on a second CPU pair measured 1.26–1.30×. On the latter pair the new code ran at 0.99–1.00× the baseline. The apparent primary regression did not reproduce. The separate quantized-input screen still has 16 worker1 float64 `tan` rows below NumPy at 0.79–0.96×.
2. **Full-width integers.** Another 30 [rows below NumPy](below-numpy.csv) are mixed-suite 32-bit or 64-bit integers, from 0.63× to just below 1×. Large inputs frequently miss the compact tables. Timings on compact distributions overstate gains for this workload.
3. **Windows variance.** Of 186 longer follow-ups, five Windows rows lost more than 5% to baseline in both orders. None of the 23 final controls crossed that threshold in both orders. A prototype put Linux and Windows complex tangent in one non-inlined method. It lost 8–13% on mixed Windows views. Separating the two paths gave [0.97–1.00× on the final builds](mixed-windows.csv) over eight cases.
4. **Large inputs.** The [second pair](large-controls.csv) measured 0.97× of baseline on both Windows runtimes and 1.15× / 1.10× on worker1. Of the five cases below 0.95×, only Windows .NET 10 float16 `arctan` remained below on [longer runs](large-rechecks.csv), at 0.82× of the old speed and 51.28× NumPy. Alternating the two builds in one process on [CPUs 2 and 4](half-2.csv) and [CPUs 10 and 12](half-10.csv) gave 1.04× / 0.94× by best time and 0.99× / 1.01× by median. Float16 `tan` measured 0.91× / 0.93× by best time and 1.05× / 0.97× by median. The spread leaves Windows 10M half throughput unresolved. Neither function changed its existing half table.
5. **Cold cost.** At 100K full-range int16, the median first fresh result took 1.65–5.30 ms longer, including first-use compilation and table construction. Warm calls improved by roughly 12–25× on the same inputs. The [first-use check](first-use.csv) takes six alternating fresh processes per case and checks an explicit destination against NumPy before timing the first allocated result. The full table occupies 256 KiB per function and signedness when built.

## Reproduction

Use the [Project D commands](../../../benchmark/layout/simd/README.md#project-d-tangent-and-inverse-tangent). Windows ran on a Core i9-13900K with AVX2 and FMA, .NET 8.0.34 and 10.0.1. Worker1 ran on a Xeon E5-2690 v2 with AVX and no AVX2 or FMA, .NET 8.0.34 and 10.0.15. NumPy reported baseline X86_V2 loops on both. The `journey5` oracle and harness pin 2.5.4. AVX-512, Arm, other math libraries and every possible shape were outside the measured set.

The Release harness pins both engines and NumPy to the same two CPUs, disables tiering and ReadyToRun, validates the fixture, warms the loops and rotates the batch order. Primary and mixed cases use seven rounds in each traversal order. We take the best time per call in each order and combine ratios geometrically. Median gains across both functions were 2.10× / 2.17× on Windows and 2.06× / 2.24× on worker1. The separate repeated and 10M screens use five and three rounds in one order. Longer follow-ups swap both binary order and case order. They never replace the original scores.

An exploratory Windows oracle run hit the polynomial-root watchdog during heavy unrelated load. The machine subsequently restarted. We discarded the interrupted measurements, rebuilt the test directories and used fresh complete runs for this report. Worker1's initial staging directory lacked the random API inventory files. The final runs include them and verified both inventory tests.
