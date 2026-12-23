# Journey5 performance survey after partition

**22–23 December 2026 · All 15 ranked group means above NumPy on both hosts and both runtimes.** The starting point for all comparisons is `45e8d06e` on `journey5`. The [previous scorecard](worker2-priority-gaps.md) covers the earlier interventions. No timings carry forward into the ranking here.

| Stage | Status | Acceptance check |
| --- | --- | --- |
| Inventory | Complete | Freeze the same 4,163 deterministic DefaultEngine calls, compare the operation, dtype, tier, input dimensions and group for each key. |
| Discovery on Windows and worker2 | Complete | Fresh Release .NET 10 and NumPy 2.5.4 measurements, matched inputs and result checks, monitoring on worker2. |
| Freeze the new priorities | Complete | Use the first 15 multi-member groups from [rank15](../../benchmark/layout/groups/rank15.py), retaining excluded calls with reasons. |
| Exercise layouts | Complete | Keep dtype, layout, flag and edge results separately from the ranked workload. |
| Fix and remeasure | Group goal met, individual losses documented | Reproduce losses, check NumPy source and outputs, profile the actual hot paths, prototype and verify against a frozen baseline. |
| Verify and integrate | Verified on both machines | Require the matching NumPy contract, independent oracle and guard checks and measured gains in both timing orders. Integrate proven changes into local `journey5`. |

## Paired results

All 60 group comparisons exceeded 1× NumPy. The complete replay compares `45e8d06e` with `ee6721bf` using the same 1,034 calls per machine and runtime. The [final copy change](#follow-up-on-64-bit-copies) at `7510f256` was measured separately. Its timings do not replace observations in this table.

| Machine | .NET | Calls ahead of NumPy, before → after | NumPy / NumSharp, before → after | Speedup | Same-round median | Alerts | Repeated losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | 8 | 819 → 949 | 1.95× → 3.22× | 1.65× | 1.64× | 10 | 0 |
| Worker2 | 8 | 478 → 736 | 0.94× → 1.70× | 1.81× | 1.81× | 2 | 2 |
| Windows | 10 | 882 → 973 | 2.04× → 3.37× | 1.65× | 1.63× | 8 | 1 |
| Worker2 | 10 | 521 → 756 | 0.98× → 1.79× | 1.83× | 1.85× | 3 | 0 |

Each cell below shows the original and revised NumPy / NumSharp ratios. The bold number gives the speedup over the original engine.

| Group | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| Inverse hyperbolic | 1.41 → 3.12 (**2.21×**) | 1.47 → 3.18 (**2.16×**) | 0.33 → 1.27 (**3.91×**) | 0.33 → 1.42 (**4.37×**) |
| Inverse trig | 1.74 → 2.92 (**1.68×**) | 1.80 → 3.03 (**1.69×**) | 0.35 → 1.10 (**3.17×**) | 0.35 → 1.15 (**3.27×**) |
| Circular trig | 1.43 → 3.27 (**2.28×**) | 1.51 → 3.52 (**2.33×**) | 0.65 → 1.89 (**2.89×**) | 0.64 → 2.05 (**3.18×**) |
| Tensor products | 1.74 → 1.95 (**1.12×**) | 1.80 → 1.97 (**1.09×**) | 1.53 → 1.73 (**1.13×**) | 1.55 → 1.73 (**1.12×**) |
| Unique | 1.64 → 5.99 (**3.66×**) | 1.61 → 6.60 (**4.10×**) | 1.22 → 3.67 (**3.01×**) | 1.25 → 4.21 (**3.37×**) |
| Sort | 1.71 → 2.67 (**1.56×**) | 1.73 → 2.70 (**1.56×**) | 0.93 → 1.40 (**1.51×**) | 1.03 → 1.55 (**1.51×**) |
| Ranges and grids | 2.18 → 2.64 (**1.21×**) | 2.48 → 2.86 (**1.15×**) | 0.96 → 1.30 (**1.35×**) | 1.12 → 1.37 (**1.22×**) |
| Exponential | 2.46 → 2.85 (**1.16×**) | 2.46 → 2.81 (**1.14×**) | 1.15 → 1.21 (**1.06×**) | 1.14 → 1.23 (**1.08×**) |
| Hyperbolic | 3.20 → 3.98 (**1.24×**) | 3.24 → 4.18 (**1.29×**) | 0.98 → 1.40 (**1.43×**) | 0.99 → 1.41 (**1.42×**) |
| Set algebra | 2.47 → 5.54 (**2.25×**) | 2.65 → 6.24 (**2.35×**) | 1.91 → 4.06 (**2.13×**) | 1.94 → 4.31 (**2.22×**) |
| Stack and join | 2.45 → 3.49 (**1.43×**) | 2.40 → 3.43 (**1.43×**) | 0.93 → 1.37 (**1.48×**) | 0.99 → 1.40 (**1.41×**) |
| Arithmetic | 1.57 → 4.15 (**2.64×**) | 1.75 → 4.25 (**2.43×**) | 0.89 → 2.56 (**2.88×**) | 0.98 → 2.65 (**2.71×**) |
| Buffer conversion | 1.91 → 2.23 (**1.17×**) | 2.16 → 2.53 (**1.17×**) | 1.16 → 1.33 (**1.15×**) | 1.16 → 1.34 (**1.16×**) |
| Vector products | 1.72 → 3.10 (**1.80×**) | 1.75 → 3.21 (**1.83×**) | 1.27 → 2.36 (**1.85×**) | 1.30 → 2.40 (**1.85×**) |
| Logarithms | 2.42 → 2.64 (**1.09×**) | 2.64 → 2.76 (**1.05×**) | 1.24 → 1.26 (**1.02×**) | 1.38 → 1.41 (**1.02×**) |
| All groups | 1.95 → 3.22 (**1.65×**) | 2.04 → 3.37 (**1.65×**) | 0.94 → 1.70 (**1.81×**) | 0.98 → 1.79 (**1.83×**) |

[Per-call times, checks and repeats](journey5-fresh15-replay.csv) · [Per-operation and dtype scores](journey5-fresh15-summary.csv) · [Reproduction instructions](../../benchmark/layout/groups/README.md#post-partition-priority-measurements)

Three calls were more than 5% slower than the original in both measurements. These comparisons are included in the averages.

| Machine | Runtime | Call | First speedup | Repeat speedup | Revised NumPy / NumSharp |
| --- | --- | --- | ---: | ---: | ---: |
| Windows | .NET 10 | float64 matmul, 384 × 384 | 0.85× | 0.91× | 0.52× |
| Worker2 | .NET 8 | float64 log2, 100K | 0.84× | 0.89× | 0.64× |
| Worker2 | .NET 8 | float64 exp2, 10M | 0.94× | 0.94× | 1.06× |

Slower than NumPy and slower than the original engine are independent tests. For example, worker2 .NET 10 float64 `tan` at 100K improved 1.46× but still reached only 0.18× NumPy. The 10M label denotes a suite size tier. Its matrices may have far fewer elements.

## Measurement

NPY/NS divides NumPy time by NumSharp time. Values above 1× favor NumSharp. Speedup divides original NumSharp time by revised time. The two measures answer different questions.

Use warm Release processes on pinned CPUs. Reject a paired round if either side compiled during it or the worker2 monitor flagged it. Require at least three usable rounds and repeat noisy calls. For discovery, use the previous timing floor of 1 µs and ceiling of 20×. Preserve the per-host ratios and check sensitivity to median time and removing the ceiling.

Weight spellings within tier, tiers within dtype, dtypes within operation, operations within group, and both machines equally by geometric mean. Cap each host ratio at 1× before computing the priority score. A group must have at least two distinct slow members. Record the uncapped means for each machine. Maintain a list of slow members, dtypes and layouts even after the mean improves.

For the paired replay each worker warmed both Release engines and the NumPy twin after a pilot. The processes used one math thread with tiered compilation and ReadyToRun disabled. The primary schedule targeted eight 6 ms windows per order, or six windows for slow calls. The 47 calls selected during the last round used ten 9 ms windows, reduced to eight for slow calls. The layout schedule used seven 4 ms windows per order. Compare the best time on each side and retain both order-specific ratios and the median of paired ratios. Flag a regression only when all four speedup measures are below 0.95×. Repeat flagged calls in four alternating blocks of five windows for the ranked suite, or nine 10 ms windows per order for layouts.

The same NumPy timing supplies both ratios in a row. Input checks, comparisons and hashes run outside timed windows. Sample counts exclude flagged rounds. Other test runs on Windows and other guests on worker2 caused substantial interference. The harness repeated cases with fewer than three valid rounds per order. The Windows layout replay could recover either order independently on its assigned CPUs. No repeated loss is removed from its original score.

## Coverage and completion

- Include Boolean, the eight signed and unsigned integer widths, Char, Half, Single, Double, Decimal and Complex. Distinguish unsupported signatures, promoted output dtypes and exact-value proxies from native comparisons.
- Exercise C, Fortran, transposed, offset, positive and negative strides, reversed outer axes, read-only, alignment flag cleared, byte-misaligned and row, column and scalar broadcast views where applicable. Check shape, strides, flags, output dtype and source preservation. Include scalar, empty, singleton, rank and SIMD boundaries, nonfinite values, signed zeros and full-width integer inputs.
- Check correctness before timing. Replay .NET 8 and 10 locally and on worker2, including scalar and appropriate SIMD controls. Compare FuzzMatrix by test name with the [previous gate](partition-journey5-oracle.csv). Retain both the NumPy oracle pin and benchmark-version comparisons.
- Confirm any remaining losses in longer runs. A passing group average alone cannot close an individual slow case. Record every known exception. Keep optimization changes isolated from other worktrees until verified.

## Fresh priorities

[Full screen](journey5-fresh15-screen.csv) · [Group scores](journey5-fresh15-groups.csv) · [Member and dtype results](journey5-fresh15-dtypes.csv) · [Recompute from individual timings](../../benchmark/layout/groups/summarize_fresh15.py)

The original 4,163 workload keys, shapes, labels, members, tiers and dtypes matched. Of those, 2,924 qualified for ranking. The top 15 contain 1,034 measured workloads. All 15 groups lead NumPy on Windows and nine lead on worker2. The weakest member column is the worker2 geometric mean across that operation's eligible dtypes and sizes.

| Priority | Group | Cases | Windows | Worker2 | Capped joint | Weakest member |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Inverse hyperbolic | 50 | 1.449× | 0.326× | 0.537× | arcsinh 0.283× |
| 2 | Inverse trig | 38 | 1.858× | 0.347× | 0.547× | arctan 0.236× |
| 3 | Circular trig | 24 | 1.568× | 0.647× | 0.730× | tan 0.225× |
| 4 | Tensor products | 54 | 1.634× | 1.487× | 0.835× | matvec 1.152× |
| 5 | Unique | 12 | 1.679× | 1.182× | 0.848× | unique_counts 0.739× |
| 6 | Sort | 60 | 1.585× | 1.034× | 0.850× | argsort 0.753× |
| 7 | Ranges and grids | 26 | 2.718× | 1.102× | 0.858× | indices 0.681× |
| 8 | Exponential | 21 | 2.711× | 1.106× | 0.862× | expm1 0.892× |
| 9 | Hyperbolic | 23 | 3.253× | 0.952× | 0.872× | cosh 0.834× |
| 10 | Set algebra | 30 | 2.684× | 2.005× | 0.903× | setxor1d 1.638× |
| 11 | Stack and join | 108 | 2.325× | 0.986× | 0.905× | column_stack 0.702× |
| 12 | Arithmetic | 471 | 1.867× | 0.985× | 0.915× | mod 0.912× |
| 13 | Buffer conversion | 30 | 2.159× | 1.169× | 0.917× | asfortranarray 0.476× |
| 14 | Vector products | 59 | 1.791× | 1.299× | 0.925× | vdot 0.835× |
| 15 | Logarithms | 28 | 2.969× | 1.378× | 0.929× | log10 1.062× |

Median timing preserves the same 15 groups and the same first four places. With the ceiling removed, logarithms move to 21st. Keep the original scoring rules for this study. Partition now ranks 26th at 1.223× on worker2. Real and complex FFT rank 21st and 22nd.

### How the screen was measured

The .NET 10 processes loaded the same Release engine on both hosts (SHA-256 `db61dd82cf60062001f67f33e93a9f0b22d97ebff27a7aea0e9e19e78676f854`). The paired benchmark harness is the frozen version from the [prior study](journey5-refresh-15.md#measurement-and-replay-contract). The local Windows CPU is a Core i9-13900K. Worker2 uses a Xeon Platinum 8269CY in Linux CT 905. The timing twin is NumPy 2.5.4. All cases use the managed default backend, pinned processes and warm Release iterations. Cross-host performance differences include OS, libraries, CPU and memory.

Of 4,163 rows, 773 fell below the floor and 167 exceeded the ceiling. Preserve the other exclusions in the screen. These include 110 metadata differences, 94 unchecked results, 34 different inputs across hosts, 33 type errors, 19 different operands within a host and nine value differences. Full value or order comparisons replayed the 95 Windows and 265 worker2 cases where aggregate agreement alone was inconclusive.

Worker2's first pass used a 60-second quiet check and a continuous host monitor. It discarded 1,277 of 27,137 paired rounds and repeated 161 cases with too few clean samples. The final 10M float64 argsort repeated in alternating blocks of five windows to reduce frequency changes, retaining 13 of 20 rounds. Windows used separate CPU sets for discovery and prototype work. Discard every interval that overlapped prototype builds or experiments and rerun the 245 affected cases with too few remaining rounds. Replacements must have the same input and output hashes. All timed rows qualified on sample count.

## Validation of the final engine

The starting engine is `45e8d06e`. The full replay used `ee6721bf`. The final engine `7510f256` adjusts the 64-bit copy path on AVX2 machines without AVX-512F. Both hosts used identical frozen Release assemblies for each version. The [oracle ledger](journey5-fresh15-final-oracle.csv) compares every verdict by test name to the earlier partition run. The current [repository pin](../../numpy-version.txt) is NumPy 2.5.4. The second math comparison uses 2.4.2 on Windows.

| Check | Windows .NET 8 | Windows .NET 10 | Worker2 .NET 8 | Worker2 .NET 10 |
| --- | ---: | ---: | ---: | ---: |
| Release unit tests excluding OpenBugs and HighMemory | 24,735 passed, 9 skipped | 24,741 passed, 9 skipped | Focused tests | Focused tests |
| FuzzMatrix, per run | 313 passed | 313 passed | 279 passed, 34 skipped | 279 passed, 34 skipped |
| FuzzMatrix modes | Default | Default | Five | Five |
| Guarded differential checks | 33,592 | 33,592 | 33,592 | 33,592 |
| Unexpected changes from the starting engine | 0 | 0 | 0 | 0 |
| Bit-exact ranked math streams | 149 / 159 | 149 / 159 | 57 / 159 | 57 / 159 |
| Maximum error against NumPy in those streams | 3 ulps | 3 ulps | 3 ulps | 3 ulps |

All twelve new FuzzMatrix tests passed. Worker2 kept the prior 301 verdicts in every mode. The 34 skipped tests passed on Windows. The five worker2 modes are default, AVX disabled, AVX-512 disabled, preferred width 512 and all hardware intrinsics disabled. For each target framework worker2 also ran 66 focused unit tests and 13 focused oracle tests with guard pages in all five modes and with FMA disabled. Windows passed 492 focused unit tests and 13 focused oracle tests with guard pages on each runtime.

The [math ledger](journey5-fresh15-math.csv) compares every element in 159 distinct streams, 614,751,000 values per host and runtime. It checks shape, dtype, output layout, nonfinite classes and signed zeros before measuring finite error. On Windows, the expected bytes matched between the two NumPy releases. The 159 streams cover 184 spellings in the ranked set.

The [differential ledger](journey5-fresh15-validation.csv) covers five overlapping suites per host and runtime. It counts 18,408 general checks, 8,890 math-domain checks, 1,674 product checks, 4,080 higher-rank checks and 540 arithmetic edge checks. The approved changes were the signed-byte membership correction, 45 empty-result stride fixes, 14 corrections to transposed `cross` outputs and six scalar `einsum` ownership fixes. All five output flags matched in the returned results. There were 130 byte-stride differences per run from narrow `sort_complex` outputs.

**Known differences.** NumSharp supplies Complex128 for narrow types where NumPy supplies complex64. Some comparisons differ on signed zeros among equal sort and set keys. Complex math comparisons outside the ranked real streams include differences for `expm1` and on Linux also `tan`, `tanh`, `log1p`, `arccosh` and some nonfinite inputs. The starting engine produced the same differences. Decimal and Char use float64 and uint16 as input and output proxies. Decimal arithmetic and storage can diverge from that reference. Each differential run includes 199 cases in which both libraries raised. These categories stay visible in the results.

## First measured changes

These are paired runs against the starting engine in fresh processes on each runtime. Each entry shows NPY/NS before → after, followed by the NumSharp speedup in parentheses. The earlier discovery scores use their own measured NumPy times. Do not divide a discovery score by a replay score. Group weights stay fixed within each comparison.

| Group | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | --- | --- | --- | --- |
| Inverse hyperbolic | 2.092 → 2.181 (1.04×) | 2.162 → 2.245 (1.04×) | 0.446 → 0.688 (1.54×) | 0.465 → 0.745 (1.60×) |
| Inverse trig | 2.225 → 2.623 (1.18×) | 2.436 → 2.837 (1.16×) | 0.401 → 0.687 (1.71×) | 0.423 → 0.755 (1.78×) |
| Circular trig | 2.115 → 2.978 (1.41×) | 2.222 → 3.127 (1.41×) | 0.919 → 1.367 (1.49×) | 0.939 → 1.547 (1.65×) |
| Unique | 1.734 → 5.398 (3.11×) | 1.773 → 6.157 (3.47×) | 1.155 → 3.388 (2.93×) | 1.160 → 4.152 (3.58×) |
| Sort, excluding 10M argsort | 1.595 → 2.400 (1.51×) | 1.588 → 2.423 (1.53×) | 0.906 → 1.352 (1.49×) | 1.004 → 1.523 (1.52×) |
| Set algebra | 2.843 → 5.982 (2.10×) | 2.875 → 6.185 (2.15×) | 1.943 → 3.940 (2.03×) | 1.968 → 4.511 (2.29×) |

The [first math pass](journey5-fresh15-angles.csv) covers 120 calls per machine and runtime. Its ranked subset contains 87 distinct calls accounting for 112 spellings. The 25 duplicate inverse hyperbolic aliases use the same operations and inputs. The float32 paths and integer lookups account for these gains. Float64 inverse functions remain open in this pass. The trial ran in both directions. The first call at 1K integers may use a different route after the 10M run has initialized the lookup. Both orders appear separately in the CSV. The digest of the result and the output metadata matched the original engine before timing. Of 4,500 guarded cases per machine and runtime, real native comparisons passed and no tested output changed. Decimal comparisons use a float64 proxy and some complex results still differ from NumPy.

The [first sorting and set pass](journey5-fresh15-order.csv) covers 86 calls per machine and runtime. It measures the functional entry points once per input, including both components of unique counts in the timed call. The 10M tier uses 1M physical elements for allocation-heavy operations. The four actual 10M argsorts are separate. The data streams match the screening inputs. Signed zeros, stable ties and NaN handling have separate tests. Late outliers, descending integer ranges and repeated double prefixes exposed extra work on fallback. The next revision samples both ends and skips equal runs.

### First validation findings

The first layout campaign included 18,408 cases on each machine and runtime. The corrected full-width fixture requires the second array to own its storage on both sides. It exposed an existing signed-byte `isin` bug with 594 false positives in 3,093 values. Both NumPy 2.4.2 and 2.5.4 and a direct membership check agreed. Keep this intentional correction separate from performance results. Other differences to audit include complex64 output for narrow inputs to `sort_complex`, signed-zero order, complex function accuracy and Decimal proxy comparisons.

Float64 `arccosh` required scalar treatment around 2.0. After that adjustment, six prototype kernels each matched the original Linux scalar function on 137,625,600 inputs per runtime including random encodings and neighborhoods of the cutovers. Public dispatch, long-run timings and the full gate are independent checks.

## Validation checkpoint before the large allocator change

The [grouped guard results](journey5-fresh15-guards.csv) retain NumPy verdicts, prior verdicts, output dtype, flags and strides. Each machine and runtime ran 18,408 general cases, 8,890 math cases and 1,674 product cases. The three campaigns overlap. Only the signed-byte membership result changed in the general run. The previous build and candidate had identical output bytes and metadata in the math and product comparisons. This is a regression check. A pre-existing mismatch still appears as a mismatch against NumPy.

All five result flags matched NumPy across the general checks with a returned value. Of the 155 stride differences, 110 are narrow-input `sort_complex` returning Complex128 where NumPy returns complex64. The other 45 are empty vectors returned by `unique_values`, `unique_counts` and `flatten`. In the separate products campaign, six `einsum` scalar results differ from NumPy in ownership and writeability. Neither difference was introduced here.

The [oracle verdicts](journey5-fresh15-oracle.csv) include all 307 test names in each runtime and mode. Windows passed all 307 tests on both runtimes. Worker2 passed 273 with 34 skips and zero failures in each of ten runs. Both runtimes ran with default settings, AVX disabled, AVX-512 disabled, a 512-bit width preference and all hardware intrinsics disabled. The 301 prior verdicts match [the previous gate](partition-journey5-oracle.csv) in every configuration. Each of the six new tests passed each time. Windows passed all 34 Linux skips.

Use the repository's [version pin](../../numpy-version.txt) for the full gate. It specifies 2.5.4 and the Windows BLAS library hash begins with `ed4f167a5330`. The first local run against 2.4.2 had a random API soak failure, four LAPACK-related unit failures per framework and skipped BLAS tiers. Regenerating the random comparisons with 2.5.4 and using its matching library cleared those failures. Retain independent 2.4.2 checks for the requested compatibility target.

Raw kernel checks on worker2 compared both runtimes with the matching scalar routines. All 4,294,967,296 float16 input pairs passed for `arctan2`, including NaN payloads. All 2,130,706,432 positive normal float32 encodings passed for `log10`. For each sign of float32 inputs with magnitude below 88, 1,118,830,592 encodings passed for `exp` and for `expm1`. The latter also passed without AVX-512. Before the midpoint check the vector and scalar paths differed for the single input `32.564632f` on Linux. The fixed kernel matches the Linux scalar and NumPy 2.5.4 for that input. Another 67,108,864 mixed float64 inputs passed for `expm1` on each runtime.

## Second measurement pass

The copy and layout tests exercised 1,477 cases per host and runtime. Both implementations rejected five unsupported combinations. These speedups use the geometric mean of the valid calls in each row. On worker2, 70 .NET 8 cases needed additional timing windows after host monitoring flagged activity.

| Operation | Cases | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| indices | 70 | 2.80× | 2.70× | 2.76× | 2.69× |
| meshgrid | 238 | 1.26× | 1.27× | 1.22× | 1.25× |
| dstack | 194 | 10.14× | 9.91× | 11.47× | 11.48× |
| column_stack | 194 | 1.50× | 1.55× | 1.52× | 1.56× |
| c_ | 194 | 1.46× | 1.51× | 1.48× | 1.51× |
| stack on last axis | 194 | 1.46× | 1.49× | 1.45× | 1.48× |
| concatenate on last axis | 194 | 1.53× | 1.56× | 1.53× | 1.56× |
| asfortranarray | 194 | 1.89× | 1.96× | 1.90× | 1.90× |

Arithmetic and unary operations now reuse the bounded slot for fresh dense outputs that they fill completely. The masked, aliasing and partially written cases retain their allocation rules. The 31 large arithmetic pilot cases on worker2 improved from 0.688× to 1.361× NumPy on .NET 8 and from 0.677× to 1.331× on .NET 10. The full replay has 200 large arithmetic calls. Keep both scalar conversion and large allocation effects separate from the layout results.

The matrix-vector case now uses the validated input strides directly. Integer vector contractions reduce the products in their loop width, with the same modular low bits for unsigned and signed values. A prototype shortcut in `vdot` skipped a reshape for all one-dimensional contiguous inputs. A reversed singleton has the contiguous flag and a negative stride. The full suite caught a change in Complex128 NaN priority on both runtimes even though the differential matrix and all 307 oracle tests passed. Checking the actual unit strides fixed that case. The 572 focused tests including the NaN priority cases passed, followed by the full Windows unit runs with 24,711 and 24,717 passes on .NET 8 and .NET 10 respectively and nine skips each.

## Kernel checks and second full gate

The [raw kernel ledger](journey5-fresh15-kernels.csv) counts **input pairs** once even when the test checks both the quotient and the remainder. Comparisons in this ledger use the original scalar implementations. The public API and NumPy comparisons are independent checks.

- Multiplication treats two adjacent bytes as a word. The low product supplies the even byte and a second word multiply positions the odd product. Doubling can add each byte to itself. Tests cover all 65,536 byte input pairs for signed and unsigned operands.
- For integer division the intermediate type has enough precision to floor the quotient without crossing an integer. Full-width 64-bit values outside the conversion interval use integer arithmetic. For real inputs, the fused residual distinguishes a rounded-up quotient from an exact multiple. A zero remainder takes the divisor's sign. Exceptional inputs and large quotients use the original helper.
- The paired division checks passed all 4,294,967,296 float16 pairs on each machine and runtime. They also passed 75,497,472 float32 pairs and the same number of float64 pairs on each, including operands near exact multiples, scalar on either side, and random encodings.
- For natural log, subtracting the encoding immediately above 1/√2 before extracting the exponent combines two adjustments for positive normals. The wide and narrow loops matched the scalar result for every positive normal float32.
- Windows inverse hyperbolic functions retain the float32 operations around the host logarithm. The finite checks cover |x| < 1 for arctanh, |x| ≤ 16 for arcsinh and 1 ≤ x ≤ 16 for arccosh. The worker2 AVX-512 reductions also passed all finite float32 inputs for arcsinh and arctan, and every finite in-domain arccosh, arcsin and arccos. The harness prepends an ordinary vector so extreme inputs exercise the body even when an initial sample of those values would select the scalar path.
- A less conservative float64 tangent prototype disagreed with the scalar result on 38 of 268,435,456 inputs. The retained threshold reserves 1/8 ulp at either side of a midpoint and limits the reduction to |x| < 8. Tests with octants, poles and mixed intervals passed 536,870,912 inputs per worker2 runtime. The dispatch checks for the tested host's rounding and uses scalar math near poles and for exceptional values.

At `c2987a32`, the full Windows suites passed 24,718 tests on .NET 8 and 24,724 on .NET 10, with nine skips each. The pinned oracle passed all 310 on Windows. Each of ten worker2 runs passed 276 with 34 skips, retaining all prior verdicts and passing the nine new tests. Six hardware modes per runtime also passed the worker2 guard tests, including FMA disabled. The 159 distinct math streams account for 184 benchmark labels. Against NumPy 2.5.4, 149 streams were bit-exact on Windows, 57 on worker2 and all remaining streams were within three ulps. The two NumPy versions yielded identical expected bytes on Windows.

## What changed after the first replays

The .NET 8 AVX2 multiplication loop handles signed and unsigned 64-bit inputs through three products of 32-bit halves. The product of the two high halves contributes no low bits. The first implementation used a generic vector right shift. Its generated code contained eight scalar shifts in each four-lane product. Explicit AVX2 logical shifts reduced the loop from 593 to 121 bytes on Windows. The .NET 10 and AVX-512DQ/VL paths keep the existing multiplication loop.

For `vecdot` the Boolean, integer and float16 loops now walk broadcast rows at the actual input strides. Boolean products stop at a true pair. A Boolean matrix product with adjacent output columns can stop each vector of columns once all are true. Zero-stride integers need one reduction and a multiply. Opposite unit strides reverse one vector before multiplying. Products wrap to the loop width. The float16 dot loop accumulates in float32 and narrows once. The float16 `cross` loop must narrow both products **before** subtraction. The tests use inputs for which the two rules yield different bits.

The higher-rank checks exposed a KEEPORDER difference in `cross` over transposed 4-D inputs. NumPy writes into a fresh C-order buffer before moving the component axis. NumSharp now does that too. The empty results of `unique_counts`, `unique_values` and `flatten` have the zero strides NumPy assigns to fresh empty outputs. A scalar `einsum` result owns a read-only value, while an explicit output stays writable. For a single shared vector label and no surviving label, the fast path skips the label sets and keeps the same matrix product and accumulation order.

The AVX2 float32 `exp` and `exp2` loops refine lanes close to a rounding boundary. On Windows both loops matched the previous scalar implementation on all 4,294,967,296 encodings on .NET 8 and 10. The Windows paired replay found about 1.19× speedup for `exp` and 1.28× for `exp2`. On worker2 .NET 10, the packed byte product won at 100K but lost at 10M. The revised dispatch uses the runtime's vectorized loop from 1 MiB on AVX-512BW. The [direct comparison](journey5-fresh15-byte-widths.csv) compares this dispatch against the earlier packed-only implementation. It includes two arrays and a scalar on either side, both signs and sizes on both sides of the cutoff. At 1 MiB the change was 1.01×, at 4 MiB 1.03× and at 10M elements 1.06×. Below 1 MiB the two kernels are identical, so the variation there is measurement noise.

### Changes driven by layout measurements

- The `arctan2` iterator now runs the existing float16, float32 or float64 dense kernel on supported hosts after gathering non-unit input strides into bounded blocks. Contiguous rows feed the kernel directly. A 256-element block keeps both input buffers together within 4 KiB. The dispatcher handles scalar, mask and explicit destination semantics separately.
- Stepped copies and joins use the cast iterator's same-dtype shuffle routines. They accept a row pitch, so the second half of a joined output starts at its actual column. The original iterator still handles 16-byte transposes and wide gathers along the stepped outer axis.
- A short float64 `expm1` call on worker2 .NET 8 initially went from 3.81 to 4.23 µs. A second run confirmed the loss. Reusing scalar repairs for isolated near-zero lanes cut this to 3.48 µs against a paired baseline of 3.89 µs. NumPy took 2.87 µs. The [55 independent checks](journey5-fresh15-expm1.csv) compare both optimized versions from 511 to 100,000 elements with sparse, large, small, mixed and changing input distributions. The bounded path applies on AVX-512 from 512 through 2,048 elements. The sampler selects a loop and every element is still checked.
- Small float32 matrix products with contiguous right rows keep four result rows in registers. They fuse complete eight-column blocks and separately round the last partial block to match the previous kernel. Nonfinite outputs trigger the previous loop. The float32 unit range uses two runs of exactly representable indices up to 2²⁴. Fractional, negative-zero and longer ranges keep the general fill.
- Complex128 arithmetic processes two or four values at once. Multiplication retains NumPy's operand order for the fused product and the rounded imaginary contribution. Before a block with a NaN result is stored, the scalar loop takes over. The full fallback remains available when FMA or AVX2 is unavailable.
- Counting a compact integer interval now handles strided higher-rank inputs with a long last axis. Broadcast axes multiply the counts without expanding the input. A sampled range that misses a later value falls back to the original computation.

### Final changes from the regression checks

The [range sweep](journey5-fresh15-ranges.csv) and [streaming trial](journey5-fresh15-range-stream.csv) isolate the issue. A 10M float32 unit range on worker2 .NET 10 was still faster than NumPy, but slower than the starting engine. The first comparison showed 0.90× the original speed and the longer repeat 0.79×. A sweep from 100,000 to 16,777,217 elements reproduced the slowdown with and without AVX-512. Two independent sequences won at 100K and 1 Mi elements. By 4 Mi elements the general .NET 10 loop won. A lower-level trial also checked an immediate read of the entire result after filling it. Streaming stores lost to cached stores at every tested size from 1 to 64 MiB. Above 4 MiB of output, .NET 10 retains its general fill. .NET 8 uses the two sequences with 256-bit stores up to the float32 precision boundary.

The higher-rank `matvec` case with a zero row stride exposed repeated creation of input and output subviews. The managed batched product now computes the two input addresses from the broadcast coordinates and advances the output by a whole matrix. It passes those addresses and the four core strides to the same dtype-specific kernels as a single product. Mixed dtypes and an installed BLAS retain the previous dispatch. The batch tests broadcast both inputs along different axes and reverse the first batch and both last axes.

A single row against a reversed, broadcast or stride-two float32 or float64 matrix now skips packing when the edge kernel would have processed it. The new loop fuses full vectors, rounds the scalar suffix separately and returns to the original kernel for NaNs. The two loads for a stride-two vector overlap by one element so the final read stops at the last requested column.

### Follow-up on 64-bit copies

The full replay exposed repeated losses on Windows when copying a dense Fortran-order matrix into C order. In the 17 × 521 float64 case the tiled loop ran at about 0.72× the speed of the starting engine. The [copy sweep](journey5-fresh15-transpose.csv) measures 272 cases on each Windows runtime. In 105 of those cases the final choice of kernel differs. On .NET 8 the speedup over the starting engine for those 105 rose from 0.68× to 1.08×. On .NET 10 it rose from 0.69× to 1.07×. All 93 slowdown alerts in the changed subset cleared on each runtime.

The final dispatch uses the existing AVX2 gather loop on dense 8-byte transposes from 32 KiB to 2 MiB with at least 128 output columns, when the source pitch is not a multiple of 128 bytes or there are at least 1,024 output columns. It retains the transpose tiles on AVX-512F. The [independent size sweep](journey5-fresh15-copy-boundaries.csv) includes sizes just outside these limits. The 183 eligible cases there averaged 1.05× over the original on each runtime. Two tripped the initial slowdown check on .NET 8. These are exploratory checks, separate from the two-pass layout numbers.

The longer [float64 matrix check](journey5-fresh15-matrices.csv) repeats 21 calls on Windows .NET 10 with 30 ms windows. It includes the 384 × 384 matrix product labelled 10M in the original suite. This call ran at 0.85× the original speed, 0.91× on the first repeat and 0.97× on the longer check. The report retains the first two comparisons. None of the 21 calls met the slowdown criterion on the longer check.

The [direct comparison](journey5-fresh15-copy-square.csv) also covers both copy directions and square matrices. The following follow-up uses `7510f256` against the original engine on 97 ranked calls and 3,029 independent controls per platform. Each column gives NumPy / NumSharp before and after, followed by the speedup. The controls cover the buffer family, 64-bit joins and grids and 64-bit F-order and transposed views across the groups.

| Host | .NET | Ranked copies and joins | Layouts | Repeated layout losses |
| --- | ---: | ---: | ---: | ---: |
| Windows | 8 | 2.30× → 2.79× · 1.21× | 2.46× → 3.04× · 1.24× | 5 |
| Worker2 | 8 | 1.02× → 1.31× · 1.28× | 1.52× → 2.26× · 1.49× | 0 |
| Windows | 10 | 2.65× → 3.17× · 1.20× | 2.76× → 3.40× · 1.23× | 0 |
| Worker2 | 10 | 1.13× → 1.35× · 1.20× | 1.61× → 2.44× · 1.52× | 0 |

All 97 calls passed the repeat check on each machine and framework. For the twelve F-order and transposed 64-bit copies in `ascontiguousarray` and `require`, Windows speedup over the starting engine rose from 0.72× to 1.12× on .NET 8 and from 0.73× to 1.13× on .NET 10. The five remaining Windows .NET 8 losses were scalar-broadcast Boolean or byte calls in `ascontiguousarray`, `asfortranarray` and `byteswap`. Their overhead grew by 30–45 ns. All five still beat NumPy. Neither worker2 runtime had a repeated loss in this follow-up.

[Follow-up workloads](journey5-fresh15-copy-replay.csv) · [Follow-up .NET 8 views](journey5-fresh15-copyviews8.csv) · [Follow-up .NET 10 views](journey5-fresh15-copyviews10.csv)

## Independent layout measurements

The 19,801 controls per host and runtime consist of 14,131 ordinary views, 1,260 binary broadcast combinations, 330 constructor calls and 4,080 higher-rank views. The 74 operation labels each exercise all 15 engine dtypes. Each dtype has 1,325 controls except Decimal, which has 1,251 because the one-byte displacement fixture cannot represent a Decimal array. The same limits apply to the original and revised engines.

A control uses the same input hash, shape, strides, dtype and flags for both implementations. The flags in the layout files are C-contiguous, F-contiguous, own data, writable and aligned in that order. A dash means that flag was clear. A zero stride and a read-only flag identify the broadcast views. The higher-rank cases include permutations of four axes, stepped views ending at the final element of their parent, a reversed last axis and zero strides.

Inputs, ownership and output strides are checked before timing. A changed digest or metadata field prevents a comparison even when it fixes a bug. The same applies when both sides reject the call, the output type differs or values fail the NumPy comparison. A rejected call records that both sides raised. It does not establish identical exception types and text. The order checks allow unspecified hash order for unique values and require NumSharp's stable ordering for tied indices.

Each timing pass rotates all three participants, including NumPy, after calibration. The reverse pass uses fresh processes and a different CPU assignment. Windows uses pairs of logical CPUs per process. Worker2 uses one pinned logical CPU per process under the host monitor. For the layout grid, four workers run on Windows and eight on worker2, each on disjoint CPUs. These measurements include concurrent memory traffic and are reported separately from the original priorities.


### Layout results

All 60 native group comparisons cleared 1×. Each native dtype and each layout, averaged across groups, also exceeded 1× on each machine and framework. The narrowest margin was float64 on worker2 .NET 8 at 1.011×. These are separate averages. Individual combinations can still be slower. The four full-grid runs had 88 repeated losses in total. The [copy follow-up](#follow-up-on-64-bit-copies) measures which of those were addressed.

The replay assemblies used SHA-256 prefixes `c9fd26db5a2a3010` and `db61dd82cf600620` for the baseline on .NET 8 and .NET 10 respectively, `cd34333b5c6e4538` and `3733545fd1bc9285` for the full replay, and `5751dacc177d6371` and `aa6625ad43f1bc38` for the copy follow-up.

| Machine | .NET | Comparable native calls | NumPy / NumSharp, before → after | Speedup | All timed calls including proxies | Repeated losses on all timed calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | 8 | 16,970 | 3.41× → 4.19× | 1.23× | 19,130 | 27 |
| Worker2 | 8 | 16,931 | 1.85× → 2.39× | 1.29× | 19,091 | 32 |
| Windows | 10 | 16,980 | 3.64× → 4.49× | 1.23× | 19,140 | 18 |
| Worker2 | 10 | 16,931 | 1.98× → 2.57× | 1.30× | 19,091 | 11 |

[.NET 8 cases](journey5-fresh15-layouts8.csv) · [.NET 10 cases](journey5-fresh15-layouts10.csv) · [Detailed summaries and exclusions](journey5-fresh15-views.csv) · [Repeated losses in the full replay](journey5-fresh15-residuals.csv)

The independent grid uses equal weights for groups, members, dtypes and layouts at successive levels. The group and layout tables use native NumPy dtypes. The dtype table includes Char and Decimal proxies. Its overall row therefore measures a different population. Decimal uses higher precision than the float64 reference and remains slower. These measurements cover the stated fixtures and supported calls. They do not guarantee a speedup for every possible shape, flag combination or data distribution.

| Group | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| Inverse hyperbolic | 14.71 → 15.67 (**1.06×**) | 14.27 → 15.21 (**1.07×**) | 4.44 → 5.86 (**1.32×**) | 4.62 → 6.12 (**1.32×**) |
| Inverse trig | 10.56 → 11.30 (**1.07×**) | 10.97 → 11.80 (**1.08×**) | 2.53 → 3.30 (**1.31×**) | 2.69 → 3.55 (**1.32×**) |
| Circular trig | 8.35 → 9.04 (**1.08×**) | 8.58 → 9.44 (**1.10×**) | 3.58 → 4.48 (**1.25×**) | 3.73 → 4.74 (**1.27×**) |
| Tensor products | 1.14 → 1.40 (**1.23×**) | 1.23 → 1.51 (**1.22×**) | 0.94 → 1.15 (**1.23×**) | 1.00 → 1.24 (**1.24×**) |
| Unique | 2.40 → 4.10 (**1.70×**) | 2.58 → 4.58 (**1.78×**) | 2.75 → 4.23 (**1.54×**) | 2.81 → 4.92 (**1.75×**) |
| Sort | 2.03 → 2.70 (**1.33×**) | 2.13 → 2.86 (**1.34×**) | 1.53 → 1.96 (**1.28×**) | 1.69 → 2.18 (**1.29×**) |
| Ranges and grids | 1.36 → 1.75 (**1.28×**) | 1.50 → 1.94 (**1.29×**) | 0.84 → 1.10 (**1.30×**) | 0.91 → 1.18 (**1.29×**) |
| Exponential | 8.38 → 8.61 (**1.03×**) | 8.52 → 8.81 (**1.03×**) | 2.35 → 2.66 (**1.13×**) | 2.51 → 2.85 (**1.13×**) |
| Hyperbolic | 11.34 → 11.33 (**1.00×**) | 11.54 → 11.56 (**1.00×**) | 2.65 → 2.85 (**1.08×**) | 2.77 → 3.00 (**1.08×**) |
| Set algebra | 2.34 → 2.89 (**1.24×**) | 2.50 → 3.14 (**1.26×**) | 3.00 → 3.63 (**1.21×**) | 3.06 → 3.86 (**1.26×**) |
| Stack and join | 1.13 → 1.87 (**1.65×**) | 1.18 → 2.00 (**1.69×**) | 0.77 → 1.35 (**1.75×**) | 0.80 → 1.42 (**1.77×**) |
| Arithmetic | 1.64 → 2.04 (**1.24×**) | 1.87 → 2.28 (**1.22×**) | 1.02 → 1.28 (**1.25×**) | 1.13 → 1.40 (**1.23×**) |
| Buffer conversion | 2.11 → 2.55 (**1.21×**) | 2.26 → 2.79 (**1.23×**) | 1.38 → 1.70 (**1.23×**) | 1.46 → 1.81 (**1.24×**) |
| Vector products | 1.11 → 1.75 (**1.57×**) | 1.46 → 2.11 (**1.45×**) | 0.96 → 1.39 (**1.46×**) | 1.09 → 1.54 (**1.41×**) |
| Logarithms | 10.38 → 10.53 (**1.01×**) | 10.78 → 10.90 (**1.01×**) | 4.04 → 4.55 (**1.13×**) | 4.35 → 4.92 (**1.13×**) |
| All | 3.41 → 4.19 (**1.23×**) | 3.64 → 4.49 (**1.23×**) | 1.85 → 2.39 (**1.29×**) | 1.98 → 2.57 (**1.30×**) |

| Dtype | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| bool | 5.00 → 5.90 (**1.18×**) | 4.18 → 5.03 (**1.20×**) | 3.08 → 3.69 (**1.19×**) | 2.73 → 3.30 (**1.21×**) |
| char | 3.00 → 3.83 (**1.28×**) | 3.22 → 4.19 (**1.30×**) | 1.34 → 1.66 (**1.24×**) | 1.36 → 1.76 (**1.29×**) |
| complex128 | 2.02 → 2.15 (**1.06×**) | 2.05 → 2.17 (**1.06×**) | 1.89 → 2.01 (**1.06×**) | 1.97 → 2.10 (**1.06×**) |
| decimal | 0.82 → 0.86 (**1.05×**) | 0.86 → 0.90 (**1.05×**) | 0.56 → 0.58 (**1.04×**) | 0.57 → 0.60 (**1.05×**) |
| float16 | 5.35 → 6.05 (**1.13×**) | 5.95 → 6.76 (**1.14×**) | 1.69 → 1.95 (**1.15×**) | 1.83 → 2.11 (**1.16×**) |
| float32 | 1.55 → 2.11 (**1.36×**) | 1.63 → 2.23 (**1.37×**) | 0.67 → 1.04 (**1.56×**) | 0.70 → 1.10 (**1.57×**) |
| float64 | 1.38 → 1.62 (**1.18×**) | 1.47 → 1.71 (**1.16×**) | 0.77 → 1.01 (**1.32×**) | 0.80 → 1.06 (**1.32×**) |
| int16 | 3.51 → 4.68 (**1.33×**) | 3.71 → 5.06 (**1.36×**) | 1.52 → 1.98 (**1.30×**) | 1.59 → 2.11 (**1.33×**) |
| int32 | 4.41 → 5.60 (**1.27×**) | 4.64 → 6.02 (**1.30×**) | 2.43 → 3.38 (**1.39×**) | 2.59 → 3.66 (**1.42×**) |
| int64 | 3.76 → 4.85 (**1.29×**) | 4.27 → 5.43 (**1.27×**) | 2.49 → 3.55 (**1.43×**) | 2.62 → 3.86 (**1.47×**) |
| int8 | 5.67 → 6.69 (**1.18×**) | 6.47 → 7.60 (**1.18×**) | 3.01 → 3.57 (**1.19×**) | 3.65 → 4.21 (**1.16×**) |
| uint16 | 3.24 → 4.21 (**1.30×**) | 3.47 → 4.60 (**1.33×**) | 1.45 → 1.83 (**1.26×**) | 1.46 → 1.92 (**1.31×**) |
| uint32 | 3.98 → 4.99 (**1.25×**) | 4.21 → 5.36 (**1.27×**) | 2.32 → 3.12 (**1.35×**) | 2.49 → 3.50 (**1.41×**) |
| uint64 | 3.27 → 4.21 (**1.29×**) | 3.79 → 4.76 (**1.26×**) | 2.24 → 3.21 (**1.43×**) | 2.49 → 3.67 (**1.47×**) |
| uint8 | 5.33 → 6.29 (**1.18×**) | 6.18 → 7.25 (**1.17×**) | 3.03 → 3.61 (**1.19×**) | 3.72 → 4.28 (**1.15×**) |
| All | 3.06 → 3.73 (**1.22×**) | 3.27 → 4.00 (**1.22×**) | 1.66 → 2.11 (**1.27×**) | 1.76 → 2.26 (**1.29×**) |

| Layout | Windows 8 | Windows 10 | Worker2 8 | Worker2 10 |
| --- | ---: | ---: | ---: | ---: |
| C | 4.10 → 5.01 (**1.22×**) | 4.23 → 5.17 (**1.22×**) | 2.06 → 2.78 (**1.35×**) | 2.11 → 2.87 (**1.36×**) |
| F | 3.76 → 4.64 (**1.23×**) | 3.82 → 4.76 (**1.25×**) | 1.88 → 2.56 (**1.36×**) | 1.91 → 2.66 (**1.39×**) |
| T | 3.46 → 4.12 (**1.19×**) | 3.54 → 4.23 (**1.20×**) | 1.73 → 2.26 (**1.30×**) | 1.76 → 2.33 (**1.32×**) |
| align-off | 4.32 → 5.47 (**1.27×**) | 4.45 → 5.60 (**1.26×**) | 2.22 → 3.09 (**1.39×**) | 2.25 → 3.18 (**1.41×**) |
| column | 3.47 → 4.26 (**1.23×**) | 3.80 → 4.70 (**1.24×**) | 2.04 → 2.51 (**1.23×**) | 2.18 → 2.71 (**1.24×**) |
| offset | 3.13 → 3.83 (**1.22×**) | 3.47 → 4.26 (**1.23×**) | 1.59 → 1.97 (**1.24×**) | 1.86 → 2.35 (**1.26×**) |
| outer-reverse | 3.31 → 4.07 (**1.23×**) | 3.66 → 4.50 (**1.23×**) | 1.65 → 2.05 (**1.24×**) | 1.94 → 2.46 (**1.27×**) |
| readonly | 4.14 → 5.24 (**1.27×**) | 4.26 → 5.37 (**1.26×**) | 2.08 → 2.91 (**1.40×**) | 2.12 → 2.99 (**1.41×**) |
| reverse | 2.04 → 2.39 (**1.17×**) | 2.23 → 2.62 (**1.17×**) | 1.14 → 1.34 (**1.18×**) | 1.25 → 1.50 (**1.20×**) |
| row | 3.79 → 4.64 (**1.22×**) | 4.18 → 5.13 (**1.23×**) | 2.12 → 2.58 (**1.22×**) | 2.24 → 2.75 (**1.23×**) |
| scalar-broadcast | 5.42 → 6.78 (**1.25×**) | 5.91 → 7.50 (**1.27×**) | 3.78 → 4.84 (**1.28×**) | 4.08 → 5.24 (**1.28×**) |
| step | 1.96 → 2.28 (**1.16×**) | 2.13 → 2.50 (**1.17×**) | 1.11 → 1.29 (**1.17×**) | 1.20 → 1.43 (**1.19×**) |
| unaligned | 4.26 → 5.37 (**1.26×**) | 4.38 → 5.52 (**1.26×**) | 2.17 → 3.02 (**1.39×**) | 2.22 → 3.10 (**1.40×**) |
| All | 3.41 → 4.19 (**1.23×**) | 3.64 → 4.49 (**1.23×**) | 1.85 → 2.39 (**1.29×**) | 1.98 → 2.57 (**1.30×**) |
