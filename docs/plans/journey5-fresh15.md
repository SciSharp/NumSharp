# Journey5 performance survey after partition

**22 December 2026 · In progress.** The starting point for all comparisons is `45e8d06e` on `journey5`. The [previous scorecard](worker2-priority-gaps.md) covers the earlier interventions. No timings carry forward into the ranking here.

| Stage | Status | Acceptance check |
| --- | --- | --- |
| Inventory | Complete | Freeze the same 4,163 deterministic DefaultEngine calls, compare the operation, dtype, tier, input dimensions and group for each key. |
| Discovery on Windows and worker2 | Complete | Fresh Release .NET 10 and NumPy 2.5.4 measurements, matched inputs and result checks, monitoring on worker2. |
| Freeze the new priorities | Complete | Use the first 15 multi-member groups from [rank15](../../benchmark/layout/groups/rank15.py), retaining excluded calls with reasons. |
| Exercise layouts | Correctness checks complete for the first build, performance replay running | Keep dtype, layout, flag and edge results separately from the ranked workload. |
| Fix and remeasure | Running | Reproduce losses, check NumPy source and outputs, profile the actual hot paths, prototype and verify against a frozen baseline. |
| Verify and integrate | Pending | Require the matching NumPy contract, independent oracle and guard checks and measured gains in both timing orders. Integrate proven changes into local `journey5`. |

## Measurement

NPY/NS divides NumPy time by NumSharp time. Values above 1× favor NumSharp. Speedup divides original NumSharp time by revised time. The two measures answer different questions.

Use warm Release processes on pinned CPUs. Reject a paired round if either side compiled during it or the worker2 monitor flagged it. Require at least three usable rounds and repeat noisy calls. For discovery, use the previous timing floor of 1 µs and ceiling of 20×. Preserve the per-host ratios and check sensitivity to median time and removing the ceiling.

Weight spellings within tier, tiers within dtype, dtypes within operation, operations within group, and both machines equally by geometric mean. Cap each host ratio at 1× before computing the priority score. A group must have at least two distinct slow members. Record the uncapped means for each machine. Maintain a list of slow members, dtypes and layouts even after the mean improves.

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

### Remaining validation

The layout campaign includes 18,408 cases on each machine and runtime. The corrected full-width fixture requires the second array to own its storage on both sides. It exposed an existing signed-byte `isin` bug with 594 false positives in 3,093 values. Both NumPy 2.4.2 and 2.5.4 and a direct membership check agreed. Keep this intentional correction separate from performance results. Other differences to audit include complex64 output for narrow inputs to `sort_complex`, signed-zero order, complex function accuracy and Decimal proxy comparisons.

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
