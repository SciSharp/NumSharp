# Journey5 performance and NumPy parity

This is the follow-up to the Project A–D review at `161981c9`. It includes the [dense float64 log family](../journey5-dense-log-family.md) through `882cfaad`, the row and sorting changes in `55c810f0`, and numerical and test changes in `5d5da71b`. All measurements here are for the default engine.

## Status

| Track | State | Evidence |
|---|---|---|
| Reproduce the original 68 Project C failures | Closed | All 60 Windows complex `expm1` cases now match exactly. All eight Linux complex `log10` cases meet the original four-ULP threshold. [Per-input replay](cancellation.csv) |
| Scalar expression coverage | Closed | The fixed seed previously supplied 139 eligible cases against a floor above 180. All hosts now use 400 deterministic attempts instead of 260 and retain the original assertion. |
| Strided and repeated views | Improved | Integer `rint` casts directly into the promoted output. Eligible fresh C results reuse packed storage and zero-stride views compute the distinct row or column. Masks, explicit destinations and incompatible layouts retain their existing routes. |
| Clipping | Improved | The scalar-bound path respects NumPy’s constant-loop decision for float32/64, including NaN payloads. AVX compares two complex pairs lexicographically with strict bound ties. The final pass keeps narrow repeated columns on the iterator where the extra dispatch cost was visible. |
| Short sorts | Improved | AVX2 handles eight 32-bit lanes, can sort signed keys directly and inserts a tail of up to four keys after a full power-of-two network. The real-valued complex shortcut checks the whole row before writing and declines negative zero, NaNs or nonzero imaginary bits. |
| Numerical edge cases | Improved | Complex cumulative products copy the first value, including signed zero and infinities. Complex inverse functions use NumPy’s small-argument branch at ±1. Complex powers combine the scale on overflow. Host-specific fixes cover Linux square-root scaling, exponentials, hyperbolic signs and log cancellation. |
| Worker2 | Pending | The existing NumSharp service was active in its solo phase at the last read-only status check. No new command ran a benchmark there. The old 506-case backlog on `80707ac4` needs a separate replay when that machine is available. |
| Wider survey | Open | FFT output width, default sort tie order, residual complex precision, other earlier survey families and untested CPUs remain separate from the Project A–D speedups. |

## What changed in the measurements

Higher is better. Ratios compare NumPy time with NumSharp time. A gain compares baseline NumSharp time with candidate NumSharp time for the same input. Each timed native call gets one vote, including distinct sort API forms. These are geometric means. They do not predict a workload with a different call mix.

| Host | Framework | NumPy / baseline | NumPy / candidate | Gain | Calls below NumPy |
|---|---|---:|---:|---:|---:|
| Windows | .NET 8 | 6.30× | 7.65× | 1.21× | 203 → 70 |
| Windows | .NET 10 | 6.74× | 8.12× | 1.20× | 196 → 76 |
| Worker1 | .NET 8 | 5.17× | 6.03× | 1.17× | 178 → 20 |
| Worker1 | .NET 10 | 5.58× | 6.48× | 1.16× | 163 → 20 |
| **All 9,188 calls** | | **5.92×** | **7.02×** | **1.19×** | **740 → 186** |

All 512 [function and dtype means](dtypes.csv) exceed 1×. These are 128 native function–dtype pairs on each of four host and runtime combinations. The lowest is 1.55× for Windows .NET 10 float64 sorting. The primary grid covers dense and layout cases for all projects, plus row lengths and distributions for sorting. It excludes the earlier review's 52 ten-million-element sorting controls. The three historical losses in that large suite are included in the separate backlog replay.

[Host summary](primary.csv) · [Projects](projects.csv) · [Functions](functions.csv) · [Individual timings](timings.csv) · [Rechecks](controls.csv)

| Operation | Calls | Baseline µs | Candidate µs | NumPy µs | Gain | Calls below NumPy |
|---|---:|---:|---:|---:|---:|---:|
| Complex128 sort, row suite | 56 | 251.36 | 49.68 | 144.88 | 5.06× | 40 → 1 |
| `rint` | 780 | 8.63 | 3.93 | 22.45 | 2.20× | 229 → 10 |
| `clip` | 780 | 7.49 | 4.91 | 16.47 | 1.52× | 92 → 2 |
| `conjugate` | 780 | 2.81 | 2.09 | 6.90 | 1.35× | 50 → 9 |
| `negative` | 720 | 2.81 | 2.13 | 5.33 | 1.32× | 70 → 10 |
| `log10` | 780 | 8.68 | 8.51 | 93.14 | 1.02× | 22 → 4 |

The row sort number applies to the row suite, whose ordinary complex inputs have zero imaginary parts. The overall sort gain across 2,288 calls is 1.08×. The distribution suite alone measured 0.94× baseline. `cbrt`, `expm1`, `tan` and `arctan` each measured within 0.5% of baseline overall. Sorting accounts for 134 of 186 individual losses. Across all primary calls 590 crossed above NumPy and 36 moved below it.

## Original backlog

The [1,037 historical rows](backlog.csv) match by host, runtime, function, dtype, suite, case ID and layout. This selection deliberately includes the slower large, broad and repeated-input calls. Do not add this count to the primary sample. The original review had 744 primary and 293 supplemental misses. Results below use the newly timed baseline and candidate, with the original ratios retained in the CSV.

| Project | Historical rows | NumPy / baseline | NumPy / candidate | Gain | Calls below NumPy |
|---|---:|---:|---:|---:|---:|
| A | 460 | 0.71× | 4.24× | 5.94× | 403 → 17 |
| B | 262 | 0.60× | 1.13× | 1.87× | 244 → 116 |
| C | 263 | 1.01× | 1.17× | 1.16× | 141 → 94 |
| D | 52 | 1.05× | 1.06× | 1.01× | 18 → 20 |
| **Combined** | **1,037** | **0.76×** | **2.04×** | **2.68×** | **806 → 247** |

Of the 790 candidate wins on historical inputs, 586 were losses for the paired baseline and 204 were already wins on replay. Of the 247 remaining losses, 220 also lost on the paired baseline and 27 newly fell below 1×. The remaining 247 include 132 primary and 115 supplemental cases.

## Repeatability and remaining performance gaps

Of the 186 primary calls below 1×, **110 also lost in the reverse-order check**. Of those 110, 93 were sorts, seven were `cbrt`, five were `conjugate`, two each were `clip` and `rint`, and one was `negative`. The worst repeated result was the Windows .NET 8 sort of 16,384 float64 values drawn from a small set (0.298× and 0.299×). The [sorting follow-up](../journey5-sort93/README.md) replays all 93 with the same input hashes and tracks the remaining cases.

The final confirmation covered 489 native calls. It included every call below NumPy and every gain below 0.82×, using 13 rounds of at least 4 ms target duration in reverse traversal. **15 also measured below 0.82× baseline in this repeat.** All 15 beat NumPy in both runs. These include reversed float64 `rint` and Boolean `conjugate` on Fortran and transposed views. The measurements also flagged paths outside the changed kernels. A follow-up needs isolated, interleaved timings to attribute those differences. Filter [controls.csv](controls.csv) on both `after` and `confirm_ratio` below 1 for the repeated losses to NumPy, or both `gain` and `confirm_gain` below 0.82 for the regression flags.

## Parity and safety

The project harness checks input layout, result dtype and data before timing. The differential replay includes 15 NumSharp types, C/F order, transposes, offsets, negative and non-unit strides, read-only and broadcast views, alignment variations, masked calls, supplied outputs, empty and singleton axes, NaNs, infinities, and signed zeros. Char and Decimal are proxy comparisons and are excluded from the native speedups. Boolean negative and complex cube root are expected refusals.

- The focused A–C checks covered 12,875 cases per host and framework. Each included 11,230 native cases. The stock and forced scalar signatures agreed, as did the narrow SIMD run on Windows. Windows had 9,575 exact native results and 37 within four ULP. Worker1 had 9,155 exact and 457 within four ULP. The rest on each were 1,474 matching refusals, 80 non-native byte-order setup exclusions, 52 AxisError message suffix differences and 12 default sorts matching stable NumPy only in the ordering of signed zeros. The sorted values agree.
- The 60 Windows complex `expm1` failures moved from a peak of 1,024 ULP to byte equality. The eight Linux complex `log10` failures moved from a peak of 345 ULP to four. No error limit changed. The Windows x64 in-band rational approximation uses coefficients checked against the installed CRT. The 114,689-element float and double digests in the oracle were produced independently with NumPy. The Linux checks include compensated radius calculations near one, NaN signs and square-root rescaling at extreme magnitudes.
- The [Linux reference generator](../../../test/oracle/gen_libm_linux.py) rebuilds views from the original operands and calls NumPy 2.5.4 on glibc x86-64. It found 58 outputs for `sqrt`, `logaddexp` and `logaddexp2` whose bytes differed from the Windows corpus. The original corpus is unchanged. Only these Linux reference bytes are selected by case ID. The `logaddexp` unit test also pins the measured Linux cancellation pairs. No tests were moved out of the gate.
- Windows focused tests ran with guard pages. On worker1, the [protected mapping diagnostic](../../../benchmark/layout/simd/SortGuard/Program.cs) tested both ends of each allocation. Per runtime and CPU mode, 5,310 row checks, 17,760 sort checks and 3,520 math checks passed. Across .NET 8 and 10 with hardware enabled and disabled this was 106,360 checks.

### Test runs

| Suite | Windows .NET 8 | Windows .NET 10 | Worker1 .NET 8 | Worker1 .NET 10 |
|---|---:|---:|---:|---:|
| CI-filtered unit suite | 25,320 / 284 | 25,326 / 284 | — | — |
| Focused tests | 132 / 0 | 132 / 0 | 129 / 3 | 129 / 3 |
| Focused, intrinsics off | 130 / 2 | 130 / 2 | 129 / 3 | 129 / 3 |
| FuzzMatrix | 343 / 1 | 343 / 1 | 304 / 40 | 304 / 40 |

Cells give passed / skipped. All completed runs in the table had zero failures. Windows used the CI filter `TestCategory!=OpenBugs&TestCategory!=HighMemory`. Worker1 ran the focused and full oracle suites. The hardware and scalar runs include the formerly failing expression coverage check and the cumulative-product regression. The full oracle includes the seven new tests, with host-specific assertions conditional on the runtime identifier. Windows and Linux skip different platform and long-running tests.

The final Release builds also passed with analyzers enabled. The build after committing the source has different revision metadata. Comparing every method body with the timed DLLs found identical IL for 28,958 methods on .NET 8 and 28,944 on .NET 10.

### Wider audit

The [census](census.csv) covers 60,065 calls per configuration, including 51,957 native calls and 8,108 with a Char or Decimal proxy operand. A matching exception, an allowed permutation and a setup exclusion have distinct statuses. The [remaining differences](audit.csv) are outside the narrower project gate. A passing oracle does not establish equality for every input in this audit.

| Host | Framework | Output dtype | Zero order | Finite error | Nonfinite mismatch |
|---|---|---:|---:|---:|---:|
| Windows | .NET 8 | 496 | 11 | 29 | 0 |
| Windows | .NET 10 | 496 | 11 | 28 | 0 |
| Worker1 | .NET 8 | 496 | 11 | 27 | 0 |
| Worker1 | .NET 10 | 496 | 11 | 26 | 0 |

- Each configuration has 444 FFT-family and 52 `sort_complex` results using a wider complex representation. NumSharp's numeric model still lacks complex64. These cases need native dtype support before timing them as equivalents.
- Default floating sorts can return the two zero signs in a different order. The audit retains all 11 differences, even though the zero values compare equal.
- Complex128 `power` accounts for 16 finite differences on .NET 8 and 15 on .NET 10. Windows also has 13 complex `sinc` differences, and worker1 has 11 complex `arccosh` differences. The four-ULP component check remains in force. One complex power case per configuration moved from a nonfinite mismatch to a finite error and still fails that check.
- The full audit separately excludes 100 non-native view setups per configuration. Decoded copies are distinct cases.

## Reproducing the results

Use NumPy 2.5.4, the version pinned by this branch. Build `benchmark/layout/simd/SimdAudit.csproj` in Release for both frameworks in independent checkouts. The measured assemblies were frozen before starting each batch. The baseline is the earlier Project D binary. The final candidate’s identical DLLs were used on both hosts.

| Release DLL | .NET 8 SHA-256 | .NET 10 SHA-256 |
|---|---|---|
| Baseline | `46D97C3DF4FE69A31EFB9D15322085FA1EC98B5E842A531B70CF7D702F84A00E` | `6DAB9834EE8D3FD9D6A8CBBE55E9D9AA2B112C935B1D46B36D72ED2CED055602` |
| Final | `E71200A33F3498D19A35F70DC069F058BC2A1B98363B13F9377D91D54FCD3BFE` | `288AD6A7F6E7D9F01A9DAA7D6B78ADDE496C207F8333400ED94BDDC7728FC07A` |

Use [the report script](../../../benchmark/layout/simd/gap_report.py) with a lab root containing `results/` and `worker/results/`. Each contains the JSONL runs emitted by the existing [Project A](../../../benchmark/layout/simd/project_a.py), [B](../../../benchmark/layout/simd/project_b.py), [C](../../../benchmark/layout/simd/project_c.py), [D](../../../benchmark/layout/simd/project_d.py) and [audit](../../../benchmark/layout/simd/audit.py) drivers. The checked-in CSVs are sufficient for reviewing the measurements without a lab checkout.

- `p11-{net}-all-{project}-{suite}.jsonl` covers the primary suites. Run each driver with `--suite`, `--dll`, `--baseline`, `--cpus`, `--rounds 7 --ms 2`. The final timing pairs were Windows 0/12 and worker1 3/5. Apply the same affinity to the Python twin and both persistent .NET processes. The driver disables tiered compilation, warms each side, rotates the order and checks correctness before timing. Times use the minimum per-call cost from the warmed rounds.
- `p11-{net}-extra-{project}-{suite}.jsonl` uses `--only` with the union of previously slow IDs for each large, broad or repeated-input suite. The selected IDs are in [backlog.csv](backlog.csv). The primary and supplemental populations overlap in function names and have different weights.
- `p6-{net}-all-*` is the first candidate pass in reverse traversal. `p8-{net}-recheck-*` contains the 11-round, 3 ms follow-up of calls below NumPy or below 0.82× baseline in the first pass. Those builds preceded the final dispatch changes. [controls.csv](controls.csv) preserves the independent runs beside the final numbers. Blank fields mean no longer control was selected. The final 13-round checks are `p11-{net}-confirm-*`. They use candidate IDs below 1× NumPy or 0.82× baseline in the final primary run with `--reverse --rounds 13 --ms 4`. No best-of-build substitution is used.
- `p11-{net}-audit.jsonl` comes from `audit.py --modes stock` without a timing pass. `p11-{net}-cancel-c-{suite}.jsonl` comes from Project C with the IDs in [cancellation.csv](cancellation.csv), the baseline, stock and scalar modes, and narrow SIMD on Windows.
- From the repository root use `python benchmark/layout/simd/gap_report.py <lab-root> <new-output-directory> --history docs/plans/journey5-gap-closure/backlog.csv`. Input identities, mode agreement, coverage and counts are checked before reporting.

The Windows host provided AVX2 and FMA. Worker1 provided AVX with 128-bit integer SIMD and no AVX2 or FMA. These runs cannot establish AVX-512 or ARM64 performance. Other lab work and verification processes ran on the machines during the measurements. Treat small differences, particularly on short calls, as unresolved without an isolated repeat.
