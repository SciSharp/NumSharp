# Float64 arcsin on Windows and worker2

**Status** · Verified on Windows and worker2, .NET 8 and 10. Integrated into the local `journey5` branch.

[All 2,500 comparisons](dense-arcsin-cases.csv) · [Dtypes](dense-arcsin-types.csv) · [Controls](dense-arcsin-controls.csv) · [Oracle ledger](dense-arcsin-oracle.csv) · [Replay instructions](../../benchmark/layout/groups/README.md#float64-arcsin) · [Group survey](journey5-refresh-15.md)

The first inverse trig change targets `np.arcsin` on mixed float64 inputs. At 10M elements, worker2 saves about **113–114 ms per call** and Windows saves **37–39 ms**. Worker2 still trails NumPy, which finishes in roughly 35 ms there. The new Windows result is faster than NumPy on this workload.

## Original float64 workload

Milliseconds per public call, including the output allocation. Speedup is the baseline time divided by candidate time. NPY/NS is NumPy time divided by NumSharp time. Higher is better for both ratios. The two order-specific measurements use independent processes and different CPU pins.

| Size | Host | .NET | Before ms | After ms | Speedup | NumPy ms | NPY/NS before → after | Forward / reverse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1K | worker2 | 8 | 0.0093 | 0.0067 | 1.40× | 0.0027 | 0.29× → 0.41× | 1.40× / 1.40× |
| 1K | worker2 | 10 | 0.0088 | 0.0065 | 1.35× | 0.0028 | 0.32× → 0.44× | 1.37× / 1.33× |
| 1K | local | 8 | 0.0054 | 0.0040 | 1.36× | 0.0045 | 0.82× → 1.12× | 1.36× / 1.26× |
| 1K | local | 10 | 0.0045 | 0.0038 | 1.19× | 0.0046 | 1.03× → 1.22× | 1.17× / 1.19× |
| 100K | worker2 | 8 | 1.9166 | 0.6901 | 2.78× | 0.1966 | 0.10× → 0.28× | 2.79× / 2.74× |
| 100K | worker2 | 10 | 1.8870 | 0.6670 | 2.83× | 0.2056 | 0.11× → 0.31× | 2.84× / 2.75× |
| 100K | local | 8 | 0.9244 | 0.5499 | 1.68× | 0.9567 | 1.03× → 1.74× | 1.68× / 1.95× |
| 100K | local | 10 | 0.8666 | 0.5336 | 1.62× | 0.9055 | 1.04× → 1.70× | 1.62× / 1.62× |
| 10M | worker2 | 8 | 225.8575 | 111.6310 | 2.02× | 34.7488 | 0.15× → 0.31× | 2.02× / 2.01× |
| 10M | worker2 | 10 | 223.1463 | 110.1869 | 2.03× | 34.8465 | 0.16× → 0.32× | 2.03× / 2.01× |
| 10M | local | 8 | 104.1865 | 65.1672 | 1.60× | 99.3598 | 0.95× → 1.52× | 1.60× / 1.60× |
| 10M | local | 10 | 101.1382 | 63.8379 | 1.58× | 100.3816 | 0.99× → 1.57× | 1.58× / 1.58× |

The two additional worker2 runs with AVX-512 disabled measured **1.78× / 1.85×** on 10M and **2.21× / 2.33×** on 100K, in .NET 8 / .NET 10 order. Disassembly of the stress runner shows YMM square roots and FMAs on Windows and the worker2 256-bit path, and ZMM instructions on the worker2 wide path. The forced scalar measurements disabled hardware intrinsics. On both machines the FMA-only switch left FMA enabled under .NET 10, so the no-AVX and scalar runs provide the actual fallback checks.

## Layout results

These are the 389 × 257 float64 replays. `step` uses every other element, `reverse` negates the last stride and `outer-reverse` negates the first. `align-off` explicitly clears the alignment flag. `unaligned` starts one byte into a buffer. Broadcast cases retain the existing reuse path. The input layout and output metadata matched the baseline throughout.

| Layout | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | --- | --- | --- | --- |
| C | 1.64× | 1.62× | 2.95× | 2.74× |
| F | 1.67× | 1.62× | 2.85× | 2.75× |
| T | 1.65× | 1.60× | 2.84× | 2.76× |
| offset | 1.59× | 1.59× | 2.52× | 2.59× |
| step | 1.53× | 1.55× | 2.39× | 2.37× |
| reverse | 1.60× | 1.61× | 2.48× | 2.65× |
| outer-reverse | 1.57× | 1.69× | 2.58× | 2.56× |
| readonly | 1.69× | 1.62× | 2.91× | 2.74× |
| align-off | 1.68× | 1.70× | 2.95× | 2.74× |
| unaligned | 1.65× | 1.57× | 2.62× | 2.49× |
| row | 1.02× | 1.04× | 1.05× | 1.05× |
| column | 1.02× | 0.97× | 0.98× | 1.00× |
| scalar-broadcast | 1.03× | 1.03× | 0.99× | 1.05× |

For 36 tile-boundary cases at widths 63–65, 127–129 and 511–513, the geometric mean gains were **1.55× / 1.57×** on Windows and **2.33× / 2.38×** on worker2. The 15 adjacent controls cover `arccos`, `arctan` and `exp2`. The shared strided driver also serves exp2, whose geometric means stayed within 1% of baseline after rounding.

## All storage types

Geometric mean speedup over the 65 × 257 layout cases, including broadcasts. Only float64 input with float64 output uses the new computation. Integer promotion to double continues to use the existing loops and tables. Char uses a uint16 proxy. Decimal uses a float64 comparison proxy and a separate managed check for an odd-address Decimal view.

| Input | Output | Views | Local 8 | Local 10 | Worker2 8 | Worker2 10 |
| --- | --- | --- | --- | --- | --- | --- |
| bool | float16 | 13 | 1.00× | 1.00× | 1.00× | 1.00× |
| int8 | float16 | 13 | 1.00× | 0.98× | 1.00× | 1.01× |
| uint8 | float16 | 13 | 1.00× | 0.99× | 1.01× | 1.00× |
| int16 | float32 | 13 | 1.01× | 0.99× | 1.06× | 0.95× |
| uint16 | float32 | 13 | 1.00× | 0.99× | 0.92× | 1.00× |
| int32 | float64 | 13 | 1.00× | 1.01× | 0.99× | 1.00× |
| uint32 | float64 | 13 | 1.00× | 1.00× | 0.99× | 1.00× |
| int64 | float64 | 13 | 1.00× | 1.00× | 1.00× | 1.00× |
| uint64 | float64 | 13 | 1.01× | 1.00× | 1.00× | 1.00× |
| float16 | float16 | 13 | 0.99× | 1.00× | 1.01× | 1.00× |
| float32 | float32 | 13 | 1.00× | 0.98× | 1.00× | 1.02× |
| float64 | float64 | 13 | 1.53× | 1.53× | 2.32× | 2.37× |
| complex128 | complex128 | 13 | 1.01× | 1.00× | 1.00× | 1.00× |
| char | float32 | 13 | 1.02× | 1.00× | 1.12× | 1.02× |
| decimal | decimal | 12 | proxy | proxy | proxy | proxy |

**Follow-up for slow measurements.** A loss was flagged if best speedup, both order-specific speedups and median paired speedup were all below 0.95×. The following cases triggered that test in the parallel sweep or first serial follow-up. Final repeat columns keep the two orders separate. The baseline control compares two independent processes using identical old assemblies.

| Machine and runtime | Input | Flagged speedup | Last repeat, best | Forward / reverse | Median | Baseline control, best |
| --- | --- | --- | --- | --- | --- | --- |
| Local 10 | int16 unaligned, ID 84 | 0.93× | 1.00× | 1.17× / 1.00× | 1.04× | 1.00× |
| Local 10 | float64 special values, step, ID 472 | 0.93× | 1.00× | 0.97× / 1.02× | 0.97× | 1.01× |
| Worker2 8 | uint16 C, ID 97 | 0.71× | 0.97× | 1.39× / 0.69× | 1.09× | 0.98× |
| Worker2 8 | uint16 cleared alignment, ID 105 | 0.69× | 0.94× | 1.36× / 0.69× | 0.81× | 1.00× |
| Worker2 10 | int16 reverse, ID 80 | 0.53× | 1.00× | 1.00× / 1.00× | 1.00× | 0.99× |

None met the same criterion in the final repeat. The uint16 results are particularly noisy. ID 105 still had a 0.94× best-time ratio in one repeat, with the two orders pointing in opposite directions. In the baseline-only control one order measured 0.70×. For ID 80 even the baseline-only reverse run measured 0.53×. These integer kernels are unchanged. The evidence does not resolve a small speed difference on those cases.

## Implementation and decisions

| Stage | Evidence and decision |
| --- | --- |
| Reproduce | Freeze the [previous survey](journey5-refresh-15.md) branch at `94dda19a`. Inspect NumPy's ufunc generator and `loops_umath_fp.dispatch.c.src` for the scalar and vector routes. Reproduce the twelve original input hashes, including float64 10M `6ab75aabf525d0ac`. |
| Prototype | Use an independent high-precision reference to study the two hosts. A pilot applying a derivative to the whole function counted part of the upper-interval correction twice. Holding the reduced square fixed corrected the rounding. Retain the failing inputs as fixtures. |
| First integration | `1e618517` accelerated mixed values but an unsuitable strided input could continue paying gather costs. The deliberately difficult rounding cases fell to 0.58–0.71× on worker2. |
| First-block fallback | `770bcd44` lets the iterator take over when at least 24 of the first 32 lanes require scalar repair. Worker2's hard cases stayed near 0.90× with AVX-512, compared with about 0.99× when disabled. |
| Width selection | `490c7e6b` checks the first block at 256 bits before entering a separate wide loop. Isolated hard-rounding cases returned to 0.96–1.04× across both hosts and runtimes. No CPU frequency cause is assumed from this comparison. |
| Verify and integrate | Complete. Timings, stress tests, unit tests and the differential gates used the same final DLLs. |

[The kernel](../../src/NumSharp.Core/Backends/Kernels/DoubleAsin.cs) requires AVX2, FMA, a supported Windows or Linux x64 runtime and five matching scalar rounding probes. It operates on a fresh, disjoint destination. It preserves the existing repeated-value check. The first 32 values must include a mix of magnitudes below and above 0.5 with few exceptional inputs. Predictable scalar inputs can be cheaper. Linux uses AVX-512 when available after this initial decision.

For magnitudes from 0.5 to 1 the kernel uses the half-angle identity. On both halves it evaluates a polynomial on a reduced square in [0, 0.25] and tracks low terms from the arithmetic. Windows checks both ends of an error interval around the final addition. Linux checks distance to a rounding midpoint. Uncertain lanes, tiny magnitudes, domain errors, NaNs, infinities, endpoints and tails go through `Math.Asin`. The thresholds are empirically validated for the measured libraries. The stress tests do not prove every binary64 argument on every future libm.

[DefaultEngine](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.UnaryOp.cs) keeps the ordinary small-array and repeated-input paths. The dense optimization starts at 512 elements. Eligible 1D and 2D views with at least 512 elements and a last axis of at least 64 elements use the existing 512-element gather buffer. Scalar, masked and supplied-output calls retain their original execution paths. Tests cover aliases and negative-stride outputs.

## Numerical results

- Each host and runtime validated 625 cases, including 610 arcsin inputs and 15 adjacent controls. All results matched the baseline in bytes, dtype, shape, flags and strides. Independent NumPy comparison checked logical inputs, output types, flags, significant strides, signed zeros, special-value classes and finite components. The raw case file retains both verdicts.
- In 21,502,891 float64 arcsin outputs per host and runtime, Windows matched NumPy 2.5.4 bit for bit. Local NumPy 2.4.2 produced the same comparison results. On worker2, 1,569,183 finite outputs differed by **one ULP**, and 684,570 nonfinite encodings differed from NumPy. Nonfinite classifications and zero signs agreed. In the 10M benchmark, 840,889 values differed by one ULP and none differed by more. All of those differences were present in the baseline. NumPy can dispatch to a different vector math library on Linux.
- The other comparable loops stayed within the probe's four-ULP limit. The 13 numerical misses per host and runtime were pre-existing Decimal-versus-float64 proxy differences. They contribute no timing claim. The managed Decimal extension kept its own bytes and dtype, including in the odd-address test.
- Each runtime checked 201,326,592 inputs against `Math.Asin` per enabled width, including a 16,777,216-input public-API subset. Windows tested AVX2 and worker2 tested both AVX2 and AVX-512. There were zero bit differences. These inputs include near-endpoint values, neighboring representations around interval cuts, full significands and both signs.

## Test gates

| Gate | .NET 8 | .NET 10 |
| --- | --- | --- |
| Local CI-filtered units | 24,652 passed, 9 skipped | 24,658 passed, 9 skipped |
| Local FuzzMatrix | 288 passed | 288 passed |
| Worker2 FuzzMatrix per CPU mode | 254 passed, 34 skipped | 254 passed, 34 skipped |
| Focused guard pages per mode and host | 62 unit and 11 oracle tests passed | 62 unit and 11 oracle tests passed |

**Zero failures.** The CI unit filter excluded OpenBugs and HighMemory. Both new [oracle tests](../../test/NumSharp.Tests.Oracle/Fuzz/ArcsinOracleTests.cs) passed on each runtime and host. All 286 existing worker2 verdicts matched the [previous ledger](journey5-refresh-15-oracle.csv) by name in every mode. The 34 skips include the general Unary and BroadcastUnary_NumPy tiers. The new tests and the independent numerical campaign ran on Linux. The [unit tests](../../test/NumSharp.Tests/Math/DoubleAsinTests.cs) cover signed values, rounding cuts, an exceptional second block, scalar and gathered tails, dtype promotion, odd addresses, read-only input, aliased output and masked negative strides.

Windows guard runs used the default configuration, no AVX, no hardware intrinsics and the FMA-disable request. Worker2 additionally exercised disabled AVX-512 and preferred 512-bit width. Full worker2 FuzzMatrix runs used default, no AVX, no hardware intrinsics, no AVX-512 and preferred 512-bit width. The test binaries loaded the same engine hashes as the timed runs.

## Measurement contract

Windows used an i9-13900K with .NET 8.0.34 / 10.0.1. Worker2 used a Xeon Platinum 8269CY in CT 905 with .NET 8.0.34 / 10.0.15. Both used the default managed engine and NumPy 2.5.4. The local supplemental reference was NumPy 2.4.2. The 10M official int32 control casts a unit-interval stream to integers and consists of zeros. The separate full-width integer cases use arbitrary input bits.

Each runtime used the same signed probe on both sides, with frozen Release engines. Both implementations checked the same fixture before timing. A changed result or output layout suppressed timing. Inputs and reference generation, JIT, calibration and warmup were excluded. Tiered compilation and ReadyToRun were disabled. Native math libraries were restricted to one thread.

The original workload used nine interleaved rounds of about 10 ms per side per order. The control sweep used seven rounds of about 4 ms and split work over disjoint CPU sets. Separate repeats used thirteen rounds targeting 15 ms. In each comparison both engines and NumPy shared the same CPU pins. The reverse pass rotated pins and reversed launch and input order. Windows used two logical P-core CPUs per pair. Worker2 pinned each comparison to one physical core after a 60-second quiet window. Across the final worker2 measurements and their additional controls, the monitor excluded 99 of 15,388 rounds. Any affected participant disqualified the entire round. Every retained measurement has at least three valid rounds per order.

The case ledger gives best valid nanoseconds per call over both orders, forward and reverse speedups and the median of within-round speedups. `sweep_` denotes additional measurements of the official cases in the parallel sweep. `solo_`, `extra_` and `control_` are serial repeats. `null_`, `aa_` and `null2_` compare the baseline against itself. `no512_` and `scalar_` hold forced CPU controls. These are warm timings and do not include startup.

| .NET | Baseline NumSharp.dll SHA-256 | Final NumSharp.dll SHA-256 |
| --- | --- | --- |
| 8 | `6c7a582c423871bbd2bf42add3b7cf5caca17f3526dd567558235b72e6fb490e` | `8bb753b7545b8e10bd98501bb4047cb057dd5cbdf9833e0bb992d3ce2d517cb8` |
| 10 | `a706b9bbb01d2a059a207d6e49ccac2b05fcfffdbc609f604b17722f40ce8880` | `eff56ddca590549c5c1801fab750377a356aded6f184337850a3771423d5a35f` |

The baseline was built at `60fb3478` and has the same library source as `94dda19a`. The local evidence archive `outputs/asin/journey5-490c7e6b.zip` includes the engines, stress source, assembly listings, raw observations, host monitor logs and oracle result files with a SHA-256 manifest.
