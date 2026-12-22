# Tensor products and broadcast arithmetic on worker2

**22 December 2026.** Both groups exceed NumPy on both machines and both runtimes. Worker2 float64 broadcast arithmetic crossed 1× on .NET 8 and 10. Float64 tensor products still trail NumPy on both hosts. The fast integer cases lift the overall #9 result.

This is the second part of the [top-15 update](worker2-priority-gaps.md). It keeps all 50 tensor product and 29 broadcast arithmetic cases. The baseline is the Fourier, powers and roots build at `74f968d6`. The candidate is `bf91a203`. Follow the [replay instructions](../../benchmark/layout/groups/README.md#tensor-products-and-broadcast-arithmetic) to reconstruct the inputs and weights.

## Paired performance

The [paired runs](worker2-priority-products-paired.csv) use the same inputs, probe and NumPy timings on both sides of each comparison. Before and after are geometric means of NPY/NS. Speedup compares NumSharp with its previous build.

| Group | .NET | Worker2 before | Worker2 after | Speedup | Windows before | Windows after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #9 Tensor products | 8 | 0.961× | 1.718× | 1.787× | 1.175× | 1.896× | 1.614× |
| #9 Tensor products | 10 | 0.981× | 1.735× | 1.768× | 1.153× | 1.962× | 1.701× |
| #15 Broadcast arithmetic | 8 | 1.041× | 1.426× | 1.371× | 2.170× | 2.840× | 1.309× |
| #15 Broadcast arithmetic | 10 | 1.053× | 1.455× | 1.382× | 2.314× | 2.312× | 0.999× |

### Ranked dtypes

| Group | Dtype | Worker2 .NET 8 | Worker2 .NET 10 | Windows .NET 8 | Windows .NET 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #9 Tensor products | float64 | 0.597× → 0.758× | 0.605× → 0.824× | 0.751× → 0.789× | 0.711× → 0.828× |
| #9 Tensor products | int32 | 1.547× → 3.892× | 1.591× → 3.657× | 1.837× → 4.554× | 1.870× → 4.651× |
| #15 Broadcast arithmetic | float64 | 0.899× → 1.584× | 0.863× → 1.569× | 1.818× → 2.972× | 2.022× → 1.996× |
| #15 Broadcast arithmetic | int32 | 1.205× → 1.285× | 1.284× → 1.349× | 2.589× → 2.715× | 2.649× → 2.678× |

### Independent .NET 10 replay

These [original benchmark classes](worker2-priority-products-replay.csv) used two fresh process orders. They also checked the NumPy fixtures and original output signatures.

| Group | Worker2 before | Worker2 after | Speedup | Windows before | Windows after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #9 Tensor products | 0.970× | 1.740× | 1.793× | 1.188× | 1.900× | 1.599× |
| #15 Broadcast arithmetic | 1.080× | 1.503× | 1.392× | 2.123× | 2.749× | 1.295× |

## What changed

The [integer product loop](../../src/NumSharp.Core/Backends/Default/Math/BLAS/Default.MatMul.Strided.cs) reads a row of the right operand in parallel when its last stride is one. Adjacent output columns are independent. The accumulation order and wraparound are unchanged. Signed and unsigned 16-bit and 32-bit inputs and Char use the low product bits for each lane. Short tails and other types retain the existing paths.

The [double product kernel](../../src/NumSharp.Core/Backends/Kernels/SimdMatMul.Double.cs) packs selected dense panels. An AVX-512 register holds all eight columns of an 8×8 tile. Each lane follows the original FMA order. The smaller products use complete tiles only. Partial blocks keep their old logic and a range check excludes nonfinite or extreme inputs. The default engine still runs on a single thread.

[Broadcast addition and multiplication](../../src/NumSharp.Core/Backends/Default/Math/DefaultEngine.BinaryOp.cs) can use the existing single reusable slot for a large, fresh float64 output. This includes the promoted output of an int32 matrix multiplied by a double literal. Both kernels fill every element. The allocation still obeys the slot's size, memory pressure and ownership checks. Using `out=` or `where=` preserves its separate write-back rules.

### Representative worker2 .NET 10 calls

All rows use the original 10M tier. The benchmark caps the matrix sides. Times are milliseconds per call.

| Operation | Dtype | Actual size | Previous | Candidate | NumPy | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| matmul | int32 | 384×384 | 36.517 | 7.753 | 57.868 | 4.71× |
| matmul | float64 | 384×384 | 3.185 | 2.692 | 2.004 | 1.18× |
| matrix_power(a, 3) | float64 | 128×128 | 0.795 | 0.219 | 0.190 | 3.63× |
| matrix + row | float64 | 3162×3162 | 41.162 | 12.973 | 24.860 | 3.17× |
| matrix × column | float64 | 3162×3162 | 40.275 | 12.986 | 25.116 | 3.10× |
| matrix × 2.0 | int32 | 3162×3162 | 45.295 | 12.210 | 19.965 | 3.71× |

Buffer reuse depends on the sequence of allocations. Windows .NET 10 broadcast throughput was flat in the matched probe (0.999×), with float64 at 0.987×. The original benchmark classes gained 1.295× overall. Windows .NET 8 had a 0.997× forward comparison and a 1.335× reverse comparison. Worker2 showed a gain in both orders on both runtimes.

## Dtypes and array state

The [check ledger](worker2-priority-products-checks.csv) covers 1,642 comparisons on each host and runtime. It includes all 15 dtypes, C and Fortran order, offset, transpose, step, reverse, read-only and broadcast views, cleared alignment flags and byte-misaligned storage except Decimal. Matrix tests include zero dimensions, vector edges, full-width integers, signed zero, nonfinite and extreme values, tile boundaries and partial panels. The largest official tiers are checked separately before timing. The [unit tests](../../test/NumSharp.Tests/LinearAlgebra/ProductTileTests.cs) also exercise strided destinations, row broadcasts, signed overflow, a dirty reusable buffer and a live view.

All four runs kept the previous result bytes, dtype, shape, flags and strides. Each had 1,580 exact NumPy matches, 15 ULP comparisons and 27 tolerance comparisons. The remaining 20 are pre-existing signed-zero differences for Decimal's float64 proxy. Local NumPy 2.4.2 and 2.5.4 agreed on the verdicts. All 316 paired timing rows passed numerical checks. The product tolerance for accumulated rounding is unchanged. The original and candidate output hashes must also match.

| Release engine SHA-256 | .NET 8 | .NET 10 |
| --- | --- | --- |
| Previous | `4bd4858fd13676fa9b3976b52b6be37ea27a7b0355344a5878a7b3703ab0360c` | `013d6c6f9921ea9067b9b2ffa91d95cf5344d4709c660999a13bc5b5e09090b5` |
| Candidate | `0b18bd05cfa846c0a5227e50b085e59fc441b6019c58aac07facf205b98fc955` | `a135ff556a0a5c701264d83c65d8e46fac1e9021503095c9ab97be0670f136b9` |

## Repeatability and verification

Of 547 additional [layout cases](worker2-priority-products-sweep.csv) per host and runtime, 543 timed successfully. Four Decimal cases differed on the sign of zero. The geometric mean across matched matmul cases improved by 1.58–1.66×. The small broadcast controls were within 0.3% of baseline in the best-time comparison. These small outputs do not exercise the large buffer slot.

| Host | Runtime | Operation | Matched | Best speedup | Median speedup | Losses >5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| worker2 | 8 | matmul | 339 | 1.652× | 1.641× | 2 |
| worker2 | 8 | add | 102 | 1.000× | 0.996× | 0 |
| worker2 | 8 | multiply | 102 | 0.999× | 0.999× | 0 |
| worker2 | 10 | matmul | 339 | 1.584× | 1.573× | 0 |
| worker2 | 10 | add | 102 | 0.998× | 0.996× | 0 |
| worker2 | 10 | multiply | 102 | 0.999× | 1.002× | 0 |
| local | 8 | matmul | 339 | 1.648× | 1.642× | 6 |
| local | 8 | add | 102 | 0.999× | 0.991× | 1 |
| local | 8 | multiply | 102 | 1.001× | 0.994× | 0 |
| local | 10 | matmul | 339 | 1.661× | 1.651× | 3 |
| local | 10 | add | 102 | 0.997× | 0.964× | 0 |
| local | 10 | multiply | 102 | 0.997× | 0.962× | 0 |

The [measurement protocol](worker2-priority-gaps.md#measurement) is the same as the first part. Worker2 rejected rounds with monitor flags. The layout sweep required 65 replacement orders after a period of contention. No ranked product or broadcast timing needed a replacement. A loss flag requires previous/candidate below 0.95× for best times, both orders and the median. The [independent checks](worker2-priority-products-recheck.csv) retained the initial observations.

- The only ranked flag was a 316×316 float64 `vecmat` on worker2 .NET 8. Its first comparison was 0.934×. On repeat, forward was 1.043×, reverse 0.746× and median 0.919×. The result remains sensitive to execution order.
- Both worker2 layout flags involved existing float32 matrix paths. Neither repeated in both orders. Windows had three uint8 flags on .NET 10, plus six reversed float64 cases and one Decimal case on .NET 8. Three reversed cases remained slow on the first repeat. A second repeat of the six reversed cases produced 0.987–1.016×, with 0.990–1.007× when using the same binary on both sides. Reversed inputs fail the new dense eligibility test.
- The Windows CI-filtered suites passed 24,681 tests on .NET 8 and 24,687 on .NET 10 with nine skips each after staging the test fixture. The 298-test local oracle passed on each runtime. The [combined final oracle](worker2-priority-roots.md#final-validation) includes this change and the separate cube-root follow-up. The [oracle test for products](../../test/NumSharp.Tests.Oracle/Fuzz/ProductTileOracleTests.cs) checks overflow and partial columns.
