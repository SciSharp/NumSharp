# NDExpr before and after on worker1

26 December 2026 · Linux x64 · .NET 10 Release · [Timing windows](windows.csv) · [Comparison script](before_after.py)

Worker1 ran two frozen builds of NumSharp from `journey5`. The baseline was `a2e5f120`, including the public graph API refactor. The candidate was `a2626b1d`. The same candidate benchmark executable loaded each library in its own process. This lets the baseline run all five new backpropagation workloads. The subsequent `5702ebff` change qualifies a test fixture's random generator and leaves both binaries unchanged.

**On 100,000 elements**, the tanh activation improved by 18.4× in float32 and 37.4× in float64. The nine-stage Horner graph improved by 2.19× and 2.58×. The two-layer network's loss and gradients improved by 10.9× and 26.5× at that tier. Each of these gains persisted when the build order was reversed.

**These are shared-host development measurements.** The dedicated quiet check measured 35.5% activity on the benchmark CPUs and their siblings, above the 2% limit. Clocks were left unlocked. Small margins, especially at the 1K and 10M tiers, need a quiet rerun.

## What changed

- **Tanh without hardware FMA.** The float32 path widens the product and handles ambiguous rounding with the original fused operation. The float64 path bounds the error in ordinary Horner steps and replays ambiguous steps with fused arithmetic. On 10M float64 values, `tanh(x × y − z)` fell from 29.05 seconds to 772 ms. JAX still led at 218 ms. See [TanhSoftware](../../../src/NumSharp.Core/Utilities/NDFloatMath.TanhSoftware.cs).
- **Arithmetic chains on AVX without AVX2.** Eligible contiguous NDExpr trees can use 256-bit floating-point instructions. Long, narrow chains run independent vectors together. The original path handles NaNs before stores and processes tails. At 100K, NDExpr, Numba and JAX took 0.075, 0.115 and 0.174 ms for float32 Horner and 0.144, 0.178 and 0.196 ms for float64. At 10M float64 the best window improved by 10%, while the median regressed by 7% in the primary run. See [AvxArithmetic](../../../src/NumSharp.Core/Backends/Iterators/NDExpr.AvxArithmetic.cs).
- **Backpropagation.** The [expanded graph suite](../../../benchmark/graph/README.md) checks a matrix product, a two-layer network, a softmax vector-Jacobian product, cross-entropy and an Adam update alongside the existing loss-gradient and SGD cases. The biggest remaining gaps were float32 softmax and cross-entropy. They took 74.8 and 90.6 ms at 100K, compared with 0.71 and 0.74 ms in JAX. Profile the float32 exponential and log paths on this host next.

## Focus cases

Gain is baseline time divided by candidate time. Higher than 1 means the candidate ran faster. The first two time columns use the best retained window in milliseconds per call. The median uses the same raw windows. The reverse run starts the candidate first and omits the competing frameworks. A dash indicates no reverse run.

| Graph | Dtype | Tier | Before (ms) | After (ms) | Gain | Median gain | Reversed gain |
|---|---|---:|---:|---:|---:|---:|---:|
| activation | float32 | 1,000 | 0.46164 | 0.027561 | 16.75× | 15.31× | 21.68× |
| activation | float32 | 100,000 | 45.931 | 2.4975 | 18.39× | 21.60× | 16.82× |
| activation | float32 | 10,000,000 | 7260.4 | 314.99 | 23.05× | 22.92× | — |
| activation | float64 | 1,000 | 2.8461 | 0.077326 | 36.81× | 32.56× | 30.57× |
| activation | float64 | 100,000 | 292.02 | 7.8104 | 37.39× | 37.38× | 37.75× |
| activation | float64 | 10,000,000 | 29054 | 771.99 | 37.63× | 29.39× | — |
| horner | float32 | 1,000 | 0.0028298 | 0.0026099 | 1.08× | 1.18× | 1.39× |
| horner | float32 | 100,000 | 0.16431 | 0.075131 | 2.19× | 2.05× | 2.30× |
| horner | float32 | 10,000,000 | 18.139 | 16.236 | 1.12× | 1.07× | 1.18× |
| horner | float64 | 1,000 | 0.0045973 | 0.0026561 | 1.73× | 1.37× | 1.85× |
| horner | float64 | 100,000 | 0.37087 | 0.14369 | 2.58× | 2.56× | 2.57× |
| horner | float64 | 10,000,000 | 36.548 | 33.323 | 1.10× | 0.93× | 1.15× |
| mlp | float32 | 1,000 | 0.24577 | 0.034602 | 7.10× | 4.76× | 5.15× |
| mlp | float32 | 100,000 | 8.3755 | 0.76776 | 10.91× | 10.51× | 7.79× |
| mlp | float32 | 10,000,000 | 830.21 | 77.043 | 10.78× | 10.77× | — |
| mlp | float64 | 1,000 | 0.47244 | 0.038013 | 12.43× | 12.44× | 12.66× |
| mlp | float64 | 100,000 | 43.71 | 1.6486 | 26.51× | 22.42× | 27.08× |
| mlp | float64 | 10,000,000 | 4511.2 | 182.06 | 24.78× | 20.78× | — |

## All workloads at 1K and 100K

The geometric means weight the four combinations of tier and precision equally. The 10M focus rows above are separate. The control workloads include changes on both sides of parity.

| Graph | Primary gain | Median gain | Reversed gain |
|---|---:|---:|---:|
| affine | 1.10× | 1.18× | 1.04× |
| ratio | 0.99× | 1.09× | 1.01× |
| shared | 1.05× | 1.10× | 0.93× |
| horner | 1.80× | 1.71× | 1.97× |
| select | 1.07× | 0.89× | 0.92× |
| mse | 0.99× | 0.91× | 1.13× |
| activation | 25.52× | 25.19× | 25.47× |
| gradient | 1.10× | 1.03× | 1.09× |
| sgd | 1.22× | 1.09× | 0.94× |
| matmul | 0.96× | 0.95× | 1.21× |
| mlp | 12.64× | 10.87× | 10.83× |
| softmax | 1.00× | 0.97× | 0.90× |
| cross_entropy | 1.02× | 1.00× | 0.91× |
| adam | 1.00× | 0.95× | 0.91× |

## Backpropagation at the 100K tier

These are best warm times in milliseconds. Each call returns the same quantities and starts with the same weights and optimizer state. The MLP has a tanh hidden layer and returns the loss and gradients of both sets of weights. Adam returns the loss, new weights and both updated moments.

| 100K tier | Dtype | Before (ms) | After (ms) | JAX JIT (ms) | PyTorch (ms) | Compiled PyTorch (ms) |
|---|---|---:|---:|---:|---:|---:|
| gradient | float32 | 0.18524 | 0.12263 | 0.32518 | 1.1958 | 0.34527 |
| gradient | float64 | 0.23005 | 0.22413 | 0.35318 | 1.7009 | 0.33457 |
| sgd | float32 | 0.20191 | 0.13146 | 0.24614 | 1.8485 | 0.40204 |
| sgd | float64 | 0.25259 | 0.22529 | 0.35706 | 2.4819 | 0.36565 |
| matmul | float32 | 0.40733 | 0.41618 | 0.34141 | 1.559 | 0.3574 |
| matmul | float64 | 0.52926 | 0.54071 | 0.27167 | 1.595 | 0.48071 |
| mlp | float32 | 8.3755 | 0.76776 | 0.30973 | 1.9745 | 0.52722 |
| mlp | float64 | 43.71 | 1.6486 | 0.56495 | 2.0802 | 0.69661 |
| softmax | float32 | 75.534 | 74.808 | 0.71351 | 5.5176 | 2.1479 |
| softmax | float64 | 1.4466 | 1.4455 | 0.9144 | 4.3824 | 2.8619 |
| cross_entropy | float32 | 90.65 | 90.601 | 0.74204 | 4.4323 | 1.6486 |
| cross_entropy | float64 | 1.1549 | 1.1397 | 0.77268 | 3.7142 | 1.8545 |
| adam | float32 | 0.44177 | 0.47336 | 0.5312 | 7.4923 | 1.4445 |
| adam | float64 | 1.2792 | 1.2702 | 1.4537 | 8.8706 | 2.0083 |

The dense cases use a batch of ⌈N/64⌉ examples and eight features. Every timed engine uses broadcast multiplication and summation with shared weights. NumPy matrix multiplication supplies the independent reference. The softmax and cross-entropy cases use ⌈N/8⌉ rows with eight logits. The vector cases use N elements.

## Validation

- The primary run covered 56 combinations at 1K and 100K, plus six focused combinations at 10M. Reverse runs covered the original 56 and the two 10M Horner cases. Both builds produced the same output digests in every comparison. Each worker checked the same seeded input bytes and every output before timing.
- All seven training workloads passed at three sizes and two precisions. The 42 cases included four engines and 408 checked output tensors. NumPy supplied independent analytic references.
- On both .NET 8 and .NET 10, 1,234 focused expression, math and threading tests passed and three platform-specific tests were skipped. Each runtime passed all 24 targeted guard-page tests in normal mode, with AVX disabled and with hardware intrinsics disabled. The Python benchmark suite had 142 passes and eight Windows or opt-in integration skips.
- Seven focused oracle tests passed per runtime. Seven Windows-specific tests were skipped. Separate Linux lab replays used the existing corpus reader on 44 stored tanh cases and 13,854 arithmetic expressions from the NumPy corpus.
- Additional before/after checks matched all 2,628 byte fingerprints across layouts, lengths and exceptional values, including 1,266,316 float32 and 1,200,748 float64 tanh inputs. The installed NumPy wheel on this AVX-only CPU can use a different scalar math routine from the pinned fixture generator. Both builds had the same maximum absolute differences from live NumPy on this sample, 5.96e−8 for float32 and 2.22e−16 for float64. NaN encodings also differed from live NumPy. The optimized code preserves the original NumSharp bytes.

## Reproduction

The host was an Intel Xeon E5-2690 v2 without AVX2 or hardware FMA. Versions were .NET 10.0.15, NumPy 2.5.4, NumExpr 2.14.2, Numba 0.68.1, JAX 0.6.2 and PyTorch 2.16.0+cpu. JAX used CPU JIT and compiled PyTorch used Inductor. All workers shared logical CPUs 11 and 18 on separate cores. The runner rotates worker order and uses nine warm windows, or three if any pilot exceeds one second. For four or more samples it applies two-sided Tukey filtering before computing the best and median. Setup, the first invocation, file I/O and validation are outside the warm measurements.

Build NumSharp.Core in a clean baseline checkout and GraphBench in the candidate checkout. Run from the candidate repository root with the script in this directory and the matched Python environment active. Use the appropriate affinity for your host.

```bash
export NUMSHARP_BENCHMARK_AFFINITY=0x40800 NUMSHARP_BENCHMARK_LOCK_CLOCK=0 DOTNET_PROCESSOR_COUNT=2
dotnet build benchmark/graph -c Release -p:GeneratePackageOnBuild=false
script=docs/plans/journey5-graph-optimizations/before_after.py
before=/path/to/baseline/src/NumSharp.Core/bin/Release/net10.0/NumSharp.dll
after=src/NumSharp.Core/bin/Release/net10.0/NumSharp.dll
args=(--before "$before" --after "$after")
run=(nice -n 8 taskset -c 11,18 python "$script")
"${run[@]}" "${args[@]}" --output benchmark/results/matrix --peers numpy numexpr numba jax torch torch-compile
"${run[@]}" "${args[@]}" --output benchmark/results/large --sizes 10000000 --cases horner mlp activation --peers numpy numba jax torch torch-compile
"${run[@]}" "${args[@]}" --output benchmark/results/reverse --reverse
"${run[@]}" "${args[@]}" --output benchmark/results/horner-reverse --sizes 10000000 --cases horner --reverse
```

| Measured Release binary | SHA-256 |
|---|---|
| Baseline NumSharp.dll | `b9f07741cc676e81e199b5dced67c8f9cd9ec87f0e19e4320c4c52ee57cb8561` |
| Candidate NumSharp.dll | `bd3371a0d28ade4b06d036b78a32f6e4033a04e724834dc431a8ffdbe6b584d9` |
| Shared GraphBench.dll | `0695f891f0dfa73f639aeb8351e4019ac0f96b8993934a438f450bd1ebc5d347` |
