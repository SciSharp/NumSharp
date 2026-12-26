# NumSharp expression graphs on worker1

26 December 2026 · `journey5` at `f9843ff4` · .NET 10 Release · CPU

**NDExpr recorded the lowest warm time on 12 of 12 training cases.** Compared with the fastest of JAX JIT, eager PyTorch and compiled PyTorch on each case, the geometric mean advantage was 2.35× using minimum windows and 2.24× using medians (12 of 12 lower). This small benchmark covers a single squared-error loss, repeated at three sizes and two precisions with either a gradient or an SGD update.

**Forward performance depends on the formula.** NDExpr beat NumPy in 36 of 42 cases, with a geometric mean of 1.89×. Across the six formulas without tanh the result was 4.09× against NumPy (36 of 36 lower). Against the fastest of all six external engines in each fully matched forward case, NDExpr led in 25 of 36. The large tanh gap pulled the geometric mean down to 0.59×, so NDExpr took 1.68× as long as the fastest peer by that measure. Excluding tanh, the ratio was 1.40× in favor of NDExpr. Both fastest-peer comparisons omit mean squared error because NumExpr has no matching reduction.

**The timings are provisional.** This shared host failed the dedicated run's quiet check. The clock was unlocked and the paired interference judge was inactive. Treat small differences as unresolved. The measurements cover CPU graph execution only.

## What to prioritize

1. **Optimize tanh on CPUs without hardware FMA.** For 10 million float32 elements, `tanh(x × y − z)` took 5.47 s with NDExpr, 142.6 ms with NumPy and 29.2 ms with JAX. At float64 the same graph took 29.47 s with NDExpr, 317 ms with NumPy and 232 ms with JAX. The host lacks AVX2 and FMA. A separate JIT trace on 1,000 elements showed six scalar fused multiply-add calls for float32 and sixteen for float64. See the [vector dispatch](../../../src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.Unary.cs) and [precision-preserving scalar code](../../../src/NumSharp.Core/Utilities/NDFloatMath.cs). Retain the numerical checks when optimizing this path.
2. **Investigate the polynomial at intermediate sizes.** At 100,000 float64 elements, NDExpr took 0.348 ms versus 0.191 ms for Numba and 0.203 ms for JAX. At 10 million elements, NDExpr led both. Measure those sizes separately.
3. **Confirm the training lead under controlled conditions.** At 10 million float32 elements, loss and gradient took 28.5 ms for NDExpr, 38.1 ms for JAX and 49.8 ms for compiled PyTorch. Repeat on quiet worker1 cores and on a CPU with AVX2 and FMA before generalizing.

## Warm execution by framework

Each cell gives the geometric mean of **peer time divided by NDExpr time**, followed by the number of lower NDExpr times over the number of included comparisons. A ratio above 1 favors NDExpr. A dash indicates that the suite has no matching case.

| Peer | Forward | Loss + gradient | SGD step |
|---|---:|---:|---:|
| NumPy | 1.89× (36/42) | — | — |
| NumExpr | 2.18× (28/34) | — | — |
| Numba | 1.07× (30/42) | — | — |
| JAX JIT | 1.18× (31/40) | 2.61× (6/6) | 2.20× (6/6) |
| PyTorch eager | 2.55× (30/36) | 7.26× (4/4) | 9.44× (4/4) |
| PyTorch compiled | 1.24× (24/31) | 2.75× (5/5) | 2.63× (5/5) |
| NumSharp eager | 2.80× (42/42) | — | — |

The forward set has seven formulas. The two differentiation tracks use one vector of weights and the loss `0.5 × sum((x × w − z)²)`. One returns the loss and the gradient with respect to the weights. The other returns the loss and new weights after one step of size 0.125. Each evaluation starts from the same weights. NumPy supplies the analytic check for both training tracks.

### Effect of tanh

Splitting the same forward data by formula shows how much the activation affects the full result. The other six are affine, ratio, shared subexpression, Horner polynomial, conditional selection and mean squared error. NumExpr participates in five of those six.

| Peer | Other forward formulas | tanh(x × y − z) | All forward |
|---|---:|---:|---:|
| NumPy | 4.09× (36/36) | 0.0187× (0/6) | 1.89× (36/42) |
| NumExpr | 5.77× (28/28) | 0.0235× (0/6) | 2.18× (28/34) |
| Numba | 2.10× (30/36) | 0.0186× (0/6) | 1.07× (30/42) |
| JAX JIT | 2.68× (31/34) | 0.0112× (0/6) | 1.18× (31/40) |
| PyTorch eager | 7.07× (30/30) | 0.0155× (0/6) | 2.55× (30/36) |
| PyTorch compiled | 3.09× (24/25) | 0.0281× (0/6) | 1.24× (24/31) |
| NumSharp eager | 3.20× (36/36) | 1.26× (6/6) | 2.80× (42/42) |

### Training times in milliseconds

Each entry is the best retained warm time per call. A dagger marks a peer comparison filtered from the summary above.

| Result | Dtype | Elements | NDExpr | JAX JIT | PyTorch eager | PyTorch compiled |
|---|---|---:|---:|---:|---:|---:|
| Loss + gradient | float32 | 1,000 | 0.00427 | 0.03785 | 0.48750† | 0.10823† |
| Loss + gradient | float32 | 100,000 | 0.18109 | 0.30165 | 1.213 | 0.38584 |
| Loss + gradient | float32 | 10,000,000 | 28.476 | 38.069 | 213.415 | 49.791 |
| Loss + gradient | float64 | 1,000 | 0.00556 | 0.03555 | 0.43002† | 0.09447 |
| Loss + gradient | float64 | 100,000 | 0.24106 | 0.42927 | 1.741 | 0.33845 |
| Loss + gradient | float64 | 10,000,000 | 54.718 | 77.566 | 419.809 | 97.079 |
| SGD step | float32 | 1,000 | 0.00475 | 0.03683 | 0.52860† | 0.10386† |
| SGD step | float32 | 100,000 | 0.14346 | 0.29048 | 1.463 | 0.42020 |
| SGD step | float32 | 10,000,000 | 28.404 | 36.915 | 270.794 | 53.798 |
| SGD step | float64 | 1,000 | 0.01047 | 0.03461 | 0.45574† | 0.09516 |
| SGD step | float64 | 100,000 | 0.25300 | 0.33830 | 2.147 | 0.40067 |
| SGD step | float64 | 10,000,000 | 56.141 | 70.522 | 539.758 | 88.881 |

### Sensitivity to the timing window

The median uses the same set of comparisons as the minimum in each column. Three of the 297 included pairwise comparisons changed their ordering.

| Peer | Forward best | Forward median | Training best | Training median |
|---|---:|---:|---:|---:|
| NumPy | 1.89× (36/42) | 1.89× (36/42) | — | — |
| NumExpr | 2.18× (28/34) | 2.24× (28/34) | — | — |
| Numba | 1.07× (30/42) | 1.07× (29/42) | — | — |
| JAX JIT | 1.18× (31/40) | 1.26× (33/40) | 2.40× (12/12) | 2.34× (12/12) |
| PyTorch eager | 2.55× (30/36) | 2.53× (30/36) | 8.28× (8/8) | 7.70× (8/8) |
| PyTorch compiled | 1.24× (24/31) | 1.32× (24/31) | 2.69× (10/10) | 2.84× (10/10) |
| NumSharp eager | 2.80× (42/42) | 2.81× (42/42) | — | — |

### Forward performance by array size

| Peer | 1,000 elements | 100,000 elements | 10,000,000 elements |
|---|---:|---:|---:|
| NumPy | 2.16× (12/14) | 1.89× (12/14) | 1.66× (12/14) |
| NumExpr | 4.67× (8/10) | 1.98× (10/12) | 1.28× (10/12) |
| Numba | 0.91× (10/14) | 1.00× (9/14) | 1.35× (11/14) |
| JAX JIT | 4.24× (10/12) | 0.70× (9/14) | 0.66× (12/14) |
| PyTorch eager | 3.02× (8/10) | 2.26× (12/14) | 2.55× (10/12) |
| PyTorch compiled | 0.47× (1/3) | 1.59× (12/14) | 1.20× (11/14) |
| NumSharp eager | 2.10× (14/14) | 2.44× (14/14) | 4.28× (14/14) |

### Forward performance by formula

| Formula | NumPy | NumExpr | Numba | JAX JIT | PyTorch eager | PyTorch compiled | NumSharp eager |
|---|---:|---:|---:|---:|---:|---:|---:|
| Affine | 1.48× (6/6) | 3.60× (6/6) | 1.54× (6/6) | 3.20× (6/6) | 4.24× (6/6) | 2.13× (4/4) | 1.58× (6/6) |
| Ratio | 3.08× (6/6) | 6.10× (6/6) | 1.51× (6/6) | 3.00× (5/6) | 5.75× (6/6) | 3.62× (4/4) | 2.56× (6/6) |
| Shared square | 4.18× (6/6) | 5.68× (5/5) | 4.55× (6/6) | 2.86× (6/6) | 9.72× (6/6) | 3.01× (4/4) | 4.37× (6/6) |
| Horner polynomial | 6.88× (6/6) | 7.24× (6/6) | 0.93× (2/6) | 1.86× (4/6) | 8.50× (2/2) | 3.85× (5/5) | 5.39× (6/6) |
| Selection | 6.25× (6/6) | 7.35× (5/5) | 6.59× (6/6) | 2.35× (5/5) | 9.61× (5/5) | 5.35× (4/4) | 3.65× (6/6) |
| Mean squared error | 5.69× (6/6) | — | 1.35× (4/6) | 3.12× (5/5) | 7.80× (5/5) | 1.71× (3/4) | 3.10× (6/6) |
| tanh | 0.0187× (0/6) | 0.0235× (0/6) | 0.0186× (0/6) | 0.0112× (0/6) | 0.0155× (0/6) | 0.0281× (0/6) | 1.26× (6/6) |

## First call and restart

A one-off expression can favor an eager library. The first float32 affine graph at 1,000 elements took 155 ms for NDExpr setup and first use, versus 0.020 ms in NumPy. Warm times were 1.99 µs and 3.27 µs respectively. This is one initialization example. Worker imports and process startup are outside these values.

The original compiled PyTorch worker reached its specialization limit on the ninth training variant. The runner retained all 42 completed cases and resumed with fresh workers for the last 12, beginning at the float64 100,000-element gradient. The checkpoint was verified unchanged. All timing windows used the same unmodified benchmark source. A follow-up harness fix gives the two training functions separate code objects so each needs only six specializations. A single PyTorch Inductor process then replayed all 12 training variants successfully. Both NDExpr and compiled PyTorch reproduced all recorded output digests. Setup times immediately after a restart can reflect initialization.

## What was measured

The Release build at `f9843ff4` ran on the worker1 Intel(R) Xeon(R) CPU E5-2690 v2 under Linux with .NET 10.0.15 and Python 3.13.5. The peers were NumPy 2.5.4, NumExpr 2.14.2, Numba 0.68.1, JAX JIT 0.6.2, PyTorch eager 2.16.0+cpu, PyTorch compiled 2.16.0+cpu. All eight worker processes used the same two logical CPUs, 11 and 18, on distinct physical cores. Turbo remained enabled. Before the run the dedicated measurement check recorded 44.6% utilization across the benchmark CPUs and their siblings. Its limit is 2%. These development timings carry no paired confidence intervals or monitored wins.

The matrix covers 1,000, 100,000 and 10,000,000 contiguous values in float32 and float64. The graph is built once and reused. Each peer receives the same seeded input files. Input digests, output shapes, dtypes, finiteness and every result element are checked before warm-up. The reference is NumPy, with analytic derivatives for the training rows. Graph construction, input conversion and file I/O are outside the warm windows. Returned array allocation and disposal are included. Each worker process persists, so first-call measurements can reuse earlier compilation.

The runner rotates engine order, collects nine warm windows per engine (three when a pilot exceeds one second), and removes outliers using two-sided 1.5 IQR fences for four or more samples. The minimum retained time per call is the primary measure. The geometric means give equal weight to each included case. Denominators vary because NumExpr lacks the mean reduction and only autodiff frameworks enter the two training tracks. The harness also excludes pairs below 1 µs on either side (0 here) and apparent NDExpr speedups over 20× (27 here). The [timing data](windows.csv) includes those observations and labels each exclusion. Comparisons near 1× warrant a repeat on a quiet host.

## Reproduction

Use the [graph suite](../../../benchmark/graph/README.md) with the matching CPU wheels and compiler environment. This command uses the same affinity and avoids changing the shared host clock.

```sh
NUMSHARP_BENCHMARK_AFFINITY=0x40800 NUMSHARP_BENCHMARK_LOCK_CLOCK=0 DOTNET_PROCESSOR_COUNT=2 \
  nice -n 6 taskset -c 11,18 python benchmark/run_benchmark.py graph --depth measure \
  --cases affine ratio shared horner select mse gradient sgd activation --dtypes f32,f64 \
  --sizes 1000 100000 10000000 --peers numexpr numba jax torch torch-compile \
  --output benchmark/results/graph-f9843ff4-replay
```

The recorded run reused verified Release binaries with `--skip-build`. The command above includes the build for a fresh checkout. NumSharp.dll SHA-256 was `5b0c111bb6e32f6e0953f0ac48906bb2bdf0d648403085d07de9e37b5c7c362c`. GraphBench.dll SHA-256 was `7588fa3d9c6c3e14a5f32af7fe7fe5d2bf72020bb2f3dd54c807e78ae80c6d74`.
