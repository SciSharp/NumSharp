# Expression graph comparisons

Use this optional suite to compare what the public `NDExpr` and `np.evaluate` APIs execute on the CPU. It complements the existing [fusion tests](../fusion/) with shared inputs, full output checks, multiple expression shapes, external engines and a separate startup measurement.

## Development runner

Use Python with the checkout's pinned NumPy and a .NET 10 SDK. The first command requires no other Python packages. Run from the repository root.

```sh
python benchmark/run_benchmark.py graph --depth pass --sizes 1000
python benchmark/run_benchmark.py graph --depth light --dtypes f32 --cases shared horner
python benchmark/run_benchmark.py graph --depth pass --cases gradient sgd --sizes 1000 --peers torch torch-compile jax
python benchmark/run_benchmark.py graph --depth pass --cases matmul mlp softmax cross_entropy adam --sizes 1000 100000 --peers torch torch-compile jax
python benchmark/run_benchmark.py graph --depth measure --peers numexpr numba jax torch torch-compile --output benchmark/results/graph-lab
```

Each named peer must be installed in the Python environment running the command. PyTorch CPU provides both Torch entries. `torch-compile` uses Inductor with `fullgraph=True` and needs a working C++ toolchain. Select a JAX wheel compatible with the lab CPU. A missing package or failed worker stops the run. Use a new output directory for a new experiment.

To include this sheet in a regular op-matrix run, append `--with-graph` for NumPy and eager NumSharp or `--with-graph numexpr numba jax torch torch-compile` for the additional comparisons. Normal runs keep their existing scope. An enabled graph stage uses the same depth, dtype filter, build identity, affinity and run directory. It is separate from the matrix's operation-glob and rerun filters. Completed sheets are appended to the Markdown report and travel with the run's history snapshot.

## Workloads

Each case runs at size tiers N = 1,000, 100,000 and 10,000,000 in float32 and float64. All workers read the same seeded NumPy input files for each case. The forward formulas use contiguous vectors x, y and z of length N sampled uniformly in [0.125, 1.125). The ratio and shared denominators stay positive.

| Graph | Expression | What it measures |
|---|---|---|
| affine | `x*y + z` | Short bandwidth-bound arithmetic |
| ratio | `(x-y)/(x+y)` | Two operands read twice |
| shared | `p = (x*y-z)²`, then `(p+y)/(p+z)` | One subexpression with two readers |
| horner | Start at y, apply `h = h*x + c` nine times with alternating z and y | An 18-operation chain |
| select | `where(x > y, x*z, y+z)` | Comparison and conditional selection |
| mse | `mean((x*y-z)²)` | Reduction of a computed array |
| activation | `tanh(x*y-z)` | Arithmetic with a transcendental |

### Automatic differentiation

Each backward case has its own track and score. Selecting JAX, PyTorch or compiled PyTorch includes all seven by default. Use `--cases` to narrow the selection. A correctness-only run with `--depth pass` also works without an AD peer. NumPy supplies independent analytic references and never earns a training time. JAX uses `value_and_grad`, PyTorch uses `torch.func.grad_and_value`, and NumSharp builds `NDExpr.Gradient` once. The softmax case uses each library's vector-Jacobian product (VJP). Every call starts from the same weights and optimizer state and produces fresh outputs.

| Case | Computation | Checked outputs |
|---|---|---|
| `gradient` | `L = 0.5 * sum((x*w-z)²)` on vectors of length N | L, dL/dw |
| `sgd` | Same loss and one step of size 0.125 | L, updated w |
| `matmul` | `A = X @ W`, `L = 0.5 * mean((A-target)²)` | L, dL/dW |
| `mlp` | `h = tanh(X @ W)`, `L = 0.5 * mean((h @ head-target)²)` | L, dL/dW, dL/dhead |
| `softmax` | Row probabilities p and their VJP with a nonuniform signed seed s | p, `p * (s - sum(s*p, axis=1, keepdims=True))` |
| `cross_entropy` | Summed negative log probability of one-hot targets | L, gradient with respect to logits |
| `adam` | Same vector loss as `gradient` and one bias-corrected Adam step | L, updated w, first moment, second moment |

- The matrix product and two-layer perceptron (MLP) use B = ceil(N/64) rows of eight features. Each worker receives X as (B,8,1) and shared W as (8,8). All timed engines implement the product as `sum(X * W, axis=1)`, so these cases measure broadcast and reduction graphs independently of native GEMM libraries. The NumPy oracle uses matrix products for both the forward value and reverse derivatives. The MLP has an eight-element output vector and one target per row. The matrix case has eight targets per row. Features and targets are uniform in [−1,1), weights in [−0.25,0.25).
- Softmax and cross-entropy use ceil(N/8) rows of eight logits in [−4,4). Each timed graph subtracts the detached row maximum before exponentiation. Cross-entropy computes log probabilities directly from the shifted logits and log normalizer. The VJP uses a seed in [−1,1) because summing a row of probabilities yields a constant.
- Adam shares the same x, w and target bytes as `gradient`. It starts at step 12 with nonzero incoming moments sampled in [−0.1,0.1) and [0.01,0.1). It uses β₁ = 0.9, β₂ = 0.999, learning rate 0.001 and ε = 10⁻⁸ outside the square root. Both moments and the updated weights are returned out of place.

The public C# entry points share one reverse pass. For a quick evaluation, use `loss.Backward(y)`. To reuse the derivative graph or run it with the loss, use the following pattern.

```csharp
NDExpr error = (NDExpr)x * y - z;
NDExpr loss = NDExpr.Sum(error * error) * 0.5;
NDExpr dy = NDExpr.Gradient(loss, y)[0];
var results = np.evaluate(new[] { loss, dy });
using var value = results[0];
using var gradient = results[1];
```

Start with the expression cast before arithmetic. An eagerly computed loss has no history and is refused. NumSharp records no eager tape. `np.gradient` computes finite differences between samples.

## Timing and correctness

1. Build in Release. Both the driver and NumSharp.Core reject unoptimized binaries. Each runtime persists in its own process, with the same affinity. BLAS, NumExpr and Torch use one compute thread. JAX uses CPU JIT with 64-bit types enabled, and waits for completion on each invocation. NumSharp uses its managed backend. Input conversion, host serialization and file I/O are outside the clock.
2. Build the graph and execute it once, then compare every returned element to NumPy. Shape, dtype and finiteness must match. The tolerances are 8 machine epsilons absolute and 32 relative, with a relative floor of 1e-12 for the scalar mean. This accommodates different summation orders. Numba accumulates the squared residuals in float64 and casts the mean back to the input dtype. NumExpr has no mean primitive, so its MSE cells are absent.
3. `pass` stops after that check. For timing, each engine warms up twice. A 150 ms pause between .NET warm-ups lets tiered compilation advance. Large inputs use one evaluation per warm-up. A pilot calibrates repetitions for about 200 ms total per engine at `measure` depth or one sixth at `light`. Rotate the order of the workers across nine or four rounds. If any warm pilot exceeds a second, take three rounds. Fresh result allocations and disposal count.
4. Apply the matrix’s two-sided Tukey filter (1.5 IQR) and compare best retained warm-window times. The viewer can switch to median windows and setup plus first execution. A process can reuse compiled code across cases. A compiler may also use a disk cache. The setup view excludes imports and process startup. It measures the first invocation of the case in the current process.
5. A score above 1 favors NDExpr. Aggregate ratios use geometric means over credible pairs. The matrix excludes a duration under 1 µs on either side or a speedup above 20×. A win against the fastest peer requires every requested peer to have a checked measurement. Missing cases never count as wins. Summaries apply only to the measured inputs, installed versions and host.

## Output

`graph_results.html` is an offline viewer with track, graph, dtype, size, metric and competitor filters. `graph_results.md` contains the summary and `graph_results.tsv` contains per-engine times and exact input shapes. `graph_results.json` includes shapes, input and output hashes, all warm windows, versions, binary hashes and CPU context. The default standalone directory is `benchmark/results/graph`. A pass produces no HTML or warm comparisons.

The driver saves each finished case atomically in `graph_partial.json`. To continue after an interruption, repeat the same graph command with `--resume`. An incompatible build, selection, host or runtime set is rejected. A successful run removes the partial file. Both graph runners use an OS lock under `.graph/` so that only one can write to a given result directory at a time. The OS releases it on exit.

A worker has up to ten minutes to send a complete reply. A paired run also enforces the remaining measurement time and the controller's shorter pilot or window timeout. The driver stops a stalled worker and preserves completed checkpoints. A deferred pair leaves the rest of the slot available to other workloads. Use the local runner for development and paired measurements for a guarded comparison.

For a worker1 run under Linux, select two quiet physical cores for the runners and background JIT with `NUMSHARP_BENCHMARK_AFFINITY` (hexadecimal). For example, `0xc` selects logical CPUs 2 and 3. Report the machine and available instruction sets. Worker1's Xeon E5-2690 v2 lacks AVX2 and FMA, which strongly affects some math kernels.

```sh
python -m unittest discover -s benchmark/scripts/tests -p 'test_graph*.py'
```

## Paired comparisons on worker1

Worker1 has the paired harness from `bench/worker2-stability` in `/root/bench/fftab`. `paired_graph.py` imports that runner, its stable core selection, its ratio-of-means report and worker1's judge. It needs the installed harness. On another checkout, supply its worker1 lab path via `--lab`. The worker1-specific host tools themselves use the existing lab layout.

Start with the input and output audit. Set `GRAPH_PYTHON` to the Python interpreter containing the CPU frameworks. The following assumes the current working directory is the worker1 checkout and its Release runner is built. Pick a new results directory for each new experiment.

```sh
export GRAPH_PYTHON=/absolute/path/to/env/bin/python
experiment="$PWD/benchmark/results/graph-paired"
cases=(--cases gradient sgd matmul mlp softmax cross_entropy adam --peers torch torch-compile jax --dtypes f32 --sizes 1000)
"$GRAPH_PYTHON" benchmark/graph/paired_graph.py --audit --output "$experiment" "${cases[@]}"
```

Use the dedicated host only. The launcher checks for an existing campaign, runs the quiet gate, saves the machine settings through the worker1 host tool, caps the clock, disables turbo and starts the 1-second monitor. It restores the original turbo value before restoring clock limits. A busy host causes an early exit before any host change.

```sh
systemd-run --wait --collect --slice=fftab.slice --unit="fftab-graph-$(date +%s)" \
  --working-directory="$PWD" --setenv="GRAPH_PYTHON=$GRAPH_PYTHON" --setenv="PATH=$PATH" \
  taskset -c 0,1,10,11 bash "$PWD/benchmark/graph/worker1.sh" "$experiment" "${cases[@]}"
```

Keep the same Python and compiler environment as the audit. If using the lab's private compiler, pass CXX, LD_LIBRARY_PATH, LIBRARY_PATH, CPLUS_INCLUDE_PATH, C_INCLUDE_PATH and TORCHINDUCTOR_CACHE_DIR to the transient service as well.

- Each graph, dtype and size hashes to a stable CPU in 2–9. Only one pair runs at a time. Each pass starts two fresh processes. The C# worker disables tiered compilation and ReadyToRun, and releases each result. Both workers verify input hashes and check all outputs before timing.
- The paired runner calibrates warm windows, checks JIT activity, page fault stability and drift, alternates the order of each round, and adapts the round count to a 95% interval with a target half-width of 2%. It applies the upstream slow-call limits. Real collection costs stay in the mean.
- The worker1 judge uses the calibrated TSC and its guest exclusions. A contaminated pass is retried on the same core as pass + 100, up to two retries. All attempts remain on disk. Repeat the launch with the same arguments and results directory after the next quiet window to finish deferred work.
- `paired_results.md` and `paired_results.json` group comparisons by track and peer. Only verified, steady, monitored comparisons with three complete passes and sufficient precision count. A win requires the lower 95% bound to exceed 1. Missing and rejected passes stay visible. An audit alone gives no ranking. This is worker1 lab evidence and does not publish to the official dashboard.
