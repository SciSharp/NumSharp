# NumSharp Benchmark Suite - Development Guide

This document provides comprehensive guidance for working with the NumSharp benchmark infrastructure. It covers architecture, patterns, API usage, extending benchmarks, and troubleshooting.

Interactive startup (`run_benchmark.py` without arguments) offers the newest unfinished
compatible run before the depth/dtype picker. Discovery includes the last custom output
directory via `results/last-run.json`, excludes complete/planned/active runs, and checks
source/environment compatibility. Probe the OS lock rather than treating a surviving
lock file as an active process. Explicit CLI invocations never prompt; non-interactive
invocations require explicit options. Gate: `scripts/tests/test_benchmark_startup.py`.

---

## ⚠️ CRITICAL: ad-hoc `dotnet run` scripts build DEBUG by default

`dotnet run file.cs` / `dotnet_run <<'EOF'` (file-based apps) compile **both the
script AND any `#:project`-referenced NumSharp.Core in Debug** with
`DebuggableAttribute(DisableOptimizations)` — the JIT honors it even over
`[MethodImpl(AggressiveOptimization)]`. Measured effect: hand-written C# hot
loops run ~2× slower; `NDIterRef` construction ~40% slower.

**Rule: every timing script must run as `dotnet run -c Release - < script.cs`.**
- `#:property Optimize=true` fixes only the *script* assembly — NumSharp.Core stays Debug.
- `#:property Configuration=Release` changes output paths but the binaries remain unoptimized.
- Only the command-line `-c Release` produces optimized script + optimized NumSharp.Core.

**Diagnostic signature of a Debug-tainted measurement**: paths through
`DynamicMethod`-emitted kernels (ILKernelGenerator, `ExecuteExpression`) look
normal — emitted IL is always JIT-optimized — while hand-written C# kernels and
NumSharp.Core C# glue inflate ~2×. If strided/custom-kernel numbers look ~2×
worse than contiguous/IL-kernel numbers suggest, check
`Assembly.GetCustomAttribute<DebuggableAttribute>().IsJITOptimizerDisabled`
for both assemblies.

The BenchmarkDotNet projects below are unaffected (they already mandate `-c Release`).

---

## Table of Contents

1. [Overview](#overview)
2. [Directory Structure](#directory-structure)
3. [Architecture](#architecture)
4. [Infrastructure Classes](#infrastructure-classes)
5. [Benchmark Categories](#benchmark-categories)
6. [Python Benchmark System](#python-benchmark-system)
7. [Report Generation](#report-generation)
8. [Running Benchmarks](#running-benchmarks)
9. [Adding New Benchmarks](#adding-new-benchmarks)
10. [Type System](#type-system)
11. [NumSharp API Patterns](#numsharp-api-patterns)
12. [Common Issues & Solutions](#common-issues--solutions)
13. [Performance Interpretation](#performance-interpretation)
14. [CI Integration](#ci-integration)

---

## Overview

The benchmark suite provides fair, reproducible performance comparisons between NumSharp and NumPy. It was designed with these principles:

- **Matching methodology**: Same operations, same array sizes, same random seeds
- **Comprehensive type coverage**: All 15 NumSharp-supported data types
- **Categorical organization**: Operations grouped by type (arithmetic, unary, reduction, etc.)
- **Automated reporting**: JSON export and Markdown report generation
- **Cross-platform**: Runs on Windows, Linux, macOS

### Key Metrics

| Metric | Current Coverage |
|--------|-----------------|
| API benchmark coverage | **456 / 456 benchmarkable compatibility APIs** (generated ledger in `benchmark/coverage/generated/`) |
| Data Types | **15** (all NumSharp types) |
| Comparison suites | **18** (the original 14 + fft, random, ndarray, api) |
| Backend profiles | **2** — Managed C# and OpenBLAS; the complete official LinearAlgebra BDN suite runs in both, then targeted backend-only routes supplement it |
| Complementary subsystems | **6** appended to every official run (nditer, layout, operand, cast, fusion, strings) |
| Optional graph comparison | [graph/README.md](graph/README.md) · `python benchmark/run_benchmark.py graph` on its own or `--with-graph` on a matrix run. Shares inputs with eager NumSharp, NumPy and selected CPU peers. Every peer must pass the full output check before timing. |
| Array Sizes | **3** cache tiers in the official run (1K / 100K / 10M); the C# project also defines Scalar/100 |
| Convention | **NPY/NS** — ratio = NumPy_ms / NumSharp_ms, **>1 = NumSharp faster** |
| Timing basis | **best window (min)** — each side's fastest sample per case. Min-based harnesses (NumPy op-matrix, subsystems, backends) run each case to a ~200 ms time budget (a >20 ms/call op runs exactly 100 times); the C# op-matrix keeps BenchmarkDotNet's 50 iterations. Per-case means retained in the JSON as tail diagnostics |

---

## Directory Structure

```
benchmark/
├── CLAUDE.md                              # This file (development guide)
├── run-benchmarks.ps1                     # PowerShell benchmark runner
├── README.md                              # Orientation guide to this folder (NOT the report — see "Reports & UI")
├── benchmark-report.md                    # THE generated op-matrix report (NPY/NS); tracked, refreshed by CI
├── benchmark-report.json / .csv           # Machine-readable merged results (GITIGNORED at root)
├── benchmark-dashboard.md                 # ASCII-bar dashboard from scripts/render_dashboard.py (GITIGNORED; seeds the DocFX UI)
│
├── run_benchmark.py                       # THE entry point (orchestrates everything below)
│
├── history/                               # TRACKED snapshots — *what we commit and reference*
│   ├── latest -> <date>_<sha>             # symlink (git mode 120000) → the newest snapshot
│   └── <date>_<sha>/                      # MANIFEST.md + benchmark-report.{md,json,csv}
│                                          #   + numpy-results.json + every subsystem
│                                          #   *_results.{md,tsv} + cards/  (full provenance)
├── results/                               # GITIGNORED raw per-run scratch (results/<timestamp>/)
│
├── scripts/                               # Helper scripts
│   ├── merge-results.py                   # Merges NumPy and Managed C# op-matrix results
│   ├── merge-backend-profiles.py          # Merges Managed/OpenBLAS JSON + effective selection
│   ├── bench_common.py                    # Shared driver for the matrix subsystems (build/run/parse)
│   ├── audit_coverage.py                  # Benchmark wiring/routes → generated JSON/CSV/Markdown
│   ├── render_dashboard.py                # benchmark-report.json → benchmark-dashboard.md (ASCII sheet; NOT wired into run_benchmark.py)
│   └── snapshot_history.py                # Builds history/<date>_<sha>/ + latest (the publish step)
│
├── nditer/                               # Subsystem: iterator machinery (aspect × tier)
├── layout/                                # Subsystem: reduction/copy/elementwise × memory layout × dtype
│   ├── {reduce_layout,copy_path,elementwise_layout}_bench.{cs,py}
│   └── layout_sheet.py → layout_results.md (+ .tsv)
├── operand/                               # Subsystem: 1-D / scalar / mixed-operand / broadcast
│   ├── operand_bench.{cs,py}
│   └── operand_sheet.py → operand_results.md (+ .tsv)
├── cast/                                  # Subsystem: astype src→dst × layout × dtype
│   ├── cast_matrix_bench.{cs,py}
│   └── cast_sheet.py → cast_results.md (+ .tsv)
├── fusion/                                # Subsystem: np.evaluate fused vs unfused
│   ├── evaluate_bench.{cs,py}
│   └── fusion_sheet.py → fusion_results.md
├── strings/                               # Subsystem: text computation over S / U / StringDType
│   ├── strings_bench.{cs,py}              #   the NumPy twin writes the data, the C# side loads the same arrays
│   ├── strings_sheet.py → strings_results.md (+ .tsv)
│   ├── strings_full_bench.{cs,py}         #   the FULL evaluation: every text op over S / U / T (~2,900 keys), standalone
│   ├── strings_full_sheet.py → strings_full_results.md (+ .tsv)   (not run by run_benchmark.py: ~40 min)
│   └── strings_full_evaluation.md         #   its analysis: root causes of the slow cells, NumPy defects, priorities
│
├── NumSharp.Benchmark.Python/             # Python/NumPy benchmarks
│   └── numpy_benchmark.py                 # NumPy benchmark implementation
│
├── NumSharp.Benchmark.CSharp.OpenBLAS/     # OpenBLAS official LinearAlgebra BDN runner
│   └── Program.cs                          # Enables one-thread OpenBLAS, reuses shared classes/config
│
└── NumSharp.Benchmark.CSharp/              # Core-only C# BenchmarkDotNet project + shared benchmark assembly
    ├── README.md                          # C# benchmark documentation
    ├── Program.cs                         # Entry point with interactive menu
    ├── NumSharp.Benchmark.CSharp.csproj
    │
    ├── Infrastructure/                    # Base classes and configuration
    │   ├── BenchmarkConfig.cs             # BenchmarkDotNet configurations
    │   ├── BenchmarkBase.cs               # Base class for all benchmarks
    │   ├── TypeParameterSource.cs         # Type parameter sources (NPTypeCode)
    │   └── ArraySizeSource.cs             # Standard array size constants
    │
    └── Benchmarks/                        # Benchmark implementations
        │   # Experimental (no NumPy counterpart — NOT run by run_benchmark.py):
        ├── DispatchBenchmarks.cs          # DynamicMethod dispatch
        ├── FusionBenchmarks.cs            # Kernel fusion patterns
        ├── NumSharpBenchmarks.cs          # NumSharp baseline
        ├── DynamicEmissionBenchmarks.cs   # Per-op DynMethod
        ├── SimdVsScalarBenchmarks.cs      # SIMD vs scalar kernels
        ├── Allocation/                    # Alloc/zero-init micro + size sweeps
        │   ├── AllocationMicroBenchmarks.cs
        │   ├── AllocationSizeBenchmarks.cs
        │   ├── NumSharpAllocationBenchmarks.cs
        │   └── ZeroInitBenchmarks.cs
        │
        │   # Comparison suites (the 18 run by run_benchmark.py, each with a NumPy twin):
        ├── Arithmetic/                    # +, -, *, /, % (Add/Subtract/Multiply/Divide/Modulo)
        ├── Unary/                         # MathBenchmarks, ExpLogBenchmarks, TrigBenchmarks,
        │                                  #   PowerBenchmarks, UnaryExtraBenchmarks (cbrt/reciprocal/
        │                                  #   square/negative/positive/trunc)
        ├── Reduction/                     # Sum, Mean, VarStd, MinMax, Prod,
        │                                  #   CumulativeBenchmarks (cumsum/cumprod), NanReductionBenchmarks
        ├── Broadcasting/                  # BroadcastBenchmarks (scalar/row/column/3D/broadcast_to)
        ├── Creation/                      # CreationBenchmarks (zeros/ones/empty/full/*_like)
        ├── Manipulation/                  # Reshape, Stack, Dims
        ├── Slicing/                       # SliceBenchmarks (contiguous/strided/reversed/copy)
        ├── Comparison/                    # ComparisonBenchmarks (==, !=, <, >, <=, >=)
        ├── Bitwise/                       # BitwiseBenchmarks (and/or/xor/invert/shifts)
        ├── Logic/                         # LogicBenchmarks (logical_and/or/not/xor, all/any, isnan/…)
        ├── Statistics/                    # StatisticsBenchmarks (median/percentile/quantile/average/ptp)
        ├── Sorting/                       # SortingBenchmarks (sort/argsort/searchsorted)
        ├── LinearAlgebra/                 # LinAlgBenchmarks (dot/matmul/outer/trace)
        ├── Selection/                     # WhereBenchmarks (np.where + fancy/boolean selection)
        └── MultiDim/                      # MultiDimBenchmarks (1D vs 2D vs 3D — experimental)
```

> The **18 comparison suites** are wired into `run_benchmark.py`'s `SUITES` map (namespace filters like `*Benchmarks.Statistics.*`); the experimental/allocation classes are excluded because they have no NumPy twin. See `run_benchmark.py` for the authoritative list.

> The user-facing **UI is not in this folder** — it is the hand-built DocFX page `docs/website-src/docs/benchmarks-dashboard.md` (the website's "Benchmarks" hub), which links to the raw reports under `benchmark/history/latest/`. See [Reports & UI surfaces](#reports--ui-surfaces).

---

## Architecture

### Three-Tier Design

```
┌─────────────────────────────────────────────────────────────────┐
│                    Report Generation Layer                       │
│  run_benchmark.py → merge-results.py + subsystem *_sheet.py       │
│    → benchmark-report.md + history/<date>_<sha>/  (legacy: ps1)   │
└─────────────────────────────────────────────────────────────────┘
                              ↑
┌─────────────────────────────────────────────────────────────────┐
│                    Benchmark Execution Layer                     │
│  ┌─────────────────────┐    ┌─────────────────────────────────┐ │
│  │  C# / BenchmarkDotNet │    │  Python / NumPy                │ │
│  │  NumSharp.Benchmark   │    │  numpy_benchmark.py            │ │
│  └─────────────────────┘    └─────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              ↑
┌─────────────────────────────────────────────────────────────────┐
│                    Infrastructure Layer                          │
│  BenchmarkBase → TypeParameterSource → ArraySizeSource           │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

```
1. Setup Phase:
   - CreateRandomArray(N, dtype, seed) → NDArray
   - Same seed ensures reproducibility across C#/Python

2. Benchmark Phase:
   - BenchmarkDotNet / Python benchmark() wrapper
   - Warmup iterations excluded
   - Statistical analysis (mean, stddev, min, max)

3. Export Phase:
   - C#: BenchmarkCheckpoint event processor atomically exports each case in BDN's full JSON format
   - Python: numpy_checkpoint stores each case atomically before announcing completion
   - The parent rebuilds aggregate NumPy JSON from successful checkpoints; logs are diagnostic, not resume state

4. Report Phase:
   - run_benchmark.py → scripts/merge-results.py joins C# + NumPy on (op, dtype, N)
   - Writes benchmark-report.{md,json,csv}, then appends the 6 subsystem sheets
   - (the legacy run-benchmarks.ps1 path has its own PowerShell merge instead)
```

---

## Infrastructure Classes

### BenchmarkBase

Base class providing array creation helpers.

```csharp
public abstract class BenchmarkBase
{
    // Override in derived class
    public virtual int N { get; set; } = ArraySizeSource.Large;

    // Reproducible random seed
    protected const int Seed = 42;

    // Create typed random arrays
    protected static NDArray CreateRandomArray(int n, NPTypeCode dtype, int seed = Seed);
    protected static NDArray CreatePositiveArray(int n, NPTypeCode dtype, int seed = Seed);
    protected static NDArray CreateRandomArray2D(int rows, int cols, NPTypeCode dtype, int seed = Seed);
    protected static NDArray CreateRandomArray3D(int d1, int d2, int d3, NPTypeCode dtype, int seed = Seed);

    // Create scalar values for each type
    protected static object GetScalar(NPTypeCode dtype, double value = 42.0);
}
```

### TypedBenchmarkBase

Extension that adds dtype parameterization.

```csharp
public abstract class TypedBenchmarkBase : BenchmarkBase
{
    [ParamsSource(nameof(Types))]
    public NPTypeCode DType { get; set; }

    // Override to customize available types
    public virtual IEnumerable<NPTypeCode> Types => TypeParameterSource.CommonTypes;
}
```

### TypeParameterSource

Static class providing type collections.

```csharp
public static class TypeParameterSource
{
    // All 15 NumSharp types
    public static IEnumerable<NPTypeCode> AllNumericTypes;

    // Fast subset: int32, int64, float32, float64
    public static IEnumerable<NPTypeCode> CommonTypes;

    // All except bool and char
    public static IEnumerable<NPTypeCode> ArithmeticTypes;

    // float32, float64, decimal (for sqrt, log, trig)
    public static IEnumerable<NPTypeCode> TranscendentalTypes;

    // Minimal: int32, float64
    public static IEnumerable<NPTypeCode> MinimalTypes;

    // Integer types only
    public static IEnumerable<NPTypeCode> IntegerTypes;

    // Floating types only
    public static IEnumerable<NPTypeCode> FloatingTypes;

    // Helpers
    public static string GetDtypeName(NPTypeCode code);   // NumPy dtype name
    public static string GetShortName(NPTypeCode code);   // Display name
}
```

### ArraySizeSource

Standard array sizes for consistency.

```csharp
public static class ArraySizeSource
{
    public const int Small = 1_000;        // L1 cache, per-element overhead
    public const int Medium = 100_000;     // L2/L3 cache, typical use
    public const int Large = 10_000_000;   // Memory-bound throughput

    public static IEnumerable<int> StandardSizes;  // All three
    public static IEnumerable<int> QuickSizes;     // Large only

    // 2D/3D size tuples
    public static IEnumerable<(int, int)> Matrix2DSizes;
    public static IEnumerable<(int, int, int)> Tensor3DSizes;
}
```

**Universal-tier contract:** any operation/dtype group that schedules both `Small` and `Medium`
must also schedule `Large`. `merge-results.py --require-universal-tiers` enforces this independently
for the NumPy and C# profiles; a scalar/Small-only dispatch case is allowed, while the historical
`Small, Medium` shortcut is not. The formerly capped allocation-heavy classes use
`ArraySizeSource.ResolveMemoryHeavyWorkload`: their `Large` parameter/report key stays 10M, but both
language bodies operate on 1M physical elements. Do not add 1M as a dashboard tier.

---

## Benchmark Categories

### Arithmetic (`Benchmarks/Arithmetic/`)

Binary arithmetic operations between arrays and scalars.

| File | Operations | Notes |
|------|------------|-------|
| `AddBenchmarks.cs` | `+`, `np.add`, scalar add, row/col broadcast | Tests both operator and function syntax |
| `SubtractBenchmarks.cs` | `-`, scalar subtract | Tests both directions (a-b, scalar-a) |
| `MultiplyBenchmarks.cs` | `*`, square, scalar multiply | Tests self-multiplication |
| `DivideBenchmarks.cs` | `/`, scalar divide | Uses positive arrays to avoid div-by-zero |
| `ModuloBenchmarks.cs` | `%`, scalar modulo | Limited to types supporting modulo |

**Type coverage**: `ArithmeticTypes` (excludes bool, char)

### Unary (`Benchmarks/Unary/`)

Single-input mathematical functions.

| File | Operations | Notes |
|------|------------|-------|
| `MathBenchmarks.cs` | sqrt, abs, sign, floor, ceil, around, clip | Basic math operations |
| `ExpLogBenchmarks.cs` | exp, exp2, expm1, log, log2, log10, log1p | Exponential/logarithmic |
| `TrigBenchmarks.cs` | sin, cos, tan | Trigonometric (expensive!) |
| `PowerBenchmarks.cs` | power(a, 2), power(a, 3), power(a, 0.5) | Scalar exponents only |

**Type coverage**: `TranscendentalTypes` (float32, float64, decimal)

**Note**: NumSharp `np.power` only supports scalar exponents (`ValueType`), not element-wise NDArray exponents.

### Reduction (`Benchmarks/Reduction/`)

Operations that reduce array dimensionality.

| File | Operations | Notes |
|------|------------|-------|
| `SumBenchmarks.cs` | sum, sum(axis=0), sum(axis=1), cumsum | Full and axis reductions |
| `MeanBenchmarks.cs` | mean, mean(axis) | Returns floating-point |
| `VarStdBenchmarks.cs` | var, std (full and axis) | Multiple passes required |
| `MinMaxBenchmarks.cs` | amin, amax, argmin, argmax | Value and index operations |
| `ProdBenchmarks.cs` | prod (full and axis) | Uses small arrays to avoid overflow |

**Type coverage**: `ArithmeticTypes` for sum/minmax, `TranscendentalTypes` for var/std

### Broadcasting (`Benchmarks/Broadcasting/`)

Operations involving shape broadcasting.

| File | Operations | Notes |
|------|------------|-------|
| `BroadcastBenchmarks.cs` | scalar, row, column, 3D, broadcast_to | All broadcast patterns |

**Broadcasting patterns**:
- Scalar: `(N,M) + scalar`
- Row: `(N,M) + (M,)` → broadcasts row across all rows
- Column: `(N,M) + (N,1)` → broadcasts column across all columns
- 3D: `(D,D,D) + (D,D)` → broadcasts 2D across first dimension

### Creation (`Benchmarks/Creation/`)

Array allocation and initialization.

| File | Operations | Notes |
|------|------------|-------|
| `CreationBenchmarks.cs` | zeros, ones, empty, full, arange, linspace, copy, *_like | All creation patterns |

**Key insight**: `zeros` and `empty` are O(1) lazy allocation (~0.01ms), while `ones` and `full` require initialization (~8-16ms for 10M elements).

### Manipulation (`Benchmarks/Manipulation/`)

Shape and dimension manipulation.

| File | Operations | Notes |
|------|------------|-------|
| `ReshapeBenchmarks.cs` | reshape, transpose, ravel, flatten | View vs copy semantics |
| `StackBenchmarks.cs` | concatenate, stack, hstack, vstack, dstack | Combining arrays |
| `DimsBenchmarks.cs` | squeeze, expand_dims, swapaxes, moveaxis, rollaxis | Dimension manipulation |

**Key insight**: View operations (reshape, transpose, ravel) are O(1), while copy operations (flatten, concatenate) are O(N).

### Slicing (`Benchmarks/Slicing/`)

Array slicing and view operations.

| File | Operations | Notes |
|------|------------|-------|
| `SliceBenchmarks.cs` | contiguous, strided, reversed, row/col slices, copy | View creation and operations |

**Key insight**: Strided slices are slower than contiguous due to non-sequential memory access.

### MultiDim (`Benchmarks/MultiDim/`)

Comparing 1D, 2D, and 3D array performance.

| File | Operations | Notes |
|------|------------|-------|
| `MultiDimBenchmarks.cs` | add, sum, sqrt on 1D/2D/3D | Same total elements, different shapes |

### Added comparison categories

These suites were added on top of the original set; each has a NumPy twin in `numpy_benchmark.py` and is wired into `run_benchmark.py`.

| Category (dir) | File | Operations |
|---|---|---|
| Comparison | `ComparisonBenchmarks.cs` | `equal`/`not_equal`/`less`/`greater`/`less_equal`/`greater_equal` |
| Bitwise | `BitwiseBenchmarks.cs` | `bitwise_and`/`or`/`xor`, `invert`, `left_shift`/`right_shift` |
| Logic | `LogicBenchmarks.cs` | `logical_and`/`or`/`not`/`xor`, `all`/`any`, `isnan`/`isfinite`/`isinf` |
| Statistics | `StatisticsBenchmarks.cs` | `median`, `percentile`, `quantile`, `average`, `ptp` |
| Sorting | `SortingBenchmarks.cs` | `sort`, `argsort`, `searchsorted` |
| LinearAlgebra | `LinAlgBenchmarks.cs` | `dot`, `matmul`, `outer`, `trace` |
| Selection | `WhereBenchmarks.cs` | `np.where`, fancy / boolean selection |
| Reduction (+) | `CumulativeBenchmarks.cs`, `NanReductionBenchmarks.cs` | `cumsum`/`cumprod`; `nansum`/`nanmean`/`nanmax`/… |
| Unary (+) | `UnaryExtraBenchmarks.cs` | `cbrt`, `reciprocal`, `square`, `negative`, `positive`, `trunc` |
| Allocation* | `Allocation/*.cs` | alloc / zero-init micro + size sweeps (*no NumPy twin — not in the official run) |

### Backend profiles and complementary subsystems

The official LinearAlgebra BenchmarkDotNet classes execute twice: the Core-only project is the Managed
profile, while `NumSharp.Benchmark.CSharp.OpenBLAS` enables one-thread OpenBLAS and discovers the same shared
classes with the same `OfficialBenchmarkConfig`. `merge-backend-profiles.py` refuses publication when
any measured Managed LinearAlgebra exact cell lacks an available OpenBLAS-profile peer. The targeted
`benchmark/backends/` harness then supplements product/LAPACK routes outside the official op matrix,
records MissingBackendException and NotSupportedException as availability, and merges the fastest valid
exact-cell result. Every profile publishes `1K / 100K / 10M`; physical work remains operation-specific
and bounded (LAPACK maps those tiers to matrix sides `32 / 96 / 128`). Controls that never dispatch to
`TensorEngine.Blas` retain `actual_backend: managed` even in the OpenBLAS process. The run finally
appends six independent result models: `nditer`, `layout`, `operand`, `cast`, `fusion`, and `strings`.

---

## Python Benchmark System

### Structure

```python
# Configuration
ARRAY_SIZES = {'small': 1_000, 'medium': 100_000, 'large': 10_000_000}
DTYPES = {'int32': np.int32, 'float64': np.float64, ...}
COMMON_DTYPES = ['int32', 'int64', 'float32', 'float64']

# Benchmark function
def benchmark(func, n, warmup=10, iterations=50) -> BenchmarkResult

# Suite functions (each emits BenchmarkResult rows keyed (op, dtype, n) for the merge)
def run_arithmetic_benchmarks(n, dtype_name, iterations) -> List[BenchmarkResult]
def run_unary_benchmarks(n, dtype_name, iterations) -> List[BenchmarkResult]
def run_unary_extra_benchmarks(n, dtype_name, iterations) -> ...   # cbrt/reciprocal/square/negative/positive/trunc
def run_reduction_benchmarks(n, dtype_name, iterations) -> List[BenchmarkResult]
def run_cumulative_benchmarks(n, dtype_name, iterations) -> ...    # cumsum/cumprod
def run_prod_benchmarks(n, dtype_name, iterations) -> ...
def run_nan_reduction_benchmarks(n, dtype_name, iterations) -> ... # nansum/nanmean/nanmax/…
def run_broadcast_benchmarks(n, iterations) -> List[BenchmarkResult]
def run_creation_benchmarks(n, dtype_name, iterations) -> List[BenchmarkResult]
def run_manipulation_benchmarks(n, iterations) -> List[BenchmarkResult]
def run_slicing_benchmarks(n, iterations) -> List[BenchmarkResult]
def run_comparison_benchmarks(n, dtype_name, iterations) -> ...
def run_bitwise_benchmarks(n, dtype_name, iterations) -> ...
def run_logic_benchmarks(n, dtype_name, iterations) -> ...         # + run_bool_logic_benchmarks(n, iterations)
def run_statistics_benchmarks(n, dtype_name, iterations) -> ...
def run_sorting_benchmarks(n, dtype_name, iterations) -> ...
def run_linalg_benchmarks(n, iterations) -> ...
def run_where_benchmarks(n, iterations) -> ...
# Experimental (no C# comparison wired into run_benchmark.py):
def run_dispatch_benchmarks(n, iterations) -> List[BenchmarkResult]
def run_fusion_benchmarks(n, iterations) -> List[BenchmarkResult]
```

### Command-Line Interface

```bash
cd NumSharp.Benchmark.Python
python numpy_benchmark.py                       # All benchmarks
python numpy_benchmark.py --suite statistics    # Specific suite
python numpy_benchmark.py --cache-sizes         # Sweep 1K/100K/10M in one run (what run_benchmark.py uses)
python numpy_benchmark.py --quick               # 10 iterations
python numpy_benchmark.py --type int32          # Specific dtype
python numpy_benchmark.py --size large          # 10M elements
python numpy_benchmark.py --output results.json # JSON export
```

> `run_benchmark.py` first discovers exact case IDs, then invokes each suite with `--cache-sizes`,
> `--cases-file`, and `--checkpoint-dir`. Each result carries its own `n`; completed cases survive
> an interrupted suite, and aggregate `--output` JSON can be rebuilt from the checkpoints.

### Result Format

```python
@dataclass
class BenchmarkResult:
    name: str          # "np.sum (float64)"
    category: str      # "Sum"
    suite: str         # "Reduction"
    dtype: str         # "float64"
    n: int             # 10000000
    mean_ms: float     # 5.248
    stddev_ms: float   # 0.395
    min_ms: float      # 4.821
    max_ms: float      # 6.134
    iterations: int    # 50
    ops_per_sec: float # 190.55
```

---

## Report Generation

> **The official report is generated by `run_benchmark.py`**: it merges C# + NumPy, merges the
> Managed/OpenBLAS profile JSON, appends six subsystem sheets, and writes the committable history snapshot.

### Reports & UI surfaces

The run produces **several artifacts at different fidelities**. Know which is canonical and who
refreshes it, because they drift:

| Surface | Path | Tracked? | Produced / refreshed by | What it is |
|---------|------|----------|-------------------------|------------|
| **Op-matrix report** (canonical text) | `benchmark/benchmark-report.md` | ✅ tracked | both merge scripts via `run_benchmark.py`; CI commits it | Backend-aware per-(op, dtype, N, scenario) report + appended subsystem sections. |
| **Merged data** | `benchmark/benchmark-report.{json,csv}` | ❌ gitignored at root | `merge-results.py` | Machine-readable form; the JSON also feeds `render_dashboard.py`. Only committed *inside* a `history/<date>_<sha>/` snapshot. |
| **ASCII dashboard** | `benchmark/benchmark-dashboard.md` | ❌ gitignored | `scripts/render_dashboard.py` (run **by hand** — NOT wired into `run_benchmark.py` or CI) | A dense, fenced, ASCII-bar sheet (headline geomean, by-size / by-suite / by-dtype bars, top-12 fastest/slowest) rendered from `benchmark-report.json`. Its role is to **seed the numbers** for the rich DocFX dashboard below. |
| **Rich DocFX dashboard** (the real UI) | `docs/website-src/docs/benchmarks-dashboard.md` | ✅ tracked | Curated HTML/CSS/JS (tippy.js tooltips, dtype heatmaps, a benchmark coach); the Function Explorer reads generated `docs/.../data/benchmark-report.json` | The website's **"Benchmarks" hub page**. Official runs refresh real timing rows; narrative cards/prose remain hand-maintained. |
| **Raw report links** | `benchmark/history/latest/*.md` | ✅ tracked | `snapshot_history.py` | The DocFX toc (`docs/website-src/docs/toc.yml`) links the hub's "Raw Reports" node straight at `../../../benchmark/history/latest/{MANIFEST,benchmark-report,cast_results,fusion_results,layout_results,nditer_results,operand_results}.md`. |
| **NDIter cards** | `benchmark/nditer/cards/{ops,cat}.png` | ✅ tracked | `nditer/nditer_cards.py` (committed by CI `benchmark.yml`) | Two PNG summary cards rendered from `nditer_results.tsv` — `ops.png` (operations vs NumPy: geomean + by-size-tier + by-op-class bars) and `cat.png` (the IL-generation dividends: construction vs `np.nditer`, fusion, reuse, parallel loop, chunk-width, pathology). Produced *for* the README/site; not currently embedded in either. |

**Status bands** the canonical report uses (from `merge-results.py`, **NPY/NS** — ratio = NumPy_ms ÷
NumSharp_ms, higher is better; `%NumPy🕐` = NumSharp_ms ÷ NumPy_ms × 100 = the share of NumPy's time
NumSharp uses):

| Icon | Status | Ratio | `%NumPy🕐` | Meaning |
|:-:|--------|:-----:|:---------:|---------|
| ✅ | faster | ≥ 1.05× | ≤ 95.2% | NumSharp materially faster |
| 🟡 | close | 0.8–<1.05× | >95.2–125% | near parity / up to 25% slower |
| 🟠 | slower | 0.33–<0.8× | >125–303.0% | optimization target |
| 🔴 | much_slower | < 0.33× | >303.0% | priority fix |
| ▫ | **negligible** | semantic O(1)-in-N scenario, < 1µs either side, or > 20× | — | not a credible throughput comparison — kept in raw tables but **excluded from every rollup and ranking** |
| ⚪ | no_data | — | — | C# side has no row at this (op, dtype, N) — the join found no match |

**Credibility gating** (`merge-results.py` `classify()` + `scripts/credibility.py`): a row is only a
believable throughput comparison when the scenario is not semantically O(1) in element count, **both
sides did ≥ `WORK_FLOOR_MS` (1µs)** of work, and the speedup is within
`MAX_CREDIBLE_SPEEDUP` (20×). Anything else is `negligible` (▫). O(1) view/metadata/fixed-count
wrapper scenarios are excluded regardless of noisy timing; see `benchmark/O1_EXCLUSIONS.md`.

**How CI publishes** (`.github/workflows/benchmark.yml`, post-release/manual): it runs
`run_benchmark.py`, then `git add`s the refreshed `benchmark-report.md`, the subsystem `*_results.*`,
the cards, and the whole `benchmark/history/` snapshot, and redeploys the docs. Two things it does
**not** touch, so they can drift: it does **not** refresh `benchmark/README.md` (that file is a
static guide, not the report), and it does **not** re-render the curated narrative cards in
`docs/website-src/docs/benchmarks-dashboard.md` (it does refresh the Function Explorer JSON). (Historical note: the workflow's "render docs" step
still writes `docs/website-src/docs/benchmark-matrix.md` + `benchmark-iterator.md` and references a
`benchmarks.md`; the current site toc instead uses `benchmarks-dashboard.md` + `history/latest/*`, so
those two emitted pages are not linked from the toc — refresh the dashboard hub by hand when numbers change.)

### PowerShell Script (`run-benchmarks.ps1`, legacy)

```powershell
# Parameters
-Quick           # Fewer iterations
-Suite           # Specific suite (all, arithmetic, reduction, etc.)
-OutputPath      # Report file path
-SkipCSharp      # Skip C# benchmarks
-SkipPython      # Skip Python benchmarks
-Type            # Specific dtype
-Size            # Array size preset
```

### Report Sections

1. **Environment** - .NET SDK, Python, NumPy versions, CPU
2. **Executive Summary** - Operations tested, suites, array size
3. **NumPy Baseline Performance** - Grouped by suite with tables
4. **NumSharp Results** - BenchmarkDotNet tables (when C# runs)
5. **Performance Comparison Guide** - Legend and interpretation
6. **Key Insights** - Improvement areas and advantages
7. **Reproduction** - Command examples
8. **Type Coverage Matrix** - NumPy dtype to C# type mapping

### Status Icons

> ⚠️ **Convention note.** The **canonical Performance Convention** (project `.claude/CLAUDE.md`)
> is **NPY/NS**: `ratio = NumPy_ms / NumSharp_ms`, **`>1` = NumSharp faster** (higher is better) —
> used by the canonical op-matrix report (`merge-results.py`), the `render_dashboard.py` sheet, the
> subsystem `*_sheet.py` renderers, and the `nditer` sheet. Its bands are the **Status bands** table
> under [Reports & UI surfaces](#reports--ui-surfaces) (✅/🟡/🟠/🔴/▫/⚪). The legacy `run-benchmarks.ps1`
> table BELOW is the **inverse** (NS/NPY, lower is better) — kept only for that one legacy path. Prefer
> the canonical NPY/NS direction for anything new.

Legacy `run-benchmarks.ps1` icons (NS/NPY — NumSharp_ms / NumPy_ms, **lower is better**):

| Ratio (NS/NPY) | Icon | Meaning |
|-------|------|---------|
| ≤ 1.0 | ✅ | NumSharp faster or equal |
| 1.0 - 2.0 | 🟡 | Close to NumPy |
| 2.0 - 5.0 | 🟠 | Slower |
| > 5.0 | 🔴 | Much slower |

---

## Running Benchmarks

### Official run — `run_benchmark.py` (cross-platform, recommended)

`run_benchmark.py` builds, discovers an exact execution plan, measures the selected NumPy and
BenchmarkDotNet cells, and merges the result. Both engines save each case atomically before
announcing completion; recovery does not depend on a suite or class finishing. Runs live under
`results/<timestamp>/` or `--run-dir` (gitignored by default). Only a successful full `measure` run
updates the canonical root/docs reports and committable history snapshot; subsets, pass/light,
targeted reruns, and incomplete runs remain local to their run directory. `--no-history` skips
the snapshot of an otherwise publication-eligible run.

```bash
python run_benchmark.py                      # interactive depth + dtype picker
python run_benchmark.py --depth measure --run-dir results/nightly
python run_benchmark.py --suites arithmetic unary
python run_benchmark.py --skip-build         # reuse the existing Release build
python run_benchmark.py --skip-csharp        # NumPy only
python run_benchmark.py --quick              # deprecated alias for --depth light
python run_benchmark.py --no-lock-clock      # leave turbo boost on (default: locked OFF for the run)
python run_benchmark.py --no-pin-core        # don't pin C#/NumPy to one performance core
```

### Durable runs and targeted reruns

Commands here run from `benchmark/`. Use `--plan-only` to build/discover/save without timing,
then `--resume results/nightly` (or `--resume latest`) to execute the saved selection:

```bash
python run_benchmark.py --depth measure --run-dir results/nightly --plan-only
python run_benchmark.py --resume results/nightly --attempts 3 --progress-interval 10
python run_benchmark.py --resume latest --process-timeout 3600 --verbose --no-title
python run_benchmark.py --depth light --operations "np.add*" --plan-only
python run_benchmark.py --rerun failed --from-results results/nightly
python run_benchmark.py --rerun bad --from-results history/latest/benchmark-report.json --plan-only
python run_benchmark.py --rerun degraded --from-results results/current --baseline results/baseline --regression-percent 10
```

The parent owns the global terminal/title progress across child processes: discovered matrix
total, completed, remaining, failures, approximate ETA, and current stage. Totals count NumPy,
Managed, and OpenBLAS cases independently. They must come from discovery, never a hard-coded
scenario count: existing September 6 raw runs contain 21,720 C# rows alone. Subsystems expose
separate pending stages; their internal cases are not included in the matrix count or ETA.

`--attempts` limits attempts per incomplete matrix suite (default 3); each retry keeps completed
cases. `--process-timeout` optionally bounds each child process in seconds and terminates its
process tree on expiry. All output is logged; `--verbose` also echoes it and `--no-title` disables
title updates. Ctrl+C leaves a resumable directory. Source/environment fingerprints and saved
options prevent a resume from mixing different code, runtimes, or measurement configurations;
after changing code, create a new targeted rerun instead.

`failed` selects actual failures. `bad` adds pending/unmeasured and credible slower/much_slower
results, excluding known missing_backend/not_supported states and negligible work. `degraded`
compares absolute NumSharp **minimum** times against the same baseline profile and exact
operation/dtype/N/scenario, selecting increases strictly above the percentage threshold. A change
in NumPy's timing or effective fastest profile does not establish a NumSharp regression. Available
provenance is checked; older missing metadata is reported. Selection cannot broaden a subsystem
scenario into a different official workload; unmatched selectors are recorded.

Run files and ownership:

| File/directory | Contract |
|---|---|
| `run-config.json`, `plan.json` | Fixed selection and code/environment provenance; exact engine/case IDs |
| `run-state.json`, `events.jsonl` | Parent progress/stage state and append-only completion events |
| `numpy-checkpoints/` | Atomic per-case NumPy success/failure records |
| `csharp/`, `csharp-openblas/` | Atomic per-case BDN reports, including raw measurements |
| `logs/`, `selection.json` | Full child output and selection reasons/unmatched cases |
| `numpy-results.json`, `benchmark-report.*` | Rebuilt aggregates and comparisons |

The implementation is split between `scripts/benchmark_session.py`, `scripts/benchmark_selection.py`,
`scripts/numpy_checkpoint.py`, and C# `Infrastructure/BenchmarkCheckpoint.cs`. Matrix resume skips
successful exact cells; subsystem resume skips successful **stages**, and only fresh successful
subsystem output is copied. Legacy history snapshots and pre-checkpoint runs are selection inputs,
not resumable execution state: raw BDN measurements were omitted from snapshots. The audited old
`results/20260906-230207/` contains 4,996 NumPy rows, only 990 copied C# rows, and no final report.

### Official measurement configuration

The C# side runs under `OfficialBenchmarkConfig` (Infrastructure/BenchmarkConfig.cs):

- **InProcessEmit toolchain** — avoids BenchmarkDotNet's out-of-process project search, which
  fails here ("project names need to be unique") because sibling git worktrees under
  `.claude/worktrees/` contain same-named copies of the benchmark project. In-process also
  matches the warm long-lived Python/NumPy process, so the cross-language ratio is fair.
- **In-process timeout 30 min (`OfficialToolchain.InProcess`), and no measured child ever holds the
  console.** BDN's `InProcessEmitToolchain.Instance` carries a 5-minute per-benchmark execution
  timeout that is NOT a soft failure: `InProcessEmitExecutor` THROWS `InvalidOperationException`
  ("takes too long to run"), nothing in BDN catches it, and a class's finished cases live only in
  memory until the class exports — one false timeout discards the class. The 2026-09-07 unary run
  lost 941 finished `UnaryFamilyBenchmarks` cases (3.25 h) that way, and the trigger was the
  **console**: a Pause/Ctrl+S keystroke in the Windows Terminal pane set conhost's
  `CONSOLE_OUTPUT_SUSPENDED` (its cooked `ENABLE_LINE_INPUT` mode; released by the next
  non-modifier key, which conhost swallows), after which conhost parks every `WriteConsole` from
  every process on that console. The BDN worker blocked on its 48th `WorkloadActual` line, the
  5-min timeout threw on the main thread, the runtime's unhandled-exception printer
  (`DefaultCatchHandler` → `PrintToStdErrW` → `NtWriteFile`) blocked on the same console in
  cooperative-GC mode, and the next GC — a low-memory notification handled on the finalizer thread —
  spun `SuspendEE` at 100 % of one core forever waiting to suspend it: alive, not exiting, and
  undebuggable by EventPipe (`dotnet-stack`/`dotnet-counters` hang; a full dump + `clrthreads` shows
  the finalizer marked `(GC)` and the main thread Cooperative inside `NtWriteFile`). Fixes: the
  30-min toolchain; both runners catch a BDN abort in `Program.cs` and exit 70 instead of taking the
  crash path; and `run_benchmark.py`'s `run_logged` sends every measured child (NumPy suites, C#
  shards, NDIter, the matrix subsystems) to `results/<ts>/logs/<phase>.log`, mirrored to the console
  by a daemon tail thread — a suspended console now stalls only the mirror. **Recovery when an
  inherited-console run (an ad-hoc `dotnet run`) does freeze:** press any key in that pane; a process
  already past the timeout then prints the unhandled exception and dies, and the classes it had
  exported are still in `BenchmarkDotNet.Artifacts/results`. Never `dotnet build` the runner while a
  frozen run is alive (its DLLs are locked) — verify in a detached worktree.
- **Iteration time capped at 25 ms** with 50 measured iterations. BDN's default Throughput
  strategy ramps to ~8192 invocations/iteration for nanosecond microbenchmarks; for µs–ms
  array ops that made a single 10M case take ~25 s and the full matrix take days. Capping the
  iteration time lets the pilot pick a per-op invocation count that fits 25 ms — fast ops
  still get hundreds–thousands of invocations, slow ops drop to 1/iteration. (~15× faster,
  all 50 iterations preserved.)
- **Timing basis: best window (min), not the mean.** `merge-results.py` compares each side's
  per-case MINIMUM (BDN `Statistics.Min` / NumPy `min_ms` — both taken AFTER symmetric Tukey outlier
  removal, `OutlierMode.RemoveAll` / `_remove_outliers_tukey`, so a lucky-FAST window cannot become
  the min; BDN's default RemoveUpper trimmed only the slow tail): interference — GC pauses, page-fault
  storms, ambient machine load — only ever *adds* time, and it lands almost entirely in the
  NumSharp side's right tail (measured on a full run: NS mean/min p75 = 1.68 vs NumPy's 1.08,
  enough to move the credible-row geomean **0.86 → 0.99 from the same raw data**), so comparing
  means turned machine state into fake ratio regressions. Per-case means are retained in the JSON
  (`numpy_mean_ms`/`numsharp_mean_ms`) — a large mean/min gap on one side flags a contaminated
  measurement window. The **min-time rule** backing the min is time-budgeted, not a fixed sample
  count: every min-based harness — `numpy_benchmark.benchmark()` and the subsystem / backend
  best-of helpers (layout / operand / cast / fusion / strings / nditer / backends) — runs each case to a
  ~200 ms total window, auto-sizing ~1 ms batched windows for fast ops (a call >20 ms/call runs
  EXACTLY 100 times instead). The C# op-matrix keeps BenchmarkDotNet's fixed 50 iterations / 25 ms
  cap (`OfficialBenchmarkConfig`, unchanged). Note min cannot
  rescue stress that outlasts a whole case (~seconds) — a uniformly slow window inflates the min
  too; that regime is only catchable by re-measuring against a reference (see the contamination
  notes in `benchmark/history/` MANIFESTs).

- **Host stability: locked clock + one performance core** (`scripts/benchmark_host.py`; on by
  default, opt out with `--no-lock-clock` / `--no-pin-core`). Two ambient sources of wall-clock
  variance were measured on the i9-13900K this suite runs on (8 P + 16 E cores). **Turbo boost:**
  the High-performance plan ships "Processor performance boost mode" = **Aggressive**, a setting
  *hidden* from `powercfg -query` until `powercfg -attributes SUB_PROCESSOR <guid> -ATTRIB_HIDE`;
  Min/Max processor state 100 %/100 % does NOT stop it (those cap the non-turbo P0 state, boost sits
  above). A pinned spin load reads 166–174 % "Processor Performance" with boost on, 91–95 % with it
  Disabled — a ~1.7× clock swing that surfaced as a 30–50 % *faster* excursion in 2 of 50 BDN
  iterations that never reproduced, and — because BDN keeps fast outliers (`OutlierMode.RemoveUpper`)
  — became `Statistics.Min`, the harness's best-window basis. **Core placement:** an unpinned thread
  migrates between P-cores of differing boost residency or lands on an E-core (2–3× slower); only the
  nditer probes were pinned. The orchestrator now (a) sets boost to Disabled on the High-performance
  scheme (the one BDN itself activates) for every measured phase — NumPy, C# managed + OpenBLAS, the
  subsystems — and restores it via `atexit` plus a self-heal state file (`results/.clock-lock.json`,
  repaired on the next start after a hard kill); and (b) picks one P-core (first SMT thread of the
  second P-core → logical 2, mask `0x4`, avoiding CPU 0's interrupt work) and exports
  `NUMSHARP_BENCHMARK_AFFINITY`, which `Infrastructure/BenchmarkHost.cs` (called from
  `OfficialBenchmarkConfig`, so BOTH C# runners) and `numpy_benchmark.py` honor. Both sides then run on
  identical silicon at a fixed clock; absolute times drop by the base/boost ratio on both sides
  equally — repeatable ratios instead of peak numbers. **Trap:** a `ctypes.windll.kernel32`
  `SetProcessAffinityMask(GetCurrentProcess(), …)` call with no `argtypes`/`restype` fails
  SILENTLY (the pseudo-handle -1 is truncated to a 32-bit int → invalid HANDLE → returns 0) — the
  probes' `numpy_twins.py` carried exactly that and was never actually pinned; `benchmark_host`
  declares the signatures and reads the mask back, so a pin is proven, never assumed. **Trap: `start /affinity`
  launched from Git Bash does NOT pin:** `cmd //c "start \"\" /wait /b /affinity 14 cmd /c X.cmd"` runs X, but every
  child gets the full mask 0xFFFFFFFF, and the thread migrates to the E-cores, where a memory-bound copy runs at half
  speed (`np.copyto` cells read 0.46× NumPy that way, 1.00× pinned). Launch from PowerShell (`cmd /c 'start "" /wait /b
  /affinity 14 cmd /c X.cmd'`) or through a wrapper that sets its own `ProcessorAffinity` (children inherit it), and read
  the mask a child reports (`[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity`) or
  `Thread.GetCurrentProcessorId()` in the harness. **Every runner
  is covered, not just the op matrix:** a child process inherits its parent's affinity mask at spawn
  (verified child AND grandchild), so each *driver* pins itself after its build — `run_benchmark.py`,
  every `*_sheet.py` through `bench_common.run_cs/run_py` (lazily, at the first measured child),
  `nditer_sheet.collect`, `backend_profiles.py` — and the `dotnet run -c Release -` scripts and Python
  twins they launch are pinned with no code of their own; each also honors the variable standalone.
  The driver-to-driver contract: `NUMSHARP_BENCHMARK_PIN=0` / `NUMSHARP_BENCHMARK_LOCK_CLOCK=0`
  propagate the opt-outs, `NUMSHARP_BENCHMARK_CLOCK_LOCKED=1` says a parent holds the lock (never
  nest — a nested lock would record "Disabled" as the original). **Outliers on BOTH tails, both
  languages:** every BDN config uses `OutlierMode.RemoveAll` and `numpy_benchmark.py` applies the same
  Tukey k=1.5 rule (`_remove_outliers_tukey`, `outliers_removed` recorded per row) — BDN's default
  `RemoveUpper` kept the fast turbo window and handed it to `Statistics.Min`.

The language merge keys on `(op, dtype, N)`. The targeted backend harness then measures all 39
backend-sensitive APIs under Managed C# and OpenBLAS, capturing MissingBackendException and
NotSupportedException as availability. `merge-backend-profiles.py` joins on
`(op, dtype, N, scenario)` and publishes both profiles plus the fastest valid exact-cell result.

**Op coverage** spans comparison, bitwise, logic, NaN-aware reductions, statistics,
sorting/searching, linear algebra, selection (`where`), and unary extras (cbrt/reciprocal/
square/negative/positive/trunc) in addition to the original arithmetic/unary/reduction/
broadcast/creation/manipulation/slicing suites.

After the backend-profile merge, the orchestrator runs the **NDIter iterator benchmark**
(`benchmark/nditer/`, via `nditer_sheet.py` + `nditer_cards.py`) and appends its sheet to
`benchmark-report.md` as its own section (`--skip-nditer` opts out). That harness has a
different result model — *aspect × cache-tier* (construction, traversal, reductions, selection,
dtypes, pathologies, dividends) rather than op/dtype/N — so it is **appended, not merged**: it
measures the iterator machinery the op matrix cannot isolate. It is file-based and
section-isolated (each section runs in its own subprocess); a section that hits NumSharp's known
intermittent AccessViolation across all retries is reported **NA / IGNORED** with a header rather
than crashing the run. See `benchmark/nditer/README.md` for the harness internals. Both the
`.github/workflows/benchmark.yml` post-release workflow and this entry point produce the same
unified report + the two summary cards (`cards/ops.png`, `cards/cat.png`).

After NDIter, the orchestrator runs five more **complementary subsystems** that fill axes the
op/dtype/N matrix cannot express, each appended as its own report section (and `--skip-layout`
/ `--skip-operand` / `--skip-cast` / `--skip-fusion` / `--skip-strings` opt out):

| Subsystem | Dir | What it adds | Result model |
|-----------|-----|--------------|--------------|
| **Layout** | `benchmark/layout/` | reduction / copy / elementwise across the 8 layouts (C/F/T/sliced/strided/negrow/negcol/bcast) — the op matrix is C-contiguous only | op × layout × dtype ratio matrix |
| **Operand** | `benchmark/operand/` | 1-D (contig/strided/reversed), scalar operand, mixed operand layouts (C+F, C+T), binary broadcast (row/col) — classes the per-operand grid can't express | case × dtype ratio table |
| **Cast** | `benchmark/cast/` | full `astype` src→dst × 8 layouts at 1M — no op-matrix coverage at all | 15×15 per-layout ratio matrices |
| **Fusion** | `benchmark/fusion/` | `np.evaluate` fused vs unfused np.* chains (+ NumPy context) | fixed-expression report (fenced) |
| **Strings** | `benchmark/strings/` | text computation over S / U / StringDType — comparisons, concatenation and repetition, the reductions, sorting / searching / sets, the np.strings functions and the text → number cast, on data kinds that separate the kernels' cases (short ASCII, non-ASCII, long arena texts, missing values, digits) at 1K / 100K (1M for a core set) and stepped views — the op matrix has no string dtype at all | op × data kind × size ratio tables, geomeans by family / dtype / size |

Each appended subsystem mirrors NDIter's shape: a NumSharp `*_bench.cs` (fed on stdin via
`dotnet run -c Release -`, the author's absolute `#:project` path rewritten to the running
checkout) + a NumPy `*_bench.py` twin emitting identical keys, merged and rendered by a
`*_sheet.py` to a committed `*_results.md`. The shared build/run/parse plumbing lives in
`benchmark/scripts/bench_common.py`. The convention is **NPY/NS** throughout
(ratio = NumPy_ms / NumSharp_ms, **>1.0 = NumSharp faster**).

**Strings runs the NumPy twin first.** `strings_bench.py` writes every array it times with `np.save` into a
temporary directory (`NUMSHARP_STRINGS_BENCH_DATA`; a `StringDType` array as NumPy's pickle), and
`strings_bench.cs` loads the same files with `np.load_npy(path, allow_pickle: true)`, so both sides time the very
same texts; the sheet deletes the directory afterwards. Its best-of helper caps a call over 20 ms at ~1 s of
single-call rounds (5 to 100) instead of a fixed 100 — the sheet has about a hundred such cells per side (NumPy's
object-path string functions and the 1M core set). `np.sum` of a `StringDType` array is timed at 1K only: NumPy's is
quadratic (155 s for 100K texts of 20–40 characters). A call one side refuses for a data kind (NumPy has no loop
for it) has no comparand and no cell.

**The full strings evaluation (`strings_full_sheet.py`) is a standalone sheet, not a subsystem of the official run.**
It times every text operation over `S` / `U` / `StringDType` (casts between every text class and the numbers, every
`NDStringCopy` route and store, the dtype layer, ufuncs, reductions, sorts and sets, all 46 `np.strings` names, `np.char`,
the chararray members and operators, indexing, creation, printing, `.npy` / text I/O) at 1K and 100K: ~2,900 keys, about
20 minutes per side. The same twin protocol as the strings subsystem, plus three rules of its own: (1) each side computes
a result signature (dtype, shape, total text length / NA count, True count or sum) and the join flags a cell whose two
results differ (the evaluation lists the 8 it found, all NumPy defects or `np.empty`'s uninitialized `S` bytes); (2) the
cases NumPy 2.4.2 segfaults on (`np.intersect1d` / `np.setxor1d` over `StringDType`) or cannot finish (`np.setdiff1d`
over `StringDType` at 100K, quadratic) are constants in the NumPy twin (`NUMPY_CRASHES` / `NUMPY_STALLS`), printed as
`CRASH` / `SKIP` lines and kept as NumSharp-only rows; (3) it pins both languages to two P-cores
(`NUMSHARP_BENCHMARK_AFFINITY=0x14` unless already set), because one pinned CPU starves .NET's tier-1 compiler.
`--render-only <numpy.tsv> <numsharp.tsv>` re-renders the sheet from saved outputs; `--filter` takes key prefixes (an
entry ending in `$` is one exact key, so a 1K key does not also select its 100K twin).

### History snapshots & the publish ritual

A full run ends by writing a **committable snapshot** — this is *what we commit and
reference*, distinct from the gitignored raw scratch:

| Path | Tracked? | Contents |
|------|----------|----------|
| `benchmark/results/<timestamp>/` | ❌ gitignored | raw per-run scratch: per-suite NumPy JSONs, BenchmarkDotNet per-class reports, the merged json/csv. Ephemeral. |
| `benchmark/history/<date>_<sha>/` | ❌ gitignored | the snapshot: MANIFEST + combined/separate profile JSON + report/csv + NumPy input + subsystem results + cards. Published to the orphan `data` branch (NOT committed to master). |
| `benchmark/history/latest` | ❌ gitignored symlink | relative symlink → the newest LOCAL snapshot: `benchmark/history/latest/benchmark-report.md`. The durable copy the docs site reads is `benchmark/latest/` on the `data` branch (via the `refs/data` submodule). |

`benchmark/scripts/snapshot_history.py` assembles the snapshot, repoints `latest`, and
auto-generates `MANIFEST.md` (provenance, env, methodology, headline geomeans, NDIter/Cast
headlines). `run_benchmark.py` invokes it only after a successful publication-eligible full
`measure` run (skip with `--no-history`):

```bash
python run_benchmark.py --depth measure                   # full successful run writes history/<date>_<sha>/ + latest
python benchmark/scripts/snapshot_history.py              # (re)build from newest results/ at HEAD
python benchmark/scripts/snapshot_history.py --commit     # also git-commit the snapshot + latest
python benchmark/scripts/snapshot_history.py \
    --results-dir benchmark/results/<ts> --snap-name <date>_<sha> --head <sha>   # after-the-fact
```

The folder is `<date>_<HEAD-short-sha at snapshot time>` (the benchmarked commit; the MANIFEST
records the dirty/WIP state when the tree isn't clean). Raw BenchmarkDotNet per-class JSON
(~tens of MB) is **not** persisted — regenerable. **Publishing to the `data` branch is automatic:** an
eligible full `run_benchmark.py` then publishes the snapshot straight into the **`refs/data`** submodule
via `tools/dashboard_data/publish.py --pull --commit` — pull `data` to its tip, override `benchmark/latest/`,
and commit locally on branch `data` (opt out with `--no-data-publish`); push `refs/data` when ready. The
other three kinds get the same flow through `python tools/dashboard_data/refresh_data.py [--type <t>|all]
[--push]`. The post-release `.github/workflows/benchmark.yml` publishes via its own throwaway worktree and
pushes + redeploys the docs. master carries **no** benchmark data — the docs site reads it from the `data`
branch via the `refs/data` submodule.

### Quick Start (PowerShell, Windows)

```powershell
# Full suite with report
.\run-benchmarks.ps1

# Quick NumPy-only
.\run-benchmarks.ps1 -Quick -SkipCSharp

# Specific suite
.\run-benchmarks.ps1 -Suite arithmetic -Type float64
```

### C# Interactive Menu

```bash
cd NumSharp.Benchmark.CSharp
dotnet run -c Release -f net10.0
```

Menu options:
1. Dispatch Mechanism Comparison
2. Fusion Pattern Benchmarks
3. NumSharp Current Performance
4. DynamicMethod Emission
5. Arithmetic Operations
6. Unary Operations
7. Reduction Operations
8. Broadcasting Operations
9. Array Creation Operations
10. Shape Manipulation
11. Slicing Operations
12. Multi-dimensional Arrays
A. All Benchmarks
Q. Quick smoke test

### C# Command-Line

```bash
# Filter by name pattern
dotnet run -c Release -- --filter "*Add*"

# Specific job type
dotnet run -c Release -- --job Short --filter "*"

# JSON export
dotnet run -c Release -- --exporters json

# Multiple filters
dotnet run -c Release -- --filter "*Arithmetic*,*Reduction*"
```

### Python Standalone

```bash
cd NumSharp.Benchmark.Python

# All with JSON
python numpy_benchmark.py --output ../benchmark-report.json

# Quick arithmetic only
python numpy_benchmark.py --quick --suite arithmetic

# Specific type and size
python numpy_benchmark.py --type float32 --size medium
```

---

## Adding New Benchmarks

### C# Benchmark Template

```csharp
using BenchmarkDotNet.Attributes;
using NumSharp;
using NumSharp.Benchmark.CSharp.Infrastructure;

namespace NumSharp.Benchmark.CSharp.Benchmarks.YourCategory;

/// <summary>
/// Brief description of what this benchmarks.
/// </summary>
[BenchmarkCategory("YourCategory", "SubCategory")]
public class YourBenchmarks : TypedBenchmarkBase
{
    private NDArray _a = null!;
    private NDArray _b = null!;

    // Array sizes to test
    [Params(ArraySizeSource.Small, ArraySizeSource.Medium, ArraySizeSource.Large)]
    public override int N { get; set; }

    // Types to test (override for custom selection)
    public override IEnumerable<NPTypeCode> Types => TypeParameterSource.CommonTypes;

    [GlobalSetup]
    public void Setup()
    {
        _a = CreateRandomArray(N, DType);
        _b = CreateRandomArray(N, DType, seed: 43);  // Different seed
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _a = null!;
        _b = null!;
        GC.Collect();
    }

    [Benchmark(Description = "Operation description")]
    [BenchmarkCategory("SubCategory")]
    public NDArray YourOperation() => np.your_operation(_a);

    [Benchmark(Description = "Another operation")]
    [BenchmarkCategory("AnotherSubCategory")]
    public NDArray AnotherOperation() => _a + _b;
}
```

### Python Benchmark Template

```python
def run_your_benchmarks(n: int, dtype_name: str, iterations: int) -> List[BenchmarkResult]:
    """Benchmark your operations."""
    results = []
    dtype = DTYPES[dtype_name]

    # Setup
    np.random.seed(42)
    a = create_random_array(n, dtype_name, seed=42)
    b = create_random_array(n, dtype_name, seed=43)

    # Benchmark 1
    def your_operation(): return np.your_operation(a)
    r = benchmark(your_operation, n, iterations=iterations)
    r.name = f"np.your_operation ({dtype_name})"
    r.category = "YourCategory"
    r.suite = "YourSuite"
    r.dtype = dtype_name
    results.append(r)

    # Benchmark 2
    def another_operation(): return a + b
    r = benchmark(another_operation, n, iterations=iterations)
    r.name = f"a + b ({dtype_name})"
    r.category = "AnotherCategory"
    r.suite = "YourSuite"
    r.dtype = dtype_name
    results.append(r)

    return results
```

### Adding to main()

```python
# In main():
if args.suite in ["yoursuite", "all"]:
    for dtype in dtypes_to_run:
        results = run_your_benchmarks(args.n, dtype, args.iterations)
        all_results.extend(results)
```

### Updating Program.cs Menu

```csharp
// Add to menu:
Console.WriteLine("13. Your New Benchmarks");

// Add to switch:
"13" => ["--filter", "*YourBenchmarks*"],
```

### Updating run-benchmarks.ps1

```powershell
# Add to $filter switch:
'yoursuite' { "*YourBenchmarks*" }

# Add to ValidateSet:
[ValidateSet('all', ..., 'yoursuite')]
```

---

## Type System

### NumSharp NPTypeCode to NumPy dtype Mapping

| NPTypeCode | C# Type | NumPy dtype | Size (bytes) |
|------------|---------|-------------|--------------|
| Boolean | bool | bool | 1 |
| Byte | byte | uint8 | 1 |
| SByte | sbyte | int8 | 1 |
| Int16 | short | int16 | 2 |
| UInt16 | ushort | uint16 | 2 |
| Int32 | int | int32 | 4 |
| UInt32 | uint | uint32 | 4 |
| Int64 | long | int64 | 8 |
| UInt64 | ulong | uint64 | 8 |
| Char | char | uint16 | 2 |
| Half | System.Half | float16 | 2 |
| Single | float | float32 | 4 |
| Double | double | float64 | 8 |
| Decimal | decimal | float128* | 16 |
| Complex | System.Numerics.Complex | complex128 | 16 |

All **15** NumSharp dtypes are swept by the official op matrix and the cast subsystem.

*Note: NumPy's float128 is platform-dependent and not exactly equivalent to C# decimal; the cast subsystem reports `—` for Decimal cells (no NumPy counterpart).*

### Type Selection Guidelines

| Operation Type | Use Types |
|----------------|-----------|
| Arithmetic (+, -, *, /) | `ArithmeticTypes` |
| Transcendental (sqrt, exp, log, trig) | `TranscendentalTypes` |
| Reduction (sum, mean) | `ArithmeticTypes` |
| Variance/StdDev | `TranscendentalTypes` |
| Comparison | `AllNumericTypes` |
| Quick benchmarks | `CommonTypes` or `MinimalTypes` |

---

## NumSharp API Patterns

### Array Creation

```csharp
// NumSharp requires Shape, not int
np.zeros(new Shape(N), typeCode);           // NOT np.zeros(N, typeCode)
np.ones(new Shape(N), typeCode);
np.empty(new Shape(N), typeCode);
np.full(new Shape(N), value, typeCode);

// Scalar creation
NDArray.Scalar(value, typeCode);            // NOT np.array(value)
```

### Rounding

```csharp
// NumPy 2.x's np.round (np.around is its alias); np.round_ went with NumPy 2.0
np.round(_a);
np.around(_a);
```

### Power

```csharp
// NumSharp np.power only accepts ValueType exponents
np.power(_a, 2);                            // OK
np.power(_a, 0.5);                          // OK
np.power(_a, _b);                           // NOT SUPPORTED - use _a * _b
```

### Type Conversion

```csharp
// astype for conversion
_a.astype(NPTypeCode.Float64);
_a.astype(np.float64);

// copy vs view
_a.copy();                                  // Always creates copy
np.copy(_a);                                // Same as above
```

### Slicing Syntax

```csharp
// String-based slicing
_arr["100:1000"];                           // Contiguous slice
_arr["::2"];                                // Every 2nd element
_arr["::-1"];                               // Reversed
_arr["10:100, :"];                          // 2D row slice
_arr[":, 10:100"];                          // 2D column slice (strided)
```

---

## Common Issues & Solutions

### Build Error: Type object has no attribute 'type'

**Python error**: `AttributeError: type object 'numpy.int32' has no attribute 'type'`

**Cause**: Using `dtype.type(5)` instead of `dtype(5)`

**Fix**:
```python
# Wrong
scalar = dtype.type(5)

# Correct
scalar = dtype(5)
```

### Build Error: Cannot reshape array

**Python error**: `ValueError: cannot reshape array of size X into shape (Y,Z)`

**Cause**: Integer division means `rows * cols != n`

**Fix**:
```python
rows = int(np.sqrt(n))
cols = n // rows
actual_n = rows * cols  # May be slightly less than n
arr_1d = np.random.random(actual_n)  # Use actual_n
```

### Build Error: CS8377 - Type must be non-nullable value type

**C# error**: `np.array<T>(params T[])` fails when T is object

**Cause**: `GetScalar` returns `object`, not `ValueType`

**Fix**:
```csharp
// Wrong
_scalar = np.array(GetScalar(DType, 5.0)).astype(DType);

// Correct
_scalar = NDArray.Scalar(GetScalar(DType, 5.0), DType);
```

### Build Error: CS0117 - 'np' does not contain definition for 'round_'

**Cause**: NumPy 2.0 removed `np.round_`, and NumSharp followed: the function is `np.round` (or its alias `np.around`)

**Fix**:
```csharp
// Wrong
np.round_(_a);

// Correct
np.round(_a);
// or
np.around(_a);
```

### Build Error: File is locked

**Error**: `The file is locked by: "NumSharp.Benchmark.CSharp (PID)"`

**Cause**: Previous benchmark run is still executing

**Fix**: Wait for process to complete or kill it manually

### PowerShell Variable Conflict

**Error**: `The value Microsoft.PowerShell.Commands.GroupInfo is not a valid value for the Suite variable`

**Cause**: Local variable `$suite` conflicts with parameter `$Suite`

**Fix**: Rename local variable to `$suiteGroup` or similar

---

## Performance Interpretation

### What the Numbers Mean

| Time Range | Interpretation |
|------------|----------------|
| < 0.1 ms | O(1) operation (view creation, metadata) |
| 0.1 - 1 ms | Small overhead + minimal computation |
| 1 - 10 ms | Cache-efficient operations |
| 10 - 50 ms | Memory-bound operations |
| 50 - 200 ms | Complex operations (trig, var/std) |
| > 200 ms | Multi-pass or unoptimized |

### Memory Bandwidth Expectations

For 10M elements:
- float32 (40 MB) read: ~5 ms theoretical minimum
- float64 (80 MB) read: ~10 ms theoretical minimum
- Operations should be within 2-5x of theoretical minimum

### What Affects Performance

1. **Memory layout**: Contiguous > strided > random access
2. **Cache utilization**: L1 > L2 > L3 > RAM
3. **SIMD**: Vectorized operations are 4-8x faster
4. **Type size**: Smaller types = more elements per cache line
5. **Complexity**: Arithmetic < transcendental < trig

### NumPy Advantages (Why It's Fast)

1. **BLAS/LAPACK**: Highly optimized linear algebra
2. **AVX/SSE**: SIMD vectorization throughout
3. **C implementation**: No GC overhead
4. **Memory pools**: Reduced allocation overhead
5. **Expression templates**: Some kernel fusion

### NumSharp Advantages

1. **.NET integration**: Type safety, tooling, ecosystem
2. **Unmanaged memory**: No GC pressure for large arrays
3. **View semantics**: Zero-copy slicing
4. **Future potential**: SIMD via DynamicMethod emission

---

## CI Integration

> **The actual CI is `.github/workflows/benchmark.yml`** — a post-release / manual-dispatch run of
> `run_benchmark.py` that commits the refreshed report + cards + `history/` snapshot and redeploys the
> docs (see [Reports & UI surfaces → How CI publishes](#reports--ui-surfaces)). The JSON-export
> commands and the `CI Workflow Example` below are **illustrative templates**, not a description of
> that workflow (e.g. it does not run weekly, and it uses `run_benchmark.py`, not raw per-tool `dotnet
> run --exporters json`).

### JSON Export

```bash
# Python (from benchmark/ directory)
python NumSharp.Benchmark.Python/numpy_benchmark.py --output benchmark-report.json

# C#
cd NumSharp.Benchmark.CSharp
dotnet run -c Release -- --exporters json
# Results in BenchmarkDotNet.Artifacts/results/*.json
```

### CI Workflow Example

```yaml
name: Benchmarks

on:
  push:
    branches: [master]
  schedule:
    - cron: '0 0 * * 0'  # Weekly

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Setup .NET
        uses: actions/setup-dotnet@v4
        with:
          dotnet-version: '10.0.x'

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'

      - name: Install NumPy
        run: pip install numpy tabulate

      - name: Run NumPy benchmarks
        run: |
          cd benchmark
          python NumSharp.Benchmark.Python/numpy_benchmark.py --quick --output benchmark-report.json

      - name: Run NumSharp benchmarks
        run: |
          cd benchmark/NumSharp.Benchmark.CSharp
          dotnet run -c Release -- --job Short --exporters json

      - name: Upload results
        uses: actions/upload-artifact@v4
        with:
          name: benchmark-results
          path: |
            benchmark/benchmark-report.json
            benchmark/NumSharp.Benchmark.CSharp/BenchmarkDotNet.Artifacts/
```

### Regression Detection

Use the official selector to preserve size, dtype, scenario, backend, timing basis, and provenance:

```bash
python run_benchmark.py --rerun degraded --from-results results/current --baseline results/baseline --regression-percent 10 --plan-only
```

Inspect `selection.json`, then resume the saved plan. The threshold compares same-profile
NumSharp minimum time, not a name-only mean or a NumPy/NumSharp ratio. See
[Durable runs and targeted reruns](#durable-runs-and-targeted-reruns).

---

## Quick Reference

### Common Commands

```powershell
# Full benchmark with report
.\run-benchmarks.ps1

# Quick NumPy only
.\run-benchmarks.ps1 -Quick -SkipCSharp

# Specific suite
.\run-benchmarks.ps1 -Suite arithmetic

# C# interactive
cd NumSharp.Benchmark.CSharp && dotnet run -c Release

# C# specific filter
dotnet run -c Release -- --filter "*Sum*" --job Short

# Python specific
python NumSharp.Benchmark.Python/numpy_benchmark.py --suite reduction --type float64 --quick
```

### File Locations

| Item | Location |
|------|----------|
| **Official orchestrator** | `run_benchmark.py` |
| C# benchmarks | `NumSharp.Benchmark.CSharp/Benchmarks/` |
| Infrastructure | `NumSharp.Benchmark.CSharp/Infrastructure/` |
| Python benchmarks | `NumSharp.Benchmark.Python/numpy_benchmark.py` |
| Subsystem sheets | `{nditer,layout,operand,cast,fusion,strings}/*_sheet.py` |
| Helper scripts | `scripts/{merge-results,bench_common,snapshot_history,render_dashboard}.py` |
| Generated report (canonical) | `benchmark-report.md` |
| Orientation guide | `README.md` (a static guide to this folder — **not** the report) |
| ASCII dashboard | `benchmark-dashboard.md` (from `scripts/render_dashboard.py`; gitignored) |
| Rich DocFX dashboard (the UI) | `docs/website-src/docs/benchmarks-dashboard.md` (hand-built HTML/JS) |
| Committed snapshots | `history/<date>_<sha>/` + `history/latest` (symlink) |
| Results JSON / scratch | `benchmark-report.json`; raw per-run under `results/<ts>/` (gitignored) |
| C# JSON | `NumSharp.Benchmark.CSharp/BenchmarkDotNet.Artifacts/results/` |
| Report generator (legacy) | `run-benchmarks.ps1` |
| CI publisher | `.github/workflows/benchmark.yml` (post-release / manual dispatch) |

### Type Shorthand

| Short | Full | NumPy |
|-------|------|-------|
| i32 | Int32 | int32 |
| i64 | Int64 | int64 |
| f32 | Single | float32 |
| f64 | Double | float64 |
| u8 | Byte | uint8 |
| bool | Boolean | bool |

---

*Last updated: 2026-08-21*
*Benchmark suite version: 5.0 — `run_benchmark.py` orchestrator: 18-suite API-complete op matrix + unified Managed/OpenBLAS profiles + six complementary subsystems + committable history snapshots; NPY/NS convention.*
