# Why the remaining dtype scores differ on worker2

**22 December 2026.** The [top-15 scorecard](worker2-priority-gaps.md#top-15-status) now has 25 of 46 ranked group and dtype combinations above NumPy on worker2. Of the remaining 21, **19 beat NumPy on Windows**. Float64 tensor products and int32 partition still trail on both machines.

## What would move a score above one

The following are break-even calculations using the original equal weights. They are targets for experiments. They do not predict the gains of an implementation. If just one of *m* members improves by a factor of *s*, the geometric mean increases by *s* raised to the power 1/*m*. Each target holds every other member fixed. A gain in only one tier or one constituent dtype has less effect.

| Goal | Current worker2 score | Candidate member | Member speedup to reach 1× | First comparison |
| --- | ---: | --- | ---: | --- |
| #2 inverse trig int32 | 0.988× | arctan | 1.048× | Compare promotion and lookup cost on dense and stepped inputs, including a late table miss |
| #5 logarithms float64 | 0.957× | log10 | 1.193× | Separate the ordinary vector loop from scalar repairs around powers of ten |
| #1 hyperbolic float32 | 0.902× | cosh | 1.362× | Profile range reduction and overflow handling against the current vector loop |
| #11 partition overall | 0.717× | partition | 1.948× | Time copying, block scanning and swapping separately, retaining the pivot and tie order |
| #8 circular trig overall | 0.653× | tan | 3.590× | Measure range reduction and scalar fallbacks by precision on each CPU |

In the inverse groups, all float32 and float64 members are below 1×. The near-parity int32 opportunity is only one dtype. An int32 improvement alone would leave a large floating-point gap.

## Cross-host times

**W/L** is worker2 time divided by local Windows time for the same library. A W/L of 0.5× means the library takes half as long on worker2. For the NPY/NS columns, higher is better. The last column identifies the lowest-scoring member within the dtype on worker2.

| Priority | Group | Dtype | Windows NPY/NS | Worker2 NPY/NS | NumPy time W/L | NumSharp time W/L | Lowest member on worker2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Hyperbolic | float32 | 4.813× | 0.902× | 0.164× | 0.875× | `cosh` 0.780× |
| 1 | Hyperbolic | float64 | 1.421× | 0.613× | 0.238× | 0.551× | `cosh` 0.390× |
| 2 | Inverse trig | float16 | 1.082× | 0.921× | 1.038× | 1.219× | `arctan2` 0.921× |
| 2 | Inverse trig | float32 | 1.078× | 0.097× | 0.106× | 1.177× | `arctan2` 0.082× |
| 2 | Inverse trig | float64 | 1.517× | 0.277× | 0.250× | 1.370× | `arccos` 0.178× |
| 2 | Inverse trig | int32 | 3.207× | 0.988× | 0.422× | 1.371× | `arctan` 0.592× |
| 3 | Inverse hyperbolic | float32 | 1.069× | 0.160× | 0.127× | 0.845× | `arctanh` 0.132× |
| 3 | Inverse hyperbolic | float64 | 1.045× | 0.203× | 0.294× | 1.516× | `arctanh` 0.138× |
| 4 | Exponential | float32 | 1.707× | 0.606× | 0.293× | 0.826× | `expm1` 0.286× |
| 4 | Exponential | float64 | 1.071× | 0.806× | 0.344× | 0.457× | `expm1` 0.710× |
| 5 | Logarithms | float32 | 2.242× | 0.825× | 0.256× | 0.696× | `log10` 0.518× |
| 5 | Logarithms | float64 | 1.070× | 0.957× | 0.351× | 0.392× | `log10` 0.665× |
| 8 | Circular trig | float32 | 1.385× | 0.364× | 0.415× | 1.576× | `tan` 0.127× |
| 8 | Circular trig | float64 | 1.090× | 0.533× | 0.925× | 1.891× | `tan` 0.164× |
| 9 | Tensor products | float64 | 0.828× | 0.824× | 1.858× | 1.869× | `matmul` 0.543× |
| 11 | Partition | float32 | 1.415× | 0.872× | 0.763× | 1.239× | `partition` 0.712× |
| 11 | Partition | float64 | 1.374× | 0.840× | 0.763× | 1.247× | `partition` 0.755× |
| 11 | Partition | int32 | 0.920× | 0.567× | 0.777× | 1.262× | `partition` 0.362× |
| 11 | Partition | int64 | 1.520× | 0.635× | 0.542× | 1.297× | `partition` 0.500× |
| 13 | Sort | float64 | 1.305× | 0.790× | 0.790× | 1.306× | `sort` 0.560× |
| 14 | Unique | float64 | 1.194× | 0.741× | 0.848× | 1.366× | `unique_values` 0.670× |

- In **seven** cases both libraries were faster on worker2. NumPy improved more. For float64 logarithms, NumPy took 35.1% of its Windows time and NumSharp took 39.2%.
- In **twelve** cases NumPy ran faster and NumSharp ran slower. For float32 inverse trig, NumPy took 10.6% of its Windows time while NumSharp took 117.7%.
- In **two** cases both libraries took longer. Float16 inverse trig and float64 tensor products lost more time in NumSharp. The float64 tensor ratios were nearly the same across hosts.

Use the [summary script](../../benchmark/layout/groups/summarize_priority_gaps.py) to reproduce these numbers. The script checks that multiplying Windows NPY/NS by NumPy W/L and dividing by NumSharp W/L yields worker2 NPY/NS. It uses the [fixed screen](worker2-priority-gaps-screen.csv) for untouched groups and the [Fourier and powers](worker2-priority-gaps-paired.csv) and [products and broadcasts](worker2-priority-products-paired.csv) .NET 10 pairs for the changed groups. These times capture the host, OS, runtime and numerical library together. They cannot identify a particular SIMD instruction as the cause.
