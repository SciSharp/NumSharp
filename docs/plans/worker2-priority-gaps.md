# Worker2 gaps in the fifteen journey5 priorities

This pass starts at `b094df6c` after the exponential changes. It keeps the 532 ranked pair keys and their original priority numbers from the [journey5 survey](journey5-refresh-15.md). The primary target is a worker2 geometric mean above 1 for each selected family, with the same check per dtype. A fast Windows result cannot offset a worker2 shortfall.

| Step | Status |
| --- | --- |
| Freeze both Release engines and the original group, member, dtype and tier weights | Complete at `b094df6c` |
| Remeasure every ranked case on Windows and worker2 | Windows complete, worker2 awaiting a quiet window |
| Localize the gaps by dtype, function and tier | In progress. The previous direct comparison left complex FFT at 0.917× and real FFT at 0.983× on worker2. |
| Improve three families | Implemented in the performance worktree. Candidate frozen at `74f968d6` |
| Verify dtypes, layouts, errors, bounds, fallback paths and oracle verdicts on .NET 8 and 10 | [22,196 checks](worker2-priority-gaps-checks.csv) complete. Both Windows unit suites passed. Final oracle replay in progress. |
| Replay matched workloads against both engines and NumPy in both orders | First Windows pass complete. Retest the Linux cube-root path in the final binaries. |
| Integrate the verified code into journey5 | Pending |

Ratios are NumPy time divided by NumSharp time. A speedup divides previous NumSharp time by candidate NumSharp time. The workload table and separate stress tests have different purposes. Extra layouts and new test sizes never change a ranked denominator.

## Why these three groups

The previous ranking preceded the last Fourier and unary changes. These are the last **historical** .NET 10 comparisons that motivated this round. They use the [earlier Fourier replay](journey5-refresh-15-effect.csv) and the [powers and roots survey](journey5-refresh-15-dtypes.csv). Each row compares the same dtype on the two machines.

| Group | Dtype | Windows | Worker2 |
| --- | --- | ---: | ---: |
| #6 Complex FFT | int32 | 1.924× | 0.910× |
| | float64 | 1.947× | 0.922× |
| | complex128 | 1.875× | 0.919× |
| #7 Real FFT | int32 | 1.970× | 0.963× |
| | float64 | 1.897× | 1.003× |
| #10 Powers and roots | int32 | 1.778× | 0.655× |
| | float64 | 1.346× | 0.554× |
| | float32 | 1.508× | 1.005× |
| | float16 | 2.433× | 3.139× |

The other completed groups have their own before-and-after records for [hyperbolic](hyperbolic-journey5.md), [exponential](exponential-journey5.md) and [logarithms](logarithms-journey5.md). The earlier [float64 arcsin](dense-arcsin.md) result applies to one member of inverse trig.
