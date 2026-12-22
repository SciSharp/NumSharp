# Journey5 performance survey after partition

**22 December 2026 · In progress.** The starting point for all comparisons is `45e8d06e` on `journey5`. The [previous scorecard](worker2-priority-gaps.md) covers the earlier interventions. No timings carry forward into the ranking here.

| Stage | Status | Acceptance check |
| --- | --- | --- |
| Inventory | Complete | Freeze the same 4,163 deterministic DefaultEngine calls, compare the operation, dtype, tier, input dimensions and group for each key. |
| Discovery on Windows and worker2 | Complete | Fresh Release .NET 10 and NumPy 2.5.4 measurements, matched inputs and result checks, monitoring on worker2. |
| Freeze the new priorities | Complete | Use the first 15 multi-member groups from [rank15](../../benchmark/layout/groups/rank15.py), retaining excluded calls with reasons. |
| Exercise layouts | Running | Keep dtype, layout, flag and edge results separately from the ranked workload. |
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
