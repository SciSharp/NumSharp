# Implementing the fifteen DefaultEngine priorities

This work follows the [fresh two-host screen](cross-host-groups-15.md). The frozen baseline is `5c264e9b` on `journey5`, the commit that recorded the screen. Both timing processes load the same probe assembly. Each loads its own Release NumSharp DLL. No timings from the older study count as proof of improvement.

## Work queue

| Study rank | Family | First change to prove | Status |
|---|---|---|---|
| 1 | Inverse trig | Strided promotion and the separate double arctan2 gap | Investigating |
| 2 | Hyperbolic | Reuse the existing promoting loops on slices | Investigating |
| 3 | Exponential | Double exp2 with scalar fallback near rounding boundaries | In verification |
| 4 | Inverse hyperbolic | Strided promotion | Investigating |
| 5 | Logarithms | Strided promotion | Investigating |
| 6 | Complex FFT | Repeated inputs and layout costs | Queued |
| 7 | Real FFT | Repeated inputs and layout costs | Queued |
| 8 | Circular trig | Strided promotion | Investigating |
| 9 | Tensor products | Transposed vecmat without matrix packing | In verification |
| 10 | Powers and roots | Reuse the promoted cbrt result | In verification |
| 11 | Partition | Repeated slices and index outputs | Queued |
| 12 | Ranges and grids | Range generation | Queued |
| 13 | Unique | Broadcast inputs | Queued |
| 14 | Sort | Repeated slices and index outputs | Queued |
| 15 | FFT frequencies | Fill the final array directly | Queued |

## Acceptance

1. Probe NumPy first. Exercise all applicable dtype codes and record unsupported combinations. Compare each candidate to the old engine including output bytes, dtype, shape, flags, strides and errors. Track pre-existing differences from NumPy separately. Never award speedups to an invalid pair.
2. Check dense C and F inputs, transpose, offset and step to the end of the allocation, reverse in both directions, read-only, alignment metadata, physical misalignment and zero-stride rows, columns and scalars. Include empty arrays, size one, odd tails, dispatch boundaries, nonfinite values, saturation and late table misses. Keep masked and aliased calls under test.
3. Run the unit suite and differential oracle. Run the focused tests with guard pages and reduced vector support. Record host-specific skips.
4. Time pinned Release .NET 8 and 10 alongside NumPy on Windows and worker2. Warm first and alternate the order. Discard a whole affected round on worker2 when the host monitor flags any of its samples. Repeat borderline cases separately. Record the old and new times, old/new speedup and NPY/NS. Confirm gains on the target workload and examine losses on controls before integrating.
5. Advance `journey5` only after verifying the exact candidate. Retain raw logs, hash manifests and the machine-readable comparisons.
