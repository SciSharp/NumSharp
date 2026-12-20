# Dense float64 arctan2

Follow-up to the [fifteen-group study](cross-host-optimization.md). Baseline is journey5 `391207b7`. Work continues on `perf/atan2-journey5`.

| Stage | Status | Evidence for acceptance |
| --- | --- | --- |
| Reproduce the worker2 bottleneck | Complete | Unary 10M inputs match the study hashes. A five-round pilot on .NET 10 measured NumSharp 349.51 ms and NumPy 50.58 ms. |
| Prototype a vector loop | Complete | The AVX2 and FMA prototype improved both hosts. The final engine matched the host scalar bits on 100,663,296 pairs per host and runtime. |
| Integrate the proven subset | Complete | `2a5651f5` selects the loop in the dense mixed kernel cache. Overlap, hardware and range checks protect the fallback. |
| Differential and safety tests | In progress | Both hosts, Release .NET 8 and 10, all 15 dtype codes, layout and flag variations, tails, guard pages and FuzzMatrix. |
| Performance and decision | In progress | Interleave frozen before, after and NumPy. Check parity before timing, repeat in reverse order, record worker2 host interference and retain negative results. |

The branch pins NumPy 2.5.4. A separate local 2.4.2 replay agrees on the original 10M random fixture. On worker2, NumPy's vector loop already differs from its scalar counterpart by one ULP for 774,776 pairs. The candidate must keep the old engine's bytes on both machines. Track that comparison separately from the NumPy differential.
