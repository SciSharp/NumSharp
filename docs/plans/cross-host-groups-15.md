# Remeasure fifteen DefaultEngine performance gaps

## Scope and status

Freeze `journey5` at `7483cd8b07fc45fb62b4e6c05b2314665ab235a8` on December 20, 2026.
Use a separate worktree. Reuse only the case identities and grouping rules of the
[previous cross-host study](cross-host-groups.md). Discard its timings and eligibility decisions.
Measure one-thread managed DefaultEngine against NumPy 2.5.4 on Windows and worker2.
Use .NET 10 for discovery, as in that study. Cross-check the chosen workloads on .NET 8 and .NET 10.
Keep the source fixed through ranking and confirmation. This is a measurement baseline.

| Work | Status | Completion criterion |
|---|---|---|
| Define the population | Planned | Inventory every pair in the original 5,002-case manifest before exclusions. Include previously slow, fast or below-floor rows regardless of historical timing. |
| Measure both machines | Planned | Rebuild Release, verify engine hashes and probe versions, measure the same 1K, 100K and 10M tiers and retain raw paired observations. |
| Review eligibility | Planned | Log each rejection, inspect numerical disagreements, validate full values for aggregate-only matches and repeat contaminated samples. |
| Rank families | Planned | Export all groups, both hosts and the fifteen priorities under the fixed rules below. |
| Measure array states | Planned | Exercise the expanded layout matrix and add missing group representatives. Keep dtype, flags, shape and edge results alongside the timings. |
| Confirm | Planned | Freeze the case list before independent runs. Reverse the order and remeasure both hosts. Show times, ratios, dispersion, exceptions and unresolved gaps. |
| Publish | Planned | Verify the report from raw data, commit the replay tools and results, update the tracker and integrate the evidence locally on journey5. |

## Discovery and ranking

1. Start from the paired benchmark inventory. Exclude random state, uninitialized data, file and text I/O and fixed-cost view or metadata scenarios. A tier is a benchmark setting. Record the actual shapes. A case must have a valid deterministic reference on both machines.
2. Use warm Release workers pinned to the same CPU set for each pair. Pin Windows pairs to two performance cores. Use disjoint physical workers on Linux with the existing quiet-host check and per-window interference monitor. Disable tiering and ReadyToRun, cap native math threads at one and exclude setup, validation, calibration, JIT and warm-up. Alternate sides each round. Schedule seven rounds at 7 ms per side, with five or three for long calls. Keep at least three valid pairs per case. Verify assigned CPU IDs against the timing records. Retest only missing or rejected measurements.
3. Compare input dtype, shape and content within and across machines. Check output shape, dtype and bytes or typed scalar. Replay aggregate matches for elementwise or permutation checks. Log unsupported cases and wrong results separately. Use the repository credibility filter of 1 µs per side and NPY/NS at most 20. Keep a second view with the ceiling lifted. Include the ratio of median times as a stability check.
4. NPY/NS is best valid NumPy time divided by best valid NumSharp time. Higher favors NumSharp. Merge aliases, methods, operator spellings and call variants by canonical operation. Within a family, weight variants equally per tier, tiers equally per dtype, dtypes equally per member and members equally per group. Use geometric means throughout. Give the two hosts equal weight. Require at least two distinct members.
5. Publish the full group rankings jointly and per host, including wins. A score below one indicates an overall deficit. Also rank the workload gaps by the same calculation with each eligible ratio capped at one. This second score prevents fast paths from canceling slow paths elsewhere in the family. Select fifteen groups with deficits in at least two distinct members on either host, in ascending order of this second score. Label groups with a net win explicitly. Show both views, the evidence counts, time lost per call and affected members. No production traffic distribution is assumed.

## Layout and confirmation plan

- Run the independent expanded group probe. Add state coverage for the selected families it misses. Include C and F owners, transposes, sliced offsets, step-two views ending at the parent boundary, reversed axes, read-only arrays, cleared alignment, genuinely unaligned data, row, column and scalar broadcasts where applicable. Preserve distinct ownership and flag states. Check logical bytes, shape, dtype, flags, significant strides and input preservation before timing.
- Include Boolean, signed and unsigned integers, float16/32/64 and complex128 where supported. Separate Char and Decimal proxy results. Include empty axes, singleton, scalar, high-rank and vector-tail shapes, extreme integers, NaN, infinities and signed zero. Apply operation-specific checks for transformed axes, partition boundaries, invalid inputs and zero contractions. Keep exceptions and mismatches out of the timing rollup.
- Measure representative layouts in forward and reverse passes. Freeze the most costly and largest relative gaps from both hosts with comparable dense controls before fresh-process checks. Use longer isolated alternating rounds. Report absolute times, NPY/NS and repeatability. A host-specific loss is not evidence of a universal slowdown.
- Keep the full screening population and targeted layout population separate. Preserve noisy and below-floor cases for diagnosis. A numerical tolerance used for timings cannot authorize a production change. Future changes require isolated before/after builds, NumPy tests, guard pages for pointer code, the oracle and repeats on both hosts and runtimes.
