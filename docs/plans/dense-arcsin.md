# Inverse trig · float64 arcsin

**Baseline** · `journey5` at `94dda19a` on 20 December 2026, with the verified Release engine from `60fb3478`. In the [group survey](journey5-refresh-15.md) 10M float64 arcsin on worker2 took 224.70 ms against NumPy's 35.22 ms.

| Step | Status | Acceptance |
| --- | --- | --- |
| Reproduce | Complete | Inspect NumPy's unary loops, check all result types and match the benchmark's deterministic unit-interval stream. |
| Prototype | In progress | Measure a vector reduction and conservative host rounding fallback on both machines. Include distributions where branch prediction makes scalar execution fast. |
| Integrate | Queued | Preserve repeated values, shape, strides, writeability and aliases. Use the existing scalar operation outside the validated range. |
| Verify | Queued | Check the old and new engines by bytes, separately compare NumPy, stress near rounding boundaries and test the CPU fallbacks. |
| Measure | Queued | Time frozen Release binaries with identical input streams, rotating process order and CPU pins. Reject contaminated worker2 rounds. Recheck any persistent losses. |
| Deliver | Queued | Check full FuzzMatrix verdicts against the prior ledger and publish the results before integrating into journey5. |
