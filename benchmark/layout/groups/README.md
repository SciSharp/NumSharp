# Cross-host DefaultEngine probes

[Measurements and work plan](../../../docs/plans/cross-host-groups.md)

Use this probe to reproduce the **layout and edge cases** or compare a proposed kernel with its baseline.
The separate broad screen is a snapshot of the paired benchmark. Its group mapping and timings are
in [cross-host-screen.csv](../../../docs/plans/cross-host-screen.csv).

## Inspect the existing data

From the repository root, these commands use only the Python standard library.

```sh
python benchmark/layout/groups/rank.py
python benchmark/layout/groups/rank.py --host worker2 --limit 15
python benchmark/layout/groups/rank.py --host local --median
python benchmark/layout/groups/rank.py --include-ceiling
python benchmark/layout/groups/rank.py --layout step
python benchmark/layout/groups/rank.py --matrix
```

Smaller NPY/NS means a larger gap. The default report gives each canonical operation one vote.
`--layout` selects the independent layout experiment, with a different set of operations, shapes
and dtypes. For example, it tests the matrix products on rectangular inputs. Scores from the two
experiments answer different questions. `--matrix` keeps the same member and dtype pairs in each
applicable column within a group and prints local and worker2 ratios side by side.

## Run the probe

Use .NET 10 Release, a Python environment with NumPy 2.5.4 and a quiet host. Choose logical CPUs
on separate physical performance cores on Windows. For worker2 the Linux container runs a single
pair on logical CPU 10 with tiering disabled. Both workers use the same affinity. Adjust the numbers
to the machine. Keep the same options for all builds on that machine.

```sh
dotnet build -c Release benchmark/layout/groups/GroupProbe.csproj
python benchmark/layout/groups/run.py checks.jsonl --cpus 2 4 --check-only
python benchmark/layout/groups/run.py forward.jsonl --cpus 2 4
python benchmark/layout/groups/run.py reverse.jsonl --cpus 2 4 --reverse
```

Each command creates a new file. A check-only run records comparisons including failures. Inspect
`check` in the JSON lines. Only `exact`, `ulp`, `order` and `tolerance` can lead to timings. Verify the
expected rows ran. A mismatch or a paired exception is logged and omitted from timing.

To repeat the isolated confirmation, export its case numbers to a text file, one per line.

```sh
python -c "import csv, pathlib; p=pathlib.Path('docs/plans/cross-host-confirmation.csv'); pathlib.Path('selection.txt').write_text(' '.join(r['id'] for r in csv.DictReader(p.open())))"
python benchmark/layout/groups/run.py selected.jsonl --cpus 2 4 --ids selection.txt --rounds 11 --ms 15
```

For the parallel survey use `--part I --parts N`, one file and one disjoint CPU set per zero-based
shard. Rotate the CPU assignment one position on the reverse run. For final checks run one pair at
a time. Paired side order alternates every round. The probe disables tiering and ReadyToRun, sets
the common BLAS and OpenMP thread counts to one, and excludes setup, file transfers, input and output
validation, and three calibration windows from measurement. The managed loop disposes results.
The Python loop releases each return value immediately.

The files include timestamps around each timed batch for the worker2 host monitor. Reject the entire
paired round if either side has an interference flag. The comparison script recognizes an optional
`flags` list on each side of each round. Use the worker2 monitor and annotate the raw data first on that
host. The files emitted directly by the probe contain timing data without monitor verdicts.

## Evaluate a change

Build two fixed checkouts with the same probe. Run the baseline and candidate in alternating order
on the same host, then reverse their order in fresh processes. Compare matching directions separately.

```sh
python benchmark/layout/groups/compare.py --before base-forward.jsonl --after new-forward.jsonl > forward.csv
python benchmark/layout/groups/compare.py --before base-reverse.jsonl --after new-reverse.jsonl > reverse.csv
```

The comparison checks case identity, CPU assignment, shape, dtype, stride, flag and input hashes.
It reports old/new **NumSharp** time for best and median samples. Above 1 means a speedup. Review
any change in result checks even if both pass their numerical thresholds. `recheck` marks a drop
below 0.95 in either time ratio. `floor` and `proxy` are diagnostic. Check very short calls and any
change in allocation separately. These timings do not replace the bitwise oracle or the regression
checks in the [work plan](../../../docs/plans/cross-host-groups.md).
