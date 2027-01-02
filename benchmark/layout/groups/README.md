# Cross-host DefaultEngine probes

[Measurements and work plan](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-groups.md)
· [Kernel results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-kernels.md)

Use this probe to reproduce the **layout and edge cases** or compare a proposed kernel with its baseline.
The separate broad screen is a snapshot of the paired benchmark. Its group mapping and timings are
in [cross-host-screen.csv](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-screen.csv).

## Historical inputs

The ranking and summary scripts read CSVs under `outputs/journey5/` when present. For missing default inputs they
read the same files directly from commit `71cba496` using Git. A shallow checkout needs that commit or a local
copy of the tables. To run the manual CSV commands below, extract the tables once from the repository root.

```powershell
New-Item -ItemType Directory -Force outputs/journey5 | Out-Null
git archive --format=tar --output=outputs/journey5.tar 71cba496:docs/plans -- '*.csv' '*.tsv'
tar -xf outputs/journey5.tar -C outputs/journey5 --keep-old-files
```

## Dense float64 exp2, log2, log10 and log1p

The [four-function study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-dense-log-family.md)
compares `161981c9` with `db455f54`. Use the two-copy Release setup and
measurement order in [the preceding study](#dense-float64-exp-expm1-and-log).
The fixtures and ID lists are independent. In an empty working directory run
`python -B "$tools/dense_exp_log.py" --log-family`. Use `--dense-log-family`
for `confirm15.py` and the prefix `l2-` throughout. Each host and runtime
has 608 checks, 12 official timings, 52 view timings and 80 controls.

For the second reference use NumPy 2.4.2 and the identical inputs and assemblies.
Check both engines and keep the per-element difference counts in the ledger.
The finite comparison allows one ULP for `exp2`, two for `log1p` and zero for
`log2` and `log10`. A changed result digest relative to the old engine disqualifies
the row even when both versions meet the numerical limits.

```powershell
python -B "$tools/confirm15.py" "$outdir/l2-pinned-$fx.jsonl" --dense-log-family --check-only --ids check.txt --cpus @pair --dll $new --previous $old
# With both host directories available and NumPy 2.5.4
python -B "$tools/summarize_dense_exp_log.py" --log-family --tag l2 $data "$data/primary.csv"
# After the 9-round confirmation and 21-round repeats in both directions
python -B "$tools/summarize_dense_exp_log.py" --log-family --tag l2 --confirm --repeats $data "$data/log-family.csv"
```

## Dense float64 exp, expm1 and log

The [exp and log study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-dense-exp-log.md)
compares `fbdde325` and `93737f03`. Follow the two-copy Release setup under
[continuous float64 hyperbolic inputs](#continuous-float64-hyperbolic-inputs)
in a fresh directory. Use `python -B "$tools/dense_exp_log.py"` to generate the
ID lists. Pass `--dense-exp-log` to `confirm15.py` with the same DLLs, CPU
pair, options and warm-ups for each direction. Use the `e3-` prefix and run
`dense`, `dense_b`, `controls`, `controls_b`, `layouts`, `layouts_b`, then
`check` with NumPy 2.5.4. Use `--reverse` for each job ending in `_b`.

Run a second check in the NumPy 2.4.2 environment on the same host.
Each comparison checks all values, including the signs of zeros and infinities.
The candidate must have the previous engine's output digest, shape, strides
and flags. The maximum observed finite difference from NumPy was 3 ULP for
`expm1`. The verifier rejects larger differences, any finite difference for
`exp` or `log`, and any change in the baseline's discrepancy counts.

```powershell
python -B "$tools/confirm15.py" "$outdir/e3-pinned-$fx.jsonl" --dense-exp-log --check-only --ids check.txt --cpus @pair --dll $new --previous $old
# Once both hosts and frameworks have finished, with NumPy 2.5.4
python -B "$tools/summarize_dense_exp_log.py" $data "$data/primary.csv"
```

For the independent confirmation run .NET 8 before .NET 10 and reverse
before forward. Use `dense.txt` with nine rounds of 12 ms per direction and
write `e3-confirm-dense_b-$fx.jsonl` and `e3-confirm-dense-$fx.jsonl`.
For every primary gain below 0.95, repeat those IDs with 21 rounds of
12 ms in each order, writing `e3-repeat-$fx.jsonl` and `e3-repeat_b-$fx.jsonl`.
The following command keeps the original measurements alongside both follow-ups.

```powershell
python -B "$tools/summarize_dense_exp_log.py" --confirm --repeats $data "$data/exp-log.csv"
```

## Dense float64 sin, cos and arctan

The [trigonometric study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-dense-trig.md) compares
`5391c60e` with `1b8575e6`. Use the setup for the preceding angle study below
in a fresh directory. Generate the independent ID lists with
`python -B "$tools/dense_angles.py" --trig`. Use `--dense-trig` for
`confirm15.py` and the file prefix `s3-` for all check and timing jobs.
Retain the same job order, core pair, warm-ups, repeats, and timer settings.

```powershell
# On each host with NumPy 2.4.2 following the NumPy 2.5.4 comparisons
python -B "$tools/replay_dense_hyperbolic.py" --trig "$outdir/s3-check-8.jsonl" "$outdir/s3-check-10.jsonl"
# With the two host directories under $data
python -B "$tools/summarize_dense_hyperbolic.py" --trig --tag s3 --repeats $data "$data/trig.csv"
```

Each host and framework has 456 checks and 108 paired timings. The additional
controls exercise neighbors of the table grid boundaries and wide inputs.
The inherited `poles` profile covers multiples of π/2 for sin and cos and
the large-input limit for arctan.

## Dense float64 arcsin, arccos and tan

The [angle study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-dense-angles.md) compares `385f09ab`
with `77bf8d89`. Follow the paired setup immediately below in a separate run
directory. Use `dense_angles.py` to create the four ID lists and replace
`--dense-hyperbolic` with `--dense-angles` in the probe. Use the output prefix
`a3-` in place of `h2-`. The recorded job order is check, controls, controls_b,
dense, dense_b, layouts, layouts_b. Each reverse pass uses `--reverse`.
Repeat every case with an initial best-time gain below 0.95 in both orders.
Keep the same case IDs and use `--rounds 21 --ms 12`. Name the files
`a3-repeat-$fx.jsonl` and `a3-repeat_b-$fx.jsonl`. The verifier adds repeat
columns without replacing primary timings. Omit `--repeats` for a first summary.
Use the same two pinned CPUs and priority for Python and both .NET processes.
For this run all three Windows timing processes used AboveNormal priority.
Run these commands to verify the two-version comparison and build the ledger.

```powershell
# On each host with NumPy 2.4.2 after the NumPy 2.5.4 runs
python -B "$tools/replay_dense_hyperbolic.py" --angles "$outdir/a3-check-8.jsonl" "$outdir/a3-check-10.jsonl"
# After collecting both hosts under $data
python -B "$tools/summarize_dense_hyperbolic.py" --angles --tag a3 --repeats $data "$data/angles.csv"
```

Each framework should report 432 checks per host, of which 102 are timed in
both orders. The public API measurements cover the three benchmark sizes,
13 layouts and 18 controls per function.

## Continuous float64 hyperbolic inputs

The [dense study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-dense-hyperbolic.md) uses
`9a78ab9f` as baseline. Use the same two-copy Release setup as the next section,
with NumPy 2.5.4 and two CPUs pinned per host. In an empty run directory,
`$tools` is the absolute path to this directory, `$data` is the parent results
directory and `$machine` is `worker1` or `local`. Set `$old` and `$new` to the
two GroupProbe.dll paths for runtime `$fx` (`8` or `10`). Use identical probe
assemblies and separate copies of NumSharp.dll.

```powershell
$env:DOTNET_TieredCompilation = '0'
$env:DOTNET_ReadyToRun = '0'
$pair = @(2, 4)  # 6, 8 on worker1
$outdir = "$data/$machine"
New-Item -ItemType Directory -Force $outdir | Out-Null
python -B "$tools/dense_hyperbolic.py"
foreach ($job in 'check','dense','dense_b','layouts','layouts_b','controls','controls_b') {
    $name = $job -replace '_b$',''
    $opts = @('--rounds','7','--ms','5')
    if ($name -eq 'check') { $opts = @('--check-only') }
    if ($name -eq 'dense') { $opts = @('--rounds','11','--ms','12') }
    if ($job.EndsWith('_b')) { $opts += '--reverse' }
    python -B "$tools/confirm15.py" "$outdir/h2-$job-$fx.jsonl" --dense-hyperbolic --ids "$name.txt" --cpus @pair --dll $new --previous $old @opts
    if ($LASTEXITCODE) { throw "Failed $job" }
}
# Once both hosts and runtimes have been collected
python -B "$tools/summarize_dense_hyperbolic.py" $data "$data/summary.csv"
# On each matching host using the second NumPy environment
python -B "$tools/replay_dense_hyperbolic.py" "$outdir/h2-check-8.jsonl" "$outdir/h2-check-10.jsonl"
```

Use `NUMSHARP_DEBUG_GUARD_PAGES=1` for the Windows check-only run and unset it
before timing. The paired aggregator verifies the input and output digests,
metadata, CPU affinity, order and engine hashes before computing ratios.

## Float64 priorities 2–5

The [float64 plan](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-float64-waves.md) compares against `961b3c18`.
Build one Release copy of GroupProbe for each runtime and put identical copies beside the frozen
and candidate NumSharp.dll assemblies. Use NumPy 2.5.4. In an empty run directory,
set `$tools` to the absolute path of this directory, `$data` to the results directory and
`$pair` to two physical CPUs. Set `$machine` to `worker1` or `local` and `$fx` to `8` or `10`.
Set `$old` and `$new` to the matching GroupProbe.dll paths for this runtime. The generator
writes eleven ID lists to the current directory. Use the matching suite for each ID space.

```powershell
$env:DOTNET_TieredCompilation = '0'
$env:DOTNET_ReadyToRun = '0'
$env:DOTNET_PROCESSOR_COUNT = '2'
python -B "$tools/float64.py"
$folder = "$data/$machine/$fx"
New-Item -ItemType Directory -Force $folder | Out-Null
foreach ($name in 'check-atan2','time-atan2','short-atan2','check2','time2','check3','time3','check4','time4','check5','time5') {
    $opts = if ($name.EndsWith('-atan2')) { @('--atan2') } else { @('--float64') }
    $opts = @($opts)
    if ($name.StartsWith('check')) {
        $opts += '--check-only'
    } elseif ($name -eq 'time-atan2' -and $machine -eq 'local') {
        $opts += '--rounds','15','--ms','12'
    } elseif ($name.EndsWith('-atan2')) {
        $opts += '--rounds','11','--ms','5'
    } else {
        $opts += '--rounds','7','--ms','5'
        if ($fx -eq '8') { $opts += '--reverse' }
    }
    python -B "$tools/confirm15.py" "$folder/$name.jsonl" --ids "$name.txt" --dll $new --previous $old --cpus @pair @opts
    if ($LASTEXITCODE) { throw "Probe failed for $name" }
}
# After collecting both runtimes from both hosts
python -B "$tools/summarize_float64.py" $data "$data/float64.csv"
```

For the original measurements, the eight `screen` IDs appended to `time3` ran in a
separate 11-round pass. The replay above runs them in the same pass as the other FFT
fixtures. The report verifies the IDs, checked output, baseline, flags, strides and timing
samples. Use the `profile` column to keep single transforms separate from batched ones.

## Journey5 refresh after arctan2

The [updated priorities](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-refresh-15.md) use a fresh paired
screen at `3a99ae7e`. The previous snapshot remains available below. From this directory,
use the branch's NumPy environment and a new output directory for each run.

```powershell
$plans = '../../../outputs/journey5'
$screen = "$plans/journey5-refresh-15-screen.csv"
python -B rank15.py --file $screen
python -B rank15.py --file $screen --median
python -B rank15.py --file $screen --include-ceiling
python -B rank15.py --file $screen --sort worker2
python -B rank15.py --file $screen --sort local
python -B summarize_refresh.py
python -B -m unittest discover
```

The command `summarize_refresh.py` recomputes the gains for all 87 eligible discovery
workloads in the three changed groups. It checks workload identity, per-host validation
verdicts, round counts and timing arithmetic before using the screen's original weights.

Use the survey commands below for the state matrix and
[journey5-refresh-15-selection.csv](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-refresh-15-selection.csv)
for the independent historical comparison. Select `--implementation` for the 85 IDs and
use 11 rounds of 11 ms with the old and refreshed engines. Both use the original layout IDs.

For the new FFT and hyperbolic kernels, place identical Release probe assemblies in
`before` and `after` beside the baseline and candidate NumSharp.dll for **one runtime at a time**.
Run this block in the same directory as `confirm15.py`. Each suite has its own ID space.
The check pass includes incompatible types, small inputs and views that have no timing.
IDs for the official matrices and unary arrays are measured separately from the controls.

```powershell
$rows = Import-Csv "$plans/journey5-refresh-15-kernels.csv" |
    Where-Object { $_.runtime -eq '10' -and $_.host -eq 'local' }
foreach ($suite in 'fft','hyperbolic') {
    $flag = if ($suite -eq 'fft') { '--radix' } else { '--hyperbolic' }
    $argsPair = @($flag,'--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
    $set = $rows | Where-Object { $_.suite -eq $suite }
    $set.id -join ' ' | Set-Content -Encoding ascii "$suite-all.txt"
    $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
    python -B confirm15.py "$suite-check.jsonl" @argsPair --cpus 2 4 --ids "$suite-all.txt" --check-only
    $env:NUMSHARP_DEBUG_GUARD_PAGES = $null
    foreach ($trial in 'original','sweep') {
        $ids = "$suite-$trial.txt"
        ($set | Where-Object { $_.trial -eq $trial -or ($trial -eq 'sweep' -and $_.sweep_speedup) }).id -join ' ' |
            Set-Content -Encoding ascii $ids
        $timing = if ($trial -eq 'original') { @('--rounds','9','--ms','10') } else { @('--rounds','7','--ms','4') }
        python -B confirm15.py "$suite-$trial-forward.jsonl" @argsPair @timing --cpus 2 4 --ids $ids
        python -B confirm15.py "$suite-$trial-reverse.jsonl" @argsPair @timing --cpus 6 8 --ids $ids --reverse
    }
}
```

These commands run serially. To reproduce the parallel control schedule, split the
IDs round-robin over disjoint CPU sets and rotate the sets in the reverse run. Use
fresh output paths. On worker2, apply the host monitor to the entire round. A `changed`
field means a disagreement with the baseline and prevents timing. Read `check` for
the separate NumPy verdict.

## Hyperbolic group replay

The [expanded study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/hyperbolic-journey5.md) keeps the
original 594 cases and appends the remaining dtypes, layouts and `tanh`.
From this directory, run `python -B summarize_hyperbolic.py` to recompute the
scores from the committed ledger using the original survey's membership.

To repeat a measurement, use two probe directories as above. Select the
runtime under test. The guard setting belongs to the correctness pass only.

```powershell
$rows = Import-Csv ../../../outputs/journey5/hyperbolic-journey5-cases.csv |
    Where-Object { $_.runtime -eq '10' -and $_.host -eq 'local' }
$argsPair = @('--hyperbolic','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
$rows.id -join ' ' | Set-Content -Encoding ascii hyp-all.txt
try {
    $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
    python -B confirm15.py hyp-check.jsonl @argsPair --cpus 2 4 --ids hyp-all.txt --check-only
} finally {
    $env:NUMSHARP_DEBUG_GUARD_PAGES = $null
}
foreach ($trial in 'original','sweep') {
    $ids = "hyp-$trial.txt"
    ($rows | Where-Object { $_.trial -eq $trial }).id -join ' ' | Set-Content -Encoding ascii $ids
    $timing = if ($trial -eq 'original') { @('--rounds','9','--ms','10') } else { @('--rounds','7','--ms','4') }
    python -B confirm15.py "hyp-$trial-forward.jsonl" @argsPair --cpus 2 4 --ids $ids @timing
    python -B confirm15.py "hyp-$trial-reverse.jsonl" @argsPair --cpus 6 8 --ids $ids @timing --reverse
}
```

## Worker2 priority gaps

[Report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-gaps.md) · [Direct comparisons](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-gaps-paired.csv) · [All fifteen groups](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-gaps-screen.csv)

Run `python -B summarize_priority_gaps.py` here to reconstruct the weighted
screen and the paired scores. It verifies the membership of each group
against the original survey, including the dtype and tier of every spelling.
`python -B -m unittest test_implementation15.ImplementationTests.test_priority_replay`
checks case IDs, layout coverage and seeded input hashes.

Use the [two Release probe directories](#hyperbolic-group-replay) with the
same GroupProbe assembly in both. Select the .NET runtime by the build in
each directory. Generate separate outputs for each host, runtime and order.
The original FFT tiers use matrix sides 31, 316 and 1000. The inverse cases
use spectra produced by NumPy. The seed dtype in the ranking can differ
from the actual input dtype of an inverse transform.

```powershell
$plan = '../../../outputs/journey5/worker2-priority-gaps'
$paired = Import-Csv "$plan-paired.csv" | Where-Object { $_.host -eq 'local' -and $_.runtime -eq '10' }
$paired.id -join ' ' | Set-Content -Encoding ascii ranked.txt
$probes = @('--priorities','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
try {
    $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
    (0..5593) -join ' ' | Set-Content -Encoding ascii all.txt
    python -B confirm15.py check.jsonl @probes --cpus 2 4 --ids all.txt --check-only
} finally {
    $env:NUMSHARP_DEBUG_GUARD_PAGES = $null
}
python -B confirm15.py forward.jsonl @probes --cpus 2 4 --ids ranked.txt --rounds 9 --ms 10
python -B confirm15.py reverse.jsonl @probes --cpus 6 8 --ids ranked.txt --rounds 9 --ms 10 --reverse
```

The archived guard run separates the 45 largest official fixtures from the
5,549 smaller cases. To reproduce that selection, take the IDs from the
[checks](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-gaps-checks.csv) for one host
and runtime. The paired run checks every ranked case again before timing.
For the [layout measurements](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-gaps-sweep.csv),
take the corresponding IDs and use seven rounds at 4 ms. Worker2 also
requires a quiet start and full monitoring of all participating processes.
Discard an entire round if any participant is flagged.

### Tensor products and broadcast arithmetic

The [follow-up report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-products.md)
uses `74f968d6` and `bf91a203` as the two engine builds. Use the same
commands as above with `--products` in place of `--priorities` and use
`worker2-priority-products` as the plan stem. Take the ID list for
each run from its [paired](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-products-paired.csv),
[check](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-products-checks.csv) or
[sweep](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-products-sweep.csv) file,
filtering by host and runtime before selecting IDs. Products and earlier
priorities use independent ID spaces. `python -B -m unittest test_implementation15`
also checks the corresponding products, broadcast shapes and input hashes.

### Cube-root controls

For the [final cube-root comparison](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-roots.md),
use `--priorities` and the `worker2-priority-roots` plan stem. Use
`bf91a203` for the baseline and `c848608f` for the candidate. The
[checks](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-roots-checks.csv) include
the largest cube-root fixtures. The other priority cases are unchanged.
Keep the separate [ranked timings](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-roots-official.csv)
and [layout timings](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/worker2-priority-roots-sweep.csv)
out of the earlier paired denominator.

## Partition and argpartition

The [partition report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/partition-journey5.md) keeps the
36 original cases from priority 11, including the ndarray methods and the
1M physical cap on the largest tier. Use `python -B summarize_partition.py`
to verify group membership, recompute geometric means and compare the
full-output hashes from the separate .NET 10 benchmark replay.

Use identical Release probe assemblies from this revision in `before` and
`after`. Replace only NumSharp.dll in each directory with the appropriate
build for that runtime. See [the build instructions](#hyperbolic-group-replay).
Run these commands here with NumPy 2.5.4. Each invocation needs an unused
output path. Choose CPUs and monitor the host as in the priority report.

```powershell
$study = '../../../outputs/journey5/partition-journey5'
$pair = @('--partitions','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
foreach ($phase in 'checks','official','stress','sweep') {
    $rows = Import-Csv "$study-$phase.csv" | Where-Object { $_.host -eq 'local' -and $_.runtime -eq '10' }
    ($rows.id -join ' ') | Set-Content -Encoding ascii "$phase.txt"
    if ($phase -eq 'checks') {
        try {
            $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
            python -B confirm15.py checks.jsonl @pair --cpus 2 4 --ids checks.txt --check-only
        } finally {
            $env:NUMSHARP_DEBUG_GUARD_PAGES = $null
        }
        continue
    }
    $cost = if ($phase -eq 'official') { @('--rounds','9','--ms','10') } else { @('--rounds','7','--ms','4') }
    python -B confirm15.py "$phase-forward.jsonl" @pair --cpus 2 4 --ids "$phase.txt" @cost
    python -B confirm15.py "$phase-reverse.jsonl" @pair --cpus 6 8 --ids "$phase.txt" @cost --reverse
}
```

To repeat parity with the oracle pin, run the `--check-only` invocation with
NumPy 2.4.2 and a new output filename. Timings require NumPy 2.5.4. For
the [longer rechecks](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/partition-journey5-recheck.csv),
select the IDs for each host and runtime and use `--rounds 13 --ms 15`
for both orders.

Each result must contain the original bits or a complete index permutation.
The validator checks the requested values and sorts only the intervals
between ranks to verify both sides. An `order` verdict allows a valid
permutation that differs from NumPy. The `reordered` field compares
the candidate with the prior NumSharp build. Preserve full identity on
the multi-rank and signed-zero controls when accepting a run.

## Exponential group replay

[Results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/exponential-journey5.md) · [Cases](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/exponential-journey5-cases.csv)

Run `python -B summarize_exponential.py` from this directory to recompute the
25 ranked and 36 original workloads. Follow the [paired replay](#hyperbolic-group-replay)
using `exponential-journey5-cases.csv`, `--exponential` and unused filenames.
There are 1,665 inputs per host and runtime. The first 36 use the second
seeded stream from the original unary suite. Check the IDs, hashes and
underflow boundaries with
`python -B -m unittest test_implementation15.ImplementationTests.test_exponential_replay`.

## Logarithms group replay

[Study and results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/logarithms-journey5.md) · [Paired cases](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/logarithms-journey5-cases.csv)

Run `python -B summarize_logarithms.py` from this directory to recompute the
34 ranked and all 48 original workloads. The script checks membership, input
hashes across machines, unchanged outputs and retained samples in both orders.
To repeat the measurements use the [replay commands above](#hyperbolic-group-replay)
with `logarithms-journey5-cases.csv`, `--logarithms` and fresh filenames.
Each combination of host and runtime has 2,220 guard cases. IDs 0 through 47
use the original positive fixtures. Test the IDs and 100K hashes with
`python -B -m unittest test_implementation15.ImplementationTests.test_logarithm_replay`.

## Fifteen-group survey

The [remeasurement plan and results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-groups-15.md)
describe the broad paired screen and the independent layout study. The following commands
run from the repository root. `rank15.py` uses only the standard library. The default order
caps each host's NPY/NS ratio at one before averaging to show slow workloads even in a group
that is fast overall. The raw joint and per-host columns retain all eligible wins.

```sh
python benchmark/layout/groups/rank15.py
python benchmark/layout/groups/rank15.py --sort joint
python benchmark/layout/groups/rank15.py --sort local
python benchmark/layout/groups/rank15.py --sort worker2
python benchmark/layout/groups/rank15.py --median
python benchmark/layout/groups/rank15.py --include-ceiling
python benchmark/layout/groups/test_rank15.py
```

The probe targets .NET 8 and 10. `--survey` appends 2,658 cases after the 5,035
`--expanded` IDs. It covers more families, both sides of vector boundaries, transpose and
broadcast states, empty reductions, special values and irregular strides. Records include
actual byte strides, logical input hashes, input and output flags and the result check.
`--check-only` skips timing. Use an unused file for every new run.

```powershell
$p = 'benchmark/layout/groups'
dotnet build "$p/GroupProbe.csproj" -c Release
foreach ($v in 8,10) {
    $probe = "$p/bin/Release/net$v.0/GroupProbe.dll"
    python -B "$p/run.py" "survey-$v.jsonl" --survey --dll $probe --cpus 2 4
    python -B "$p/run.py" "survey-reverse-$v.jsonl" --survey --dll $probe --cpus 6 8 --reverse
}
```

For independent confirmation use the frozen IDs in
[the selection](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-15-selection.csv).
`confirm15.py` rotates all participants per round. Each engine has its own process and input
directory. To compare with an older engine on the same runtime, put an identical copy of the
probe next to that engine and add `--previous path/to/GroupProbe.dll` to each invocation.
An excluded older result cannot contribute to a speedup. The output identifies the exact
engines by SHA-256. Apply the worker2 monitor to the complete round, including the older
engine when present.

```powershell
(Import-Csv outputs/journey5/cross-host-15-selection.csv).id -join ' ' | Set-Content -Encoding ascii isolated.txt
$probe = "$p/bin/Release/net10.0/GroupProbe.dll"
python -B "$p/confirm15.py" forward.jsonl --ids isolated.txt --dll $probe --cpus 2 4
python -B "$p/confirm15.py" reverse.jsonl --ids isolated.txt --dll $probe --cpus 6 8 --reverse
```

## Inspect the existing data

From the repository root, these commands use only the Python standard library.

```sh
python benchmark/layout/groups/rank.py
python benchmark/layout/groups/rank.py --host worker2 --limit 15
python benchmark/layout/groups/rank.py --host local --median
python benchmark/layout/groups/rank.py --include-ceiling
python benchmark/layout/groups/rank.py --layout step
python benchmark/layout/groups/rank.py --matrix
python benchmark/layout/groups/rank.py --progress
```

Smaller NPY/NS means a larger gap. The default report gives each canonical operation one vote.
`--layout` selects the independent layout experiment, with a different set of operations, shapes
and dtypes. For example, it tests the matrix products on rectangular inputs. Scores from the two
experiments answer different questions. `--matrix` keeps the same member and dtype pairs in each
applicable column within a group and prints local and worker2 ratios side by side.

`--progress` reads the 326-case replay. Each before and after column uses NPY/NS.
The gain column compares old and new NumSharp times directly. Both builds use the
same rows, with both hosts above the time floor. Add `--include-ceiling` to include
rows whose new ratio exceeds 20. The kernel report explains the exclusions.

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
python -c "import csv, pathlib; p=pathlib.Path('outputs/journey5/cross-host-confirmation.csv'); pathlib.Path('selection.txt').write_text(' '.join(r['id'] for r in csv.DictReader(p.open())))"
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
checks in the [work plan](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-groups.md).

## Reproduce the kernel measurements

`--expanded` keeps the first 2,456 identifiers and extends the probe to 5,035 cases. The
additional inputs include all 15 numeric types, full-width integers, awkward vector lengths,
integer table hits and misses, prime FFT lengths, repeated transform lanes, zero contraction
lengths and diagonal allocation boundaries. The two final IDs exercise cold float16 tables.
The [case report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-kernel-cases.csv) identifies the timed subset.
Use the same release of the probe for both builds. Keep one directory per fixed assembly
with its `NumSharp.dll`, `GroupProbe.dll`, runtime configuration and dependencies.

```sh
python -c "import csv, pathlib; p=pathlib.Path('outputs/journey5/cross-host-kernel-cases.csv'); pathlib.Path('timed.txt').write_text(' '.join(r['id'] for r in csv.DictReader(p.open())))"
python benchmark/layout/groups/run.py old.jsonl --expanded --dll old/GroupProbe.dll --ids timed.txt --cpus 2 4 --ms 6 --rounds 7
python benchmark/layout/groups/run.py new.jsonl --expanded --dll new/GroupProbe.dll --ids timed.txt --cpus 2 4 --ms 6 --rounds 7
python benchmark/layout/groups/compare.py --before old.jsonl --after new.jsonl > changes.csv
```

Repeat with new filenames, `--reverse`, and the new build first. For a complete correctness
pass use `--expanded --check-only` without `--ids`. Compare the two files with the same command.
Matching check-only pairs appear as `verified` or `excluded` in the report. The comparison
checks the managed output digest, strides and flags, including raw Decimal bytes. The numerical
comparison to NumPy still uses a float64 proxy for Decimal. The allocation fields count managed
bytes per invocation on the timing thread. They exclude unmanaged result buffers.

To include kernel compilation and lazy table construction, add `--fresh` with a small
`--ids` selection. For example, select `4465 4481 4505 4570 4572 4642 4646 4810 4814 4822 4826 4834 5033 5034`.
Each `validation_ns` then measures the first operation in a new managed worker, after input
construction and before exporting the result. Without `--fresh`, previous cases may have warmed
the same kernel. Warm timing rounds always exclude the validation call.

[The dense math probe](../../nditer/probes/dense_math_floor.cs) compares the allocating engine
with the same scalar operations writing into preallocated storage. It checks all result bytes
before timing 11 alternating rounds. In PowerShell from the repository root, use

```powershell
$env:NUMSHARP_BENCHMARK_AFFINITY = '14'
dotnet run -c Release --no-cache --file benchmark/nditer/probes/dense_math_floor.cs
```

## Replay the fifteen-group optimizations

The [implementation report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-optimization.md) uses the same probe
on both sides. Build GroupProbe in a clean worktree at the candidate and build NumSharp.Core
at the baseline for the same target framework. Copy the **whole candidate output directory**
to `before` and `after`. Replace only `before/NumSharp.dll` with the baseline DLL. The runner
checks that the two GroupProbe assemblies match and records the SHA-256 of both engines.
Keep both directories frozen for the run.

Use NumPy 2.5.4, the runtime matching the binaries and two available CPUs on Windows.
From this directory in PowerShell, choose fresh destinations for each run.

```powershell
python -B -c "from implementation15 import campaign;print(*range(len(list(campaign()))))" | Set-Content -Encoding ascii all.txt
$cases = Import-Csv ../../../outputs/journey5/cross-host-optimization-timings.csv
foreach ($wave in 'short','speed','again') {
    $ids = $cases | Where-Object { $_.wave -eq $wave -and $_.runtime -eq 10 } | ForEach-Object { $_.id }
    ($ids -join ' ') | Set-Content -Encoding ascii "$wave.txt"
}
$pair = @('--implementation','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
$env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
python -B confirm15.py verify.jsonl @pair --cpus 2 4 --ids all.txt --check-only
$env:NUMSHARP_DEBUG_GUARD_PAGES = $null
python -B confirm15.py forward.jsonl @pair --cpus 2 4 --ids short.txt --rounds 9 --ms 10
python -B confirm15.py reverse.jsonl @pair --cpus 6 8 --ids short.txt --rounds 9 --ms 10 --reverse
```

The first 7,693 IDs retain the original survey definitions. The implementation set adds 5,586
cases in `implementation15.py`. The `short` and `again` sets run in isolation. The second is a
repeatability check and is excluded from the group averages. The `speed` set uses seven rounds
of about 4 ms per side. For throughput, split its sorted IDs round-robin onto disjoint CPU
sets, rotate those sets for the reverse pass and keep all three workers for each ID on the same
set. The check-only set can be split the same way.

Inspect any `changed` field before interpreting results. A case with different bytes or metadata
is withheld from timing even if both engines passed the approximate numerical comparison.
The output digest covers the C-order result bytes, including raw Decimal storage. The `check`
field describes the separate comparison to NumPy. A host monitor can mark the individual
samples in each round. Exclude a whole round if any of its three samples was marked.
For each side take the best nanoseconds per call across both orders and report the median
ratio and the two order-specific ratios separately. See the report for the group weights.

To rebuild the group table, run the following from the same directory. The script drops the
isolated repeats and rows lacking a comparable result on either host. It takes a geometric
mean over the cases for each operation, then over the operations. The timing CSV includes
both orders, the medians and the number of clean rounds.

```powershell
$plans = '../../../outputs/journey5'
python -B summarize_implementation.py "$plans/cross-host-optimization-timings.csv" "$plans/cross-host-15-groups.csv" group-results.csv
python -B -m unittest test_rank15.py test_implementation15.py
```

## Float64 arcsin

[Plan and results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-arcsin.md) · [625 cases](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-arcsin-cases.csv) · [Oracle ledger](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-arcsin-oracle.csv)

The `--asin` campaign uses its own IDs. The first twelve reproduce the Unary benchmark
at 1K, 100K and 10M for float64, float32, float16 and int32. The float64 cases use the
fifth random stream with seed 42. The other cases include views, rounding boundaries,
host fallback checks and the neighboring functions that share dispatch code.

Run from this directory with the branch's NumPy environment. For each framework place
the same Release probe executable and supporting files in two directories beside their
respective NumSharp.dll. Choose fresh output names for each run.

```powershell
$pair = @('--asin','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
$set = Import-Csv ../../../outputs/journey5/dense-arcsin-cases.csv |
    Where-Object { $_.host -eq 'local' -and $_.runtime -eq '10' }
$set.id -join ' ' | Set-Content -Encoding ascii asin-all.txt
$env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
python -B confirm15.py asin-check.jsonl @pair --cpus 2 4 --ids asin-all.txt --check-only
$env:NUMSHARP_DEBUG_GUARD_PAGES = $null
foreach ($trial in 'original','sweep') {
    $ids = "asin-$trial.txt"
    ($set | Where-Object { $_.trial -eq $trial -or ($trial -eq 'sweep' -and $_.sweep_speedup) }).id -join ' ' |
        Set-Content -Encoding ascii $ids
    $timing = if ($trial -eq 'original') { @('--rounds','9','--ms','10') } else { @('--rounds','7','--ms','4') }
    python -B confirm15.py "asin-$trial-forward.jsonl" @pair @timing --cpus 2 4 --ids $ids
    python -B confirm15.py "asin-$trial-reverse.jsonl" @pair @timing --cpus 6 8 --ids $ids --reverse
}
python -B -m unittest test_implementation15.py
```

This replays timed rows serially. The full study split the control sweep round-robin over
separate CPU sets and rotated the sets for the reverse pass. The guard pass includes the
Decimal proxy disagreements that have no primary time. Use the `solo_speedup` rows for
isolated repeats with 13 rounds and a 15 ms target. Run baseline against itself for the
`null_speedup` rows. Inspect any `changed` field before interpreting the data.

## Dense float64 arctan2

[Results and decision](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-atan2.md) · [Case IDs](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-atan2-cases.csv)

Use `--atan2` for the focused campaign. IDs 0–2 reproduce the official Unary inputs at 1K,
100K and 10M. Keep separate runs for those three sizes and for the layout controls.
For each runtime, put the **same** Release GroupProbe binaries in `before` and `after`,
with only the corresponding NumSharp.dll changed. Use the branch's NumPy pin.
From this directory, with a fresh output path on each run, run the following in PowerShell.

```powershell
$rows = Import-Csv ../../../outputs/journey5/dense-atan2-cases.csv |
    Where-Object { $_.runtime -eq '10' -and $_.host -eq 'local' }
($rows.id -join ' ') | Set-Content -Encoding ascii angles-all.txt
foreach ($trial in 'throughput','states') {
    (($rows | Where-Object { $_.trial -eq $trial }).id -join ' ') | Set-Content -Encoding ascii "angles-$trial.txt"
}
$pair = @('--atan2','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
$env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
python -B confirm15.py angles-check.jsonl @pair --cpus 2 4 --ids angles-all.txt --check-only
$env:NUMSHARP_DEBUG_GUARD_PAGES = $null
python -B confirm15.py angles-forward.jsonl @pair --cpus 2 4 --ids angles-throughput.txt --rounds 11 --ms 9
python -B confirm15.py angles-reverse.jsonl @pair --cpus 6 8 --ids angles-throughput.txt --rounds 11 --ms 9 --reverse
```

Use `angles-states.txt` with nine rounds and a 5 ms target for the controls. Adapt the
CPU IDs to the host. The report describes how the control IDs were split over disjoint
CPU sets. The test `python -B -m unittest test_implementation15.py`
checks the 1K input hashes. Compare the 10M input hashes to the report. A `changed` field suppresses timings even when both
implementations pass the numerical comparison against NumPy.

## Post-partition priority measurements

The [plan and results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-fresh15.md) use two independent sets of IDs.
The original screen identifies a call by its `pair` (operation spelling, dtype and size tier).
A layout ID indexes `fresh15.campaign()`. Only use that ID with `--fresh15`. The layout timings
do not change the original priorities or group weights.

From this directory, use the repository's pinned NumPy version. Use two copies of the same
Release GroupProbe as above. Keep the original library from `45e8d06e` in `before` and the
candidate library in `after`. Repeat with the other target framework. Use new output
filenames for every invocation. The commands below use the Windows CPU sets.

```powershell
python -B -m unittest test_rank15.py test_implementation15.py test_fresh15.py
python -B summarize_fresh15.py
python -B fresh15_replay.py
python -B fresh15_layouts.py

python -B -c "from fresh15 import campaign; print(' '.join(str(i) for i,r in enumerate(campaign()) if r[0]!='official' or r[4][0]<1000000))" | Set-Content -Encoding ascii guards.txt
python -B -c "from fresh15 import campaign; print(' '.join(str(i) for i,r in enumerate(campaign()) if r[0] in ('view', 'constructor', 'broadcast', 'higher-rank')))" | Set-Content -Encoding ascii views.txt
$pair = @('--fresh15','--dll','after/GroupProbe.dll','--previous','before/GroupProbe.dll')
$env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
python -B confirm15.py guards.jsonl @pair --cpus 2 4 --ids guards.txt --check-only
python -B fresh15_math.py after/GroupProbe.dll math.csv --cpus 2 4
$env:NUMSHARP_DEBUG_GUARD_PAGES = $null
python -B confirm15.py views-a.jsonl @pair --cpus 2 4 --ids views.txt --rounds 7 --ms 4
python -B confirm15.py views-b.jsonl @pair --cpus 6 8 --ids views.txt --rounds 7 --ms 4 --reverse
```

For parallel workers split the ID list round-robin across disjoint CPU sets and rotate the sets on the
reverse pass. The extra rank-three and rank-four cases are at the end of the campaign. They exercise
a stepped or reversed final axis, a broadcast on the second axis, and a reversed axis permutation.
In the higher-rank cases `stack-last` and `join-last` keep their two-dimensional axis argument of 1,
so they also test an interior axis. The math checker compares the full output for every distinct
ranked stream, including the 10M tier. Use `--parts N --part I` with zero-based I to divide it by
operation and dtype. It checks the signs of zeros and nonfinite classes before measuring ULP distance.

Use clean paired rounds only. A compilation in any timed window invalidates that whole round.
Apply the host monitor to the worker2 windows first. Require at least three rounds per order.
For each side take the minimum nanoseconds per call across both orders. Also inspect each order
independently and the median of same-round speedups. The result files flag losses when all four
speedup measures fall below 0.95. The aggregated before and after scores use the same NumPy
time for each workload. Decimal has a float64 reference and Char uses uint16.

The two result readers validate the published CSVs. `fresh15_replay.py` checks every paired call
against its discovery identity, retained samples, result hash and three measured times.
`fresh15_layouts.py` checks that the separate grid has exactly the expected 19,801 IDs on
each framework, including the untimed rows. It prints both the full comparison and the native
comparison, which omits the two proxy dtypes. The declared grouping order is group, member,
dtype and layout. A row flagged only in the first measurement remains in the primary numbers.
Inspect the repeat columns to tell a confirmed regression from an unstable result.

The signed and unsigned byte crossover compares two optimized builds on worker2 .NET 10.
Use that ledger only for the size cutoff. For improvement over the starting engine use the
ranked replay or the independent view measurements.
