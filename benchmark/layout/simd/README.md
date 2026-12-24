# SIMD coverage audit

This directory contains an offline probe for the default managed engine. The [audit report](../../../docs/plans/simd-coverage.md) gives the findings and exclusions for the recorded run. Keep the pinned NumPy version in sync with this branch. The December 2026 run used 2.5.4.

## Build

Run from the repository root in PowerShell with the pinned Python environment activated. Use a new output directory. The probe refuses a Debug assembly. The tracer uses Mono.Cecil in a separate tool. Never install or publish the rewritten assembly. The ordinary probe references an inert hook library. No hook reference is added to the shipped Core.

```powershell
$p = "benchmark/layout/simd"
$d = "outputs/my-simd-audit"
New-Item -ItemType Directory -Path $d
dotnet build "$p/Trace" -c Release
$tracer = "$p/Trace/bin/Release/net10.0/Trace.dll"
foreach ($v in "10","8") {
    dotnet build "$p/SimdAudit.csproj" -c Release -f "net$v.0" -o "$d/g$v"
    $copy = "$d/audit$v"
    New-Item -ItemType Directory -Path $copy
    Copy-Item -Path "$d/g$v/SimdAudit.*","$d/g$v/NumSharp.AuditHooks.dll" -Destination $copy
    dotnet $tracer "$d/g$v/NumSharp.dll" "$copy/NumSharp.dll" "$d/vector$v.tsv"
}
```

`vector10.surface.tsv` and `vector8.surface.tsv` list declared public methods on public types, including operators, excluding constructors, property accessors and event add/remove methods. The other TSV files list direct vector, transfer, scalar intrinsic and selected Math/MathF calls. A public wrapper can reach a vector kernel without making a direct call.

## Check, then time

Run the worker in a writable directory with enough temporary space. The order of `matrix.cases()` defines the IDs. `--ids` accepts a whitespace-separated list. Each process and its children inherit the selected CPUs. The CPU sets below are examples from worker2 with disjoint physical cores. On the desktop use two P-cores per process, for example `--cpus 2,4 6,8 10,12 0,14`. Use only CPU sets available to the machine. The Linux CT has .NET 10. Both frameworks ran on Windows.

```powershell
$cpus = 8,9,10,13,15,17,19,22
python -B "$p/sweep.py" "$d/final" --cpus @cpus -- --dll "$d/g10/SimdAudit.dll" --trace "$d/audit10/SimdAudit.dll"
python -B "$p/sweep.py" "$d/stats" --cpus @cpus -- --dll "$d/g10/SimdAudit.dll" --ms 1.25 --rounds 6
python -B "$p/grade.py" "$d/stats"
python -B "$p/report.py" "$d" "$d/report"
```

Use the repository's worker2 quiet/monitor tools for recorded results. Run `bench_quiet.py --horizon 240 --wait --timeout 600` on the host, use `bench_monitor.py` over the sweep and gzip its JSONL. Put the worker2 tools containing `paired_rerun`, `paired_report` and `bench_interference` on PYTHONPATH when grading. A command without a monitor is an unfiltered local experiment.

```powershell
python -B "$p/grade.py" "$d/stats" --monitor "$d/batch.mon.gz" --cores @cpus --retry "$d/retry.txt"
python -B "$p/sweep.py" "$d/retry" --cpus 22 8 9 10 13 15 17 19 --reverse --ids "$d/retry.txt" -- --dll "$d/g10/SimdAudit.dll" --ms 2 --rounds 8
python -B "$p/grade.py" "$d/retry" --monitor "$d/retry.mon.gz" --cores @cpus
python -B "$p/differences.py" "$d/final" "$d/differences.csv" --dll "$d/g10/SimdAudit.dll" --trace "$d/audit10/SimdAudit.dll" --cpu 10
```

Skip an empty retry list. `sweep.py --reverse` rotates core assignments one position and reverses case traversal and trial order. Pre-rotate the list one position right as above to stay on the same cores. Give `grade.py` the actual assignments by shard index. It rejects the whole interleaved round if the worker2 monitor flags the interval from its first start to its last end. It requires three good rounds. The ratio uses best warm times per side and a separate median-time ratio is retained.

* For a pre/post check, build the same probe against a frozen baseline in a separate worktree. Add `--baseline path/to/old/SimdAudit.dll --modes stock` to the child flags after `--`. Inspect `baseline-change` as well as the NumPy grades. The probe always evaluates NumPy first. No tracing is allowed during timing.
* For Windows run stock-only checks under `final10` and `final8` with `--modes stock`. Use `wtime10` and `wtime8` for the timing subset with `--modes stock narrow scalar`. Grade both, then run `report.py` with `--desktop`. Each side is pinned and warmed separately. The screen disables tiering and ReadyToRun, and uses a single runtime worker per side. It measures calls and output disposal, excluding setup, hashing and file transfers.
* The tracer rewrites compiled calls and the instructions that emit dynamic calls. It marks code only as the called body runs. It clears the thread-local mask immediately before each operation and samples it before serialization. Every traced answer is compared with its unmodified twin. A changed signature disqualifies that observation. An exception on both sides is recorded separately from value parity.
* Bits 0–3 and 4–7 record vector operations in compiled and generated paths. Bits 8–11 and 12–15 record transfers. Each group uses 1/2/4/8 for 64/128/256/512-bit APIs. Bits 16/20 are selected Math calls, 17/21 scalar intrinsics and 26 pool maintenance. Portable vector widths are resolved in the target process. A vector API can lower to software or smaller operations. Helpers and nested calls count. Use `DOTNET_JitDisasm` with `DOTNET_JitStdOutFile` on the original DLL to see machine code. Keep JIT text away from the JSON pipe.
* The regular matrix and mixed dtype grid are deterministic. Case ordering or changing the number of partitions can change lazy lookup-table state. Warm runs describe the measured process, including its choice of lookup tables. Inspect the stored input hashes, flags and strides before pooling repeated runs.

## Flat argmax and argmin

Use `--flat-arg` for an independent set of 7,224 IDs. The original IDs 0–3,801 cover all
15 dtypes, the regular layout grid plus unaligned read-only and reversed stepped views,
tile and row boundaries, special values and extrema near the end of the input. IDs
3,802–4,873 cover strided 64-bit integers and short Complex rows with monotone inputs, ties,
full-range integers, imaginary differences, infinities and a late NaN. The extra integer
strides include −2, ±3 and ±7 with the last sample at a buffer boundary. IDs 4,874–5,937
add 2D integer views with extra strides, padding, reversals, alignment and writeability
changes, full-range values, ties and monotone inputs with or without a final reset.
IDs 5,938–6,173 extend the stride-three checks to reversed views and all six input patterns.
IDs 6,174–6,593 check uint32 and int8 argmin with early, late, absent and tied extrema
and full-range random data. The [argmin follow-up](../../../docs/plans/flat-argmin-pair.md)
replays the original IDs 1717 and 4978 separately. For those two calls alone use an ID
file containing `1717 4978` with `--ids`.
IDs 6,594–7,223 exercise transposed int32 argmax, both stride signs, column padding,
dispatch boundaries and tied or extreme values. Use `1232` for the original
33 × 257 transpose and `1231` for the corresponding Fortran copy. See the
[transposed argmax measurements](../../../docs/plans/flat-argmax-transpose.md).
The default audit keeps its own IDs. See the [short-row and vector follow-up](../../../docs/plans/flat-arg-net8.md)
and the [integer matrix measurements](../../../docs/plans/flat-arg-2d.md).
Use fresh directories and pass the same flag to the grader. Keep `--flat-arg` before the
child options separator in `sweep.py`. To repeat the 2D timing set, create an ID list
from the repository root and include `--ids "$d/integers.txt"` before the separator
in both timing commands. Use the whole set for the correctness pass.

```powershell
python -B -c "import sys, pathlib; sys.path.insert(0,'benchmark/layout/simd'); import matrix as m; t='int8 uint8 int16 uint16 int32 uint32 int64 uint64 char bool'.split(); a=[str(i) for i,c in enumerate(m.cases(True)) if len(c.shape)==2 and c.dtype in t]; assert len(a)==3890; pathlib.Path(sys.argv[1]).write_text(' '.join(a))" "$d/integers.txt"
```

The earlier 2,840-case and 3,260-case sweeps used the same filter with
`i < 6174` and `i < 6594`, respectively.

```powershell
$pair = "2,4"
$old = "$d/base10/SimdAudit.dll"
$new = "$d/cand10/SimdAudit.dll"
python -B "$p/sweep.py" "$d/actual" --flat-arg --cpus $pair -- --dll $new
python -B "$p/sweep.py" "$d/forward" --flat-arg --cpus $pair -- --dll $new --baseline $old --modes stock --ms 3 --rounds 8
python -B "$p/sweep.py" "$d/back" --flat-arg --reverse --cpus $pair -- --dll $old --baseline $new --modes stock --ms 3 --rounds 8
python -B "$p/grade.py" "$d/forward" --flat-arg
python -B "$p/grade.py" "$d/back" --flat-arg
```

The return pass swaps the two engines. Divide old by new in both passes, using
`stock_us / baseline_us` for the return pass. Compute NPY/NS against the new engine.
Use the same probe on both frozen releases and the worker2 monitor options above on Linux.
Inspect the worker headers to confirm the runtime and actual instruction sets. On worker2
the `no512` mode needs `DOTNET_EnableAVX512F=0` on .NET 8 as well as `DOTNET_EnableAVX512=0`.
Confirm `avx512` and `bw` are both false. A 256-bit preferred width alone does not ensure this.
Compare the raw result signatures and check for changes before summarizing gains. Retain
only matched `measured` rows from both passes for NumPy comparisons. Keep the `char` and
`decimal` proxies separate. See the [flat reduction report](../../../docs/plans/flat-arg-views.md).

## Project A

The [Project A report](../../../docs/plans/journey5-project-a/README.md) covers clip, rint, negative and conjugate. Use separate frozen Release trees for the starting Core, the allocation-only Core and the final Core. Build the probe above once per framework. Make three copies of the probe directory for each framework, changing **only** `NumSharp.dll`. The sample uses `$d/base/8`, `$d/pool/8`, `$d/new/8` and their .NET 10 equivalents. Copy the instrumented build separately under `$d/audit8` and `$d/audit10`. Use NumPy 2.5.4. Pin both sides to the same two physical cores. Substitute the lab CPUs on Linux and omit `narrow` when the host already selects 128 bits.

From the repository root, set `$p` and `$d` as in the build section. Use a fresh directory per machine. Check values and metadata under guard pages before timing. The separate byte-order probe records the unsupported view and the decoded copy independently.

```powershell
$r = "$d/windows"
New-Item -ItemType Directory -Path $r
$cores = 2,4
python -B -c "import pathlib,sys; sys.path.insert(0,sys.argv[1]); import matrix as m, project_a as a; keys=set(a.cases('grid')); pathlib.Path(sys.argv[2]).write_text(' '.join(str(i) for i,c in enumerate(m.cases()) if c in keys))" $p "$r/grid.ids"
foreach ($v in 8,10) {
    $new = "$d/new/$v/SimdAudit.dll"
    $pair = @('--cpus') + $cores + @('--dll',$new,'--baseline',"$d/base/$v/SimdAudit.dll")
    $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
    foreach ($s in 'edges','grid','views') {
        python -B "$p/project_a.py" "$r/c7-checks-$v-$s.jsonl" --suite $s @pair --modes stock narrow scalar
    }
    Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES
    python -B "$p/audit.py" "$r/c7-audit$v.jsonl" --cpus @cores --dll $new --trace "$d/audit$v/SimdAudit.dll" --ids "$r/grid.ids" --modes stock
}
foreach ($order in 'first','repeat') {
    $reverse = @()
    $versions = 10,8
    if ($order -eq 'repeat') { $reverse = @('--reverse'); $versions = 8,10 }
    foreach ($v in $versions) {
        foreach ($s in 'dense','grid','large') {
            if ($s -eq 'large' -and $order -eq 'repeat') { continue }
            $pair = @('--cpus') + $cores + @('--dll',"$d/new/$v/SimdAudit.dll",'--baseline',"$d/base/$v/SimdAudit.dll")
            if ($s -ne 'grid') { $pair += @('--pool',"$d/pool/$v/SimdAudit.dll") }
            python -B "$p/project_a.py" "$r/c7-$order-$v-$s.jsonl" --suite $s @pair --rounds 7 --ms 1.5 @reverse
        }
    }
}
python -B "$p/summarize_project_a.py" $r $r --select
foreach ($v in 8,10) {
    foreach ($s in 'grid','dense') {
        $ids = "$r/long-$v-$s.ids"
        if ((Get-Item $ids).Length -eq 0) { continue }
        $pair = @('--cpus') + $cores + @('--dll',"$d/new/$v/SimdAudit.dll",'--baseline',"$d/base/$v/SimdAudit.dll")
        python -B "$p/project_a.py" "$r/c7-retryA-$v-$s.jsonl" --suite $s @pair --rounds 13 --ms 4 --only $ids
        python -B "$p/project_a.py" "$r/c7-retryB-$v-$s.jsonl" --suite $s @pair --rounds 13 --ms 4 --only $ids --reverse
    }
}
```

For the independent large-result measurements use the [large-results probe](../../../docs/plans/journey5-float64-reuse.md#correctness-and-reproduction) in a scratch directory. Set `DOTNET_TieredCompilation=0` and `DOTNET_ReadyToRun=0`. Run the twin first for `10000000:clip,rint,negative,conjugate,negative_out`, then both frameworks with 11 rounds and the baseline DLL first. Save the three CSVs as `c7-big-main-{np,8,10}.csv` in the host directory. Reverse the operation list and DLL order for the second run and use `c7-big-reverse-{np,8,10}.csv`. On Linux pin both programs with `taskset -c` and the same core pair as the matrix. Keep instrumented code and guard pages out of timings. To repeat both orders as in the report, use the prefix `repeat7-big-` for the second pair and pass `--confirm repeat7` to the summary command.

Collect the two host directories as `$d/windows` and `$d/worker1`. Run `python -B "$p/summarize_project_a.py" $d "$d/report"`. It verifies the selected rerun IDs, output signatures, trace consistency and NumPy metadata before writing the tables. The oracle outcomes are recorded separately from MSTest TRX files.

## Optional public entry census

The oracle test project supplies its corpus and registry. Build `Corpus` separately. Use a disposable copy of its output and the same Core as in the inventory. Ensure the ordinary unit project has also been built in Release. The corpus can occupy hundreds of MB. The separate unit diagnostic appends once per entry and needs a fresh file path.

```powershell
dotnet build "$p/Corpus" -c Release
dotnet build test/NumSharp.Tests -c Release -f net10.0
Copy-Item -Recurse "$p/Corpus/bin/Release/net10.0" "$d/corpus-host"
dotnet $tracer "$d/g10/NumSharp.dll" "$d/corpus-entries.dll" "$d/entry10.tsv" --entries
Copy-Item "$d/corpus-entries.dll" "$d/corpus-host/NumSharp.dll" -Force
dotnet "$d/corpus-host/Corpus.dll" "$d/corpus.jsonl"
dotnet $tracer "$d/g10/NumSharp.dll" "$d/test-entries.dll" "$d/unittest.tsv" --entries-only
python -B "$p/stage_tests.py" test/NumSharp.Tests/bin/Release/net10.0 "$p/Trace/bin/Release/net10.0" "$d/test-entries.dll" "$d/test-host"
$env:SIMD_AUDIT_ENTRIES = Join-Path (Resolve-Path $d) "unit-entries.txt"
try {
    dotnet test "$d/test-host/NumSharp.Tests.dll" --filter "TestCategory!=OpenBugs&TestCategory!=HighMemory"
} finally {
    Remove-Item Env:SIMD_AUDIT_ENTRIES
}
python -B "$p/report.py" "$d" "$d/report"
```

The entry numbers index the surface file from zero, excluding its header. The report checks that those files agree before joining. The corpus diagnostic only dispatches compatible non-raising cases. It excludes failed dispatches from reachability. The normal, uninstrumented oracle tests supply the actual correctness verdict, including the special schemas, error text, platform conditions and registered differences. Keep them separate from both entry diagnostics.
