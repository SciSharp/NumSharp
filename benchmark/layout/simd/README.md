# SIMD coverage audit

This directory contains an offline probe for the default managed engine. The [audit report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/simd-coverage.md) gives the findings and exclusions for the recorded run. Keep the pinned NumPy version in sync with this branch. The December 2026 run used 2.5.4.

The sorting reports read prior measurements from [the Journey 5 benchmark inputs](../groups/README.md#historical-inputs).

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
and full-range random data. The [argmin follow-up](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/flat-argmin-pair.md)
replays the original IDs 1717 and 4978 separately. For those two calls alone use an ID
file containing `1717 4978` with `--ids`.
IDs 6,594–7,223 exercise transposed int32 argmax, both stride signs, column padding,
dispatch boundaries and tied or extreme values. Use `1232` for the original
33 × 257 transpose and `1231` for the corresponding Fortran copy. See the
[transposed argmax measurements](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/flat-argmax-transpose.md).
The default audit keeps its own IDs. See the [short-row and vector follow-up](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/flat-arg-net8.md)
and the [integer matrix measurements](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/flat-arg-2d.md).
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
`decimal` proxies separate. See the [flat reduction report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/flat-arg-views.md).

## Project A

The [Project A report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-a/README.md) covers clip, rint, negative and conjugate. Use separate frozen Release trees for the starting Core, the allocation-only Core and the final Core. Build the probe above once per framework. Make three copies of the probe directory for each framework, changing **only** `NumSharp.dll`. The sample uses `$d/base/8`, `$d/pool/8`, `$d/new/8` and their .NET 10 equivalents. Copy the instrumented build separately under `$d/audit8` and `$d/audit10`. Use NumPy 2.5.4. Pin both sides to the same two physical cores. Substitute the lab CPUs on Linux and omit `narrow` when the host already selects 128 bits.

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
        python -B "$p/project_a.py" "$r/c8-checks-$v-$s.jsonl" --suite $s @pair --modes stock narrow scalar
    }
    Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES
    python -B "$p/audit.py" "$r/c8-audit$v.jsonl" --cpus @cores --dll $new --trace "$d/audit$v/SimdAudit.dll" --ids "$r/grid.ids" --modes stock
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
            python -B "$p/project_a.py" "$r/c8-$order-$v-$s.jsonl" --suite $s @pair --rounds 7 --ms 1.5 @reverse
        }
    }
}
python -B "$p/summarize_project_a.py" $r $r --select
foreach ($v in 8,10) {
    foreach ($s in 'grid','dense') {
        $ids = "$r/long-$v-$s.ids"
        if ((Get-Item $ids).Length -eq 0) { continue }
        $pair = @('--cpus') + $cores + @('--dll',"$d/new/$v/SimdAudit.dll",'--baseline',"$d/base/$v/SimdAudit.dll")
        python -B "$p/project_a.py" "$r/c8-retryA-$v-$s.jsonl" --suite $s @pair --rounds 13 --ms 4 --only $ids
        python -B "$p/project_a.py" "$r/c8-retryB-$v-$s.jsonl" --suite $s @pair --rounds 13 --ms 4 --only $ids --reverse
    }
}
```

For the independent large-result measurements use the [large-results probe](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-float64-reuse.md#correctness-and-reproduction) in a scratch directory. Set `DOTNET_TieredCompilation=0` and `DOTNET_ReadyToRun=0`. Run the twin first for `10000000:clip,rint,negative,conjugate,negative_out`, then both frameworks with 11 rounds and the baseline DLL first. Save the three CSVs as `c8-big-main-{np,8,10}.csv` in the host directory. Reverse the operation list and DLL order for the second run and use `c8-big-reverse-{np,8,10}.csv`. On Linux pin both programs with `taskset -c` and the same core pair as the matrix. Keep instrumented code and guard pages out of timings. To repeat both orders as in the report, use the prefix `repeat8-big-` for the second pair and pass `--confirm repeat8` to the summary command.

Collect the two host directories as `$d/windows` and `$d/worker1`. Run `python -B "$p/summarize_project_a.py" $d "$d/report"`. It verifies the selected rerun IDs, output signatures, trace consistency and NumPy metadata before writing the tables. The oracle outcomes are recorded separately from MSTest TRX files.

## Project B value sorts

Use the [Project B report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-b/README.md) for the tested commits and ratios. Build the same version of this probe against both frozen Core trees. Keep the Release probes in `$d/start/{8,10}` and `$d/v8/{8,10}`. Use the tracer above to create separate copies in `$d/tr-start/{8,10}` and `$d/tr-v8/{8,10}`. The two runtime directories hold the framework number alone. Run in a fresh results directory on each host. The commands below assume PowerShell and the branch's pinned Python environment.

```powershell
$p = "benchmark/layout/simd"
$r = "$d/windows"  # use $d/worker1 and cores 4,7 on the Linux host
New-Item -ItemType Directory -Path $r
$cores = 10,12
$modes = 'stock','scalar'
if ($IsWindows) { $modes += 'narrow' }
python -B -c "import sys; sys.path.insert(0,'$p'); import matrix; print(*(i for i,c in enumerate(matrix.cases()) if c.profile=='grid' and c.op in 'clip rint negative conjugate sort log10 expm1 cbrt arctan tan'.split()))" | Set-Content -Encoding ascii "$r/ten.ids"
foreach ($v in 8,10) {
    $pair = @('--cpus') + $cores + @('--dll',"$d/v8/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll")
    foreach ($tag in 'start','v8') {
        $trace = @('--cpus') + $cores + @('--dll',"$d/$tag/$v/SimdAudit.dll",'--trace',"$d/tr-$tag/$v/SimdAudit.dll")
        python -B "$p/audit.py" "$r/$tag-audit$v.jsonl" @trace --modes stock --ids "$r/ten.ids"
        python -B "$p/project_b.py" "$r/$tag-trace-$v-rows.jsonl" @trace --suite rows
    }
    $env:NUMSHARP_DEBUG_GUARD_PAGES = "1"
    try {
        foreach ($s in 'edges','intervals','grid','rows','values') {
            python -B "$p/project_b.py" "$r/v8-check-$v-$s.jsonl" @pair --suite $s --modes @modes
        }
    } finally { Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES }
}
foreach ($stage in 'first','repeat') {
    $versions = 10,8
    $suites = 'grid','rows','values','dense'
    $rev = @()
    if ($stage -eq 'repeat') {
        [array]::Reverse($versions)
        [array]::Reverse($suites)
        $rev = @('--reverse')
    }
    foreach ($v in $versions) {
        $pair = @('--cpus') + $cores + @('--dll',"$d/v8/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll")
        foreach ($s in $suites) {
            python -B "$p/project_b.py" "$r/v8-$stage-$v-$s.jsonl" @pair --suite $s --rounds 7 --ms 2 @rev
        }
    }
}
foreach ($v in 8,10) {
    $pair = @('--cpus') + $cores + @('--dll',"$d/v8/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll")
    python -B "$p/project_b.py" "$r/v8-first-$v-large.jsonl" @pair --suite large --rounds 3 --ms 1.5
}
foreach ($phase in 'long','control') {
    $select = if ($phase -eq 'long') { '--select' } else { '--select-controls' }
    python -B "$p/summarize_project_b.py" $r $r $select
    foreach ($v in 8,10) {
        foreach ($s in 'grid','rows','values','dense','large') {
            if ($phase -eq 'long' -and $s -eq 'large') { continue }
            $ids = "$r/$phase-$v-$s.ids"
            if ((Get-Item $ids).Length -eq 0) { continue }
            $a = 'v8'
            $b = 'start'
            $timing = '--rounds',13,'--ms',4
            if ($phase -eq 'control') {
                $rounds = if ($s -eq 'large') { 7 } else { 31 }
                $timing = '--rounds',$rounds,'--ms',8
            }
            foreach ($order in 'A','B') {
                $rev = @()
                if ($order -eq 'B') {
                    $rev = @('--reverse')
                    if ($phase -eq 'control') { $a,$b = $b,$a }
                }
                $pair = @('--cpus') + $cores + @('--dll',"$d/$a/$v/SimdAudit.dll",'--baseline',"$d/$b/$v/SimdAudit.dll")
                python -B "$p/project_b.py" "$r/v8-$phase$order-$v-$s.jsonl" @pair --suite $s --only $ids @timing @rev
            }
        }
    }
}
```

Collect both host directories under the same parent and run `python -B "$p/summarize_project_b.py" $d "$d/report" --controls`. The report writer checks fixture IDs, output signatures and all selected reruns. It keeps the primary timings even when a control changes the conclusion. The separate MSTest reports come from the uninstrumented test binaries.

The additional 1K check uses the same input generator and measurement commands as the controls with suite `dense`, IDs `90 91 92 99 100 101`, stages `hotA` and `hotB`, 31 rounds and 8 ms. Use CPUs 2 and 4 on Windows and 4 and 7 on Linux. Swap the two DLL roles and add `--reverse` for `hotB`. Add `--hotspot` to the final summary command to verify and export this independent comparison.

The pool honors `NUMSHARP_DEBUG_GUARD_PAGES` on Windows. On Linux x64, run the separate [SortGuard](SortGuard/Program.cs) diagnostic against the same frozen binaries. It places a borrowed numeric buffer at either end of a writable mapping between inaccessible pages and checks every byte after both fresh and in-place sorts. It never runs inside a timed process.

```bash
dotnet build benchmark/layout/simd/SortGuard -c Release
for v in 8 10; do
    dir=$(mktemp -d)
    cp benchmark/layout/simd/SortGuard/bin/Release/net$v.0/SortGuard.* "$dir/"
    cp "$d/v8/$v/NumSharp.dll" "$dir/"
    cmp "$dir/NumSharp.dll" "$d/v8/$v/NumSharp.dll" || exit 1
    for hw in 1 0; do
        DOTNET_EnableHWIntrinsic=$hw dotnet "$dir/SortGuard.dll" > "$r/guardraw-$v-$hw.csv" || exit 1
    done
done
```

The [same-process control](SortPair/Program.cs) checks the original 1K float64 copy-and-sort case with two independent assembly load contexts. Under the binary root make `pair/8` and `pair/10` alongside `start` and `v8`. Copy the corresponding Release `SortPair.*` and candidate Core DLL into each new directory. The helper loads the two specific DLLs from `start` and `v8`. It verifies both against NumPy before warming, alternates 41 batches of 1,536 calls and repeats with the builds loaded in reverse. Python times its own 41 batches, separately. Use a fresh result directory.

```powershell
dotnet build "$p/SortPair" -c Release
foreach ($v in 8,10) {
    New-Item -ItemType Directory -Path "$d/pair/$v" -Force
    Copy-Item -Path "$p/SortPair/bin/Release/net$v.0/SortPair.*","$d/v8/$v/NumSharp.dll" -Destination "$d/pair/$v"
}
python -B "$p/SortPair/run.py" $d "$r/same" --cpus 2 4
```

Use CPUs 4 and 7 on worker1. In `A`, first means baseline. In `B`, first means candidate. Take the geometric mean across orders of each side's best time and repeat for the median diagnostic. This check is separate from the full timing matrix.

## Project C unary math

The [results](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-c/README.md) compare two frozen builds. Put the same Release probe and the appropriate Core DLL in `$d/start/{8,10}` and `$d/c6/{8,10}`. Make the two trace copies under `tr-start` and `tr-c6` as above. Use each machine's NumPy 2.5.4 interpreter, set `OPENBLAS_NUM_THREADS=1` and use a new output path. The PowerShell example uses Windows CPUs. The worker1 equivalents are 3 and 5 for timings, 1 and 9 for checks, 4 and 7 for controls. Omit `narrow` on worker1.

```powershell
$p = 'benchmark/layout/simd'
$r = "$d/windows"  # $d/worker1 on Linux
New-Item -ItemType Directory -Path $r
$cores = 6,8
$checks = 0,14
$controls = 2,4
$modes = 'stock','narrow','scalar'
foreach ($v in 8,10) {
    foreach ($tag in 'start','c6') {
        python -B "$p/project_c.py" "$r/$tag-trace-$v-grid.jsonl" --suite grid --cpus @checks --dll "$d/$tag/$v/SimdAudit.dll" --trace "$d/tr-$tag/$v/SimdAudit.dll"
    }
    $pair = '--dll',"$d/c6/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll"
    $env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
    try {
        foreach ($s in 'edges','stress','dense','grid','repeat') {
            python -B "$p/project_c.py" "$r/c6-check-$v-$s.jsonl" --suite $s --cpus @checks @pair --modes @modes
        }
    } finally { Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES }
}
foreach ($stage in 'first','repeat') {
    $versions = 10,8
    $suites = 'grid','dense'
    $rev = @()
    if ($stage -eq 'repeat') {
        $versions = 8,10
        $suites = 'dense','grid'
        $rev = @('--reverse')
    }
    foreach ($v in $versions) {
        $pair = '--dll',"$d/c6/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll"
        foreach ($s in $suites) {
            python -B "$p/project_c.py" "$r/c6-$stage-$v-$s.jsonl" --suite $s --cpus @cores @pair --rounds 7 --ms 2 @rev
        }
    }
}
foreach ($s in 'large','repeat') {
    $timing = if ($s -eq 'large') { '--rounds',3,'--ms',2 } else { '--rounds',5,'--ms',1 }
    foreach ($v in 8,10) {
        $pair = '--dll',"$d/c6/$v/SimdAudit.dll",'--baseline',"$d/start/$v/SimdAudit.dll"
        python -B "$p/project_c.py" "$r/c6-first-$v-$s.jsonl" --suite $s --cpus @cores @pair @timing
    }
}
foreach ($order in 'A','B') {
    $a,$b = 'c6','start'
    $rev = @()
    if ($order -eq 'B') { $a,$b = $b,$a; $rev = @('--reverse') }
    foreach ($v in 8,10) {
        python -B "$p/project_c.py" "$r/c6-range$order-$v-broad.jsonl" --suite broad --cpus @cores --dll "$d/$a/$v/SimdAudit.dll" --baseline "$d/$b/$v/SimdAudit.dll" --rounds 7 --ms 2 @rev
    }
}
foreach ($phase in 'long','control') {
    $select = if ($phase -eq 'long') { '--select' } else { '--select-controls' }
    python -B "$p/summarize_project_c.py" $r $r $select
    foreach ($s in 'grid','dense','large') {
        foreach ($v in 8,10) {
            $ids = "$r/$phase-$v-$s.ids"
            if ((Get-Item $ids).Length -eq 0) { continue }
            $rounds = if ($s -eq 'large') { 5 } else { 13 }
            $pair = @('--cpus') + $cores + @('--rounds',$rounds,'--ms',4)
            if ($phase -eq 'control') {
                $rounds = if ($s -eq 'large') { 7 } else { 31 }
                $pair = @('--cpus') + $controls + @('--rounds',$rounds,'--ms',8)
            }
            foreach ($order in 'A','B') {
                $a,$b = 'c6','start'
                $rev = @()
                if ($order -eq 'B') { $a,$b = $b,$a; $rev = @('--reverse') }
                python -B "$p/project_c.py" "$r/c6-$phase$order-$v-$s.jsonl" --suite $s --dll "$d/$a/$v/SimdAudit.dll" --baseline "$d/$b/$v/SimdAudit.dll" --only $ids @pair @rev
            }
        }
    }
}
```

For the full-range checks, run `python -B "$p/summarize_project_c.py" $r $r --select-broad`. Repeat the `long` loop with `$s = 'broad'`, 13 rounds of 4 ms, CPUs 10 and 12 on Windows or 4 and 7 on worker1. Keep the same A/B reversal. This rechecks every loss above 5% in both orders and all four `int16` layouts for `expm1`.

Collect both host directories under `$d`. Run `python -B "$p/summarize_project_c.py" $d "$d/report" --controls`. The summary requires complete fixtures, same-host output signatures across CPU modes, matching NumPy layouts, and both orders for each selected follow-up. The primary score uses only `grid` and `dense` with native NumPy references. The separate suite named `repeat` uses quantized inputs.

For the independent .NET 10 complex component counts on each machine, run `python -B "$p/project_c_complex.py" $d "$r/complex.csv" --cpus @cores`. This includes inputs excluded from timing and reports the number of individual components moving in either direction across four ULP.

Build SortPair and SortGuard as for Project B above, substituting `c6` for `v8`. Run `python -B "$p/SortPair/unary.py" $d "$r/same" --cpus @controls` to measure 100K float32 arrays in one process per order, 41 rounds of 24 calls. For the Linux guard check, append `--unary` to the `dotnet "$dir/SortGuard.dll"` command. Run with hardware intrinsics enabled and disabled on each runtime. The independent reference uses a contiguous operand and an explicit destination. The tested input is read-only with an inaccessible page on each side.

After producing the combined report, use `python -B "$p/SortPair/recheck.py" $d "$d/report" --cpus 2 4` on Windows for the five recorded losses. The helper loads each frozen probe in its own assembly context, checks its output digest against the report, alternates 41 batches and repeats with the load order reversed.

## Project D tangent and inverse tangent

[Project D](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-d/README.md) measures the two trigonometric functions with the layout and destination checks from Project C. The tag `ref` denotes the frozen baseline, and `d8` denotes the tested candidate. Build the current `SimdAudit` probe against **both** frozen trees, including the four angle branches in `Program.cs`. Follow the build section above to produce unmodified Release probes at `$d/{ref,d8}/{8,10}` and separate instrumented copies at `$d/{tr-ref,tr-d8}/{8,10}`. The probes and their children inherit the two CPUs selected for each run.

Use fresh directories with the pinned NumPy 2.5.4 environment. These PowerShell commands use the local CPU pairs. Worker1 used 3 and 5 for both the first runs and the longer repeats, 1 and 9 for checks and traces, 4 and 7 for the separate 10M runs and 1 and 6 for the final controls. Use `stock scalar` there. Its AVX CPU lacks AVX2 and FMA.

```powershell
$p = 'benchmark/layout/simd'
$r = "$d/windows"  # use $d/worker1 on the Linux host
New-Item -ItemType Directory -Path $r
$main = 10,12
$checks = 0,14
$follow = 2,4
$control = 6,8
$modes = 'stock','narrow','scalar'
foreach ($v in 8,10) {
    foreach ($tag in 'ref','d8') {
        python -B "$p/project_d.py" "$r/$tag-trace-$v-grid.jsonl" --suite grid --cpus @checks --dll "$d/$tag/$v/SimdAudit.dll" --trace "$d/tr-$tag/$v/SimdAudit.dll"
    }
    $pair = '--dll',"$d/d8/$v/SimdAudit.dll",'--baseline',"$d/ref/$v/SimdAudit.dll"
    $env:NUMSHARP_DEBUG_GUARD_PAGES='1'
    try {
        foreach ($s in 'edges','stress','dense','grid','repeat','broad') {
            python -B "$p/project_d.py" "$r/d8-check-$v-$s.jsonl" --suite $s --cpus @checks @pair --modes @modes
        }
    } finally { Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES }
}
function Invoke-ProjectDTiming([string]$phase, [int]$v, [string]$s, [int]$rounds, [int]$ms, [int[]]$cores) {
    $opts = @()
    if ($phase -match '^(long|control|mixed|verify)') {
        $ids = "$r/$($Matches[1])-$v-$s.ids"
        if ((Get-Item $ids).Length -eq 0) { return }
        $opts += '--only',$ids
    }
    if ($phase -in 'repeat','longB','controlB','sizeB','mixedB','verifyB') { $opts += '--reverse' }
    $a,$b = 'd8','ref'
    if ($phase -in 'longB','controlB','sizeB','mixedB','verifyB') { $a,$b = $b,$a }
    python -B "$p/project_d.py" "$r/d8-$phase-$v-$s.jsonl" --suite $s --cpus @cores --dll "$d/$a/$v/SimdAudit.dll" --baseline "$d/$b/$v/SimdAudit.dll" --rounds $rounds --ms $ms @opts
    if ($LASTEXITCODE) { throw "Failed $phase $v $s" }
}
if ($IsWindows) {
    foreach ($v in 8,10) {
        '108 109 110 111' | Set-Content "$r/mixed-$v-broad.ids" -Encoding ascii
        foreach ($order in 'A','B') { Invoke-ProjectDTiming "mixed$order" $v broad 31 8 $control }
    }
}
foreach ($v in 10,8) {
    foreach ($s in 'grid','dense','broad') { Invoke-ProjectDTiming first $v $s 7 2 $main }
}
foreach ($v in 8,10) {
    foreach ($s in 'broad','dense','grid') { Invoke-ProjectDTiming repeat $v $s 7 2 $main }
}
foreach ($v in 8,10) { Invoke-ProjectDTiming first $v large 3 2 $main }
foreach ($v in 8,10) { Invoke-ProjectDTiming first $v repeat 5 1 $main }
foreach ($v in 8,10) {
    foreach ($order in 'A','B') { Invoke-ProjectDTiming "size$order" $v large 5 4 $follow }
}
foreach ($phase in 'long','control') {
    $select = if ($phase -eq 'long') { '--select' } else { '--select-controls' }
    python -B "$p/summarize_project_d.py" $r $r $select
    foreach ($v in 8,10) {
        foreach ($s in 'grid','dense','broad','repeat','large') {
            foreach ($order in 'A','B') {
                if ($phase -eq 'long') {
                    $n = if ($s -eq 'large') { 5 } else { 13 }
                    Invoke-ProjectDTiming "$phase$order" $v $s $n 4 $follow
                } else {
                    $n = if ($s -eq 'large') { 7 } else { 31 }
                    Invoke-ProjectDTiming "$phase$order" $v $s $n 8 $control
                }
            }
        }
    }
}
```

Collect the two host directories under `$d`. Run `python -B "$p/summarize_project_d.py" $d "$d/report" --controls --sizes`. This validates fixture completeness, the host's expected changes, cross-mode signatures, NumPy results, traces and follow-up selections. Results include the original timings even when later controls differ. In a result filename, the phase `repeat` means reverse traversal and the suite `repeat` means quantized values.

For the independent 10M rechecks, group `large-controls.csv` rows with gain below 0.95 by host and runtime. Save the space-separated case IDs in `$r/verify-$v-large.ids` on each host with losses. For each affected runtime use `Invoke-ProjectDTiming verifyA $v large 13 8 $main` and repeat with `verifyB`. Collect the new JSONL files and run the same summary command again to write `large-rechecks.csv`. In this campaign the three Windows .NET 10 IDs ran in two batches, with each order combined by case ID.

Build `SortPair` and `SortGuard` as for Project B, substituting the `d8` DLL. Place the `SortPair` files and matching candidate DLL under both `$d/pair/$v` and `$d/firstpair/$v`. Run the same-process and first-use checks separately on two available CPUs. The Windows run used 6 and 8 for both checks. Worker1 used 4 and 7 for the alternating test and 1 and 9 for first use.

```powershell
python -B "$p/SortPair/unary.py" $d "$r/same" --angles --cpus @control
python -B "$p/SortPair/first_angle.py" $d "$r/first.csv" --cpus @control
if ($IsWindows) {
    python -B "$p/SortPair/half_angles.py" $d "$r/half-2.csv" --cpus @follow
    python -B "$p/SortPair/half_angles.py" $d "$r/half-10.csv" --cpus @main
}
```

On Linux x64, use `dotnet "$dir/SortGuard.dll" --angles` for the protected placements at both ends of a mapping with hardware intrinsics both enabled and disabled. On both hosts run `dotnet "$dir/SortGuard.dll" --float-angles` for each framework to check the entire float32 vector interval against the ordinary host functions. This last check is intentionally outside routine unit tests.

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
