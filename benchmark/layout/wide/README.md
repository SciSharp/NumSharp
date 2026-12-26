# Replay the eight functions with the most slow dtypes

[Selection](selection.csv) fixes the 167 cases from the December 2026 worker2 managed run. The [plan](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-wide-dtypes.md) describes the filters. Each line records the original worker2 NPY/NS ratio (`worker2_npy_ns`), operation, variant, input dtype and size tier. The two square labels and both method labels preserve the multiplicities of the measured cases.

This local comparison uses new deterministic inputs. NumPy and both Release builds consume identical 257-element patterns repeated to fill each input. The 10M ndarray-method tier uses 1M elements. Square matrices use the floor of the square root of the tier. For the 12 additional 64-bit controls the whole input is stored as the pattern.

## Reproduction

Use a clean checkout of the candidate and a detached checkout of the baseline. Run from the candidate root, with the Python environment selected by `numpy-version.txt`. The example is for the Windows benchmark host. The timers pin their own processes to mask `0x14` there. On Linux set the affinity of the parent externally.

```powershell
$base = '../wide-baseline'
git worktree add --detach $base 1823dc52
dotnet build "$base/src/NumSharp.Core" -c Release
dotnet build benchmark/layout/wide -c Release
$python = (Get-Command python).Source
$dir = 'outputs/wide'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
& $python benchmark/layout/wide/twin.py "$dir/twin.csv"
& $python benchmark/layout/wide/twin.py "$dir/controls.csv" --controls
$env:DOTNET_TieredCompilation = '0'
$env:DOTNET_ReadyToRun = '0'
foreach ($f in 'net8.0', 'net10.0') {
    $runner = "benchmark/layout/wide/bin/Release/$f"
    $before = "$base/src/NumSharp.Core/bin/Release/$f/NumSharp.dll"
    dotnet "$runner/NumSharp.DotNetRunScript.dll" $before "$runner/NumSharp.dll" "$dir/twin.csv" "$dir/paired-$f.csv" all 13 $python
    dotnet "$runner/NumSharp.DotNetRunScript.dll" $before "$runner/NumSharp.dll" "$dir/controls.csv" "$dir/controls-$f.csv" all 19
}
```

## Edge cases

To check all the fixtures and the additional edge cases against another NumPy installation, keep the fixture generated above and change the Python executable here. The scratch file is about 120 MB. The 8,769 checks include all 167 paired cases and 2,028 complex arithmetic cases with a strong scalar on either side.

~~~powershell
& $python benchmark/layout/wide/edges.py "$dir/twin.csv" "$dir/edges.csv"
$env:NUMSHARP_DEBUG_GUARD_PAGES = '1'
foreach ($f in 'net8.0', 'net10.0') {
    dotnet "benchmark/layout/wide/bin/Release/$f/NumSharp.DotNetRunScript.dll" --check "$dir/edges.csv"
}
Remove-Item Env:NUMSHARP_DEBUG_GUARD_PAGES
~~~

## Flat uint32 extrema

For the [uint32 follow-up](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-uint32-extrema.md), use baseline `e7d26e0f` in place of `1823dc52` above. The `--uint32` selection includes the seven prior cases, size controls, both endpoints and views. The `u32-full` input repeats a deterministic 4,093-element pattern drawn strictly inside the uint32 range. The `first` and `last` variants place the relevant dtype bound at exactly one end. Use the same two compiled trees and Python environment as above.

~~~powershell
& $python benchmark/layout/wide/twin.py "$dir/uint32.csv" --uint32
foreach ($f in 'net8.0', 'net10.0') {
    $runner = "benchmark/layout/wide/bin/Release/$f"
    $old = "$base/src/NumSharp.Core/bin/Release/$f/NumSharp.dll"
    $new = "$runner/NumSharp.dll"
    dotnet "$runner/NumSharp.DotNetRunScript.dll" $old $new "$dir/uint32.csv" "$dir/all-$f.csv" all 19 $python
    foreach ($trial in 1..6) {
        $pair = @($old, $new)
        if ($trial % 2 -eq 0) { [array]::Reverse($pair) }
        dotnet "$runner/NumSharp.DotNetRunScript.dll" $pair[0] $pair[1] "$dir/uint32.csv" "$dir/target-$f-$trial.csv" '^(min|max),(alias|u32-full),uint32,10000000$' 31 $python
    }
}
~~~

The columns identify the first and second assemblies in argument order. On even trials swap both pairs of timing columns and the two NumPy ratios, then recompute the gain with the baseline in the numerator. Summarize each operation and input independently with the median of the six ratios. For the additional view runs, use four trials of 19 rounds and the filter `^(min|max),u32-(last|reverse|offset|fortran),uint32,10000000$`. For the edge replay, pass `uint32.csv` as the source to `edges.py`.

### End vector check

To repeat the [end vector follow-up](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-uint32-extrema.md#end-vector-follow-up), build the baseline at `385f09ab` and use the current driver. `--uint32-ends` includes the 33 original uint32 fixtures and 52 additional positions and sizes. The added `u32-last8` and `u32-last9` cases put the only decisive value at indices `n - 8` and `n - 9`. These straddle the last SIMD vector. For `min` that value is zero. For `max` it is 4,294,967,295. The other values in both cases lie strictly between those bounds.

~~~powershell
& $python benchmark/layout/wide/twin.py "$dir/ends.csv" --uint32-ends
$selection = '^(min|max),u32-(first|last|last8|last9|full),uint32,10000000$'
foreach ($trial in 1..6) {
    $frameworks = @('net10.0', 'net8.0')
    if ($trial % 2 -eq 0) { [array]::Reverse($frameworks) }
    foreach ($f in $frameworks) {
        $runner = "benchmark/layout/wide/bin/Release/$f"
        $pair = @("$base/src/NumSharp.Core/bin/Release/$f/NumSharp.dll", "$runner/NumSharp.dll")
        if ($trial % 2 -eq 0) { [array]::Reverse($pair) }
        dotnet "$runner/NumSharp.DotNetRunScript.dll" $pair[0] $pair[1] "$dir/ends.csv" "$dir/paired-$f-$trial.csv" $selection 31 $python
    }
}
~~~

Normalize the even trials as above. For the additional default JIT check, unset `DOTNET_TieredCompilation` and `DOTNET_ReadyToRun` in the timing shell, select `^max,u32-last,uint32,10000000$` and run four trials of 19 rounds with distinct output paths.

To replay the 8,687 parity cases, use `ends.csv` in place of `twin.csv` in the [edge check](#edge-cases). The same `--check` command accepts `ends.csv` directly to check just the 85 fixtures, including both sides of the minimum stream length and default cutoff.

## Timing and validation

- `twin.py` writes the expected result shape, dtype and SHA-256 of every output byte, input patterns, and reference times. The C# driver checks each implementation against these before timing. A mismatch stops the replay.
- Each assembly has its own load context in the same process. Both run the same compiled driver. A pilot sizes each build's window independently to keep early exits measurable. Each window starts with an untimed call to warm that build's input after the other build ran. Elapsed time includes output allocation and disposal. The cube also disposes its intermediate.
- With a Python executable as the final argument, NumPy runs between the two .NET measurements in each round. The C# builds swap places every round. The driver checks the live NumPy digest, and pipes carry only setup and timing messages outside the timers. Without that argument, the controls use the reference times from the fixture file.
- Each side reports its best and median window, in nanoseconds per call. `gain` divides old time by new time. `npy_old` and `npy_new` divide the local NumPy time by the respective .NET time. Each row has one vote in the geometric means. This replay does not update the official dashboard.
