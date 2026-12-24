# Replay the eight functions with the most slow dtypes

[Selection](selection.csv) fixes the 167 cases from the December 2026 worker2 managed run. The [plan](../../../docs/plans/journey5-wide-dtypes.md) describes the filters. Each line records the original worker2 NPY/NS ratio (`worker2_npy_ns`), operation, variant, input dtype and size tier. The two square labels and both method labels preserve the multiplicities of the measured cases.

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

## Timing and validation

- `twin.py` writes the expected result shape, dtype and SHA-256 of every output byte, input patterns, and reference times. The C# driver checks each implementation against these before timing. A mismatch stops the replay.
- Each assembly has its own load context in the same process. Both run the same compiled driver. Each window starts with an untimed call to warm that build's input after the other build ran. Elapsed time includes output allocation and disposal. The cube also disposes its intermediate.
- With a Python executable as the final argument, NumPy runs between the two .NET measurements in each round. The C# builds swap places every round. The driver checks the live NumPy digest, and pipes carry only setup and timing messages outside the timers. Without that argument, the controls use the reference times from the fixture file.
- Each side reports its best and median window, in nanoseconds per call. `gain` divides old time by new time. `npy_old` and `npy_new` divide the local NumPy time by the respective .NET time. Each row has one vote in the geometric means. This replay does not update the official dashboard.
