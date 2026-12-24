# GitHub references for the 100 worker2 performance gaps

24 December 2026 · [Performance plan and baseline](README.md) · [One row per function](github.csv) · [Query and sample counts](github-samples.csv)

Use this second list to judge how widely an API is spelled in Python projects. It measures **estimated matching files**. A file that calls an operation once and a file that calls it in a hot loop each count once. An operator such as `-a` does not contain `np.negative`. No runtime frequency, dtype or size can be inferred from these counts.

## The ten largest repeatable slowdowns, ordered by estimated reach

Usage rank is among the 99 measurable names in the original 100. This is a different ordering from the size of a slowdown. Take similar counts as ties.

| Usage rank | Function | Est. files | Worker2 rank | Worst NPY/NS | Method |
|---:|---|---:|---:|---:|---|
| 5 | `clip` | 2,765,701 | 10 | 0.374× | p10 |
| 15 | `sort` | 735,990 | 9 | 0.339× | p10 |
| 20 | `log10` | 517,018 | 8 | 0.322× | p10 |
| 36 | `rint` | 217,600 | 4 | 0.286× | p10 |
| 48 | `conjugate / conj` | 117,053 | 2 | 0.267× | p10 |
| 49 | `tan` | 110,848 | 7 | 0.316× | narrow |
| 55 | `arctan` | 80,640 | 5 | 0.305× | narrow |
| 56 | `expm1` | 78,766 | 1 | 0.209× | p10 |
| 74 | `cbrt` | 21,580 | 3 | 0.268× | p10 |
| 83 | `negative` | 11,258 | 6 | 0.311× | p10 |

## Method and limitations

The [October inventory](../numpy-missing-api-usage.md) ranked missing APIs. None of the ten had a direct measurement in that list. For implemented functions, the repository recorded its sampling approach in `git show -s --format=%B c9042138`. This survey uses new [GitHub REST code search](https://docs.github.com/en/rest/search/search#search-code) measurements for the December worker2 list.

* Use one quoted `np.name` per entry and `extension:py size:<40000 NOT site-packages in:file,path`. Use the API's text-match response for 100 results on page 1. Recheck page 10 for the performance top ten and the first fifteen names by initial estimated usage. The CSV records 134 responses with 13,375 sampled entries, including sensitivity checks. Counts refer to indexed files and can change.
* Retain an item if a content fragment contains the case-sensitive dotted spelling with a token boundary on both sides. Reject private results, paths under NumPy, vendor, venv, site-packages and dist-packages directories, and NumPy's own repository. Keep only aggregates. The search may also match documentation, bundled code, repeated repositories or unrelated uses of `np`.
* **p1** or **p10** means total returned by that page's search multiplied by its retained fraction and rounded once. Use page 10 when present because the first page favors exact terms. Sampling two relevance-ranked pages cannot remove selection bias. Estimated numbers are shown as integers for reproducibility, with no implication of unit precision.
* **narrow** uses the first page of an exclusion query for severe prefix collisions. For instance, the broad `np.arctan` query retained 97 of the first 100 results and only 10 of results 901–1000. The narrower measurement excludes `arctan2` and `arctanh`. Exclusions also remove files containing both APIs, so this can undercount. The per-function CSV keeps both estimates and the removed terms. The raw samples file includes the exact query strings.
* The `np.conj` prefix accepts either `np.conj` or `np.conjugate` in the same search and counts a matching file once. Other spellings use the canonical entry only. Method calls, imports under other names, `numpy.name` and infix operators are generally absent. `ndarray.flatten` has no defensible `np.flatten` proxy, so its rank is blank. Dtypes in the CSV are slow **benchmark labels**, independent of GitHub counts.
* Worker2 rank is the original order by worst eligible NPY/NS. Each function has one rank even if multiple aliases, tiers or dtypes contributed. This survey's universe is that 100-function shortlist. A census of NumPy or NumSharp usage would require a separate study.

## All 100 entries ordered by reach

| Usage rank | Function | Est. files | Worker2 rank | Worst NPY/NS | Method |
|---:|---|---:|---:|---:|---|
| 1 | `mean` | 5,060,690 | 86 | 0.846× | p10 |
| 2 | `sqrt` | 4,046,193 | 64 | 0.670× | p10 |
| 3 | `abs` | 3,906,765 | 30 | 0.464× | p10 |
| 4 | `sum` | 3,415,982 | 99 | 0.892× | p10 |
| 5 | `clip` | 2,765,701 | 10 | 0.374× | p10 |
| 6 | `linalg.norm` | 2,564,997 | 54 | 0.612× | p10 |
| 7 | `exp` | 2,097,152 | 52 | 0.597× | narrow |
| 8 | `max` | 1,953,792 | 77 | 0.795× | narrow |
| 9 | `maximum` | 1,942,856 | 34 | 0.490× | p10 |
| 10 | `argsort` | 1,386,496 | 66 | 0.687× | p10 |
| 11 | `log` | 1,378,304 | 78 | 0.797× | narrow |
| 12 | `min` | 1,024,000 | 81 | 0.807× | narrow |
| 13 | `round` | 985,457 | 33 | 0.483× | p10 |
| 14 | `minimum` | 937,288 | 87 | 0.848× | p10 |
| 15 | `sort` | 735,990 | 9 | 0.339× | p10 |
| 16 | `cumsum` | 728,064 | 63 | 0.669× | p1 |
| 17 | `tile` | 700,416 | 84 | 0.832× | p1 |
| 18 | `floor` | 588,995 | 27 | 0.458× | p1 |
| 19 | `r_` | 564,982 | 17 | 0.433× | p1 |
| 20 | `log10` | 517,018 | 8 | 0.322× | p10 |
| 21 | `bincount` | 474,624 | 88 | 0.850× | p1 |
| 22 | `nonzero` | 443,392 | 59 | 0.650× | p1 |
| 23 | `arctan2` | 439,808 | 13 | 0.403× | p1 |
| 24 | `sign` | 438,958 | 44 | 0.513× | p1 |
| 25 | `einsum` | 400,942 | 49 | 0.555× | p1 |
| 26 | `copy` | 379,453 | 20 | 0.445× | p1 |
| 27 | `power` | 333,824 | 83 | 0.827× | p1 |
| 28 | `outer` | 275,968 | 55 | 0.626× | p1 |
| 29 | `log2` | 270,336 | 51 | 0.568× | p1 |
| 30 | `corrcoef` | 269,824 | 70 | 0.724× | p1 |
| 31 | `deg2rad` | 266,240 | 31 | 0.472× | p1 |
| 32 | `arccos` | 260,096 | 24 | 0.451× | p1 |
| 33 | `add` | 236,800 | 46 | 0.533× | p1 |
| 34 | `c_` | 235,264 | 71 | 0.746× | p1 |
| 35 | `log1p` | 229,376 | 74 | 0.761× | p1 |
| 36 | `rint` | 217,600 | 4 | 0.286× | p10 |
| 37 | `random.permutation` | 210,944 | 47 | 0.551× | p1 |
| 38 | `logical_and` | 189,696 | 85 | 0.837× | p1 |
| 39 | `divide` | 187,392 | 72 | 0.746× | p1 |
| 40 | `tanh` | 183,296 | 96 | 0.887× | p1 |
| 41 | `isinf` | 180,224 | 91 | 0.867× | p1 |
| 42 | `multiply` | 179,200 | 38 | 0.495× | p1 |
| 43 | `matmul` | 177,408 | 48 | 0.554× | p1 |
| 44 | `trace` | 165,632 | 67 | 0.694× | p1 |
| 45 | `ptp` | 160,174 | 82 | 0.820× | p1 |
| 46 | `cov` | 132,224 | 68 | 0.705× | p1 |
| 47 | `arcsin` | 130,048 | 16 | 0.431× | p1 |
| 48 | `conjugate / conj` | 117,053 | 2 | 0.267× | p10 |
| 49 | `tan` | 110,848 | 7 | 0.316× | narrow |
| 50 | `logical_or` | 96,512 | 76 | 0.781× | p1 |
| 51 | `rad2deg` | 95,616 | 65 | 0.679× | p1 |
| 52 | `subtract` | 88,064 | 95 | 0.879× | p1 |
| 53 | `fromstring` | 83,584 | 56 | 0.627× | p1 |
| 54 | `setdiff1d` | 83,072 | 89 | 0.860× | p1 |
| 55 | `arctan` | 80,640 | 5 | 0.305× | narrow |
| 56 | `expm1` | 78,766 | 1 | 0.209× | p10 |
| 57 | `argpartition` | 70,912 | 90 | 0.862× | p1 |
| 58 | `take_along_axis` | 67,456 | 62 | 0.656× | p1 |
| 59 | `fft.irfft` | 64,384 | 93 | 0.877× | p1 |
| 60 | `take` | 57,984 | 73 | 0.752× | narrow |
| 61 | `equal` | 51,648 | 97 | 0.889× | p1 |
| 62 | `fft.fft2` | 49,408 | 36 | 0.493× | p1 |
| 63 | `poly` | 35,205 | 57 | 0.645× | p1 |
| 64 | `fft.ifft2` | 34,944 | 25 | 0.452× | p1 |
| 65 | `resize` | 32,896 | 22 | 0.447× | p1 |
| 66 | `sinh` | 31,264 | 60 | 0.656× | p1 |
| 67 | `cosh` | 30,730 | 15 | 0.419× | p1 |
| 68 | `tensordot` | 28,864 | 94 | 0.878× | p1 |
| 69 | `asfortranarray` | 27,392 | 58 | 0.649× | p1 |
| 70 | `partition` | 26,560 | 26 | 0.455× | p1 |
| 71 | `less_equal` | 24,646 | 92 | 0.871× | p1 |
| 72 | `arctanh` | 22,081 | 12 | 0.381× | p1 |
| 73 | `invert` | 21,888 | 19 | 0.442× | p1 |
| 74 | `cbrt` | 21,580 | 3 | 0.268× | p10 |
| 75 | `not_equal` | 18,784 | 98 | 0.890× | p1 |
| 76 | `arcsinh` | 18,752 | 40 | 0.505× | p1 |
| 77 | `linalg.matrix_power` | 17,984 | 61 | 0.656× | p1 |
| 78 | `fmax` | 17,536 | 39 | 0.503× | p1 |
| 79 | `logical_xor` | 17,184 | 79 | 0.801× | p1 |
| 80 | `bitwise_and` | 13,551 | 45 | 0.522× | p1 |
| 81 | `bitwise_xor` | 13,040 | 43 | 0.512× | p1 |
| 82 | `fft.fftn` | 12,086 | 18 | 0.434× | p1 |
| 83 | `negative` | 11,258 | 6 | 0.311× | p10 |
| 84 | `fmin` | 11,183 | 42 | 0.509× | p1 |
| 85 | `exp2` | 11,056 | 53 | 0.607× | p1 |
| 86 | `bitwise_or` | 10,720 | 41 | 0.507× | p1 |
| 87 | `diag_indices` | 9,568 | 69 | 0.709× | narrow |
| 88 | `fft.irfft2` | 9,124 | 37 | 0.493× | p1 |
| 89 | `trunc` | 8,944 | 32 | 0.480× | p1 |
| 90 | `fft.rfft2` | 7,920 | 28 | 0.460× | p1 |
| 91 | `arccosh` | 7,698 | 21 | 0.445× | p1 |
| 92 | `vander` | 7,083 | 75 | 0.776× | p1 |
| 93 | `fft.rfftn` | 4,276 | 35 | 0.492× | p1 |
| 94 | `fft.irfftn` | 3,756 | 23 | 0.447× | p1 |
| 95 | `positive` | 3,611 | 11 | 0.380× | p1 |
| 96 | `sort_complex` | 1,493 | 14 | 0.407× | p1 |
| 97 | `fft.ihfft` | 1,415 | 80 | 0.807× | p1 |
| 98 | `matvec` | 125 | 100 | 0.899× | p1 |
| 99 | `vecmat` | 37 | 50 | 0.568× | p1 |
| — | `ndarray.flatten` | — | 29 | 0.462× | no reliable receiver |
