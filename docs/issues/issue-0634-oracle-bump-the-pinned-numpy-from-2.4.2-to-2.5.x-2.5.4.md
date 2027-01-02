# #634: [Oracle] Bump the pinned NumPy from 2.4.2 to 2.5.x (2.5.4)

- **URL:** https://github.com/SciSharp/NumSharp/issues/634
- **State:** OPEN
- **Author:** @Nucs
- **Created:** 2026-11-08T19:25:03Z
- **Updated:** 2026-11-08T19:25:03Z
- **Labels:** dependencies, NumPy 2.x Compliance, infrastructure

## Description

## Overview

NumSharp's behavioral oracle is pinned to **NumPy 2.4.2** (released 2026-01-31). The pin covers every committed parity corpus, the `refs/numpy` reference clone, CI's NumPy installs, and the scipy-openblas binary that `NumSharp.Interop.OpenBLAS` bundles. NumPy **2.5.0** shipped on 2026-06-21, **2.5.4** (2026-10-10) is the current release, and the last 2.4.x release is 2.4.6 (2026-05-18). This issue tracks moving the pin to the newest 2.5.x and porting what 2.5 changed, so that "matches NumPy" means the NumPy people actually install today.

## Problem

- **The parity target is a release line that no longer gets fixes.** Anyone who compares NumSharp with their own NumPy sees 2.5 behavior, but the gate measures against 2.4.2. Any fix NumPy shipped after 2.4.2 is invisible to it. One example: `np.strings.replace` truncated the replacement to the input's width until 2.5.4.
- **2.5 changes results that NumSharp implements.** NumPy calls 2.5 "a transitional release". It expires the 2.0-era deprecations, makes `eig`/`eigvals` always complex, corrects the BTPE binomial sampler, and adds `sort(descending=)`. NumSharp implements the 2.4.2 side of each (see Evidence).
- **The OpenBLAS package cannot follow NumPy 2.5 as it stands.**
  - NumPy 2.5.0–2.5.2 pin `scipy-openblas==0.3.33.112.0`, and 2.5.3–2.5.4 pin `0.3.34.106.0`.
  - From 0.3.33.0.0 on, scipy-openblas wheels are tagged `manylinux_2_27_<arch>.manylinux_2_28_<arch>` instead of `manylinux2014_<arch>`.
  - The build-time fetch task anchors on `manylinux2014_x86_64`, so on linux-x64 and linux-arm64 it fails with `expected exactly one scipy-openblas64 … wheel for platform tag 'manylinux2014_x86_64', found 0` (`.claude/rules/openblas.md`).
  - The host-pinned `matmul_parity` / `linalg_parity` tiers match NumPy's library by content hash. They go Inconclusive as soon as NumPy moves without the package.
- **The pin is spread over many literals.** On master, `2.4.2` appears 3,979 times in 1,395 files. Most are probe notes, but these places enforce the pin:
  - the `refs/numpy` submodule (at `v2.4.2`);
  - `numpy==2.4.2` in `.github/workflows/benchmark.yml:63`, `docs.yml:55` and `fuzz-soak.yml:93/281/351`;
  - the `numpy_version` of `src/NumSharp.Interop.OpenBLAS/tools/openblas-manifest.json`, which `build-and-release.yml` installs through `test/NumSharp.Tests.Interop/python-envs/make_env.py`;
  - hard `np.__version__` asserts in 14 `test/oracle/gen_*.py` generators, `coverage/test_object_surfaces.py` and `coverage/test_signature_parity.py`;
  - `PINNED_NUMPY_VERSION` in `coverage/generate_coverage.py:33`;
  - four example `requirements.txt` files;
  - the instructions in `.claude/CLAUDE.md`, `.claude/rules/oracle.md` and the `oracle` skill.

## Proposal

Target: the newest 2.5.x when the work starts (2.5.4 today). NumPy 2.5 needs Python ≥ 3.12, and every `setup-python` step in CI already uses 3.12.

- [ ] **Phase 0: one pin.**
  - [ ] Put the version in one checked-in place that the generators, `coverage/`, `make_env.py` and the workflows read, instead of about 20 literals. The OpenBLAS manifest keeps its own `numpy_version` as the record of its binary (Phase 1).
  - [ ] Move `refs/numpy` to `v2.5.4`.
  - [ ] Update the four example `requirements.txt` files and the scipy pairing in `docs/plans/scipy.md`.
- [ ] **Phase 1: the OpenBLAS package** (a prerequisite for the host-pinned tiers).
  - [ ] Teach the build-time fetch task (`buildTransitive`) and `tools/fetch_openblas.py` the `manylinux_2_27`/`manylinux_2_28` tags (linux-x64, linux-arm64).
  - [ ] Re-pin `openblas-manifest.json` to `scipy-openblas64/32==0.3.34.106.0` with `fetch_openblas.py --refresh-manifest`.
  - [ ] Check that every RID's hash equals the library inside numpy 2.5.4's wheels.
  - [ ] Update the advanced example's `OpenBlasVersion`, today `0.3.31.188.0` (NumPy 2.4.4's).
- [ ] **Phase 2: regenerate and triage.**
  - [ ] Regenerate the 264 committed corpus files under `test/`: every `gen_oracle.py` mode; the index, Decimal, `.npy`, dtype, flags, layout, relayout, viewflags, surface, matrix, ma, nan, strings, text-I/O, lifetime and random generators; and the host-pinned `_host` / `_mvn` / `_lp64` tiers, with the WSL environment for `_lp64`.
  - [ ] Run the **unfiltered** oracle: `FuzzMatrix`, `NpyOracle` and the random-API gates.
  - [ ] Classify each red case:
    - (a) a NumPy 2.5 behavior change: port it (Phase 3);
    - (b) a NumPy 2.4.2 bug fixed upstream: delete its `MisalignedRegistry` excuse or unit pin;
    - (c) toolchain or BLAS bit drift: re-pin the host tier.
- [ ] **Phase 3: port 2.5's behavior**, each with tests taken from NumPy output.
  - [ ] **The BTPE fix in `Generator.binomial` / `multinomial`** (`numpy gh-31238`).
    - NumPy's `distributions.c` now uses `13860` (was `13680`) and subtracts the third and fourth Stirling terms. `legacy-distributions.c` keeps the old series in its own `legacy_random_binomial_btpe` for `RandomState`.
    - NumSharp's `Distributions.ComputeStirling` (`src/NumSharp.Core/RandomSampling/Distributions.cs:257-272`) still has `13680.0` with all four terms added. It serves `Generator` and the legacy path alike (`RandomBinomialBtpeFill`, `NumPyRandom.LegacyDistributions.cs:902/910`).
    - It needs NumPy's split, and the cached `_s52Bound` has to follow.
  - [ ] **`np.linalg.eig` / `eigvals` always return complex128** (`numpy gh-30411`). Drop the real collapse in `src/NumSharp.Core/Backends/Default/LinearAlgebra/DefaultLinalgEngine.Eig.cs`.
  - [ ] **`np.cross` of 2-element vectors raises** NumPy's `ValueError` (an expired 2.0 deprecation, `numpy gh-30461`). Today `src/NumSharp.Core/LinearAlgebra/np.cross.cs` computes the 2-vector forms.
  - [ ] **The `'a'` dtype alias is gone** (`numpy gh-30613`). `NPY_DEPRECATED_STRINGLTR2 = 'a'` (`src/NumSharp.Core/Creation/np.dtype.cs:1473`) becomes `TypeError: data type 'a5' not understood`.
  - [ ] **`np.finfo(null)` raises `TypeError: dtype must not be None`** (`numpy gh-30460`). Today it throws `ArgumentNullException` (`np.finfo.cs:92`).
  - [ ] **`np.where` with an out-of-range Python-int (C# literal) operand raises `OverflowError`** instead of wrapping (`numpy gh-30803`).
  - [ ] **linalg edge cases:**
    - `matrix_rank` of an empty matrix returns 0 (2.4.5).
    - `svd` / `svdvals` / `lstsq` raise `LinAlgError` on ±inf input, because 2.5.4 checks the input before calling `gesdd` / `gelsd`.
    - `cond` of a NaN matrix returns `nan`.
  - [ ] **Strings:**
    - Casting `S` → `StringDType` with invalid UTF-8 raises `TypeError` (2.5.3).
    - `np.strings.replace` no longer truncates `new` to the input's width (2.5.4).
    - Several more StringDType fixes landed in 2.5.1–2.5.4; the string-oracle regeneration finds them.
  - [ ] **numpy.ma:** the `fill_value` fixes of 2.5.3 / 2.5.4: a stale fill after a dtype-changing ufunc, an unrepresentable fill on a dtype change, and an inherited fill in `MaskedArray.__new__`.
  - [ ] **`np.sort` keeps every value's bits.** NumPy's vendored x86-simd-sort moved from `6a7a01d` to `fa944ef` (2.5.2). On AVX2, 2.4.2's float64 sort returned some `-0.0` as `+0.0` and every `-NaN` as `+NaN`; 2.5.4 returns the input values unchanged. Check NumSharp's ±0 / NaN handling against the regenerated sort tier.
  - [ ] **New: `descending=`** on `np.sort` / `np.argsort` and the `NDArray` methods (`numpy gh-31345`). NumPy's signature is `sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=False)`. NaN sorts last in both directions, and `stable=True` keeps ties in input order.
  - [ ] **New: the public `{p}valnd`** (`numpy gh-30857`). NumSharp already has NumPy's `(pts, c)` signature (`polyvalnd(object[] pts, object c)`), so its oracle can call the public functions instead of `polyutils._valnd`.
  - [ ] **Deprecated in 2.5 but still computing.** The list: `np.fix`, `np.typename`, `np.ma.round_`, the `numpy.char` chararray class with `char.array` / `char.asarray`, assigning `ndarray.shape` / `ndarray.dtype`, `take` / `compress` with an `out=` of another kind, and non-integer `N` / `M` / `k` in `tri` / `tri[lu]_indices[_from]`.
    - Keep them where NumSharp has them, as NumPy does.
    - Each docstring now carries `.. deprecated::`, so the coverage deprecation guard fails on every catalogued one until it is listed in `KEPT_DEPRECATED_APIS` with a reason, or left out.
  - [ ] **Removed in 2.5:** `np.row_stack`, the `np.chararray` re-export, `get_array_wrap`, `recfromtxt` / `recfromcsv`, `numpy.lib.math`. Drop any NumSharp counterpart and coverage row. `np.ma.row_stack` still exists in 2.5.
- [ ] **Phase 4: docs, benchmarks, interop.**
  - [ ] Change the version in `.claude/CLAUDE.md`, `.claude/rules/*.md`, the `oracle` skill, `docs/website-src/docs/compliance.md`, `README.md`, `ARCHITECTURE.md`, `coverage/README.md` and the `test/NumSharp.Tests.Oracle/Fuzz/README.md` ledger.
  - [ ] Benchmarks: move the NumPy pin in `benchmark.yml` / `docs.yml`, and mark the series break in the history snapshots (see Benchmark / Performance).
  - [ ] Interop: run `NumSharp.Tests.Interop`'s parity and ecosystem environments on 2.5.x.
    - The `StringDType` crossing goes through NumPy's NpyString C API, which 2.5.x touched.
    - torch, pandas, scipy, pyarrow, polars and opencv must all install beside the new numpy.

## Evidence

**Probe:** the script below ran under numpy 2.4.2 and numpy 2.5.4 with Python 3.12.12 on win-amd64 (AVX2 + FMA3, no AVX-512), with `OPENBLAS_NUM_THREADS=1`. It printed 155 rows; **45 differ**, 4 of them build information.

### Behavior that changed (2.4.2 → 2.5.4)

| Call | NumPy 2.4.2 | NumPy 2.5.4 |
|---|---|---|
| `np.cross([1,2],[3,4])` | `array(-2)` + DeprecationWarning | `ValueError: Both input arrays must be (arrays of) 3-dimensional vectors, but they are 2 and 2 dimensional instead.` |
| `np.finfo(None)` | float64 `finfo` + DeprecationWarning | `TypeError: dtype must not be None` |
| `np.dtype("a5")` | `dtype('S5')` + DeprecationWarning | `TypeError: data type 'a5' not understood` |
| `np.linalg.eigvals` / `eig` of `[[2,0],[0,3]]` | `float64` / `float64, float64` | `complex128` / `complex128, complex128` |
| `np.where([True,False], np.zeros(2,np.uint8), 300)` | `[0, 44]` (wrapped) | `OverflowError: Python integer 300 out of bounds for uint8` |
| `np.linalg.matrix_rank(np.empty((0,0)))` | `ValueError: zero-size array to reduction operation maximum which has no identity` | `0` |
| `np.linalg.svd([[inf,1],[1,1]], compute_uv=False)` | `[nan, nan]` | `LinAlgError: SVD did not converge` |
| `np.linalg.cond([[nan,1],[1,1]])` | `LinAlgError: SVD did not converge` | `nan` |
| `np.array([b'\xff'],'S1').astype(StringDType())` | `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff …` | `TypeError: Invalid UTF-8 bytes found, cannot convert to StringDType` |
| `np.strings.replace(np.array(['abc'],'U3'), 'b', 'XYZW')` | `['aXYZc'] <U5` (truncated) | `['aXYZWc'] <U6` |
| `np.meshgrid(x, y, sparse=True, copy=False)` | `list` | `tuple` |
| `default_rng(7).binomial([5,50,500,5000], 0.37, size=(20000,4))` | sha256 `4301efc2…` | sha256 `a915f038…` (the first 10 draws of `binomial(1000, 0.4)` still agree) |
| `np.sort([0.0,-0.0,1.0,-0.0,0.0,nan,-nan,-1.0]*3)` | 4 of the 6 `-0.0` come back `+0.0`, every `-nan` comes back `+nan` | every value's bits kept (`argsort` indices identical in both) |
| `np.sort([3,nan,1,2,3], descending=True)` | `TypeError: sort() got an unexpected keyword argument 'descending'` | `[3., 3., 2., 1., nan]` |
| `np.argsort([3,1,2,3,1], descending=True, stable=True)` | `TypeError` | `[0, 3, 2, 1, 4]` |
| `np.polynomial.polynomial.polyvalnd` (and the other five bases) | absent | `polyvalnd(pts, c)` |
| `np.row_stack`, `np.chararray` | work, with a DeprecationWarning | `AttributeError` |
| `np.fix`, `np.typename`, `np.ma.round_`, `np.char.array` / `asarray` / `chararray`, `a.shape = …`, `a.dtype = …`, `np.take` / `np.compress` with an int `out=` for float data, `np.tri(3.0)`, `np.triu_indices(3.0)`, `np.tril_indices_from(m, k=1.0)` | silent | same result, plus a DeprecationWarning |

### Unchanged (bit-identical in both)

- **float32 kernels:** `exp` / `log` / `sin` / `cos` / `tanh` / `exp2` / `log1p` / `expm1` / `arctan` over every 251st float32 bit pattern (17.1M inputs), including the MSVC-contraction tie `exp(0xc26d0e6c)`.
- **float64 kernels:** `exp` / `log` / `sin` / `cos` / `tan` / `tanh` / `arcsinh` / `arctan2` / `power` / `cbrt` / `hypot`.
- **complex128:** `*` / `/` / `abs` / `sqrt` / `exp` / `log` / `**3` / `reciprocal`.
- **float16:** `exp` / `log` / `sin` / `sqrt` / `add`.
- **Reductions:** flat, 2-D and axis `sum` / `mean` / `prod` / `cumsum` at float16, float32 and float64. 2.5's new small-reduction fast path keeps the bits.
- **Sorting:** `sort` / `argsort` / `argpartition` / `partition` with ties, from int16 to float64.
- **Random:** the Generator streams of `normal` / `gamma` / `poisson` / `integers` / `hypergeometric` / `choice` / `permutation` / `zipf`, and legacy `RandomState.binomial` / `multinomial`.
- **Other:** a 64×64 float32 / float64 `matmul`, and `median` / `quantile` with keepdims on a size-0 kept axis.
- **K12 stays.** `MisalignedRegistry` K12 (`isnan` / `isinf` / `isfinite` / `signbit` into a rank ≥ 2 `[..., ::2]` bool `out=`) still leaks in 2.5.4: 12 of 16 probe cases on both versions. That excuse stays.

### Toolchain

| | numpy 2.4.2 | numpy 2.5.4 |
|---|---|---|
| win-amd64 wheel compiler | MSVC 19.44.35222 | MSVC 19.44.35229. Still 19.44, so the FMA-contraction host pins in `.claude/rules/float-math.md` hold |
| bundled BLAS | scipy-openblas 0.3.31.22.0 (reports `0.3.31.dev`) | scipy-openblas 0.3.34.106.0 |
| vendored pocketfft / highway | `33ae5dc` / `ee36c83` | unchanged |
| vendored x86-simd-sort | `6a7a01d` | `fa944ef` |
| vendored SVML (Linux AVX-512 only) | `3a713b1` | `bd9d46e` |
| Python | ≥ 3.11 | ≥ 3.12 |

Not measured:
- Linux, macOS and arm64.
- AVX-512 hosts, where x86-simd-sort's 16-bit path and SVML are active.
- The full corpus regeneration, which is the real gate.

<details><summary>Probe script: run it under each numpy and diff the outputs</summary>

```python
"""Probe the NumPy behaviours that NumPy 2.5 changed, one ``KEY: value`` row each.

Run it under numpy 2.4.2 and under numpy 2.5.x with the same interpreter version, then diff the two
outputs: every differing row is a delta the oracle bump has to absorb.
"""
import hashlib
import inspect
import warnings

import numpy as np


def run(key, fn):
    """Print fn()'s repr, or the exception it raised, plus every warning it emitted, as one row."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = repr(fn())
        except Exception as error:  # noqa: BLE001 - every exception is a probe result
            value = f"raises {type(error).__name__}: {error}"
    notes = "; ".join(f"{w.category.__name__}: {w.message}" for w in caught)
    print(f"{key}: {value}" + (f"  [warns {notes}]" if notes else ""))


def digest(a):
    """Hash an array's bytes (C order) so a large sweep compares as one short token."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def build_info():
    cfg = np.show_config(mode="dicts")
    print("version:", np.__version__)
    for lang in ("c", "c++"):
        c = cfg["Compilers"][lang]
        print(f"compiler.{lang}:", c.get("name"), c.get("version"))
    blas = cfg["Build Dependencies"]["blas"]
    print("blas:", blas.get("name"), blas.get("version"))
    from numpy._core._multiarray_umath import __cpu_features__ as f
    print("cpu:", {k: f[k] for k in ("AVX2", "FMA3", "AVX512F", "AVX512_SKX", "AVX512_ICL") if k in f})


def expired_and_new_deprecations():
    run("cross_2d", lambda: np.cross([1, 2], [3, 4]))
    run("cross_2d_3d", lambda: np.cross([1, 2], [3, 4, 5]))
    run("finfo_None", lambda: np.finfo(None))
    run("dtype_a5", lambda: np.dtype("a5"))
    run("bincount_float", lambda: np.bincount(np.array([1.0, 2.0])))
    run("row_stack", lambda: np.row_stack(([1], [2])))
    run("ma.row_stack", lambda: np.ma.row_stack(([1], [2])))
    run("maximum_sctype", lambda: np.maximum_sctype(np.int8))
    run("np.chararray", lambda: np.chararray)
    run("fix", lambda: np.fix(np.array([-1.5, 1.5])))
    run("typename", lambda: np.typename("d"))
    run("ma.round_", lambda: np.ma.round_(np.ma.array([1.5])))
    run("char.array", lambda: np.char.array(["a"]).dtype)
    run("char.asarray", lambda: np.char.asarray(["a"]).dtype)
    run("char.chararray", lambda: np.char.chararray((2,)).shape)

    def set_shape():
        a = np.arange(6)
        a.shape = (2, 3)
        return a.shape

    def set_dtype():
        a = np.zeros(2, np.int64)
        a.dtype = np.int32
        return a.dtype

    def resize_in_place():
        a = np.arange(4)
        a.resize((2,), refcheck=False)
        return a

    run("ndarray.shape=", set_shape)
    run("ndarray.dtype=", set_dtype)
    run("ndarray.resize", resize_in_place)
    run("take_out_float_into_int", lambda: np.take(np.arange(5.0), [0, 1], out=np.empty(2, np.int64)))
    run("compress_out_float_into_int",
        lambda: np.compress([True, False, True], np.arange(3.0), out=np.empty(2, np.int64)))
    run("tri_float_N", lambda: np.tri(3.0).shape)
    run("triu_indices_float_n", lambda: np.triu_indices(3.0))
    run("triu_indices_uint64", lambda: np.triu_indices(np.uint64(3), np.uint64(1)))
    run("tril_indices_from_float_k", lambda: np.tril_indices_from(np.ones((3, 3)), k=1.0))


def compatibility_changes():
    real = np.array([[2.0, 0.0], [0.0, 3.0]])
    run("eigvals_real_input_dtype", lambda: np.linalg.eigvals(real).dtype)
    run("eig_real_input_dtypes", lambda: (np.linalg.eig(real).eigenvalues.dtype, np.linalg.eig(real).eigenvectors.dtype))
    run("where_pyint_300_uint8", lambda: np.where([True, False], np.zeros(2, np.uint8), 300))
    run("where_pyint_-1_uint8", lambda: np.where([True, False], np.zeros(2, np.uint8), -1))
    run("meshgrid_sparse_nocopy_type", lambda: type(np.meshgrid([1, 2], [3, 4], sparse=True, copy=False)).__name__)
    run("matrix_rank_0x0", lambda: np.linalg.matrix_rank(np.empty((0, 0))))
    run("matrix_rank_0x3", lambda: np.linalg.matrix_rank(np.empty((0, 3))))
    run("svdvals_inf", lambda: np.linalg.svd(np.array([[np.inf, 1.0], [1.0, 1.0]]), compute_uv=False))
    run("lstsq_inf", lambda: np.linalg.lstsq(np.array([[np.inf, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0]))[0])
    run("cond_nan", lambda: np.linalg.cond(np.array([[np.nan, 1.0], [1.0, 1.0]])))
    run("cond_inf", lambda: np.linalg.cond(np.array([[np.inf, 1.0], [1.0, 1.0]])))
    run("median_keepdims_size0_kept_axis", lambda: np.median(np.empty((0, 3)), axis=1, keepdims=True).shape)
    run("quantile_keepdims_size0_kept_axis", lambda: np.quantile(np.empty((0, 3)), 0.5, axis=1, keepdims=True).shape)
    run("S_to_StringDType_invalid_utf8", lambda: np.array([b"\xff"], dtype="S1").astype(np.dtypes.StringDType()))
    run("strings.replace_widen", lambda: np.strings.replace(np.array(["abc"], "U3"), "b", "XYZW"))
    run("strings.replace_arrays",
        lambda: np.strings.replace(np.array(["abc", "bbb"], "U3"), np.array(["bc", "b"], "U2"), np.array(["WXYZ", "Q"], "U4")))


def new_features():
    v = np.array([3.0, np.nan, 1.0, 2.0, 3.0])
    run("sort_descending", lambda: np.sort(v, descending=True))
    run("argsort_descending", lambda: np.argsort(v, descending=True))
    run("argsort_descending_stable", lambda: np.argsort(np.array([3, 1, 2, 3, 1]), descending=True, stable=True))
    mod = {"poly": np.polynomial.polynomial, "cheb": np.polynomial.chebyshev, "leg": np.polynomial.legendre,
           "herme": np.polynomial.hermite_e, "herm": np.polynomial.hermite, "lag": np.polynomial.laguerre}
    for name in ("polyvalnd", "chebvalnd", "legvalnd", "hermvalnd", "hermevalnd", "lagvalnd"):
        prefix = "herme" if name.startswith("herme") else name[: -len("valnd")]
        fn = getattr(mod[prefix], name, None)
        run(f"{name}_signature", lambda: str(inspect.signature(fn)) if fn else "absent")


def random_streams():
    run("gen.binomial_btpe", lambda: np.random.default_rng(42).binomial(1000, 0.4, size=10).tolist())
    run("gen.binomial_inversion", lambda: np.random.default_rng(42).binomial(10, 0.3, size=10).tolist())
    run("gen.binomial_sweep", lambda: digest(np.random.default_rng(7).binomial([5, 50, 500, 5000], 0.37, size=(20000, 4))))
    run("gen.multinomial", lambda: np.random.default_rng(42).multinomial(1000, [0.2, 0.3, 0.5], size=3).tolist())
    run("legacy.binomial_btpe", lambda: np.random.RandomState(42).binomial(1000, 0.4, size=10).tolist())
    run("legacy.multinomial", lambda: np.random.RandomState(42).multinomial(1000, [0.2, 0.3, 0.5], size=3).tolist())
    others = {
        "normal": lambda g: g.normal(size=50000), "gamma": lambda g: g.gamma(2.5, size=50000),
        "poisson": lambda g: g.poisson(30.0, size=50000), "integers": lambda g: g.integers(0, 1000, 50000),
        "hypergeometric": lambda g: g.hypergeometric(50, 30, 40, size=50000), "choice": lambda g: g.choice(1000, 5000),
        "permutation": lambda g: g.permutation(5000), "zipf": lambda g: g.zipf(2.5, size=50000),
    }
    for name, draw in others.items():
        run(f"gen.{name}", lambda: digest(draw(np.random.default_rng(11))))


def bit_sweeps():
    bits = np.arange(0, 2**32, 251, dtype=np.uint64).astype(np.uint32).view(np.float32)
    for op in ("exp", "log", "sin", "cos", "tanh", "exp2", "log1p", "expm1", "arctan"):
        run(f"f32.{op}_sweep", lambda: digest(getattr(np, op)(bits)))
    run("f32.exp_tie_0xc26d0e6c", lambda: hex(np.exp(np.array([0xC26D0E6C], np.uint32).view(np.float32)).view(np.uint32)[0]))
    rng = np.random.default_rng(1)
    d = np.concatenate([rng.standard_normal(200000) * 10.0 ** rng.integers(-8, 8, 200000), [0.0, -0.0, np.inf, -np.inf, np.nan]])
    for op in ("exp", "log", "sin", "cos", "tan", "tanh", "arcsinh", "arctan2", "power", "cbrt", "hypot"):
        f = getattr(np, op)
        run(f"f64.{op}_sweep", lambda: digest(f(d, d[::-1]) if op in ("arctan2", "power", "hypot") else f(d)))
    z = d[:100000] + 1j * d[100000:200000]
    for op in ("multiply", "divide", "abs", "sqrt", "exp", "log", "power_int3", "reciprocal"):
        fn = {"multiply": lambda: z * z[::-1], "divide": lambda: z / z[::-1], "abs": lambda: np.abs(z),
              "sqrt": lambda: np.sqrt(z), "exp": lambda: np.exp(z), "log": lambda: np.log(z),
              "power_int3": lambda: z ** 3, "reciprocal": lambda: np.reciprocal(z)}[op]
        run(f"c128.{op}_sweep", lambda: digest(fn()))
    h = bits[::8].astype(np.float16)
    for op in ("exp", "log", "sin", "sqrt", "add"):
        run(f"f16.{op}_sweep", lambda: digest(np.add(h, h[::-1]) if op == "add" else getattr(np, op)(h)))
    for dt in (np.float16, np.float32, np.float64):
        r = np.random.default_rng(3)
        sizes = list(range(1, 300)) + [511, 512, 513, 1000, 4096, 8191, 8192, 8193, 65537, 1_000_003]
        arrs = [(r.random(n) * 2 - 1).astype(dt) for n in sizes]
        run(f"sum_flat_{dt.__name__}", lambda: digest(np.array([np.sum(a) for a in arrs])))
        run(f"mean_flat_{dt.__name__}", lambda: digest(np.array([np.mean(a) for a in arrs])))
        run(f"prod_flat_{dt.__name__}", lambda: digest(np.array([np.prod(a[:64] + dt(1)) for a in arrs])))
        run(f"sum_2d_axisNone_{dt.__name__}", lambda: digest(np.array([np.sum(a.reshape(1, -1)) for a in arrs])))
        run(f"sum_axis1_{dt.__name__}", lambda: digest(np.sum(r.random((37, 300)).astype(dt), axis=1)))
        run(f"cumsum_{dt.__name__}", lambda: digest(np.cumsum(arrs[-1])))
    rs = np.random.default_rng(5)
    for dt in (np.int16, np.uint16, np.int32, np.int64, np.float32, np.float64):
        a = rs.integers(0, 8, 5000).astype(dt)
        run(f"argsort_ties_{dt.__name__}", lambda: digest(np.argsort(a)))
        run(f"argsort_ties_stable_{dt.__name__}", lambda: digest(np.argsort(a, kind="stable")))
        run(f"argpartition_ties_{dt.__name__}", lambda: digest(np.argpartition(a, 1234)))
        run(f"partition_{dt.__name__}", lambda: digest(np.partition(a, 1234)))
        run(f"sort_{dt.__name__}", lambda: digest(np.sort(a)))
    signed = np.array([0.0, -0.0, 1.0, -0.0, 0.0, np.nan, -np.nan] * 50, np.float64)
    run("sort_signed_zero_order", lambda: digest(np.sort(signed)))
    run("argsort_signed_zero_order", lambda: digest(np.argsort(signed)))
    m = np.random.default_rng(9).standard_normal((64, 64)).astype(np.float32)
    run("matmul_f32_64", lambda: digest(m @ m.T))
    run("matmul_f64_64", lambda: digest(m.astype(np.float64) @ m.T.astype(np.float64)))


def numpy_bug_k12():
    r = np.random.default_rng(12)
    leaks = 0
    for rows, cols in ((2, 3), (4, 50), (8, 1000), (3, 9000)):
        x = r.standard_normal((rows, cols))
        x[r.random((rows, cols)) < 0.3] = np.nan
        for op in (np.isnan, np.isinf, np.isfinite, np.signbit):
            out = np.ones((rows, 2 * cols), dtype=bool)[:, ::2]
            op(x, out=out)
            leaks += int(not np.array_equal(out, op(x)))
    run("k12_predicate_strided_out_leaks", lambda: leaks)


if __name__ == "__main__":
    build_info()
    expired_and_new_deprecations()
    compatibility_changes()
    new_features()
    random_streams()
    bit_sweeps()
    numpy_bug_k12()
```

</details>

## Scope / Non-goals

- ✅ The pin, the regenerated corpora, the OpenBLAS re-pin, and the 2.5 behavior above.
- ❌ **NumPy 2.6.** It is not released. Once Phase 0 lands, that bump repeats Phases 1–4 of this issue.
- ❌ **Changes with no NumSharp counterpart:** typing (shape typing, the `numpy.ma` annotations), free-threading, the `PyMem_RawMalloc` allocator, distutils / f2py / Cython / C API / Pixi / DLPack, structured-dtype copies, object-dtype `.real` / `.imag`, `ctypeslib`, and the scalar `__array_interface__`.
- ❌ **datetime64 / timedelta64** (the generic-unit deprecation, overflow raising). NumSharp has no datetime arithmetic yet (#554, #570, #571).
- ❌ **Rewriting historical probe notes.** A comment saying "probed against numpy==2.4.2" records what was measured. It changes when its area is re-probed, not through a search-and-replace.

## Benchmark / Performance

NumPy 2.5 is faster in two places that the dashboard measures:

- a batched `np.searchsorted`, up to 20× for many keys (`numpy gh-30517`);
- a fast path for `sum` / `prod` / `any` / `all` with `axis=None` on small contiguous arrays: about 1.3×, and up to 1.9× for `any` / `all` on bool (`numpy gh-31274`).

The NPY/NS ratios of those cells will drop with no NumSharp change. Re-run the suite under both pins (Release, two pinned CPUs, best of several rounds) and record the before/after in the snapshot that carries the new `numpy_version`.

## Breaking changes

| Change | Impact | Migration |
|---|---|---|
| `Generator.binomial` / `multinomial` use the corrected BTPE | The same seed gives different draws when `n·min(p, 1-p) > 30` | None (NumPy changed too). The legacy `np.random.binomial` / `RandomState` streams stay the same |
| `np.linalg.eig` / `eigvals` always return complex128 | Code that reads a float64 result gets complex128 | Take `np.real(w)` when `!np.any(np.imag(w))` (NumPy's own recipe), or use `eigh` / `eigvalsh` for symmetric input |
| `np.cross` of 2-element vectors throws `ValueError` | 2-D cross products stop working | Pad the vectors to 3-D and take the third component |
| `np.dtype("a…")` throws `TypeError` | The `'a'` alias no longer parses | Use `"S…"` |
| `np.finfo(null)` throws `TypeError` (was `ArgumentNullException`) | The exception type changes | Pass a dtype |
| `np.where` with an out-of-range scalar throws `OverflowError` | Silent wrap-around becomes an error | Cast the scalar, or use a wider array dtype |
| `matrix_rank(empty)` is 0; `svd` / `lstsq` throw on ±inf; `cond(NaN)` is NaN | Edge-case results change | None |
| `S` → `StringDType` of invalid UTF-8 throws `TypeError` (was `UnicodeDecodeError`); `strings.replace` widens instead of truncating | The error type and the result width change | None |
| The `NumSharp.Interop.OpenBLAS` Linux binaries become `manylinux_2_27/2_28` (today `manylinux2014`) | They are only guaranteed on glibc ≥ 2.27, so CentOS 7 and Ubuntu 16.04 may lose the bundled backend | Point `OpenBlasPath` at a compatible OpenBLAS, or stay on the previous package |

## Related issues

- #547: NumPy 2.0 breaking changes. 2.5 expires the deprecations that 2.0 introduced (`cross` of 2-vectors, the `'a'` alias, `row_stack`, `finfo(None)`).
- #560: Array API standard. `sort(descending=)` is NumPy's array-API sorting compliance.
- #627: the managed LAPACK backend. The OpenBLAS re-pin moves the host-pinned `linalg_parity` reference.
- #554 / #570 / #571: datetime64 / timedelta64. 2.5's datetime changes wait for them.
- NumPy release notes: [2.5.0](https://numpy.org/doc/stable/release/2.5.0-notes.html), plus the [2.4.3–2.4.6 and 2.5.1–2.5.4 patch notes](https://numpy.org/doc/stable/release.html).
