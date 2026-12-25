"""The NumPy CPU drift ledger: where NumPy ITSELF answers the committed corpus differently on another CPU level.

NumSharp's oracle holds every CPU path of NumSharp to ONE reference — the committed corpus, NumPy's win-amd64 wheel on
an AVX2 (x86-64-v3) host — so NumSharp answers the same on every CPU (the owner's decision of 2026-12-17). NumPy does
not: its own dispatch picks other kernels on other CPUs (no AVX2/FMA: libm / unfused loops for the float32
transcendentals, other sort kernels with other tie orders; the Linux wheel on AVX-512: Intel SVML). This generator
MEASURES that, as documentation for users whose local NumPy disagrees with NumSharp on such a CPU. It is not a gate.

Method: every gen_oracle.py mode is run in a private copy of the generator tree, once at the reference level (this
host's default dispatch must be x86-64-v3, as the corpus host's was) and once per lower level, which
``NPY_DISABLE_CPU_FEATURES`` selects at import. A case DRIFTS when its reference regeneration equals the committed
corpus and its lower-level regeneration does not; a case that does not even reproduce at the reference level is counted
apart (non-reproducible, not CPU drift). Output: ``test/NumSharp.Tests.Oracle/Fuzz/Cpu/CPU_DRIFT.md``.

Usage (the pinned NumPy, without ``python -I`` — the generators import their siblings):
    python test/oracle/gen_cpu_drift.py [--jobs 8] [--modes unary,specials,...] [--keep]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
CORPUS = REPO / "test" / "NumSharp.Tests.Oracle" / "Fuzz" / "corpus"
OUT = REPO / "test" / "NumSharp.Tests.Oracle" / "Fuzz" / "Cpu" / "CPU_DRIFT.md"

#: Every mode of gen_oracle.py's dispatch (main()), in its own order.
MODES = (
    "conversion creation ndarray multioutput iter nditer_construct nditer_protocol dtype_text out_where errors_full "
    "smoke astype_full cast_boundary binary divmod_power comparison unary reduce where place putmask matmul rounding "
    "bitwise gcd unary_extra sinc i0 unwrap nanreduce half_minmax scan long_runs nanscan stat clip_pyint clip_ufunc "
    "reduce_kwargs "
    "minmax_kwargs varstd nanvarstd mean_loops nanmean sum_identity logic modf manip sort tail params aliasing copyto "
    "copyto_full weak_scalar power_fast arange_full errors groupa nan_order reduce_start numpy_f32 matmul_parity "
    "linalg_parity linalg_empty axis_args poly einsum specials precision products random_parity generator_parity fft "
    "windows real_if_close evaluate instance emath polyeval polyseries polycalc polyvander polyalgebra polyroots "
    "polyweight polypts polygauss polyinterp polyfit polyprint polyclass"
).split()

#: The CPU levels compared with the reference: (label, NPY_DISABLE_CPU_FEATURES value, whether the UCRT's FMA3 routines
#: are off). Disabling a feature the CPU lacks is a silent no-op in NumPy, so on an x86-64-v3 host "reference" is the
#: corpus host's dispatch. NumPy's switch does not reach the C runtime: the x64 UCRT picks FMA3 versions of its
#: transcendental functions (exp, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, ...) from CPUID by itself, and
#: NumPy calls them for every float64 function it does not vectorize, so a CPU without FMA3 is only faithful with
#: `_set_FMA3_enable(0)` as well (measured 2026-12-17 on this host, 400,000 random inputs each: float64 tan 2.6 %, asin
#: 1.2 %, sin / cos ~1 %, acos 0.5 %, cosh 0.3 %, exp 0.15 % of the results change bits; log / log10 / log2 / pow / cbrt
#: and the float32 functions but tanhf none).
LEVELS = (
    ("reference (x86-64-v3)", "X86_V4 AVX512_ICL AVX512_SPR", False),
    ("x86-64-v2 (no AVX2 / FMA)", "X86_V4 AVX512_ICL AVX512_SPR X86_V3", True),
)

#: Runs gen_oracle.py (argv[1:] after the script path) with the UCRT's FMA3 routines off, process-wide: NumPy's own
#: extension modules call the same ucrtbase.dll. The generators import their siblings, which the private tree's folder as
#: the working directory resolves ('' heads sys.path under -c).
UCRT_FMA3_OFF = ("import ctypes, runpy, sys; ctypes.cdll.ucrtbase._set_FMA3_enable(0); "
                 "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def make_tree(root: pathlib.Path) -> pathlib.Path:
    """Copies the generators, the committed corpus and the NumPy pin into a private tree with the repository's layout.

    The generators locate the corpus and the pin relative to their own folder, so a copy writes into the copy and never
    touches the checkout.

    Args:
        root: An empty folder for the copy.

    Returns:
        The copy's corpus folder.
    """
    shutil.copytree(HERE, root / "test" / "oracle", ignore=shutil.ignore_patterns("__pycache__"))
    corpus = root / "test" / "NumSharp.Tests.Oracle" / "Fuzz" / "corpus"
    shutil.copytree(CORPUS, corpus)
    shutil.copy2(REPO / "numpy-version.txt", root / "numpy-version.txt")
    return corpus


def run_mode(tree: pathlib.Path, mode: str, disable: str, ucrt_fma3_off: bool) -> tuple[str, int, float, str]:
    """Runs one gen_oracle.py mode in the private tree under a NumPy CPU level.

    Args:
        tree: The private tree's root.
        mode: The gen_oracle.py mode.
        disable: The NPY_DISABLE_CPU_FEATURES value (read by NumPy at import, hence a fresh process per mode).
        ucrt_fma3_off: Turn the UCRT's FMA3 routines off in the generator's process (Windows only: elsewhere the C
            runtime is another libm with no such switch, and the flag is ignored).

    Returns:
        (mode, exit code, seconds, the last 400 characters of stderr for a failure report).
    """
    # One BLAS thread is how every committed corpus was generated: the LAPACK-backed tiers (polyroots, polygauss,
    # polyinterp, polyfit, polyclass) refuse to run unless all three thread variables say 1, because a threaded
    # OpenBLAS changes eigvals' / lstsq's bits.
    env = dict(os.environ, NPY_DISABLE_CPU_FEATURES=disable,
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    script = str(tree / "test" / "oracle" / "gen_oracle.py")
    # The launcher form only where the switch exists; the plain form keeps sys.path[0] the script's own folder.
    argv = ([sys.executable, "-c", UCRT_FMA3_OFF, script, mode] if ucrt_fma3_off and sys.platform == "win32"
            else [sys.executable, script, mode])
    start = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=tree / "test" / "oracle")
    return mode, proc.returncode, time.time() - start, proc.stderr[-400:]


def load(path: pathlib.Path) -> dict[str, dict]:
    """Reads a corpus file into {case id: case}.

    Args:
        path: A .jsonl corpus file.

    Returns:
        The cases by id (a file without ids keys them by line number).
    """
    cases = {}
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                c = json.loads(line)
                cases[c.get("id", f"#{i}")] = c
    return cases


def answer(case: dict) -> str:
    """The part of a case that is NumPy's answer (what a CPU level can change), as canonical JSON.

    Args:
        case: A corpus case.

    Returns:
        Its expected value / error / result fields, serialized with sorted keys.
    """
    return json.dumps({k: case[k] for k in ("expected", "error", "expects_throw", "result", "truth") if k in case},
                      sort_keys=True)


def compare(reference_dir: pathlib.Path, level_dir: pathlib.Path) -> tuple[collections.Counter, collections.Counter,
                                                                           dict, collections.Counter]:
    """Counts, per (file, op), the cases whose lower-level answer differs from a reference answer equal to the corpus.

    Args:
        reference_dir: The corpus regenerated at the reference level.
        level_dir: The corpus regenerated at the lower level.

    Returns:
        (drift per (file, op), total cases per (file, op), up to 3 example ids per (file, op),
         non-reproducible cases per file — the reference regeneration differs from the committed corpus).
    """
    drift, total, nonrepro = collections.Counter(), collections.Counter(), collections.Counter()
    examples = collections.defaultdict(list)
    for committed in sorted(CORPUS.glob("*.jsonl")):
        ref_path, lvl_path = reference_dir / committed.name, level_dir / committed.name
        if not (ref_path.exists() and lvl_path.exists()):
            continue
        base, ref, lvl = load(committed), load(ref_path), load(lvl_path)
        for cid, case in base.items():
            key = (committed.name, case.get("op", "?"))
            total[key] += 1
            if cid not in ref or answer(ref[cid]) != answer(case):
                nonrepro[committed.name] += 1
                continue
            if cid not in lvl or answer(lvl[cid]) != answer(case):
                drift[key] += 1
                if len(examples[key]) < 3:
                    examples[key].append(cid)
    return drift, total, examples, nonrepro


def numpy_identity(disable: str, ucrt_fma3_off: bool) -> str:
    """NumPy's version and the dispatch targets it actually enables under a level, and the UCRT's FMA3 state.

    Args:
        disable: The NPY_DISABLE_CPU_FEATURES value.
        ucrt_fma3_off: Whether the level turns the UCRT's FMA3 routines off (reported as the UCRT then answers).

    Returns:
        One line: version, baseline, enabled dispatch targets, and on Windows the UCRT's `_get_FMA3_enable()`.
    """
    code = ("import numpy as np; from numpy._core._multiarray_umath import __cpu_baseline__ as b, "
            "__cpu_dispatch__ as d, __cpu_features__ as f; "
            "print(np.__version__, '| baseline', ' '.join(b), '| dispatch on', ' '.join(x for x in d if f.get(x)) or '(none)', end='')")
    if sys.platform == "win32":
        # Ask the UCRT itself, after the level's own switch: a wrong flag would otherwise read as a measured level.
        code = (("import ctypes; ctypes.cdll.ucrtbase._set_FMA3_enable(0); " if ucrt_fma3_off else "import ctypes; ")
                + code + "; print(' | UCRT FMA3', 'on' if ctypes.cdll.ucrtbase._get_FMA3_enable() else 'off')")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=dict(os.environ, NPY_DISABLE_CPU_FEATURES=disable)).stdout.strip()


def main() -> None:
    """Regenerates the corpus per CPU level in a private tree and writes CPU_DRIFT.md.

    Raises:
        SystemExit: A mode failed at some level (the report would be incomplete), or the reference level is not the
            corpus host's x86-64-v3 dispatch on this machine.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--modes", default="", help="comma list of gen_oracle.py modes (default: all)")
    ap.add_argument("--keep", action="store_true", help="keep the private trees (printed) for inspection")
    a = ap.parse_args()
    modes = a.modes.split(",") if a.modes else list(MODES)

    ident = {label: numpy_identity(disable, fma3_off) for label, disable, fma3_off in LEVELS}
    if "X86_V3" not in ident[LEVELS[0][0]].split("dispatch on", 1)[-1].split("|")[0]:
        raise SystemExit(f"the reference level must dispatch X86_V3 (the corpus host); this host: {ident[LEVELS[0][0]]}")
    if sys.platform == "win32" and "UCRT FMA3 on" not in ident[LEVELS[0][0]]:
        # The corpus host's UCRT ran its FMA3 routines; a reference level without them would hide the libm's drift.
        raise SystemExit(f"the reference level must run the UCRT's FMA3 routines (the corpus host's); "
                         f"this host: {ident[LEVELS[0][0]]}")

    work = pathlib.Path(tempfile.mkdtemp(prefix="numsharp-cpu-drift-"))
    dirs = {}
    for label, disable, fma3_off in LEVELS:
        tree = work / label.split()[0]
        corpus = make_tree(tree)
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            results = list(pool.map(lambda m: run_mode(tree, m, disable, fma3_off), modes))
        failed = [(m, code, err) for m, code, _, err in results if code != 0]
        print(f"{label}: {len(modes)} modes in {max(s for _, _, s, _ in results):.0f} s (longest mode)")
        if failed:
            raise SystemExit(f"{label}: modes failed: " + "; ".join(f"{m} (exit {c}): {e}" for m, c, e in failed))
        dirs[label] = corpus

    ref_label = LEVELS[0][0]
    lines = [
        "# NumPy CPU drift",
        "",
        "Where NumPy ITSELF answers the committed corpus differently on another CPU level. NumSharp does not follow it:",
        "every NumSharp CPU path is held to the committed corpus (the win-amd64 wheel on an x86-64-v3 host), so on a",
        "CPU below that level NumSharp and that machine's own NumPy can disagree on exactly these cases. Not a gate.",
        "Generated by `test/oracle/gen_cpu_drift.py`; do not edit by hand.",
        "",
        "A lower level lowers NumPy's own dispatch (`NPY_DISABLE_CPU_FEATURES`) AND, on Windows, the C runtime's: the x64",
        "UCRT picks FMA3 versions of its transcendental functions from CPUID by itself, and NumPy calls them for the",
        "float64 functions it does not vectorize, so its `_set_FMA3_enable(0)` is what a CPU without FMA3 runs. Where",
        "NumSharp answers through the same UCRT call (the host-libm tiers, `RunHostLibmCorpus`), its case changes on such",
        "a CPU with NumPy's; the rest are NumPy's own kernels, which NumSharp does not follow.",
        "",
        f"Host: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | Python {platform.python_version()}",
        "",
    ]
    for label, _, _ in LEVELS:
        lines.append(f"- {label}: NumPy {ident[label]}")
    lines.append("")
    for label, _, _ in LEVELS[1:]:
        drift, total, examples, nonrepro = compare(dirs[ref_label], dirs[label])
        drifted = sum(drift.values())
        lines += [
            f"## {label} against the reference",
            "",
            f"{drifted} of {sum(total.values())} committed cases change ({len(drift)} (file, op) pairs)."
            + (f" Not reproducible even at the reference level (excluded): {sum(nonrepro.values())} cases in "
               + ", ".join(f"`{f}` {n}" for f, n in nonrepro.most_common()) + "." if nonrepro else ""),
            "",
            "| corpus file | op | cases that change | of | examples |",
            "|---|---|---:|---:|---|",
        ]
        for (f, op), n in sorted(drift.items(), key=lambda kv: (-kv[1], kv[0])):
            ex = ", ".join(f"`{e}`" for e in examples[(f, op)])
            lines.append(f"| `{f}` | `{op}` | {n} | {total[(f, op)]} | {ex} |")
        lines.append("")
    lines += [
        "## Not measured here",
        "",
        "- AVX-512: the win-amd64 wheel has no AVX-512 dispatch at all (meson disables X86_V4 under MSVC). The Linux",
        "  wheel does, and links Intel SVML for float64 `exp` / `log` and about 20 more ufuncs on AVX512_SKX; CI pins",
        "  `NPY_DISABLE_CPU_FEATURES` below AVX-512 on its Linux legs for that reason. Measuring that column needs a Linux",
        "  AVX-512 host running the Linux wheel.",
        "- arm64: another compiler and another baseline (NEON + FMA contraction); see the `arm64-numpy-pocketfft` notes.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")
    if a.keep:
        print(f"private trees kept under {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
