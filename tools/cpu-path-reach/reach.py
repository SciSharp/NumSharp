"""CPU path reach: which outcome of every CPU-dependent branch in NumSharp.Core the oracle executes, under which CPU
profile, and which outcome NO profile reaches.

Pipeline (each step can be reused with --reuse):
  1. find_gates.cs lists every gate (an if / ?: / switch on the CPU) and the source lines that prove each outcome ran.
  2. The Oracle assembly prints its CPU profile table (`--numsharp-cpu-profiles`, the same switches the in-suite profile
     replays use); every profile this host can reach is run: the whole oracle (CI's filter, minus the source-scanning
     Layering tests and the profile replays themselves) under Microsoft.CodeCoverage line coverage, one `dotnet test`
     per profile, its variables in a runsettings file.
  3. An outcome is REACHED by a profile when any of its proof lines has a hit in that profile's coverage.
  4. The report (markdown) lists per-profile reach and every outcome no profile reached, classified: an AVX-512 or arm64
     outcome this host cannot reach, or a path the corpus does not drive (a gap: add a corpus case, or the outcome is
     dead for every dtype the API accepts).

Usage (from the repository root, after a Release build of the Oracle project):
  python tools/cpu-path-reach/reach.py [--framework net10.0] [--parallel 4] [--reuse] [--profiles a,b]
                                       [--bin DIR] [--out test/NumSharp.Tests.Oracle/Fuzz/Cpu/REACH.md]
--bin replays another build output of the Oracle project (`dotnet build -c Release -f net10.0 -o DIR`), so a
long coverage run never holds the project's own bin/ while it is rebuilt or replayed elsewhere. Keep DIR inside the
checkout (e.g. test/NumSharp.Tests.Oracle/bin/private/<tag>/net10.0): the random-surface inventory tests look for an
ancestor holding test/oracle/gen_oracle.py.
Requires the .NET SDK (find_gates.cs is a file-based app) and the Microsoft.CodeCoverage package the Oracle project
already restores. Coverage runs are ~2x slower than plain ones; --parallel trades memory (~2-3 GB a run) for time.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

REPO = pathlib.Path(__file__).resolve().parents[2]
CORE = REPO / "src" / "NumSharp.Core"
ORACLE = REPO / "test" / "NumSharp.Tests.Oracle"
DEFAULT_FILTER = ("TestCategory!=OpenBugs&TestCategory!=HighMemory&TestCategory!=Layering"
                  "&TestCategory!=CpuProfileReplay")


def coverage_adapter_dir() -> pathlib.Path:
    """The Microsoft.CodeCoverage collector folder for the version the Oracle project restored.

    `dotnet test <dll>` (unlike `dotnet test <csproj>`) does not find the collector by itself, so its folder goes in
    --test-adapter-path. The version comes from the project's assets file, the package from the NuGet cache.

    Returns:
        The package's `build/netstandard2.0` folder, which holds the data collector.

    Raises:
        SystemExit: The restored version is not in the NuGet cache (the Oracle project was never restored here).
        StopIteration: The assets file lists no Microsoft.CodeCoverage (the test SDK reference changed).
        FileNotFoundError: The Oracle project has no `obj/project.assets.json` (never restored).
    """
    assets = json.loads((ORACLE / "obj" / "project.assets.json").read_text(encoding="utf-8"))
    version = next(k.split("/", 1)[1] for k in assets["libraries"] if k.lower().startswith("microsoft.codecoverage/"))
    cache = pathlib.Path(os.environ.get("NUGET_PACKAGES", pathlib.Path.home() / ".nuget" / "packages"))
    folder = cache / "microsoft.codecoverage" / version / "build" / "netstandard2.0"
    if not folder.is_dir():
        raise SystemExit(f"Microsoft.CodeCoverage {version} is not in {cache}; restore the Oracle project first")
    return folder


def profiles(dll: pathlib.Path) -> list[dict]:
    """The profile table, read from the Oracle assembly in an unrestricted process (so `reachable` is the host's).

    Inherited `DOTNET_Enable*` / `DOTNET_PreferredVectorBitWidth` switches are dropped first: a restricted process would
    report fewer profiles reachable than the host really has.

    Args:
        dll: The built NumSharp.Tests.Oracle.dll.

    Returns:
        One dict per profile: name, architecture, variables, vectorBits, on, off, realCpus, reachable, current.

    Raises:
        subprocess.CalledProcessError: The assembly could not be run (not built, wrong framework installed).
        json.JSONDecodeError: The assembly printed something else (an old build without `--numsharp-cpu-profiles`).
    """
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("DOTNET_Enable") or k == "DOTNET_PreferredVectorBitWidth")}
    out = subprocess.run(["dotnet", str(dll), "--numsharp-cpu-profiles"], capture_output=True, text=True, env=env,
                         check=True).stdout
    return json.loads(out)


def runsettings(profile: dict) -> str:
    """A runsettings document that starts the test host in `profile`.

    Args:
        profile: One row of the profile table.

    Returns:
        The XML text: the profile's variables plus NUMSHARP_CPU_PROFILE, which the in-process identity guard checks, so a
        run whose switches the runtime ignored fails instead of measuring the wrong path.
    """
    items = dict(profile["variables"])
    items["NUMSHARP_CPU_PROFILE"] = profile["name"]
    body = "".join(f"<{k}>{v}</{k}>" for k, v in items.items())
    return f"<RunSettings><RunConfiguration><EnvironmentVariables>{body}</EnvironmentVariables></RunConfiguration></RunSettings>\n"


def run_profile(profile: dict, dll: pathlib.Path, work: pathlib.Path, adapter: pathlib.Path, test_filter: str) -> dict:
    """Runs the oracle under one profile with line coverage.

    A failing test does not stop the reach measurement (coverage is still written); the run's summary line is kept so
    the report shows it, and the in-suite profile replays are the gate that fails on it.

    Args:
        profile: The profile table row to run under.
        dll: The built NumSharp.Tests.Oracle.dll.
        work: The work folder; the run writes into `<work>/<profile>/`.
        adapter: The Microsoft.CodeCoverage collector folder (`coverage_adapter_dir`).
        test_filter: The VSTest `--filter` expression.

    Returns:
        name, exit (the dotnet test exit code), seconds, coverage (the cobertura path, or None when none was written) and
        summary (the run's Passed!/Failed! line).
    """
    pdir = work / profile["name"].replace("@", "_")
    pdir.mkdir(parents=True, exist_ok=True)
    rs = pdir / "profile.runsettings"
    rs.write_text(runsettings(profile), encoding="utf-8")
    start = time.time()
    proc = subprocess.run(
        ["dotnet", "test", str(dll), "--filter", test_filter, "--settings", str(rs),
         "--collect", "Code Coverage;Format=cobertura", "--test-adapter-path", str(adapter),
         "--logger", "trx;LogFileName=run.trx", "--results-directory", str(pdir)],
        capture_output=True, text=True, cwd=pdir)
    (pdir / "run.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    # Only THIS run's coverage: the folder keeps earlier runs' files, and a run that wrote none (a crash, a missing
    # assembly) must report no coverage rather than the previous run's hits under its own name.
    cov = sorted((p for p in pdir.rglob("*.cobertura.xml") if p.stat().st_mtime >= start),
                 key=lambda p: p.stat().st_mtime)
    return {"name": profile["name"], "exit": proc.returncode, "seconds": round(time.time() - start),
            "coverage": str(cov[-1]) if cov else None, "summary": summary_line(proc.stdout)}


def summary_line(stdout: str) -> str:
    """The `Passed!` / `Failed!` line of a dotnet test run.

    Args:
        stdout: The run's console output.

    Returns:
        The last summary line, or a placeholder when the run printed none (it crashed before finishing).
    """
    m = re.findall(r"^(?:Passed|Failed)!.*$", stdout, re.MULTILINE)
    return m[-1].strip() if m else "(no summary line)"


def hit_lines(cobertura: str, known: dict[str, set[int]] | None = None) -> dict[str, set[int]]:
    """Maps each NumSharp.Core source file to its lines with a coverage hit.

    Streams the file (a whole-suite cobertura is tens of MB) and keeps only NumSharp.Core's classes.

    Args:
        cobertura: Path to a Microsoft.CodeCoverage cobertura XML.
        known: When given, receives every EXECUTABLE line of each file (a line the coverage data lists at all, hit or
            not): a statement with no IL of its own (a declaration without an initializer, a `switch` header, a brace)
            never appears there, so an outcome is judged by the executable lines inside its span.

    Returns:
        {path relative to src/NumSharp.Core with forward slashes: set of 1-based line numbers with hits > 0}.

    Raises:
        xml.etree.ElementTree.ParseError: The file is truncated (a run killed while writing it).
    """
    core = str(CORE).replace("\\", "/").lower()
    hits: dict[str, set[int]] = collections.defaultdict(set)
    current = None
    for event, el in ET.iterparse(cobertura, events=("start", "end")):
        if event == "start" and el.tag == "class":
            f = el.get("filename", "").replace("\\", "/")
            current = f[len(core) + 1:] if f.lower().startswith(core + "/") else None
        elif event == "end" and el.tag == "line":
            if current is not None:
                number = int(el.get("number"))
                if known is not None:
                    known.setdefault(current, set()).add(number)
                if el.get("hits", "0") != "0":
                    hits[current].add(number)
            el.clear()
        elif event == "end" and el.tag == "class":
            el.clear()
    return hits


def proof_lines(gate: dict, outcome: dict, known: dict[str, set[int]]) -> list[int]:
    """The executable lines whose hit proves an outcome ran.

    Every line the coverage data knows inside the outcome's span (first..last), excluding the gate's own line (it runs
    whichever way the branch goes): a hit on any of them means that side executed.

    Args:
        gate: The gate from gates.json.
        outcome: One of its outcomes (first / last span).
        known: The executable lines per file (`hit_lines`' `known`).

    Returns:
        The proof lines, possibly empty (the outcome is then not measurable: no IL of its own, or it shares the gate's
        line).
    """
    if outcome["first"] <= 0 or outcome["label"] == "same-line":
        return []
    executable = known.get(gate["file"], set())
    return [n for n in range(outcome["first"], outcome["last"] + 1) if n in executable and n != gate["line"]]


#: The report's classes of unreached outcomes, in report order.
CLASSES = (
    "needs AVX-512",
    "needs arm64",
    "unreachable by design: the callers decide first, or routing never sends work there",
    "path gap: the site runs, this side never does",
    "site outside the oracle: no outcome of it runs",
)

#: Unreached outcomes explained by READING the code, keyed by (file, gate line, outcome label) as the report prints
#: them: (one of CLASSES, the evidence). The text classifier cannot see these (a capability whose name does not say
#: 512, a guard its only caller makes redundant). An entry whose outcome some profile reaches, or that no longer names
#: an outcome, is listed as stale in the report: re-read the site when its code changes.
EXPLAINED = {
    **{("Backends/Kernels/Direct/DirectILKernelGenerator.Masking.NaN.cs", line, "then"): (
        CLASSES[2], "np.nansum / np.nanprod call NanSumSimdHelper* / NanProdSimdHelper* only for a one-element input "
                    "(Default.Reduction.Nan.cs: the shape.size == 1 branches), so their vector bodies never run")
       for line in (42, 68, 115, 138, 185, 214, 264, 290)},
    ("Backends/Kernels/Direct/DirectILKernelGenerator.Shift.cs", 586, "arm _"): (
        CLASSES[2], "IsShiftSimdSupported declines VectorBits 0 (864ad6b6), so no shift kernel asks for a width-0 count"),
    ("Backends/Kernels/Direct/DirectILKernelGenerator.Power.cs", 277, "arm _"): (
        CLASSES[2], "EmitPowerStrideZeroVectorBody's shell asks for a vector body only with a SIMD width (its documented "
                    "NotSupportedException)"),
    ("Backends/Kernels/Direct/DirectILKernelGenerator.Clip.cs", 486, "arm _"): (
        CLASSES[1], "x86's ordered max/min ISA (Sse / Sse2 / Avx / Avx512F at the width); on arm64 VectorBits is 128 "
                    "with no Sse, the only host where this arm runs"),
    **{(f, line, "then"): (
        CLASSES[0], "FusedBoolLanesAvailable is VectorBits == 128 || VectorBits == 256: false only at 512 once width 0 "
                    "is declined before the fused vector route")
       for f, line in (("Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop.Fused.cs", 144),
                       ("Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop.Fused.cs", 213),
                       ("Backends/Iterators/NDExpr.Vector.cs", 404),
                       ("Backends/Iterators/NDExpr.Vector.cs", 507))},
    **{("Utilities/NDFloatMath.Simd.cs", line, "then"): (
        CLASSES[2], "every kernel takes the vector float32 tanh through NumPyFloatKernelSimdAvailable, which asks "
                    "IsTanhVectorAccelerated: Avx2 && Fma at every width, so its own no-AVX2 SoftwareTanh arm never runs")
       for line in (814, 866)},
    **{("Backends/Default/Math/DefaultEngine.Evaluate.MinMax.cs", line, "else"): (
        CLASSES[2], "the lane's portable Vector256 fallback: every SV call (Default.Reduction.MinMax.Exact.cs) sits "
                    "behind Vector256.IsHardwareAccelerated, which implies AVX on x64 and is false on arm64, and T is "
                    "float or double, each returned above")
       for line in (590, 701)},
    ("Backends/Kernels/Direct/DirectILKernelGenerator.InnerLoop2D.Masked.cs", 141, "then"): (
        CLASSES[2], "TryGetMaskWordSupport's only caller asks TryGetMaskSupport first in the same && chain "
                    "(InnerLoop2D.cs: VectorBits == 256 && Avx2.IsSupported), so the word gate never meets a host "
                    "without AVX2"),
    ("Backends/Kernels/Direct/DirectILKernelGenerator.Reduction.Axis.Widening.cs", 1084, "else"): (
        CLASSES[2], "the widening kernels exist only with AVX2 (their factory's Avx2 gate) and TAcc is long, ulong or "
                    "double, each returned above, so the Vector256 fallback line never runs"),
}


def classify(gate: dict, outcome: dict, site_reached: bool) -> tuple[str, str | None]:
    """Why an outcome may be unreached here: the hardware it needs, a reason read from the code, a path gap, or code the
    oracle never runs.

    `EXPLAINED` first; then text-based for the hardware (the condition and the arm label), so it only sorts the report;
    it never decides a gate. A site whose other outcome some profile reached is a PATH GAP (a CPU route the corpus never
    sends work down); a site none of whose outcomes ran is code outside the oracle (an API the corpus does not call, or
    a dead route).

    Args:
        gate: A gate from gates.json.
        outcome: One of its outcomes.
        site_reached: Whether any outcome of the same gate was reached by any profile.

    Returns:
        (one of `CLASSES`, the evidence for an `EXPLAINED` outcome or None).
    """
    known = EXPLAINED.get((gate["file"], gate["line"], outcome["label"]))
    if known:
        return known
    text = gate["condition"] + " " + outcome["label"]
    if re.search(r"512|Avx512|Avx10|UseX86_512", text):
        return CLASSES[0], None
    if re.search(r"AdvSimd|Arm64|ArmBase", text):
        return CLASSES[1], None
    return (CLASSES[3] if site_reached else CLASSES[4]), None


def report(gates: dict, runs: list[dict], hits: dict[str, dict[str, set[int]]], known: dict[str, set[int]],
           out: pathlib.Path, host: str) -> None:
    """Writes the reach report: per profile, per gate kind, and every unreached outcome with its source line.

    Args:
        gates: The parsed gates.json (find_gates.cs).
        runs: The profile runs (`run_profile` results), in table order.
        hits: Per profile name, the `hit_lines` map of its coverage.
        known: The executable lines per file (the union over the runs' coverage data).
        out: The markdown file to write (its folder is created).
        host: One line naming this host's profile and the profiles it cannot reach.
    """
    names = [r["name"] for r in runs if r["coverage"]]
    reached_any = 0
    measurable = 0
    unreached = []
    measured: dict[tuple[str, int, str], bool] = {}   # every measurable outcome -> whether some profile reached it
    per_profile = collections.Counter()
    for g in gates["gates"]:
        reached_here = []
        for o in g["outcomes"]:
            lines = proof_lines(g, o, known)
            if not lines:
                continue
            measurable += 1
            by = [n for n in names if any(line in hits[n].get(g["file"], ()) for line in lines)]
            for n in by:
                per_profile[n] += 1
            if by:
                reached_any += 1
            reached_here.append((o, bool(by)))
            measured[(g["file"], g["line"], o["label"])] = bool(by)
        site_reached = any(r for _, r in reached_here)
        for o, r in reached_here:
            if not r:
                cls, why = classify(g, o, site_reached)
                unreached.append((cls, g, o, why))
    # An explanation whose outcome some profile reached (or that names no measurable outcome any more) is stale: the
    # code moved or changed, and the reason must be re-read before it hides a real gap.
    stale = sorted(k for k in EXPLAINED if measured.get(k, True))

    lines = [
        "# CPU path reach",
        "",
        "Which outcome of every CPU-dependent branch in NumSharp.Core (an `if` / `?:` / `switch` on `IsSupported`,",
        "`IsHardwareAccelerated`, `VectorBits`, `Vector<T>.Count` or a capability derived from them) the oracle executes,",
        "under which CPU profile. Generated by `tools/cpu-path-reach/reach.py`; do not edit by hand.",
        "",
        f"Host: {host}",
        "",
        "| profile | run | reached outcomes |",
        "|---|---|---:|",
    ]
    for r in runs:
        lines.append(f"| {r['name']} | {r['summary']} ({r['seconds']} s) | {per_profile.get(r['name'], 0)} |")
    by_class = collections.Counter(c for c, _, _, _ in unreached)
    lines += [
        "",
        f"Gate sites: {len(gates['gates'])} ({sum(1 for g in gates['gates'] if g['primary'])} on a CPU primitive directly,",
        f"the rest on one of {len(gates['derived'])} derived capabilities). Measurable outcomes: {measurable}; reached by at",
        f"least one profile: {reached_any}; reached by none: {len(unreached)}"
        + (" (" + ", ".join(f"{n} {c}" for c, n in by_class.most_common()) + ")." if unreached else "."),
        "",
        "An outcome is reached when any executable line inside its span (a line the coverage data lists) has a hit; it",
        "is measurable when its span holds such a line other than the gate's own: an `if` without `else` whose body",
        "does not leave the block has no measurable \"else\", and a `?:` whose branches share one line has none.",
        "",
        "## Outcomes no profile reached",
        "",
    ]
    for cls in CLASSES:
        group = [(g, o, why) for c, g, o, why in unreached if c == cls]
        if not group:
            continue
        lines += [f"### {cls} ({len(group)})", "", "| site | outcome | condition | why (read from the code) |",
                  "|---|---|---|---|"]
        for g, o, why in sorted(group, key=lambda t: (t[0]["file"], t[0]["line"])):
            cond = g["condition"].replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{g['file']}:{g['line']}` | {o['label'].replace('|', '/')} (line {o['first']}) | `{cond}` "
                         f"| {(why or '').replace('|', '/')} |")
        lines.append("")
    if stale:
        lines += ["### stale explanations (re-read the site)", "",
                  "These `EXPLAINED` entries name an outcome some profile now reaches, or one that no longer exists:", ""]
        lines += [f"- `{f}:{line}` {label}" for f, line, label in stale]
        lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {measurable} measurable outcomes, {reached_any} reached, {len(unreached)} unreached "
          f"({dict(by_class)})")


def main() -> None:
    """Command-line entry: find the gates, run every reachable profile under coverage, write the report.

    Raises:
        subprocess.CalledProcessError: find_gates.cs or the profile table could not be run.
        SystemExit: The Oracle build is missing, or the coverage collector is (see `coverage_adapter_dir`).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--framework", default="net10.0")
    ap.add_argument("--configuration", default="Release")
    ap.add_argument("--parallel", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 4)))
    ap.add_argument("--profiles", default="", help="comma list; default: every profile this host can reach")
    ap.add_argument("--filter", default=DEFAULT_FILTER)
    ap.add_argument("--work", default=str(REPO / "test" / "NumSharp.Tests.Oracle" / "bin" / "cpu-path-reach"))
    ap.add_argument("--reuse", action="store_true", help="reuse gates.json and coverage files from --work")
    ap.add_argument("--out", default=str(ORACLE / "Fuzz" / "Cpu" / "REACH.md"))
    ap.add_argument("--bin", default="", help="the build output to replay (default: the Oracle project's "
                                              "bin/<configuration>/<framework>); its framework must be --framework")
    a = ap.parse_args()

    # The private-output form must still be the framework the report names (the line coverage and the profile table
    # are per runtime), so --bin only replaces the directory, never the --framework label. Absolute, because every
    # profile's `dotnet test` runs with its own work folder as the current directory.
    bin_dir = pathlib.Path(a.bin).resolve() if a.bin else ORACLE / "bin" / a.configuration / a.framework
    dll = bin_dir / "NumSharp.Tests.Oracle.dll"
    if not dll.is_file():
        raise SystemExit(f"no Oracle build at {dll}: build it first (see the usage notes)")
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)

    gates_path = work / "gates.json"
    if not (a.reuse and gates_path.exists()):
        subprocess.run(["dotnet", "run", str(REPO / "tools" / "cpu-path-reach" / "find_gates.cs"), "--",
                        str(CORE), str(gates_path)], check=True)
    gates = json.loads(gates_path.read_text(encoding="utf-8"))

    table = profiles(dll)
    host = next((p["name"] for p in table if p["current"]), "(no profile)")
    chosen = [p for p in table if p["reachable"] or p["current"]]
    if a.profiles:
        wanted = set(a.profiles.split(","))
        chosen = [p for p in chosen if p["name"] in wanted]

    runs_path = work / "runs.json"
    if a.reuse and runs_path.exists():
        runs = json.loads(runs_path.read_text(encoding="utf-8"))
    else:
        adapter = coverage_adapter_dir()
        with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
            runs = list(pool.map(lambda p: run_profile(p, dll, work, adapter, a.filter), chosen))
        runs_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    for r in runs:
        print(f"{r['name']:13s} exit {r['exit']} {r['seconds']:5d} s  {r['summary']}")

    known: dict[str, set[int]] = {}
    hits = {r["name"]: hit_lines(r["coverage"], known) for r in runs if r["coverage"]}
    unreachable = [p["name"] for p in table if not (p["reachable"] or p["current"])]
    report(gates, runs, hits, known, pathlib.Path(a.out),
           f"{host} (.NET {a.framework}); not reachable here: {', '.join(unreachable) or 'none'}")


if __name__ == "__main__":
    main()
