"""Run the Windows x64 OpenBLAS oracle. Every selected test must report Passed."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[2]
OPENBLAS = ROOT / "src" / "NumSharp.Interop.OpenBLAS"
PROJECT = ROOT / "test" / "NumSharp.Tests.Oracle" / "NumSharp.Tests.Oracle.csproj"
TESTS = {
    "FuzzCorpusTests": (
        "MatmulParity", "LinalgParity", "PolyalgebraParity", "PolygaussParity",
        "PolyinterpParity", "PolyfitParity", "PolyclassParity", "PolyrootsParity",
        "RandomApiMultivariateNormal", "BlasBackendDelta",
    ),
    "UndisposedIntermediateTests": (
        "Corpus_BackendOps_LeaveNoUndisposedIntermediates",
        "Corpus_BackendOps_LeaveTheCallersArraysIntact",
    ),
}


def native_library():
    manifest = json.loads((OPENBLAS / "tools" / "openblas-manifest.json").read_text(encoding="utf-8"))
    asset = manifest["runtimes"]["win-x64"]
    library = OPENBLAS / "runtimes" / "win-x64" / "native" / asset["file"]
    if library.is_file():
        with library.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == asset["sha256"]:
                return library
    raise SystemExit(f"{library} is missing or differs from the manifest. "
                     "Run python src/NumSharp.Interop.OpenBLAS/tools/fetch_openblas.py first.")


def verify_results(report, expected):
    if not report.is_file():
        raise SystemExit(f"No test report was written to {report}.")
    results = ElementTree.parse(report).findall(".//{*}UnitTestResult")
    passed = {result.attrib["testName"] for result in results if result.attrib.get("outcome") == "Passed"}
    if len(results) == len(expected) and passed == expected:
        return
    for result in results:
        if result.attrib.get("outcome") != "Passed":
            reason = result.findtext("{*}Output/{*}ErrorInfo/{*}Message", default="")
            print(f"{result.attrib['testName']}: {result.attrib.get('outcome')} {reason}", file=sys.stderr)
    missing = ", ".join(sorted(expected - passed))
    raise SystemExit(f"{report.name}: expected exactly {len(expected)} passing native Oracle tests. "
                     f"Missing passes: {missing or 'none'}. Reported {len(results)} results.")


def main():
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("The committed OpenBLAS parity corpora require Windows x64.")
    library = native_library()
    env = dict(os.environ, NUMSHARP_OPENBLAS_LIBRARY=str(library),
               NUMSHARP_OPENBLAS_BUNDLE_AUTOINSTALL="0", NUMSHARP_OPENBLAS_ORACLE_PIN_CORE="1")
    env.pop("OPENBLAS_CORETYPE", None)
    test_filter = "|".join(f"FullyQualifiedName=NumSharp.Tests.Fuzz.{owner}.{name}"
                           for owner, names in TESTS.items() for name in names)
    expected = {name for names in TESTS.values() for name in names}
    results = PROJECT.parent / "TestResults" / "OpenBlasOracle"
    results.mkdir(parents=True, exist_ok=True)
    results = Path(tempfile.mkdtemp(dir=results))
    for framework in ("net8.0", "net10.0"):
        report = results / f"{framework}.trx"
        subprocess.run([
            "dotnet", "test", str(PROJECT), "--configuration", "Release", "--framework", framework,
            "--filter", test_filter, "--logger", f"trx;LogFileName={report.name}",
            "--results-directory", str(results), "--", "MSTest.Parallelize.Workers=1",
        ], env=env, check=True)
        verify_results(report, expected)


if __name__ == "__main__":
    main()
