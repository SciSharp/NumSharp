"""Run the Windows x64 OpenBLAS oracle. Every selected test must report Passed."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[2]
OPENBLAS_MANIFEST = ROOT / "src" / "NumSharp.Interop.OpenBLAS" / "tools" / "openblas-manifest.json"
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
    manifest = json.loads(OPENBLAS_MANIFEST.read_text(encoding="utf-8"))
    version = manifest["numpy_version"]
    try:
        numpy = distribution("numpy")
    except PackageNotFoundError:
        raise SystemExit(f"{sys.executable} has no NumPy installation. Run this script with the "
                         f"parity environment's Python (NumPy {version}).") from None
    if numpy.version != version:
        raise SystemExit(f"{sys.executable} has NumPy {numpy.version}. "
                         f"The Oracle requires NumPy {version} from the parity environment.")
    libraries = [file for file in (numpy.files or ()) if file.match("numpy.libs/libscipy_openblas64_*.dll")]
    if len(libraries) != 1:
        raise SystemExit(f"Expected one OpenBLAS DLL in NumPy {numpy.version}'s wheel metadata in "
                         f"{sys.executable}. Found {len(libraries)}.")
    library = Path(numpy.locate_file(libraries[0])).resolve()
    if not library.is_file():
        raise SystemExit(f"NumPy's OpenBLAS DLL is missing: {library}")
    with library.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["runtimes"]["win-x64"]["sha256"]:
            raise SystemExit(f"NumPy's OpenBLAS DLL differs from the manifest: {library}")
    return library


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
    print(f"Using NumPy's OpenBLAS from {library}", flush=True)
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
