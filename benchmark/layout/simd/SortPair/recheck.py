"""Alternate the Windows cases that lost in both initial and longer paired runs."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_c import audit, cases, generate, np, prepare
from summarize_project_a import check, table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binaries", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--cpus", type=int, nargs=2, required=True)
    cli.add_argument("--tag", default="c6")
    args = cli.parse_args()
    audit.pin(args.cpus)
    check(np.__version__ == "2.5.4", np.__version__)
    root = args.binaries.resolve()
    rows = []
    for net, suite, i in ((10, "grid", 169), (10, "dense", 27), (8, "broad", 74),
                          (8, "broad", 99), (10, "broad", 77)):
        c = list(cases(suite))[i]
        report = "broad-parity.csv" if suite == "broad" else "parity.csv"
        with (args.report / report).open() as stream:
            record, = [r for r in csv.DictReader(stream) if r["host"] == "windows" and
                       r["net"] == str(net) and r["suite"] == suite and int(r["id"]) == i]
        check(record["verdict"] in ("ulp", "exact") and record["changed"] == "0", record)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            req, before, _, _, _ = prepare(c, path, lambda *xs: generate(c, *xs))
            check(before["hash"] == record["input_sha256"], record)
            (path / "case.json").write_text(json.dumps(req))
            runner = Path(__file__).resolve().parent / "bin" / "Release" / f"net{net}.0" / "SortPair.dll"
            builds = [root / name / str(net) / "SimdAudit.dll" for name in ("start", args.tag)]
            for reverse in (False, True):
                if reverse:
                    builds.reverse()
                output = subprocess.check_output(["dotnet", runner, "--probe", *builds, record["output_sha256"]],
                                                 cwd=path, text=True)
                batches = list(csv.DictReader(io.StringIO(output)))
                check(len(batches) == 41, output)
                for batch in batches:
                    a, b = float(batch["first_ns"]), float(batch["second_ns"])
                    rows.append(dict(net=net, suite=suite, id=i, function=c.op, dtype=c.dtype, layout=c.layout,
                                     order="BA" if reverse else "AB", round=batch["round"],
                                     before_ns=b if reverse else a, after_ns=a if reverse else b))
    table(args.report / "paired-losses.csv", rows)


if __name__ == "__main__":
    main()
