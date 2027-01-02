"""Alternate 10M float16 angle calls on Windows .NET 10 after validating NumPy bytes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_c import audit, prepare
from project_d import cases, generate, np
from summarize_project_a import check, table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binaries", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--cpus", type=int, nargs=2, required=True)
    cli.add_argument("--tag", default="d8")
    args = cli.parse_args()
    audit.pin(args.cpus)
    check(np.__version__ == "2.5.4", np.__version__)
    root = args.binaries.resolve()
    runner = root / "pair" / "10" / "SortPair.dll"
    rows = []
    for c in cases("large"):
        if c.dtype != "float16":
            continue
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            request, before, _, _, call = prepare(c, path, lambda *xs: generate(c, *xs))
            digest = hashlib.sha256(call().tobytes()).hexdigest().upper()
            (path / "case.json").write_text(json.dumps(request))
            builds = [root / name / "10" / "SimdAudit.dll" for name in ("ref", args.tag)]
            for order in ("AB", "BA"):
                if order == "BA":
                    builds.reverse()
                output = subprocess.check_output(["dotnet", runner, "--probe", *builds, digest],
                                                 text=True, cwd=path)
                batches = list(csv.DictReader(io.StringIO(output)))
                check([int(b["round"]) for b in batches] == list(range(41)), output)
                for b in batches:
                    old, new = float(b["first_ns"]), float(b["second_ns"])
                    if order == "BA":
                        old, new = new, old
                    check(old > 0 and new > 0, b)
                    rows.append(dict(function=c.op, cpus=" ".join(map(str, args.cpus)), order=order,
                                     round=b["round"], before_ns=old, after_ns=new,
                                     input_sha256=before["hash"], output_sha256=digest))
    table(args.out, rows)


if __name__ == "__main__":
    main()
