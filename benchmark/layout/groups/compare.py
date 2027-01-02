"""Compare the same probe cases on two builds of NumSharp on one host."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ACCEPT = {"exact", "ulp", "order", "tolerance"}


def read(paths):
    rows = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                case = json.loads(line)
                index = case["id"]
                if index in rows:
                    raise ValueError(f"Duplicate case {index}. Compare one pass at a time.")
                rows[index] = case
    return rows


def samples(case):
    return [p["cs"]["ns"] / p["cs"]["calls"] for p in case.get("rounds", [])
            if not any(side.get("flags") for side in p.values())]


def allocated(case):
    sizes = [p["cs"]["managed_bytes"] / p["cs"]["calls"] for p in case.get("rounds", [])
             if "managed_bytes" in p["cs"] and not any(side.get("flags") for side in p.values())]
    return statistics.median(sizes) if sizes else ""


def compare(before, after, out):
    if not before or before.keys() != after.keys():
        raise ValueError("Expected the same nonempty set of case numbers in both runs")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["id", "member", "dtype", "layout", "before_check", "after_check",
                     "status", "best_gain", "median_gain", "before_ns", "after_ns",
                     "before_managed_bytes", "after_managed_bytes"])
    failures = 0
    for i, a in sorted(before.items()):
        b = after[i]
        for key in ("op", "profile", "layout", "dtype", "shape", "k", "flags", "strides", "hash", "right", "cpus"):
            if a.get(key) != b.get(key):
                raise ValueError(f"Case {i} differs in {key}")
        row = [i, a["op"], a["dtype"], a["layout"], a["check"], b["check"]]
        x, y = samples(a), samples(b)
        if any(a.get(k) != b.get(k) for k in ("actual", "expected", "output", "check", "digest",
                                              "output_flags", "output_strides", "numpy_error",
                                              "managed_error", "error")):
            status = "review"
        elif a["check"] not in ACCEPT:
            status = "excluded"
        elif "rounds" not in a and "rounds" not in b:
            status = "verified"
        elif min(len(x), len(y)) < 3:
            status = "insufficient"
        else:
            best = min(x) / min(y)
            median = statistics.median(x) / statistics.median(y)
            if min(min(x), min(y)) < 1000:
                status = "floor"
            elif a["dtype"] in ("decimal", "char"):
                status = "proxy"
            elif min(best, median) < 0.95:
                status = "recheck"
            else:
                status = "measured"
            writer.writerow(row + [status, best, median, min(x), min(y), allocated(a), allocated(b)])
            continue
        failures += status in ("review", "insufficient")
        writer.writerow(row + [status, "", "", "", "", "", ""])
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if compare(read(args.before), read(args.after), sys.stdout):
        sys.exit(1)
