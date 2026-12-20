"""Reproduce the Hyperbolic group results from the paired per-case ledger."""
import argparse
import csv
from pathlib import Path

from rank import mean
from rank15 import HOSTS, LEVELS, ROOT


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, screen):
    workloads = {r["pair"]: r for r in screen if r["group"] == "Hyperbolic"}
    ranked = {k for k, r in workloads.items() if r["status"] == "ranked"}
    if len(workloads) != 36 or len(ranked) != 26:
        raise ValueError("The group must use the frozen 26 ranked and 36 total workloads")
    hashes = {}
    for host in HOSTS:
        for runtime in ("8", "10"):
            cases = {}
            for r in rows:
                if r["host"] != host or r["runtime"] != runtime or r["profile"] != "official":
                    continue
                key = f"np.{r['operation']}|{r['dtype']}|{r['shape']}"
                if key in cases or r["baseline"] != "identical" or r["numpy_254"] not in ("exact", "ulp"):
                    raise ValueError(f"Duplicate or failed comparison for {host} .NET {runtime} {key}")
                if min(int(r[k]) for k in ("clean_forward", "clean_reverse")) < 3:
                    raise ValueError(f"Too few retained rounds for {key}")
                if hashes.setdefault(key, r["input_hash"]) != r["input_hash"]:
                    raise ValueError(f"Input changed for {key}")
                times = [float(r[k]) for k in ("before_ns", "after_ns", "numpy_ns")]
                if not all(t > 0 for t in times):
                    raise ValueError(f"Invalid timing for {key}")
                before, after, numpy = times
                cases[key] = dict(workloads[key], before=numpy / before, after=numpy / after, gain=before / after)
            if cases.keys() != workloads.keys():
                raise ValueError(f"Incomplete population on {host} .NET {runtime}")
            for label, keys in (("ranked", ranked), ("all", workloads.keys())):
                for op in ("sinh", "cosh", "tanh", "total"):
                    group = [cases[k] for k in sorted(keys) if op == "total" or cases[k]["member"] == op]
                    yield (host, runtime, label, op, len(group),
                           *(mean(group, metric, LEVELS) for metric in ("before", "after", "gain")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=ROOT / "hyperbolic-journey5-cases.csv")
    parser.add_argument("--screen", type=Path, default=ROOT / "journey5-refresh-15-screen.csv")
    args = parser.parse_args()
    print("host      .NET  group    member    n   NPY/NS before    after     gain")
    for h, v, name, op, n, before, after, gain in summarize(read(args.file), read(args.screen)):
        print(f"{h:8} {v:>5}  {name:8} {op:7} {n:3d} {before:14.3f} {after:8.3f} {gain:8.3f}")
