"""Reproduce a unary group score using its original workloads and weighting."""
import argparse
import csv
from math import isfinite
from pathlib import Path

from rank import mean
from rank15 import HOSTS, LEVELS
from survey_data import ROOT, open_table


def read(path):
    with open_table(path) as stream:
        return list(csv.DictReader(stream))


def summarize_unary(rows, screen, family, members, ranked_count):
    # The original unary survey uses four dtypes and three sizes per operation.
    count = 12 * len(members)
    workloads = {r["pair"]: r for r in screen if r["group"] == family}
    ranked = {k for k, r in workloads.items() if r["status"] == "ranked"}
    if (len(workloads) != count or len(ranked) != ranked_count or
            {r["member"] for r in workloads.values()} != set(members)):
        raise ValueError(f"Expected {ranked_count} ranked and {count} total workloads for {family}")
    hashes = {}
    for host in HOSTS:
        for runtime in ("8", "10"):
            cases = {}
            for r in rows:
                if r["host"] != host or r["runtime"] != runtime or r["profile"] != "official":
                    continue
                key = f"np.{r['operation']}|{r['dtype']}|{r['shape']}"
                if key not in workloads or key in cases or r["baseline"] != "identical" or r["numpy_254"] not in ("exact", "ulp"):
                    raise ValueError(f"Duplicate or failed comparison for {host} .NET {runtime} {key}")
                if min(int(r[k]) for k in ("clean_forward", "clean_reverse")) < 3:
                    raise ValueError(f"Too few retained rounds for {key}")
                if hashes.setdefault(key, r["input_hash"]) != r["input_hash"]:
                    raise ValueError(f"Input changed for {key}")
                times = [float(r[k]) for k in ("before_ns", "after_ns", "numpy_ns")]
                if not all(isfinite(t) and t > 0 for t in times):
                    raise ValueError(f"Invalid timing for {key}")
                before, after, numpy = times
                cases[key] = dict(workloads[key], before=numpy / before, after=numpy / after, gain=before / after)
            if cases.keys() != workloads.keys():
                raise ValueError(f"Incomplete population on {host} .NET {runtime}")
            for label, keys in (("ranked", ranked), ("all", workloads.keys())):
                for op in (*members, "total"):
                    group = [cases[k] for k in sorted(keys) if op == "total" or cases[k]["member"] == op]
                    yield (host, runtime, label, op, len(group),
                           *(mean(group, metric, LEVELS) for metric in ("before", "after", "gain")))


def run(summarize, ledger, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--file", type=Path, default=ROOT / ledger)
    parser.add_argument("--screen", type=Path, default=ROOT / "journey5-refresh-15-screen.csv")
    args = parser.parse_args()
    print("host      .NET  group    member    n   NPY/NS before    after     gain")
    for h, v, name, op, n, before, after, gain in summarize(read(args.file), read(args.screen)):
        print(f"{h:8} {v:>5}  {name:8} {op:7} {n:3d} {before:14.3f} {after:8.3f} {gain:8.3f}")
