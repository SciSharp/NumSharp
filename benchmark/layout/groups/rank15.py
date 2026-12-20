"""Recompute the two-host family survey from paired case results (standard library only)."""
import argparse
import csv
from math import sqrt
from pathlib import Path

from rank import group, mean

ROOT = Path(__file__).resolve().parents[3] / "docs/plans"
HOSTS = ("local", "worker2")
LEVELS = ("member", "dtype", "tier")


def summarize(rows, statistic="ratio", ceiling=False):
    """Use the same eligible workloads on both machines. Never rank a single operation."""
    accepted = {"ranked", "ceiling"} if ceiling else {"ranked"}
    eligible = []
    for row in rows:
        if row["status"] not in accepted:
            continue
        item = dict(row)
        for host in HOSTS:
            score = float(row[f"{host}_{statistic}"])
            if not (0 < score < float("inf")):
                raise ValueError(f"Invalid ratio for {row['operation']}")
            item[host] = score
            item[f"{host}_capped"] = min(1., score)
        eligible.append(item)

    result = []
    for name, cases in group(eligible, "group").items():
        members = group(cases, "member")
        if len(members) < 2:
            continue
        slow = {r["member"] for r in cases if min(r[h] for h in HOSTS) < 1}
        summary = dict(group=name, members=len(members), cases=len(cases), exposed=len(slow))
        for suffix in ("", "_capped"):
            for host in HOSTS:
                key = host + suffix
                summary[key] = mean(cases, key, LEVELS)
            summary["joint" + suffix] = sqrt(summary["local" + suffix] * summary["worker2" + suffix])
        for host in HOSTS:
            summary[host + "_slow_cases"] = sum(r[host] < 1 for r in cases)
        result.append(summary)

    for metric in ("joint", *HOSTS):
        for i, row in enumerate(sorted(result, key=lambda r: (r[metric], r["group"])), 1):
            row[metric + "_rank"] = i
    ordered = sorted(result, key=lambda r: (r["joint_capped"], r["group"]))
    priority = 0
    for row in ordered:
        if row["exposed"] >= 2:
            priority += 1
            row["priority"] = priority
        else:
            row["priority"] = None
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=ROOT / "cross-host-15-screen.csv")
    parser.add_argument("--sort", choices=("priority", "joint", *HOSTS), default="priority")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--median", action="store_true")
    parser.add_argument("--include-ceiling", action="store_true")
    args = parser.parse_args()
    with args.file.open(encoding="utf-8", newline="") as stream:
        rows = summarize(csv.DictReader(stream), "median" if args.median else "ratio", args.include_ceiling)
    key = "priority" if args.sort == "priority" else args.sort + "_rank"
    selected = sorted((r for r in rows if r[key] is not None), key=lambda r: r[key])
    print("  #  Group                       Local   Worker2   Joint  Capped  Members   Cases")
    for r in selected[:args.limit]:
        print(f"{r[key]:3d}  {r['group']:25} {r['local']:7.3f} {r['worker2']:9.3f} {r['joint']:7.3f}"
              f" {r['joint_capped']:7.3f} {r['members']:8} {r['cases']:7}")


if __name__ == "__main__":
    main()
