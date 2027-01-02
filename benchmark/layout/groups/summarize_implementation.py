"""Summarize paired, correctness-checked workloads without overweighting a densely sampled operation."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

HOSTS = ("windows", "worker2")
METRICS = ("old_npy_ns", "new_npy_ns", "gain", "median_gain", "forward_gain", "reverse_gain")
ACCEPT = {"exact", "ulp", "tolerance", "order"}


def summarize(timings, priority):
    """Give each operation equal weight within its group. Keep controls, wins and losses."""
    groups = defaultdict(list)
    seen = set()
    for row in timings:
        if row["wave"] == "again":
            continue
        key = int(row["runtime"]), int(row["id"])
        if key in seen:
            raise ValueError(f"Duplicate primary comparison {key}")
        seen.add(key)
        if any(row[h + "_check"] not in ACCEPT for h in HOSTS):
            continue
        if any(int(row[h + "_rounds"]) < 6 for h in HOSTS):
            raise ValueError(f"Insufficient clean rounds for {key}")
        groups[priority[row["group"]], row["group"], key[0]].append(row)

    for (rank, family, runtime), samples in sorted(groups.items()):
        members = defaultdict(list)
        for sample in samples:
            members[sample["op"]].append(sample)
        result = dict(priority=rank, group=family, runtime=runtime, pairs=len(samples),
                      members=" ".join(sorted(members)))
        for host in HOSTS:
            for field in METRICS:
                column = host + "_" + field
                means = [geometric_mean(float(r[column]) for r in cases) for cases in members.values()]
                result[column] = f"{geometric_mean(means):.9g}"
            gains = [float(r[host + "_gain"]) for r in samples]
            result[host + "_wins"] = sum(g > 1.05 for g in gains)
            result[host + "_losses"] = sum(g < 0.95 for g in gains)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("priorities", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.priorities.open(encoding="utf-8-sig") as src:
        priority = {r["group"]: int(r["priority"]) for r in csv.DictReader(src) if r["priority"]}
    with args.timings.open(encoding="utf-8-sig") as src:
        results = list(summarize(csv.DictReader(src), priority))
    if not results:
        raise ValueError("No comparable workloads")
    with args.output.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
