"""Recompute group rankings from the case CSVs. Requires only the standard library."""
import argparse
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[3] / "docs/plans"
HOSTS = ("local", "worker2")


def group(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[key]].append(row)
    return buckets


def mean(rows, metric, levels):
    if not levels:
        return geometric_mean(float(row[metric]) for row in rows)
    return geometric_mean(mean(items, metric, levels[1:]) for items in group(rows, levels[0]).values())


def rank(rows, statistic="ratio", levels=("member", "dtype", "tier")):
    # Equal weights at each level, averaging multiple spellings / variants last.
    result = []
    for name, family in group(rows, "group").items():
        members = group(family, "member")
        if len(members) < 2:
            continue
        local, remote = [mean(family, f"{host}_{statistic}", levels) for host in HOSTS]
        result.append((sqrt(local * remote), name, local, remote, len(members), len(family)))
    return sorted(result)


def load(name):
    with (ROOT / f"cross-host-{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def matrix(screen, rows, statistic, limit):
    """For each leading family, keep the same operation/dtype pairs in every applicable column."""
    layouts = ("C", "F", "step", "reverse", "row", "column", "scalar-broadcast")
    print("| Group | Pairs | C | F | Step 2 | Reverse | Row broadcast | Column broadcast | Scalar broadcast |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, name, *_ in rank(screen, statistic)[:limit]:
        members = [r for r in rows if r["group"] == name]
        if not members:
            continue
        by_layout = group(members, "layout")
        pairs = [{(r["member"], r["dtype"]) for r in by_layout[col]} for col in layouts if col in by_layout]
        common = set.intersection(*pairs)
        if not common:
            continue
        cells = []
        for col in layouts:
            subset = [r for r in by_layout[col] if (r["member"], r["dtype"]) in common]
            scores = [mean(subset, f"{host}_{statistic}", ("member", "dtype")) for host in HOSTS] if subset else []
            cells.append(" / ".join(f"{s:.2f}" for s in scores) or "—")
        print(f"| {name} | {len(common)} | " + " | ".join(cells) + " |")


def progress(include_ceiling, limit):
    """Compare both builds on the same eligible cases from the ten original groups."""
    eligible = {"valid", "ceiling"} if include_ceiling else {"valid"}
    rows = [r for r in load("kernel-resurvey") if all(r[f"{h}_status"] in eligible for h in HOSTS)]
    if not rows:
        raise ValueError("No eligible cases for the replay")
    print("Group                   Cases   Local old    new   gain   Worker2 old    new   gain")
    for _, name, _, _, _, count in rank(rows, "baseline_ratio")[:limit]:
        subset = [r for r in rows if r["group"] == name]
        columns = []
        for host in HOSTS:
            old, new, gain = (mean(subset, f"{host}_{metric}", ("member", "dtype", "tier"))
                              for metric in ("baseline_ratio", "ratio", "gain"))
            columns.append(f"{old:7.3f} {new:6.3f} {gain:6.3f}")
        print(f"{name:23} {count:5d}     " + "       ".join(columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=("both", *HOSTS), default="both")
    parser.add_argument("--median", action="store_true", help="use ratios of median times")
    parser.add_argument("--include-ceiling", action="store_true", help="diagnostic, include ratios above 20")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--matrix", action="store_true", help="print matched local / worker2 layout ratios")
    layout.add_argument("--layout", help="rank one separately measured layout, for example step")
    layout.add_argument("--progress", action="store_true", help="compare both builds on matched group cases")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.progress:
        if args.host != "both" or args.median:
            parser.error("--progress shows both hosts and uses the best retained times")
        return progress(args.include_ceiling, args.limit)
    accepted = {"ranked", "ceiling"} if args.include_ceiling else {"ranked"}
    statistic = "median" if args.median else "ratio"
    screen = [r for r in load("screen") if r["status"] in accepted]
    if args.matrix or args.layout:
        layouts = [r for r in load("layouts") if r["status"] in accepted and r["profile"] == "layout"]
        if args.matrix:
            return matrix(screen, layouts, statistic, args.limit)
        scores = rank([r for r in layouts if r["layout"] == args.layout], statistic, ("member", "dtype"))
    else:
        scores = rank(screen, statistic)
    if not scores:
        parser.error("no eligible groups")
    key = {"both": 0, "local": 2, "worker2": 3}[args.host]
    print("Group                       Local   Worker2  Joint   Members   Cases")
    for score, name, local, remote, members, count in sorted(scores, key=lambda s: s[key])[:args.limit]:
        print(f"{name:26} {local:6.3f}  {remote:7.3f} {score:6.3f}    {members:4d}   {count:5d}")


if __name__ == "__main__":
    main()
