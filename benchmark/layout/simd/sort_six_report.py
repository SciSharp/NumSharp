"""Replay the six native control losses and the two 10M floating inputs."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean

from sort_followup import identity, read_timings
from sort_gap_report import EDGE_VERDICTS, PROXIES, SUITES, best, load, match, save, scores, summarize


PRIOR = Path(__file__).resolve().parents[3] / "docs/plans/journey5-sort23/controls.csv"
HOSTS = ("windows", "worker1")
NETS = ("8", "10")
SEEDS = (7, 73, 2026)


def historical():
    with PRIOR.open(encoding="utf-8") as source:
        items = {}
        for r in csv.DictReader(source):
            if r["reference"] != "native":
                continue
            if r["suite"] == "large":
                if r["dtype"] not in ("float32", "float64"):
                    continue
            elif float(r["after"]) >= 1:
                continue
            items[r["host"], r["net"], r["suite"], int(r["id"])] = r
    ids = defaultdict(set)
    for host, net, suite, i in items:
        ids[suite].add(i)
    if len(items) != 14 or ids != {"dense": {101}, "values": {48, 100}, "rows": {27, 72}, "large": {10, 11}}:
        raise ValueError("The fixed historical observations have changed")
    return items, ids


def repeat_ids(root, ids):
    extra = {s: set() for s in SUITES}
    for tf in NETS:
        for suite, count in SUITES.items():
            sample = read_timings(root, f"verified-{tf}-all", suite, range(count), 11)
            for i, case in sample.items():
                ab = scores(case)
                if i not in ids.get(suite, ()) and (ab["gain"] < 0.90 or
                                                   (case["dtype"] not in PROXIES and ab["after"] < 1)):
                    extra[suite].add(i)
    return extra


def validate(root, host, tf, prior, ids, extra, targets, runs, controls):
    modes = ["stock", "baseline", "scalar"]
    if host == "windows":
        modes.append("narrow")
    prefix = f"verified-{tf}"
    load(root, prefix + "-parity", "edges", 3446, modes, EDGE_VERDICTS)
    for suite, count in (("buckets", 336), ("intervals", 280), ("limits", 1297), ("partitions", 456)):
        load(root, prefix + "-parity", suite, count, modes)
    for suite, count in SUITES.items():
        parity = load(root, prefix + "-parity", suite, count, modes)
        grid = read_timings(root, prefix + "-all", suite, range(count), 11)
        if len({v["dtype"] for v in grid.values()}) != 15:
            raise ValueError("Missing dtype")
        repeat = read_timings(root, prefix + "-extra", suite, extra[suite], 19) if extra[suite] else {}
        for i, case in sorted(grid.items()):
            match(case, parity[i])
            row = dict(**identity(host, tf, suite, case), **scores(case),
                       reference="proxy" if case["dtype"] in PROXIES else "native",
                       repeat_after="", repeat_gain="")
            if i in repeat:
                match(case, repeat[i])
                check = scores(repeat[i])
                row.update(repeat_after=check["after"], repeat_gain=check["gain"])
            controls.append(row)
    for suite, selected in sorted(ids.items()):
        large = suite == "large"
        original = read_timings(root, f"base-{tf}-pre", suite, selected, 5 if large else 17, ("stock",))
        for phase in ("focus", "confirm"):
            records = read_timings(root, prefix + "-" + phase, suite, selected, 7 if large else 23)
            for i, case in sorted(records.items()):
                match(case, original[i])
                tag = identity(host, tf, suite, case)
                old = prior.get((host, tf, suite, i))
                if old and any(old[k] != str(v) for k, v in tag.items()):
                    raise ValueError(f"Historical identity changed for {tag}")
                group = "10M" if large else "gap" if old else "mirror"
                runs.append(dict(**tag, group=group, run=phase, **scores(case)))
        for seed in ((7,) if large else SEEDS):
            current = read_timings(root, prefix + f"-seed{seed}", suite, selected, 7 if large else 17)
            for i, case in sorted(current.items()):
                if case["seed"] != seed or case["hash"] == original[i]["hash"]:
                    raise ValueError("Alternate seed was ineffective")
                group = "10M" if large else "gap" if (host, tf, suite, i) in prior else "mirror"
                runs.append(dict(**identity(host, tf, suite, case), group=group, run=f"seed{seed}", **scores(case)))
        for i in sorted(selected):
            case = original[i]
            tag = identity(host, tf, suite, case)
            reference = prior.get((host, tf, suite, i))
            pair = [r for r in runs if r["run"] in ("focus", "confirm") and all(r[k] == v for k, v in tag.items())]
            if len(pair) != 2:
                raise ValueError("Expected two independent runs")
            summary = {k: geometric_mean(r[k] for r in pair)
                       for k in ("numpy_us", "old_us", "new_us", "before", "after", "gain")}
            targets.append(dict(**tag, group=pair[0]["group"], previous=reference["after"] if reference else "",
                                pre=best(case, "np") / best(case, "stock"), **summary,
                                focus=pair[0]["after"], confirm=pair[1]["after"],
                                ahead=sum(r["after"] >= 1 for r in pair),
                                faster=sum(r["gain"] > 1 for r in pair)))

def longer_review(root, host, controls):
    # Keep both longer, reversed-order measurements for each host's controls
    # that were below NumPy in either pass or lost over 10% in both.
    ids = defaultdict(set)
    for r in controls:
        if r["host"] == host and r["reference"] == "native" and r["repeat_gain"] != "":
            if (r["gain"] < .90 and r["repeat_gain"] < .90) or r["after"] < 1 or r["repeat_after"] < 1:
                ids[r["suite"]].add(r["id"])
    rows = []
    for tf in NETS:
        for suite, selected in sorted(ids.items()):
            grid = read_timings(root, f"verified-{tf}-all", suite, range(SUITES[suite]), 11)
            for phase in ("review", "reverse"):
                records = read_timings(root, f"verified-{tf}-{phase}", suite, selected, 31)
                for i, case in sorted(records.items()):
                    match(grid[i], case)
                    rows.append(dict(**identity(host, tf, suite, case), run=phase, **scores(case)))
    if host == "worker1":
        # The unaligned uint32 control was still slower on .NET 8 in both
        # long repeats. Isolate the same input on two different CPU pairs.
        grid = read_timings(root, "verified-8-all", "grid", range(SUITES["grid"]), 11)
        for phase in ("isolated", "alternate"):
            case = read_timings(root, f"verified-8-{phase}", "grid", {87}, 41)[87]
            match(grid[87], case)
            rows.append(dict(**identity(host, "8", "grid", case), run=phase, **scores(case)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted evidence directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--select", choices=HOSTS, help="Prepare repeat IDs for one host")
    args = parser.parse_args()
    prior, ids = historical()
    targets, runs, controls, dtypes, review = [], [], [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for host in HOSTS:
        if args.select and host != args.select:
            continue
        folder = args.root if host == "windows" else args.root / "worker"
        root = folder / "results"
        extra = repeat_ids(root, ids)
        if args.select:
            for suite, selected in extra.items():
                print(host, suite, len(selected))
                path = args.output / f"extra-{suite}.txt"
                path.write_text(" ".join(map(str, sorted(selected))) + "\n", encoding="ascii")
            return
        for tf in NETS:
            validate(root, host, tf, prior, ids, extra, targets, runs, controls)
            current = [r for r in controls if (r["host"], r["net"]) == (host, tf)]
            for dtype in sorted({r["dtype"] for r in current}):
                group = dict(host=host, net=tf, dtype=dtype, reference="proxy" if dtype in PROXIES else "native")
                dtypes.append(summarize(group, [r for r in current if r["dtype"] == dtype]))
        review.extend(longer_review(root, host, controls))
    if len(targets) != 28 or len(runs) != 124 or len(controls) != 2640 or len(dtypes) != 60:
        raise ValueError("Incomplete replay")
    for group in ("gap", "10M", "mirror"):
        selected = [r for r in targets if r["group"] == group]
        print(summarize({"group": group}, selected))
    save(args.output, "targets", sorted(targets, key=lambda r: (r["group"], r["host"], r["net"], r["id"])))
    save(args.output, "runs", runs)
    save(args.output, "controls", controls)
    save(args.output, "dtypes", dtypes)
    save(args.output, "review", review)


if __name__ == "__main__":
    main()
