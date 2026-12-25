"""Validate the four Windows sort gaps, two uint16 controls and both baselines."""
import argparse
import csv
from pathlib import Path
from statistics import geometric_mean

from sort_followup import identity, read_timings
from sort_gap_report import EDGE_VERDICTS, PROXIES, SUITES, best, load, match, save, scores, summarize
from sort_six_report import HOSTS, NETS, SEEDS, repeat_ids, review_ids


PRIOR = Path(__file__).resolve().parents[3] / "docs/plans/journey5-sort1m/controls.csv"
IDS = {"grid": {131}, "values": {84}, "rows": {59, 66, 100, 166}}
WORDS = {59, 66}


def historical():
    with PRIOR.open(encoding="utf-8") as f:
        records = {(r["host"], r["net"], r["suite"], int(r["id"])): r for r in csv.DictReader(f)
                   if r["reference"] == "native"}
    gaps = {k for k, r in records.items() if k[0] == "windows" and float(r["after"]) < 1}
    if gaps != {("windows", "8", "rows", 166), ("windows", "8", "values", 84),
                ("windows", "10", "grid", 131), ("windows", "10", "rows", 100)}:
        raise ValueError("Changed historical control set")
    return records, gaps


def check_matrix(root, host, tf, extra):
    modes = ["stock", "baseline", "scalar"]
    if host == "windows":
        modes.append("narrow")
    prefix = f"verified-{tf}"
    load(root, prefix + "-parity", "edges", 3446, modes, EDGE_VERDICTS)
    for suite, count in (("short", 1024), ("lines", 354), ("buckets", 336), ("intervals", 280),
                         ("limits", 1297), ("partitions", 456)):
        load(root, prefix + "-parity", suite, count, modes)
    for suite, count in SUITES.items():
        parity = load(root, prefix + "-parity", suite, count, modes)
        grid = read_timings(root, prefix + "-all", suite, range(count), 11)
        if len({r["dtype"] for r in grid.values()}) != 15:
            raise ValueError(f"Missing dtypes in {suite}")
        repeats = read_timings(root, prefix + "-extra", suite, extra[suite], 19) if extra[suite] else {}
        for i, case in sorted(grid.items()):
            match(case, parity[i])
            row = dict(**identity(host, tf, suite, case), **scores(case),
                       reference="proxy" if case["dtype"] in PROXIES else "native",
                       repeat_after="", repeat_gain="")
            if i in repeats:
                match(case, repeats[i])
                ab = scores(repeats[i])
                row.update(repeat_after=ab["after"], repeat_gain=ab["gain"])
            yield row


def measure(root, host, tf, prior, gaps, runs, anchors):
    for suite, ids in IDS.items():
        pre = read_timings(root, f"base-{tf}-pre", suite, ids, 23, ("stock",))
        primary = {phase: read_timings(root, f"verified-{tf}-{phase}", suite, ids, 31)
                   for phase in ("focus", "confirm")}
        seeds = {seed: read_timings(root, f"verified-{tf}-seed{seed}", suite, ids, 17) for seed in SEEDS}
        for i in sorted(ids):
            original = pre[i]
            tag = identity(host, tf, suite, original)
            key = host, tf, suite, i
            old = prior[key]
            if any(old[k] != str(v) for k, v in tag.items()):
                raise ValueError(f"Changed identity {tag}")
            is_word = suite == "rows" and i in WORDS
            group = "uint16" if is_word else "gap" if key in gaps else "mirror"
            pair = []
            for phase, records in primary.items():
                match(original, records[i])
                ab = scores(records[i])
                pair.append(ab)
                runs.append(dict(**tag, group=group, run=phase, **ab))
            hashes = {original["hash"]}
            for seed, records in seeds.items():
                case = records[i]
                if case["seed"] != seed or case["hash"] in hashes:
                    raise ValueError(f"Repeated seed or input in {tag}")
                hashes.add(case["hash"])
                runs.append(dict(**identity(host, tf, suite, case), group=group, run=f"seed{seed}", **scores(case)))
            summary = {k: geometric_mean(r[k] for r in pair) for k in pair[0]}
            yield dict(**tag, group=group, previous=old["after"], pre=best(original, "np") / best(original, "stock"),
                       **summary, focus=pair[0]["after"], confirm=pair[1]["after"],
                       ahead=sum(r["after"] >= 1 for r in pair), faster=sum(r["gain"] > 1 for r in pair))
        if suite == "rows":
            for build, phase in (("base", "old"), ("verified", "anchor")):
                records = read_timings(root, f"{build}-{tf}-{phase}", suite, WORDS, 31)
                for i, case in sorted(records.items()):
                    match(pre[i], case)
                    anchors.append(dict(**identity(host, tf, suite, case), build=build, **scores(case)))


def pairs(folder, host, controls):
    for tf in NETS:
        if host == "windows":
            phases = {"focus": IDS, **{f"seed{s}": {"rows": {166}} for s in SEEDS},
                      "anchor": {"rows": WORDS}, "old": {"rows": WORDS}}
        else:
            phases = {"target": IDS, "control": review_ids(host, controls)}
            # The NumPy proxies stay separate from the native review.
            proxies = {}
            for r in controls:
                if (r["host"] == host and r["net"] == tf and r["reference"] == "proxy"
                        and r["repeat_gain"] != "" and max(r["gain"], r["repeat_gain"]) < .90):
                    proxies.setdefault(r["suite"], set()).add(r["id"])
            if proxies:
                phases["proxy"] = proxies
        for phase, suites in phases.items():
            for suite, ids in suites.items():
                for i in sorted(ids):
                    row = dict(host=host, net=tf, run=phase, suite=suite, id=i)
                    for order in ("AB", "BA"):
                        path = folder / f"{tf}-{phase}-{suite}-{i}-{order}.csv"
                        with path.open(encoding="utf-8") as f:
                            samples = list(csv.DictReader(f))
                        if [int(r["round"]) for r in samples] != list(range(41)):
                            raise ValueError(f"Incomplete paired run {path}")
                        a, b = (min(float(r[k]) for r in samples) for k in ("first_ns", "second_ns"))
                        before, after = (a, b) if order == "AB" else (b, a)
                        row[order + "_before_us"] = before / 1000
                        row[order + "_after_us"] = after / 1000
                        row[order + "_gain"] = before / after
                    yield row


def repeat_seeds(root, runs):
    """Check the three alternate transposed inputs again in longer local runs."""
    for tf in NETS:
        for seed in SEEDS:
            name = f"verified-{tf}-seed{seed}"
            first = read_timings(root, name, "rows", IDS["rows"], 17)[166]
            second = read_timings(root, f"verified-{tf}-check{seed}", "rows", {166}, 41)[166]
            match(first, second)
            runs.append(dict(**identity("windows", tf, "rows", second), group="recheck",
                             run=f"check{seed}", **scores(second)))


def write_ids(folder, name, ids):
    for suite, selected in ids.items():
        if selected:
            print(name, suite, len(selected))
            path = folder / f"{name}-{suite}.txt"
            path.write_text(" ".join(map(str, sorted(selected))) + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", choices=HOSTS, help="Choose repeats after the control matrix")
    mode.add_argument("--review", choices=HOSTS, help="Choose longer checks after the repeats")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    prior, gaps = historical()
    targets, runs, anchors, controls, dtypes, review = [], [], [], [], [], []
    for host in HOSTS:
        if (args.select or args.review) and host != (args.select or args.review):
            continue
        root = (args.root if host == "windows" else args.root / "worker") / "results"
        extra = repeat_ids(root, IDS)
        if args.select:
            write_ids(args.output, "extra", extra)
            return
        for tf in NETS:
            current = list(check_matrix(root, host, tf, extra))
            controls.extend(current)
            targets.extend(measure(root, host, tf, prior, gaps, runs, anchors))
            for dtype in sorted({r["dtype"] for r in current}):
                tag = dict(host=host, net=tf, dtype=dtype, reference="proxy" if dtype in PROXIES else "native")
                dtypes.append(summarize(tag, [r for r in current if r["dtype"] == dtype]))
        selected = review_ids(host, controls)
        if args.review:
            write_ids(args.output, "review", selected)
            return
        for tf in NETS:
            for suite, ids in sorted(selected.items()):
                grid = read_timings(root, f"verified-{tf}-all", suite, range(SUITES[suite]), 11)
                for phase in ("review", "reverse"):
                    records = read_timings(root, f"verified-{tf}-{phase}", suite, ids, 31)
                    for i, case in sorted(records.items()):
                        match(grid[i], case)
                        review.append(dict(**identity(host, tf, suite, case), run=phase, **scores(case)))
    repeat_seeds(args.root / "results", runs)
    paired = list(pairs(args.root / "pair", "windows", controls))
    paired.extend(pairs(args.root / "worker" / "pairs", "worker1", controls))
    tables = {"targets": targets, "runs": runs, "anchors": anchors, "controls": controls, "dtypes": dtypes,
              "paired": paired}
    if [len(v) for v in tables.values()] != [24, 126, 16, 2640, 60, 60]:
        raise ValueError("Incomplete replay")
    if review:
        tables["review"] = review
    for name, rows in tables.items():
        save(args.output, name, rows)
    for group in ("gap", "uint16", "mirror"):
        print(summarize({"group": group}, [r for r in targets if r["group"] == group]))


if __name__ == "__main__":
    main()
