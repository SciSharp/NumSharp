"""Rebuild the journey5 value-sort report from project_b.py measurements."""
import argparse
from collections import Counter
import csv
import json
import sys
from pathlib import Path
from statistics import geometric_mean as gm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "groups"))
from survey_data import ROOT, open_table


def prior_table(name):
    return open_table(ROOT / name)


SUITES = {"grid": 195, "rows": 210, "dense": 135, "values": 120}
PROXIES = {"char", "decimal"}
EDGE_VERDICTS = {"exact": 3259, "both-raise": 105, "axis-suffix": 60,
                 "stable-zero": 12, "unsupported": 10}


def historical():
    with prior_table("journey5-gap-closure/controls.csv") as stream:
        rows = {(r["host"], r["net"], r["suite"], int(r["id"])): r
                for r in csv.DictReader(stream)
                if r["function"] == "sort" and float(r["after"]) < 1
                and r["confirm_ratio"] and float(r["confirm_ratio"]) < 1}
    if len(rows) != 93:
        raise ValueError("The historical control set has changed")
    return rows


def load(root, prefix, suite, size, modes=("stock", "baseline"), expected=None):
    path = root / f"{prefix}-{suite}.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    result = {r["id"]: r for r in rows}
    if len(result) != size or len(rows) != size:
        raise ValueError(f"{path}: expected {size} unique rows")
    for name in modes:
        counts = Counter(r[name] for r in rows)
        if counts != (expected or {"exact": size}):
            raise ValueError(f"{path} {name}: {counts}")
    return result


def match(a, b):
    for field in ("id", "dtype", "mode", "profile", "layout", "shape", "flags", "strides", "hash", "result"):
        if a[field] != b[field]:
            raise ValueError(f"Case {a['id']} changed {field}")


def best(row, name):
    return min(r[name][2] / r[name][3] for r in row["rounds"]) / 1000


def scores(row):
    numpy, old, new = (best(row, mode) for mode in ("np", "baseline", "stock"))
    return dict(numpy_us=numpy, old_us=old, new_us=new, before=numpy / old, after=numpy / new, gain=old / new)


def controls(here, tag, ids):
    """Recheck potential slowdowns. Take the union of IDs across runtimes, per host."""
    result = {s: set() for s in SUITES}
    for tf in ("8", "10"):
        for suite, size in SUITES.items():
            for i, row in load(here, f"{tag}-{tf}-all", suite, size).items():
                ab = scores(row)
                if i not in ids[suite] and (ab["after"] < 1 or ab["gain"] < 0.90):
                    result[suite].add(i)
    return result


def measurements(root, tag, host, tf, gaps, ids, extra, large):
    windows = host == "windows"
    here = root / ("results" if windows else "worker/results")
    modes = ["stock", "scalar", "baseline"] + (["narrow"] if windows else [])
    prefix = f"{tag}-{tf}"
    load(here, prefix + "-parity", "edges", 3446, modes, EDGE_VERDICTS)
    load(here, prefix + "-parity", "intervals", 280, modes)
    load(here, prefix + "-parity", "limits", 1297, modes)
    for suite, size in {**SUITES, **({"large": 15} if large else {})}.items():
        if suite != "large":
            repeat = load(here, prefix + "-confirm", suite, len(ids[suite]))
            checks = extra[suite]
            other = load(here, prefix + "-extra", suite, len(checks)) if checks else {}
            if set(other) != checks:
                raise ValueError(f"{suite}: wrong control cases")
            repeat.update(other)
            initial = load(here, f"base-{tf}-pre", suite, len(ids[suite]), ["stock"])
            parity = load(here, prefix + "-parity", suite, size, modes)
            if set(repeat) != ids[suite] | checks or set(initial) != ids[suite]:
                raise ValueError(f"{suite}: wrong confirmation cases")
        timed = load(here, prefix + ("-big" if suite == "large" else "-all"), suite, size)
        if set(timed) != set(range(size)) or len({r["dtype"] for r in timed.values()}) != 15:
            raise ValueError(f"{suite}: incomplete suite")
        for i, r in sorted(timed.items()):
            if suite != "large":
                match(parity[i], r)
            prev = gaps.get((host, tf, suite, i))
            if prev and (prev["hash"] != r["hash"] or prev["dtype"] != r["dtype"]
                         or prev["layout"] != r["layout"] or prev["mode"] != r["mode"]
                         or prev["profile"] != r["profile"] or prev["shape"] != "x".join(map(str, r["shape"]))):
                raise ValueError(f"Historical case changed: {host} {tf} {suite} {i}")
            row = dict(host=host, net=tf, suite=suite, id=i, dtype=r["dtype"],
                       reference="proxy" if r["dtype"] in PROXIES else "native",
                       layout=r["layout"], mode=r["mode"], profile=r["profile"],
                       shape="x".join(map(str, r["shape"])), hash=r["hash"],
                       historical=prev["after"] if prev else "", initial="", **scores(r),
                       check="", confirm_before="", confirm_after="", confirm_gain="", outcome="")
            if suite != "large" and i in repeat:
                match(r, repeat[i])
                if i in initial:
                    match(r, initial[i])
                    row["initial"] = best(initial[i], "np") / best(initial[i], "stock")
                check = scores(repeat[i])
                row.update(check="confirm" if i in initial else "extra", confirm_before=check["before"],
                           confirm_after=check["after"], confirm_gain=check["gain"])
                wins = (row["after"] >= 1) + (check["after"] >= 1)
                row["outcome"] = ("below", "mixed", "ahead")[wins]
            yield row


def followups(root, tag, all_rows, large):
    # Keep diagnostic rounds separate. They never replace the main measurements.
    original = {(r["host"], r["net"], r["suite"], r["id"]): r for r in all_rows}
    for host, folder in (("windows", root / "results"), ("worker1", root / "worker/results")):
        for phase in ("third", "fourth", "stress", "repeat"):
            for path in sorted(folder.glob(f"{tag}-*-{phase}-*.jsonl")):
                _, tf, _, suite = path.stem.split("-")
                if suite == "large" and not large:
                    continue
                with path.open(encoding="utf-8") as f:
                    for r in map(json.loads, f):
                        source = original[host, tf, suite, r["id"]]
                        if (source["hash"] != r["hash"] or r["stock"] != "exact" or r["baseline"] != "exact"
                                or source["mode"] != r["mode"] or source["layout"] != r["layout"]):
                            raise ValueError(f"{path}: mismatched diagnostic case")
                        yield dict(host=host, net=tf, suite=suite, id=r["id"], dtype=r["dtype"],
                                   phase=phase, rounds=len(r["rounds"]), **scores(r))


def summarize(group, rows):
    return dict(**group, cases=len(rows), before=gm(r["before"] for r in rows),
                after=gm(r["after"] for r in rows), gain=gm(r["gain"] for r in rows),
                below_before=sum(r["before"] < 1 for r in rows), below_after=sum(r["after"] < 1 for r in rows))


def save(folder, name, rows):
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Directory containing results/ and worker/results/")
    p.add_argument("output", type=Path)
    p.add_argument("--tag", default="verified")
    p.add_argument("--ids-only", action="store_true")
    p.add_argument("--extra-ids", action="store_true", help="Prepare additional per-host controls after both main runs")
    p.add_argument("--without-large", action="store_true")
    args = p.parse_args()
    gaps = historical()
    ids = {s: {i for _, _, name, i in gaps if name == s} for s in SUITES}
    if args.ids_only or args.extra_ids:
        folder = args.root / "ids"
        selected = controls(args.root / "results", args.tag, ids) if args.extra_ids else ids
        name = "extra" if args.extra_ids else "gap"
        folder.mkdir(exist_ok=True, parents=True)
        for s, values in selected.items():
            (folder / f"{name}-{s}.txt").write_text(" ".join(map(str, sorted(values))) + "\n", encoding="utf-8")
        return

    all_rows, types = [], []
    for host in ("windows", "worker1"):
        extra = controls(args.root / ("results" if host == "windows" else "worker/results"), args.tag, ids)
        for tf in ("8", "10"):
            rows = list(measurements(args.root, args.tag, host, tf, gaps, ids, extra, not args.without_large))
            all_rows.extend(rows)
            for t in sorted({r["dtype"] for r in rows}):
                group = dict(host=host, net=tf, dtype=t, reference="proxy" if t in PROXIES else "native")
                types.append(summarize(group, [r for r in rows if r["dtype"] == t and r["suite"] != "large"]))
            native = [r for r in rows if r["reference"] == "native" and r["suite"] != "large"]
            for label, subset in (("all", native), ("93", [r for r in native if r["historical"]])):
                print(summarize(dict(host=host, net=tf, group=label), subset))
    targets = [r for r in all_rows if r["historical"]]
    if len(targets) != 93:
        raise ValueError("Missing historical cases")
    print("Historical cases", Counter(r["outcome"] for r in targets))
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output, "timings", all_rows)
    save(args.output, "gaps", sorted(targets, key=lambda r: r["after"]))
    save(args.output, "dtypes", types)
    probes = list(followups(args.root, args.tag, all_rows, not args.without_large))
    if probes:
        save(args.output, "followups", probes)


if __name__ == "__main__":
    main()
