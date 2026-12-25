"""Verify and tabulate the journey5 replay of the 23 persistent sorting losses."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from sort_gap_report import EDGE_VERDICTS, PROXIES, SUITES, best, load, match, save, scores, summarize


PRIOR = Path(__file__).resolve().parents[3] / "docs/plans/journey5-sort93/gaps.csv"


def targets():
    with PRIOR.open(encoding="utf-8") as f:
        items = {(r["net"], r["suite"], int(r["id"])): r for r in csv.DictReader(f)
                 if r["outcome"] == "below" and r["host"] == "windows"}
    if len(items) != 23:
        raise ValueError("The historical set has changed")
    return items


def read_timings(root, prefix, suite, ids, rounds, modes=("stock", "baseline")):
    records = load(root, prefix, suite, len(ids), modes)
    if set(records) != set(ids) or any(len(r["rounds"]) != rounds for r in records.values()):
        raise ValueError(f"Wrong case IDs or round count for {prefix}-{suite}")
    return records


def extras(folder, ids):
    selected = {s: set() for s in SUITES}
    for tf in ("8", "10"):
        for suite, size in SUITES.items():
            for i, case in read_timings(folder, f"verified-{tf}-all", suite, range(size), 11).items():
                result = scores(case)
                if i not in ids[suite] and (result["gain"] < 0.90 or
                                            (case["dtype"] not in PROXIES and result["after"] < 1)):
                    selected[suite].add(i)
    return selected


def identity(host, tf, suite, case):
    return dict(host=host, net=tf, suite=suite, id=case["id"], dtype=case["dtype"],
                layout=case["layout"], mode=case["mode"], profile=case["profile"],
                shape="x".join(map(str, case["shape"])), hash=case["hash"])


def verify(top, host, tf, items, ids, extra, focused, runs, controls):
    windows = host == "windows"
    modes = ["stock", "baseline", "scalar"] + (["narrow"] if windows else [])
    prefix = f"verified-{tf}"
    load(top, prefix + "-parity", "edges", 3446, modes, EDGE_VERDICTS)
    for name, count in (("limits", 1297), ("intervals", 280), ("partitions", 456)):
        load(top, prefix + "-parity", name, count, modes)
    for suite, count in {**SUITES, "large": 15}.items():
        large = suite == "large"
        sample = read_timings(top, prefix + ("-big" if large else "-all"), suite,
                              range(count), 5 if large else 11)
        if len({r["dtype"] for r in sample.values()}) != 15:
            raise ValueError("Incomplete dtype coverage")
        if large:
            repeat = read_timings(top, prefix + "-bigcheck", "large", {1, 7, 8}, 9) if not windows else {}
        else:
            parity = load(top, prefix + "-parity", suite, count, modes)
            more = extra[suite]
            repeat = read_timings(top, prefix + "-extra", suite, more, 19) if more else {}
        for i, row in sorted(sample.items()):
            control = dict(**identity(host, tf, suite, row), **scores(row),
                           reference="proxy" if row["dtype"] in PROXIES else "native",
                           repeat_after="", repeat_gain="")
            if not large:
                match(row, parity[i])
            if i in repeat:
                match(row, repeat[i])
                ab = scores(repeat[i])
                control.update(repeat_after=ab["after"], repeat_gain=ab["gain"])
            controls.append(control)
        if large or not ids[suite]:
            continue
        initial = read_timings(top, f"base-{tf}-pre", suite, ids[suite], 11, ["stock"])
        phases = {"focus": 23, "confirm": 23}
        if windows:
            phases.update(long=31, back=31)
        results = {name: read_timings(top, f"{prefix}-{name}", suite, ids[suite], n)
                   for name, n in phases.items()}
        for seed in (7, 73, 2026):
            phase = f"seed{seed}"
            shuffled = read_timings(top, f"{prefix}-{phase}", suite, ids[suite], 17)
            for i, variant in sorted(shuffled.items()):
                original = sample[i]
                if (variant["seed"] != seed or original["hash"] == variant["hash"] or
                        any(variant[f] != original[f] for f in
                            ("dtype", "mode", "layout", "shape", "profile", "flags", "strides"))):
                    raise ValueError(f"Invalid new seed or layout for {host} {tf} {suite} {i}")
                runs.append(dict(**identity(host, tf, suite, variant), phase=phase, rounds=17,
                                 selected=(tf, suite, i) in items, **scores(variant)))
        for i in sorted(ids[suite]):
            case = sample[i]
            key = identity(host, tf, suite, case)
            match(initial[i], case)
            old = items.get((tf, suite, i))
            if old and any(key[field] != old[field] for field in ("dtype", "profile", "layout", "mode", "shape", "hash")):
                raise ValueError(f"Changed input for {tf} {suite} {i}")
            checks = {}
            for name, data in results.items():
                match(data[i], case)
                checks[name] = scores(data[i])
                runs.append(dict(**key, phase=name, rounds=phases[name], selected=bool(old), **checks[name]))
            if old:
                primary, confirm = checks["focus"], checks["confirm"]
                wins = (primary["after"] >= 1) + (confirm["after"] >= 1)
                focused.append(dict(**key, initial=best(initial[i], "np") / best(initial[i], "stock"),
                                    **primary, confirm_before=confirm["before"], confirm_after=confirm["after"],
                                    confirm_gain=confirm["gain"], outcome=("below", "mixed", "ahead")[wins],
                                    wide_after=scores(case)["after"],
                                    long_after=checks.get("long", {}).get("after", ""),
                                    back_after=checks.get("back", {}).get("after", "")))


def worker_checks(root, controls):
    """Keep the longer checks separate from both the main and extra runs."""
    folder = root / "worker/results"
    native = [r for r in controls if r["host"] == "worker1" and r["reference"] == "native"
              and r["repeat_gain"] != ""]
    for suite in SUITES:
        ids = {r["id"] for r in native if r["suite"] == suite and
               (r["after"] < 1 or (r["gain"] < 0.90 and r["repeat_gain"] < 0.90))}
        if not ids:
            continue
        for tf in ("8", "10"):
            reference = load(folder, f"verified-{tf}-all", suite, SUITES[suite])
            for phase in ("cross", "alternate"):
                samples = read_timings(folder, f"verified-{tf}-{phase}", suite, ids, 27)
                for i, row in sorted(samples.items()):
                    match(reference[i], row)
                    yield dict(**identity("worker1", tf, suite, row), phase=phase, **scores(row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ids-only", action="store_true")
    mode.add_argument("--extra-ids", action="store_true")
    args = p.parse_args()
    items = targets()
    ids = {s: {i for _, suite, i in items if suite == s} for s in SUITES}
    if args.ids_only or args.extra_ids:
        folder = args.root / "ids"
        folder.mkdir(exist_ok=True, parents=True)
        groups = extras(args.root / "results", ids) if args.extra_ids else ids
        label = "extra" if args.extra_ids else "gap"
        for suite, group in groups.items():
            if group:
                (folder / f"{label}-{suite}.txt").write_text(" ".join(map(str, sorted(group))), encoding="utf-8")
        return

    focused, runs, controls, means = [], [], [], []
    for host in ("windows", "worker1"):
        folder = args.root / ("results" if host == "windows" else "worker/results")
        extra = extras(folder, ids)
        for tf in ("8", "10"):
            verify(folder, host, tf, items, ids, extra, focused, runs, controls)
            main_rows = [r for r in controls if r["host"] == host and r["net"] == tf and r["suite"] != "large"]
            for dtype in sorted({r["dtype"] for r in main_rows}):
                cases = [r for r in main_rows if r["dtype"] == dtype]
                group = dict(host=host, net=tf, dtype=dtype, reference=cases[0]["reference"])
                means.append(summarize(group, cases))
            subset = [r for r in focused if r["host"] == host and r["net"] == tf]
            print(summarize(dict(host=host, net=tf), subset), Counter(r["outcome"] for r in subset))
    if len(focused) != 46 or len(controls) != 2700 or len(runs) != 312:
        raise ValueError("Incomplete report")
    args.output.mkdir(exist_ok=True, parents=True)
    save(args.output, "gaps", focused)
    save(args.output, "runs", runs)
    save(args.output, "controls", controls)
    save(args.output, "dtypes", means)
    save(args.output, "worker-checks", list(worker_checks(args.root, controls)))


if __name__ == "__main__":
    main()
