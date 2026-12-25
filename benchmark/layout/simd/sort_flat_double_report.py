"""Verify the frozen flat float64 runs and reproduce the journey5 report."""
import argparse
import csv
from pathlib import Path
from statistics import geometric_mean, median

from sort_adjacent_report import load_pair, medians
from sort_followup import identity, read_timings
from sort_gap_report import SUITES, load, match, save, scores, summarize
from sort_short_report import check_matrix, write_ids
from sort_six_report import HOSTS, NETS, repeat_ids, review_ids


PRIOR = Path(__file__).resolve().parents[3] / "docs/plans/journey5-sort2/runs.csv"
ROW = 166
SEEDS = (73, 7, 42, 2026)
PROFILES = {"nearby": range(72, 104), "flatcheck": range(30)}
CONTROLS = {91, ROW}


def historical():
    with PRIOR.open(encoding="utf-8") as f:
        cases = {(r["host"], r["net"], int(r["seed"])): r for r in csv.DictReader(f)
                 if r["suite"] == "rows" and int(r["id"]) == ROW}
    if len(cases) != len(HOSTS) * len(NETS) * len(SEEDS):
        raise ValueError("The historical set has changed")
    return cases


def average(tag, samples):
    fields = ("numpy_us", "old_us", "new_us", "before", "after", "gain", "median_gain", "median_after")
    return dict(**tag, **{k: geometric_mean(x[k] for x in samples) for k in fields},
                runs=len(samples), ahead=sum(x["after"] > 1 for x in samples),
                faster=sum(x["gain"] > 1 for x in samples))


def series(seed):
    if seed == 73:
        yield "reverse73", 41, CONTROLS
        yield "focus73", 41, CONTROLS
    elif seed == 7:
        yield "repeat7", 41, {ROW}
        yield "focus7", 41, {ROW}
    else:
        yield f"focus{seed}", 31, {ROW}
    yield f"long{seed}", 81, {ROW}
    yield f"longrev{seed}", 81, {ROW}


def targets(root, host, net, prior, runs, anchors):
    regular = read_timings(root, f"verified-{net}-all", "rows", range(SUITES["rows"]), 11)
    seen = set()
    for seed in SEEDS:
        group, first = [], None
        for phase, rounds, ids in series(seed):
            measured = read_timings(root, f"verified-{net}-{phase}", "rows", ids, rounds)
            case = measured[ROW]
            if case["seed"] != seed:
                raise ValueError(f"Wrong seed in {phase}")
            if first is None:
                first = case
                tag = identity(host, net, "rows", case)
                expected = prior[host, net, seed]
                if any(expected[k] != str(v) for k, v in tag.items()) or case["hash"] in seen:
                    raise ValueError(f"Input changed for {tag}")
                seen.add(case["hash"])
                if seed == 42:
                    match(case, regular[ROW])
                tag.update(seed=seed)
            match(first, case)
            sample = dict(**tag, phase=phase, rounds=rounds, **scores(case), **medians(case))
            group.append(sample)
            runs.append(sample)
        for phase, rounds, ids in (("reverse73", 41, CONTROLS), ("prior73", 41, CONTROLS), ("prior7", 23, {ROW})):
            if seed != (73 if phase.endswith("73") else 7):
                continue
            old = read_timings(root, f"base-{net}-{phase}", "rows", ids, rounds)[ROW]
            match(first, old)
            if old["seed"] != seed:
                raise ValueError("Prior measurement used a different seed")
            anchors.append(dict(**tag, phase=phase, rounds=rounds, **scores(old), **medians(old)))
        yield average(tag, group)


def neighbors(root, host, net):
    modes = ["stock", "baseline", "scalar"]
    if host == "windows":
        modes.append("narrow")
    key = f"verified-{net}"
    load(root, key + "-parity", "adjacent", 2220, modes)
    load(root, key + "-parity", "flatstage", 571, modes)
    for suite, ids in PROFILES.items():
        expected = load(root, key + "-parity", suite, 104 if suite == "nearby" else 30, modes)
        phases = [read_timings(root, f"{key}-{phase}", suite, ids, 23) for phase in ("near", "back")]
        for i in ids:
            first = expected[i]
            if first["dtype"] != "float64":
                raise ValueError(f"Unexpected dtype at {suite} {i}")
            samples = []
            for entries in phases:
                match(first, entries[i])
                samples.append(dict(**scores(entries[i]), **medians(entries[i])))
            yield average(identity(host, net, suite, first), samples)


def short_batches(root, host, net):
    # The shortest individual baseline batches on the shared host differed
    # from median times. Keep an independent shorter-batch series for every seed.
    for seed in SEEDS:
        phase, rounds, ids = next(series(seed))
        original = read_timings(root, f"verified-{net}-{phase}", "rows", ids, rounds)[ROW]
        for order in ("burst", "burstrev"):
            row = read_timings(root, f"verified-{net}-{order}{seed}", "rows", {ROW}, 121)[ROW]
            match(original, row)
            if row["seed"] != seed:
                raise ValueError("Unexpected short-batch seed")
            yield dict(**identity(host, net, "rows", row), seed=seed, phase=order, **scores(row), **medians(row))


def state_repeats(root, states):
    # Use the same case IDs on both machines and both runtimes. Preserve the
    # short measurements and keep these longer observations separate.
    for suite, ids in PROFILES.items():
        selected = {r["id"] for r in states if r["suite"] == suite and r["gain"] < 1}
        if not selected:
            continue
        for host in HOSTS:
            data = (root if host == "windows" else root / "worker") / "results"
            for net in NETS:
                original = read_timings(data, f"verified-{net}-near", suite, ids, 23)
                for phase in ("verify", "verifyrev"):
                    repeats = read_timings(data, f"verified-{net}-{phase}", suite, selected, 41)
                    for i, case in sorted(repeats.items()):
                        match(original[i], case)
                        yield dict(**identity(host, net, suite, case), phase=phase, **scores(case), **medians(case))


def paired(folder, host):
    for net in NETS:
        for seed in SEEDS:
            phases = [f"focus{seed}"]
            if seed in (7, 73):
                phases.append(f"prior{seed}")
            for phase in phases:
                times = load_pair(folder, f"{net}-{phase}-rows-{ROW}")
                yield dict(host=host, net=net, suite="rows", id=ROW, seed=seed, phase=phase, **times)
        for i in (19, 29):
            times = load_pair(folder, f"{net}-near-flatcheck-{i}")
            yield dict(host=host, net=net, suite="flatcheck", id=i, seed="", phase="near", **times)


def combined(runs):
    """All three batch lengths, retaining each individual run in the source tables."""
    groups = {}
    for row in runs:
        key = (row["host"], row["net"], row["seed"])
        groups.setdefault(key, []).append(row)
    for (host, net, seed), samples in groups.items():
        expected = 6 if seed in (73, 7) else 5
        if len(samples) != expected or len({s["hash"] for s in samples}) != 1:
            raise ValueError(f"Incomplete sample set for {host} .NET {net} seed {seed}")
        yield average(dict(host=host, net=net, seed=seed, hash=samples[0]["hash"]), samples)


def fallback_pairs(root):
    for host in HOSTS:
        folder = (root if host == "windows" else root / "worker") / "fallback"
        for net in NETS:
            for i in (5, 6, 7, 15, 16, 17, 25, 26, 27):
                times = load_pair(folder, f"{net}-near-flatcheck-{i}")
                yield dict(host=host, net=net, suite="flatcheck", id=i, **times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", choices=HOSTS)
    mode.add_argument("--review", choices=HOSTS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    prior = historical()
    seeds, runs, anchors, controls, dtypes, review, states, pairs = [], [], [], [], [], [], [], []
    for host in HOSTS:
        if (args.select or args.review) and host != (args.select or args.review):
            continue
        folder = args.root if host == "windows" else args.root / "worker"
        root = folder / "results"
        extra = repeat_ids(root, {"rows": {ROW}})
        if args.select:
            write_ids(args.output, "extra", extra)
            return
        for net in NETS:
            current = list(check_matrix(root, host, net, extra))
            controls.extend(current)
            if args.review:
                continue
            seeds.extend(targets(root, host, net, prior, runs, anchors))
            states.extend(neighbors(root, host, net))
            for dtype in sorted({r["dtype"] for r in current}):
                group = [r for r in current if r["dtype"] == dtype]
                tag = dict(host=host, net=net, dtype=dtype, reference=group[0]["reference"])
                dtypes.append(summarize(tag, group))
        selected = review_ids(host, controls)
        if args.review:
            write_ids(args.output, "review", selected)
            return
        pairs.extend(paired(folder / "pairs", host))
        for net in NETS:
            for suite, ids in sorted(selected.items()):
                grid = read_timings(root, f"verified-{net}-all", suite, range(SUITES[suite]), 11)
                for phase in ("review", "reverse"):
                    data = read_timings(root, f"verified-{net}-{phase}", suite, ids, 31)
                    for i, case in sorted(data.items()):
                        match(grid[i], case)
                        review.append(dict(**identity(host, net, suite, case), phase=phase, **scores(case), **medians(case)))
    tables = {"seeds": seeds, "runs": runs, "anchors": anchors, "controls": controls, "dtypes": dtypes,
              "paired": pairs, "states": states}
    if [len(rows) for rows in tables.values()] != [16, 56, 12, 2640, 60, 32, 248]:
        raise ValueError("Incomplete replay")
    tables["state_repeats"] = list(state_repeats(args.root, states))
    tables["short_batches"] = [row for host in HOSTS for net in NETS
                               for row in short_batches((args.root if host == "windows" else args.root / "worker")
                                                        / "results", host, net)]
    tables["combined"] = list(combined(runs + tables["short_batches"]))
    tables["fallback"] = list(fallback_pairs(args.root))
    if review:
        tables["review"] = review
    for name, rows in tables.items():
        save(args.output, name, rows)
    for host in HOSTS:
        print(summarize({"host": host}, [r for r in seeds if r["host"] == host and r["seed"] == 73]))


if __name__ == "__main__":
    main()
