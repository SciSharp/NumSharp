"""Verify and summarize the flat double and Fortran uint32 sorting follow-up."""
import argparse
import csv
from pathlib import Path
from statistics import geometric_mean, median

from sort_followup import identity, read_timings
from sort_gap_report import SUITES, load, match, save, scores, summarize
from sort_short_report import check_matrix, write_ids
from sort_six_report import HOSTS, NETS, repeat_ids, review_ids


PRIOR = Path(__file__).resolve().parents[3] / "docs/plans/journey5-sort4"
TARGETS = {166: 73, 91: 42}
NEIGHBORS = 104


def original_inputs():
    with (PRIOR / "runs.csv").open() as f:
        doubles = {(r["host"], r["net"], 166): r for r in csv.DictReader(f)
                   if r["suite"] == "rows" and r["id"] == "166" and r["run"] == "seed73"}
    with (PRIOR / "controls.csv").open() as f:
        integers = {(r["host"], r["net"], 91): r for r in csv.DictReader(f)
                    if r["suite"] == "rows" and r["id"] == "91"}
    if len(doubles) != 4 or len(integers) != 4:
        raise ValueError("Missing historical records")
    return doubles | integers


def aggregate(tag, pair):
    a, b = pair
    return dict(**tag, **{k: geometric_mean((a[k], b[k])) for k in a},
                faster=sum(r["gain"] > 1 for r in pair), ahead=sum(r["after"] > 1 for r in pair))


def medians(case):
    old, new, numpy = [median(r[k][2] / r[k][3] for r in case["rounds"]) for k in ("baseline", "stock", "np")]
    return dict(median_gain=old / new, median_after=numpy / new)


def measure(root, host, net, historical, runs, anchors):
    normal = read_timings(root, f"verified-{net}-all", "rows", range(SUITES["rows"]), 11)
    seen = {i: set() for i in TARGETS}
    for seed in (42, 73, 7, 2026):
        primary = seed in (42, 73)
        suffix = "73" if seed == 73 else ""
        phases = [("focus" + suffix, 41), ("confirm" + suffix, 41)] if primary else [(f"seed{seed}", 23)]
        if primary:
            phases += [("prior" + suffix, 31), ("again" + suffix, 31)]
        samples = {}
        for phase, n in phases:
            build = "base" if phase.startswith(("prior", "again")) else "verified"
            samples[phase] = read_timings(root, f"{build}-{net}-{phase}", "rows", TARGETS, n)
        for i in TARGETS:
            case = samples[phases[0][0]][i]
            if case.get("seed", 42) != seed or case["hash"] in seen[i]:
                raise ValueError("Seed did not change the input")
            seen[i].add(case["hash"])
            if seed == 42:
                match(case, normal[i])
            tag = dict(**identity(host, net, "rows", case), seed=seed, target=seed == TARGETS[i])
            if tag["target"]:
                old = historical[host, net, i]
                if any(old[k] != str(v) for k, v in identity(host, net, "rows", case).items()):
                    raise ValueError(f"Input differs from previous report {tag}")
            pair = []
            for phase, data in samples.items():
                row = data[i]
                match(case, row)
                if row.get("seed", 42) != seed:
                    raise ValueError("Inconsistent input seed")
                times = scores(row)
                result = dict(**tag, phase=phase, **times, **medians(row))
                if phase.startswith(("prior", "again")):
                    anchors.append(result)
                else:
                    runs.append(result)
                    pair.append(times)
            if primary:
                yield aggregate(tag, pair)


def longer_runs(root, host, net):
    # Keep the first comparison and run both orders again for the targets
    # and the alternate seed that changed direction on Windows .NET 10.
    for seed, original, rounds in ((42, "focus", 41), (73, "focus73", 41), (7, "seed7", 23)):
        first = read_timings(root, f"verified-{net}-{original}", "rows", TARGETS, rounds)
        for phase in ("long", "repeat"):
            cases = read_timings(root, f"verified-{net}-{phase}{seed}", "rows", TARGETS, 81)
            for i, case in sorted(cases.items()):
                match(first[i], case)
                if case["seed"] != seed:
                    raise ValueError("Seed mismatch in longer repeat")
                yield dict(**identity(host, net, "rows", case), seed=seed, phase=phase, target=seed == TARGETS[i],
                           **scores(case), **medians(case))


def upper_runs(root):
    ids = {88, *range(96, 104)}
    for net in NETS:
        primary = read_timings(root, f"verified-{net}-near", "nearby", range(NEIGHBORS), 15)
        for phase in ("upper", "upperrev"):
            cases = read_timings(root, f"verified-{net}-{phase}", "nearby", ids, 51)
            for i, case in sorted(cases.items()):
                match(primary[i], case)
                yield dict(**identity("worker1", net, "nearby", case), phase=phase, **scores(case),
                           **medians(case))


def load_pair(folder, prefix):
    result = {}
    for order in ("AB", "BA"):
        path = folder / f"{prefix}-{order}.csv"
        with path.open() as f:
            data = list(csv.DictReader(f))
        if [int(r["round"]) for r in data] != list(range(41)):
            raise ValueError(f"Missing paired round in {path}")
        a, b = (min(float(r[k]) for r in data) for k in ("first_ns", "second_ns"))
        old, new = (a, b) if order == "AB" else (b, a)
        result[order + "_old_us"] = old / 1000
        result[order + "_new_us"] = new / 1000
        result[order + "_gain"] = old / new
    result["gain"] = geometric_mean((result["AB_gain"], result["BA_gain"]))
    return result


def paired(folder, host):
    for net in NETS:
        for group in ("main", "prior"):
            for i, seed in ((166, 73), (91, 42), (166, 42), (91, 73)):
                if group == "prior" and seed != TARGETS[i]:
                    continue
                times = load_pair(folder, f"{net}-{group}-{i}-{seed}")
                yield dict(host=host, net=net, run=group, id=i, seed=seed, target=seed == TARGETS[i], **times)


def control_pairs(root, review):
    # Repeat the union of the controls losing over 10% on the two-order
    # average of the longer measurements, using both load orders on each runtime.
    for host in HOSTS:
        folder = (root if host == "windows" else root / "worker") / "control-pairs"
        by_case = {}
        for rec in review:
            if rec["host"] == host:
                by_case.setdefault((rec["suite"], rec["id"], rec["net"]), []).append(rec["gain"])
        selected = {(suite, i) for (suite, i, _), gains in by_case.items() if geometric_mean(gains) < .90}
        for suite, i in sorted(selected):
            for net in NETS:
                trials = [folder]
                if host == "worker1":
                    trials.extend(folder.parent / name for name in ("independent1", "independent2"))
                for trial in trials:
                    times = load_pair(trial, f"{net}-{suite}-{i}")
                    yield dict(host=host, net=net, suite=suite, id=i, trial=trial.name, **times)


def neighbors(root, host, net):
    modes = ["stock", "baseline", "scalar"]
    if host == "windows":
        modes.append("narrow")
    load(root, f"verified-{net}-parity", "adjacent", 2220, modes)
    parity = load(root, f"verified-{net}-parity", "nearby", NEIGHBORS, modes)
    samples = [read_timings(root, f"verified-{net}-{phase}", "nearby", range(NEIGHBORS), 15)
               for phase in ("near", "nearrev")]
    for i, case in parity.items():
        pair = []
        for records in samples:
            match(case, records[i])
            pair.append(scores(records[i]))
        yield aggregate(identity(host, net, "nearby", case), pair)


def combined(targets, longer):
    """Weight each first-pass and extended run equally, keeping the two original inputs."""
    for primary in targets:
        if not primary["target"]:
            continue
        keys = ("host", "net", "id", "dtype", "layout", "mode", "shape", "hash", "seed")
        tag = {k: primary[k] for k in keys}
        repeats = [r for r in longer if all(r[k] == v for k, v in tag.items())]
        if len(repeats) != 2 or {r["phase"] for r in repeats} != {"long", "repeat"}:
            raise ValueError(f"Missing longer comparison for {tag}")
        # The primary row already summarizes two orders.
        times = {k: geometric_mean([primary[k], primary[k], *(r[k] for r in repeats)])
                 for k in ("numpy_us", "old_us", "new_us", "before", "after", "gain")}
        yield dict(**tag, **times, initial_gain=primary["gain"],
                   extended_gain=geometric_mean(r["gain"] for r in repeats),
                   faster=primary["faster"] + sum(r["gain"] > 1 for r in repeats),
                   ahead=primary["ahead"] + sum(r["after"] > 1 for r in repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", choices=HOSTS)
    mode.add_argument("--review", choices=HOSTS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    historical = original_inputs()
    targets, runs, anchors, controls, dtypes, review, nearby, pairs = [], [], [], [], [], [], [], []
    for host in HOSTS:
        if (args.select or args.review) and host != (args.select or args.review):
            continue
        folder = args.root if host == "windows" else args.root / "worker"
        root = folder / "results"
        extra = repeat_ids(root, {"rows": set(TARGETS)})
        if args.select:
            write_ids(args.output, "extra", extra)
            return
        for net in NETS:
            current = list(check_matrix(root, host, net, extra))
            controls.extend(current)
            if args.review:
                continue
            targets.extend(measure(root, host, net, historical, runs, anchors))
            nearby.extend(neighbors(root, host, net))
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
                    records = read_timings(root, f"verified-{net}-{phase}", suite, ids, 31)
                    for i, case in sorted(records.items()):
                        match(grid[i], case)
                        review.append(dict(**identity(host, net, suite, case), run=phase, **scores(case)))
    tables = {"targets": targets, "runs": runs, "anchors": anchors, "controls": controls,
              "dtypes": dtypes, "paired": pairs, "neighbors": nearby}
    if [len(rows) for rows in tables.values()] != [16, 48, 32, 2640, 60, 24, 416]:
        raise ValueError("Incomplete comparison")
    tables["longer"] = [row for host in HOSTS for net in NETS
                        for row in longer_runs((args.root if host == "windows" else args.root / "worker") / "results",
                                               host, net)]
    tables["combined"] = list(combined(targets, tables["longer"]))
    if len(tables["combined"]) != 8 or len(tables["longer"]) != 48:
        raise ValueError("Incomplete extended comparison")
    tables["upper"] = list(upper_runs(args.root / "worker" / "results"))
    # Match the first candidate's 32K measurements to the exact data
    # used to verify the adjustment for hosts without 256-bit integer SIMD.
    earlier = list(upper_runs(args.root / "diagnosis" / "worker" / "results"))
    if len(earlier) != len(tables["upper"]):
        raise ValueError("Missing early upper-bound timings")
    for prior, final in zip(earlier, tables["upper"]):
        if any(prior[k] != final[k] for k in ("net", "id", "hash", "phase", "mode", "shape", "layout")):
            raise ValueError("Upper-bound input changed")
    tables["initial_upper"] = earlier
    if review:
        tables["review"] = review
        tables["control_pairs"] = list(control_pairs(args.root, review))
    for name, rows in tables.items():
        save(args.output, name, rows)
    for host in HOSTS:
        print(summarize({"host": host}, [r for r in tables["combined"] if r["host"] == host]))


if __name__ == "__main__":
    main()
