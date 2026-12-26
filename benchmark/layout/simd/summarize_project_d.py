"""Validate Project D's paired runs, parity, trace coverage and slower cases."""
import argparse
from collections import Counter
from pathlib import Path

from project_d import cases, np
from summarize_project_a import check, group, read, table
from summarize_project_b import width
from summarize_project_c import aggregate, info, signature, timing

PRIMARY = ("dense", "grid")
PAIRED = (*PRIMARY, "broad")
TIMED = (*PAIRED, "large", "repeat")
CHECKED = (*PAIRED, "edges", "stress", "repeat")


def validate(r, ctx):
    verdict = r["stock"]
    if "baseline-change" in r:
        check(r["op"] == "tan" and r["result"].get("dtype") == "Complex" and
              verdict in ("exact", "ulp") and r.get("stock_ulp", 0) <= r.get("baseline_ulp", 0), ctx)
    else:
        check(verdict == r["baseline"], ctx)
    check(not any(k.endswith("-change") and k != "baseline-change" for k in r), ctx)
    if verdict == "setup":
        check(r["layout"] == "swapped" and r["result"]["setup"] == "NotSupportedException"
              and "non-native byte order" in r["result"]["message"], ctx)
    elif verdict == "both-raise":
        errors = {"ValueError": ("ValueError",), "TypeError": ("IncorrectTypeException",),
                  "UFuncTypeError": ("UFuncInputCastingError", "UFuncOutputCastingError")}
        check(r["result"]["error"] in errors[r["numpy_error"][0]], ctx)
        check(r["result"]["message"].replace("\r\n", "\n") == r["numpy_error"][1], ctx)
    elif verdict == "value" and r["dtype"] == "decimal":
        check(r["result"]["dtype"] == "Decimal", ctx)
    else:
        check(verdict in ("exact", "ulp"), (ctx, verdict))


def records(root, tag, phase, net, suite, ids=None):
    path = root / f"{tag}-{phase}-{net}-{suite}.jsonl"
    rows = read(path)
    plan = list(cases(suite))
    ids = range(len(plan)) if ids is None else ids
    check(sorted(r["id"] for r in rows) == sorted(ids), path)
    for r in rows:
        key = path, r["id"]
        c = plan[r["id"]]
        check(all(r[k] == (list(v) if k == "shape" else v) for k, v in c._asdict().items()), key)
        if phase == "trace":
            check("trace-change" not in r and "mask" in r and "rounds" not in r, key)
            continue
        if phase in ("longB", "controlB", "sizeB", "mixedB", "verifyB"):
            # Second follow-up swaps both the build roles and case order.
            r["stock"], r["baseline"] = r["baseline"], r["stock"]
            if "baseline-change" in r:
                r["result"], r["baseline-change"] = r["baseline-change"], r["result"]
            r["stock_ulp"], r["baseline_ulp"] = r.get("baseline_ulp", 0), r.get("stock_ulp", 0)
            for sample in r["rounds"]:
                sample["stock"], sample["baseline"] = sample["baseline"], sample["stock"]
        validate(r, key)
        if phase == "check":
            check("rounds" not in r, key)
        elif "rounds" not in r:
            check(suite == "broad" and c.op == "tan" and c.dtype == "complex128" and
                  r["baseline"] == "value", key)
        else:
            n = {"large": 3, "repeat": 5}.get(suite, 7)
            if phase.startswith(("long", "size")):
                n = 5 if suite == "large" else 13
            if phase.startswith("verify"):
                n = 13
            if phase.startswith(("control", "mixed")):
                n = 7 if suite == "large" else 31
            check(len(r["rounds"]) == n, key)
            check(all(set(q) == {"np", "stock", "baseline"} for q in r["rounds"]), key)
    return {r["id"]: r for r in rows}


def collect(root, host, tag, net, suite):
    runs = [records(root, tag, "first", net, suite)]
    if suite in PAIRED:
        runs.append(records(root, tag, "repeat", net, suite))
    timed, excluded = [], []
    for i, r in sorted(runs[0].items()):
        check(all(signature(order[i]) == signature(r) and
                  order[i].get("baseline-change") == r.get("baseline-change") for order in runs), (suite, i))
        if "rounds" in r:
            timed.append(timing(host, net, suite, [order[i] for order in runs]))
        else:
            excluded.append(dict(**info(host, net, suite, r), before=r["baseline"], after=r["stock"]))
    # Preserve the initial results. Follow up losses, both 100K real widths,
    # slow primary cases, and the platform-specific complex tangent path.
    ids = {r["id"] for r in timed if r["repeat_loss"] or r["gain"] < .90 or
           (suite == "large" and (r["gain"] < .95 or r["median_gain"] < .95)) or
           (suite in PRIMARY and r["reference"] == "NumPy" and r["after_npy_ns"] < 1) or
           (suite == "dense" and r["shape"] == "100000" and r["dtype"] in ("float32", "float64")) or
           (suite in ("grid", "repeat") and r["function"] == "tan" and r["dtype"] == "complex128"
            and r["layout"] in ("C", "step", "reverse"))}
    return runs[0], timed, excluded, ids


def follow_up(root, host, tag, net, suite, first, ids, label):
    if not ids:
        return []
    a, b = [records(root, tag, label + order, net, suite, ids) for order in ("A", "B")]
    for i in ids:
        for again in (a[i], b[i]):
            check(signature(first[i]) == signature(again) and
                  first[i].get("baseline-change") == again.get("baseline-change"), (host, net, suite, i))
    return [timing(host, net, suite, [a[i], b[i]]) for i in sorted(ids)]


def controls(suite, data, longer):
    # Retain every repeatable loss. Confirm all primary NumPy misses and
    # compare the same three sensitive broadcast/stride cases on both CPUs.
    ids = {r["id"] for r in longer if r["repeat_loss"]}
    for r in data:
        if (suite in PRIMARY and r["reference"] == "NumPy" and r["after_npy_ns"] < 1 or
                r["function"] == "tan" and (suite, r["dtype"], r["layout"]) in
                {("repeat", "complex128", "row"), ("grid", "int8", "scalar-broadcast"),
                 ("grid", "complex128", "step")}):
            ids.add(r["id"])
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tag", default="d8")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--select-controls", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--sizes", action="store_true", help="Include the independent 10M runs")
    args = parser.parse_args()
    check(np.__version__ == "2.5.4", np.__version__)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.select or args.select_controls:
        for net in (8, 10):
            for suite in TIMED:
                first, data, _, ids = collect(args.src, "", args.tag, net, suite)
                label = "long"
                if args.select_controls:
                    longer = follow_up(args.src, "", args.tag, net, suite, first, ids, label)
                    ids = controls(suite, data, longer)
                    label = "control"
                (args.out / f"{label}-{net}-{suite}.ids").write_text(" ".join(map(str, sorted(ids))))
                print(net, suite, len(ids))
        return

    parity, times, trace, skip, repeats, confirm = [], [], [], [], [], []
    sizes, mixed, verified = [], [], []
    for host in ("windows", "worker1"):
        root = args.src / host
        modes = ["stock", "scalar"] + (["narrow"] if host == "windows" else [])
        for net in (8, 10):
            checks = {}
            for suite in CHECKED:
                checks[suite] = records(root, args.tag, "check", net, suite)
                for i, r in sorted(checks[suite].items()):
                    check(all(r[k] == r["stock"] for k in modes), (host, net, suite, i))
                    if host == "windows":
                        check("baseline-change" not in r, (host, net, suite, i))
                    parity.append(dict(**info(host, net, suite, r), before=r["baseline"], verdict=r["stock"],
                                       changed=int("baseline-change" in r), modes=" ".join(modes),
                                       before_ulp=r.get("baseline_ulp", 0), after_ulp=r.get("stock_ulp", 0),
                                       before_abs=str(r.get("baseline_max_abs", 0)),
                                       after_abs=str(r.get("stock_max_abs", 0)),
                                       output_sha256=r["result"].get("digest", "")))
            for suite in TIMED:
                first, data, excluded, ids = collect(root, host, args.tag, net, suite)
                if suite in checks:
                    for i, r in first.items():
                        check(signature(r) == signature(checks[suite][i]), (host, net, suite, i))
                times.extend(data)
                skip.extend(excluded)
                longer = follow_up(root, host, args.tag, net, suite, first, ids, "long")
                repeats.extend(longer)
                if args.sizes and suite == "large":
                    measured = follow_up(root, host, args.tag, net, suite, first, set(first), "size")
                    sizes.extend(measured)
                    if (root / f"{args.tag}-verifyA-{net}-large.jsonl").exists():
                        losses = {r["id"] for r in measured if r["gain"] < .95}
                        verified.extend(follow_up(root, host, args.tag, net, suite, first, losses, "verify"))
                if host == "windows" and suite == "broad" and (root / f"{args.tag}-mixedA-{net}-broad.jsonl").exists():
                    targets = {r["id"] for r in data if r["dtype"] == "complex128" and r["function"] == "tan"}
                    mixed.extend(follow_up(root, host, args.tag, net, suite, first, targets, "mixed"))
                if args.controls:
                    selected = controls(suite, data, longer)
                    confirm.extend(follow_up(root, host, args.tag, net, suite, first, selected, "control"))
            old, new = [records(root, tag, "trace", net, "grid") for tag in ("ref", args.tag)]
            for i, r in sorted(new.items()):
                original = checks["grid"][i]
                check(signature(r) == signature(original), (host, net, i))
                check(old[i]["result"] == original.get("baseline-change", original["result"]), (host, net, i))
                trace.append(dict(**info(host, net, "grid", r), before_mask=old[i]["mask"], after_mask=r["mask"],
                                  before_bits=width(old[i]["mask"]), after_bits=width(r["mask"])))
    native = [r for r in times if r["reference"] == "NumPy"]
    main_set = [r for r in native if r["suite"] in PRIMARY]
    check(len(main_set) == 4 * 26 * 15, len(main_set))
    coverage = []
    for (host, net, op), items in group(trace, "host", "net", "function").items():
        coverage.append(dict(host=host, net=net, function=op, cases=len(items),
                             before=sum(r["before_bits"] > 0 for r in items),
                             after=sum(r["after_bits"] > 0 for r in items)))
    slow = sorted((r for r in native if r["after_npy_ns"] < 1), key=lambda r: r["after_npy_ns"])
    for name, rows in (
        ("timings", times), ("exclusions", skip), ("rechecks", repeats), ("below-numpy", slow),
        ("controls", confirm), ("large-controls", sizes), ("mixed-windows", mixed),
        ("large-rechecks", verified), ("parity", parity), ("simd", trace), ("coverage", coverage),
        ("overall", list(aggregate(main_set, "host", "net"))),
        ("summary", list(aggregate(main_set, "host", "net", "function"))),
        ("suites", list(aggregate(native, "host", "net", "suite", "function"))),
        ("layouts", list(aggregate([r for r in main_set if r["suite"] == "grid"], "host", "net", "layout"))),
        ("dtypes", list(aggregate([r for r in times if r["suite"] in PRIMARY], "host", "net", "function", "dtype")))
    ):
        if rows:
            table(args.out / (name + ".csv"), rows)
        print(name, len(rows))
    print(Counter(r["verdict"] for r in parity))


if __name__ == "__main__":
    main()
