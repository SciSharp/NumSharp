"""Check Project C fixtures and replays. Preserve every non-comparable case."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import geometric_mean as gm, median

from project_c import cases, np
from summarize_project_a import check, group, ms, read, table
from summarize_project_b import width

PAIRED = ("grid", "dense")
EXTRA = ("large", "repeat")
GUARDED = ("edges", "stress", "grid", "dense", "repeat")
PROXY = {"char": "uint16 proxy", "decimal": "float64 proxy"}


def signature(r):
    return r["hash"], r["flags"], r["strides"], r["result"], r["stock"]


def validate(row, suite, ctx):
    v = row["stock"]
    base = row.get("baseline", v)
    # The two changes to externally visible answers are deliberate.
    if "baseline-change" in row:
        if row["op"] == "cbrt":
            check(row["mode"] == "dtype-complex128" and v == "both-raise" and base == "error-detail", ctx)
        else:
            check(row["op"] == "expm1" and row["result"].get("dtype") == "Complex", ctx)
    else:
        check(base == v, ctx)
    check(not any(k.endswith("-change") and k != "baseline-change" for k in row), ctx)
    if v == "setup":
        check(row["layout"] == "swapped" and row["result"]["setup"] == "NotSupportedException"
              and "non-native byte order" in row["result"]["message"], ctx)
    elif v == "both-raise":
        check(row["result"]["error"] in {"ValueError", "TypeError", "IncorrectTypeException",
                                        "UFuncInputCastingError", "UFuncOutputCastingError"}, ctx)
        check(row["result"]["message"].replace("\r\n", "\n") == row["numpy_error"][1], ctx)
    elif v == "value" and row["dtype"] == "decimal":
        check(row["result"]["dtype"] == "Decimal", ctx)
    elif v == "value" and suite == "broad" and row["op"] == "log10" and row["dtype"] == "complex128":
        # The Linux scalar complex log differs near the unit circle.
        # Require unchanged bytes and exclude these cases from timing.
        check(base == "value" and "baseline-change" not in row
              and row["stock_max_abs"] <= np.finfo(float).eps, ctx)
    elif v == "value" and row["op"] == "expm1" and row["dtype"] == "complex128":
        check(base == "value" and row["stock_ulp"] <= row["baseline_ulp"], ctx)
    else:
        check(v in ("exact", "ulp"), (ctx, v))


def records(root, tag, stage, net, suite, ids=None):
    f = root / f"{tag}-{stage}-{net}-{suite}.jsonl"
    data = read(f)
    plan = list(cases(suite))
    expected = set(range(len(plan))) if ids is None else ids
    check(sorted(r["id"] for r in data) == sorted(expected), f)
    for r in data:
        ctx = f, r["id"]
        c = plan[r["id"]]
        check(all(r[k] == (list(v) if k == "shape" else v) for k, v in c._asdict().items()), ctx)
        if stage == "trace":
            check("trace-change" not in r and "mask" in r, ctx)
            continue
        if stage == "rangeB":
            r["stock"], r["baseline"] = r["baseline"], r["stock"]
            if "baseline-change" in r:
                r["result"], r["baseline-change"] = r["baseline-change"], r["result"]
            for metric in ("_ulp", "_max_abs"):
                stock, baseline = r.pop("stock" + metric, None), r.pop("baseline" + metric, None)
                if stock is not None:
                    r["baseline" + metric] = stock
                if baseline is not None:
                    r["stock" + metric] = baseline
            for q in r.get("rounds", []):
                q["stock"], q["baseline"] = q["baseline"], q["stock"]
        check("baseline" in r, ctx)
        validate(r, suite, ctx)
        if stage != "check":
            if "rounds" in r:
                count = {"large": 3, "repeat": 5}.get(suite, 7)
                if stage.startswith("long"):
                    count = 5 if suite == "large" else 13
                if stage.startswith("control"):
                    count = 7 if suite == "large" else 31
                check(len(r["rounds"]) == count, ctx)
                check(all(set(q) == {"stock", "baseline", "np"} for q in r["rounds"]), ctx)
            else:
                check((suite == "broad" and c.op == "log10" and c.dtype == "complex128"
                       and r["stock"] == "value") or
                      (c.op == "cbrt" and c.dtype == "complex128" and r["stock"] == "both-raise") or
                      (suite in ("repeat", "broad") and c.dtype == "complex128" and c.op == "expm1"
                       and r["baseline"] == "value"), ctx)
    return {r["id"]: r for r in data}


def info(host, net, suite, r):
    return dict(host=host, net=net, suite=suite, id=r["id"], function=r["op"], dtype=r["dtype"],
                reference=PROXY.get(r["dtype"], "NumPy"), shape="x".join(map(str, r["shape"])) or "scalar",
                layout=r["layout"], profile=r["profile"], mode=r["mode"] or "fresh",
                flags="".join(ch if bit else "-" for ch, bit in zip("CFOWA", r["flags"])),
                strides=" ".join(map(str, r["strides"])), input_sha256=r["hash"])


def timing(host, net, suite, orders):
    item = info(host, net, suite, orders[0])
    check(all(signature(r) == signature(orders[0]) for r in orders), item)
    for col, side in (("numpy", "np"), ("before", "baseline"), ("after", "stock")):
        item[col + "_ms"] = gm(ms(r, side) for r in orders)
    gains = [ms(r, "baseline") / ms(r, "stock") for r in orders]
    item.update(gain=gm(gains), median_gain=gm(ms(r, "baseline", median) / ms(r, "stock", median)
                                               for r in orders),
                before_npy_ns=item["numpy_ms"] / item["before_ms"],
                after_npy_ns=item["numpy_ms"] / item["after_ms"],
                gain_a=gains[0], gain_b=gains[1] if len(gains) > 1 else "",
                repeat_loss=int(len(gains) == 2 and max(gains) < .95))
    return item


def collect(root, host, tag, net, suite):
    stages = ("first", "repeat") if suite in PAIRED else ("first",)
    runs = [records(root, tag, stage, net, suite) for stage in stages]
    planned, excluded = [], []
    for i, r in sorted(runs[0].items()):
        if "rounds" in r:
            planned.append(timing(host, net, suite, [m[i] for m in runs]))
        else:
            check(all(signature(m[i]) == signature(r) for m in runs), (suite, i))
            excluded.append(dict(**info(host, net, suite, r), before=r["baseline"], after=r["stock"]))
    ids = set()
    if suite in PAIRED:
        ids = {r["id"] for r in planned if r["repeat_loss"] or
               (min(r["gain_a"], r["gain_b"]) < .8 and r["gain"] < .94)}
    if suite == "large":
        ids = {r["id"] for r in planned if r["gain"] < .95 or r["median_gain"] < .95}
    return runs[0], planned, excluded, ids


def rerun(root, host, tag, net, suite, first, ids, prefix):
    if not ids:
        return []
    a, b = [records(root, tag, prefix + label, net, suite, ids) for label in ("A", "B")]
    output = []
    for i in sorted(ids):
        check(signature(first[i]) == signature(a[i]), (net, suite, i))
        # Trial B swaps both the binaries and the traversal order.
        for q in b[i]["rounds"]:
            q["stock"], q["baseline"] = q["baseline"], q["stock"]
        output.append(timing(host, net, suite, [a[i], b[i]]))
    return output


def control_ids(suite, items, longer):
    selected = {r["id"] for r in items if suite == "large" or
                (r["reference"] == "NumPy" and r["after_npy_ns"] < 1) or
                (suite == "dense" and r["shape"] == "100000" and r["dtype"] in ("float32", "float64"))}
    selected.update(r["id"] for r in longer if r["gain"] < .95 or r["median_gain"] < .95 or r["repeat_loss"])
    return selected


def broad_checks(root, host, tag, net):
    # Normalize the reverse run before applying the same validation to
    # both orders. Complex expm1 can change both digest and verdict.
    first, second = [records(root, tag, phase, net, "broad") for phase in ("rangeA", "rangeB")]
    views, measured = [], []
    for i, r in sorted(first.items()):
        other = second[i]
        check(signature(r) == signature(other) and r.get("baseline-change") == other.get("baseline-change")
              and r["baseline"] == other["baseline"], (host, net, i))
        check(("rounds" in r) == ("rounds" in other), (host, net, i))
        views.append(dict(**info(host, net, "broad", r), before=r["baseline"], verdict=r["stock"],
                          changed=int("baseline-change" in r), timed=int("rounds" in r),
                          before_ulp=r.get("baseline_ulp", 0), after_ulp=r.get("stock_ulp", 0),
                          before_abs=str(r.get("baseline_max_abs", 0)), after_abs=str(r.get("stock_max_abs", 0)),
                          output_sha256=r["result"].get("digest", "")))
        if "rounds" in r:
            measured.append(timing(host, net, "broad", [r, other]))
    return views, measured


def broad_ids(measured):
    return {r["id"] for r in measured
            if r["repeat_loss"] or (r["function"] == "expm1" and r["dtype"] == "int16")}


def aggregate(rows, *keys):
    for key, block in group(rows, *keys).items():
        yield dict(zip(keys, key), cases=len(block),
                   before_npy_ns=gm(r["before_npy_ns"] for r in block),
                   after_npy_ns=gm(r["after_npy_ns"] for r in block),
                   gain=gm(r["gain"] for r in block), median_gain=gm(r["median_gain"] for r in block),
                   before_ahead=sum(r["before_npy_ns"] > 1 for r in block),
                   after_ahead=sum(r["after_npy_ns"] > 1 for r in block))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tag", default="c6")
    p.add_argument("--select", action="store_true")
    p.add_argument("--select-controls", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--select-broad", action="store_true")
    args = p.parse_args()
    check(np.__version__ == "2.5.4", np.__version__)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.select_broad:
        for net in (8, 10):
            _, measured = broad_checks(args.src, "", args.tag, net)
            ids = broad_ids(measured)
            (args.out / f"long-{net}-broad.ids").write_text(" ".join(map(str, sorted(ids))))
        return
    if args.select or args.select_controls:
        for net in (8, 10):
            for suite in (*PAIRED, "large"):
                first, items, _, ids = collect(args.src, "", args.tag, net, suite)
                phase = "long"
                if args.select_controls:
                    phase = "control"
                    longer = rerun(args.src, "", args.tag, net, suite, first, ids, "long")
                    ids = control_ids(suite, items, longer)
                (args.out / f"{phase}-{net}-{suite}.ids").write_text(" ".join(map(str, sorted(ids))))
                print(net, suite, len(ids))
        return

    controls, broad, broad_parity, broad_rechecks = [], [], [], []
    parity, times, trace, excluded, reruns = [], [], [], [], []
    for host in ("windows", "worker1"):
        root = args.src / host
        modes = ["stock", "scalar", "baseline"] + (["narrow"] if host == "windows" else [])
        for net in (8, 10):
            checks = {}
            if args.controls:
                views, measured = broad_checks(root, host, args.tag, net)
                broad_parity.extend(views)
                broad.extend(measured)
                origin = records(root, args.tag, "rangeA", net, "broad")
                broad_rechecks.extend(rerun(root, host, args.tag, net, "broad", origin,
                                            broad_ids(measured), "long"))
            for suite in GUARDED:
                checks[suite] = records(root, args.tag, "check", net, suite)
                for i, r in sorted(checks[suite].items()):
                    check(all(r[k] == r["stock"] for k in modes if k != "baseline"), (host, net, suite, i))
                    parity.append(dict(**info(host, net, suite, r), before=r["baseline"], verdict=r["stock"],
                                       changed=int("baseline-change" in r), modes=" ".join(modes),
                                       before_ulp=r.get("baseline_ulp", 0), after_ulp=r.get("stock_ulp", 0),
                                       # Retain sub-nanounit differences in the timing CSV writer.
                                       before_abs=str(r.get("baseline_max_abs", 0)),
                                       after_abs=str(r.get("stock_max_abs", 0)),
                                       output_sha256=r["result"].get("digest", "")))
            for suite in (*PAIRED, *EXTRA):
                first, data, skip, ids = collect(root, host, args.tag, net, suite)
                if suite in checks:
                    check(all(signature(r) == signature(checks[suite][i]) for i, r in first.items()), (suite, net, host))
                times.extend(data)
                excluded.extend(skip)
                longer = rerun(root, host, args.tag, net, suite, first, ids, "long")
                reruns.extend(longer)
                if args.controls and suite != "repeat":
                    selected = control_ids(suite, data, longer)
                    controls.extend(rerun(root, host, args.tag, net, suite, first, selected, "control"))
            a, b = [records(root, tag, "trace", net, "grid") for tag in ("start", args.tag)]
            for i, r in sorted(b.items()):
                orig = checks["grid"][i]
                check(signature(r) == signature(orig), (host, net, i))
                check(a[i]["result"] == orig.get("baseline-change", orig["result"]), (host, net, i))
                trace.append(dict(**info(host, net, "grid", r), before_mask=a[i]["mask"], after_mask=r["mask"],
                                  before_bits=width(a[i]["mask"]), after_bits=width(r["mask"])))

    valid = [r for r in times if r["reference"] == "NumPy"]
    main_set = [r for r in valid if r["suite"] in PAIRED]
    check(len(main_set) == 4 * 38 * 15, len(main_set))
    slow = sorted((r for r in valid if r["after_npy_ns"] < 1), key=lambda r: r["after_npy_ns"])
    coverage = []
    for (host, net, op), items in group(trace, "host", "net", "function").items():
        coverage.append(dict(host=host, net=net, function=op, cases=len(items),
                             before=sum(r["before_bits"] > 0 for r in items),
                             after=sum(r["after_bits"] > 0 for r in items)))
    for name, records_ in (
        ("timings", times), ("exclusions", excluded), ("rechecks", reruns), ("controls", controls),
        ("broad", broad), ("broad-parity", broad_parity), ("broad-rechecks", broad_rechecks),
        ("below-numpy", slow), ("parity", parity), ("simd", trace), ("coverage", coverage),
        ("overall", list(aggregate(main_set, "host", "net"))),
        ("summary", list(aggregate(main_set, "host", "net", "function"))),
        ("suites", list(aggregate(valid, "host", "net", "suite", "function"))),
        ("layouts", list(aggregate([r for r in main_set if r["suite"] == "grid"], "host", "net", "layout"))),
        ("dtypes", list(aggregate([r for r in times if r["suite"] in PAIRED], "host", "net", "function", "dtype")))
    ):
        if records_:
            table(args.out / (name + ".csv"), records_)
        print(name, len(records_))
    print(Counter(r["verdict"] for r in parity))


if __name__ == "__main__":
    main()
