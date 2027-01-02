"""Validate and summarize two-host Project B runs, including slow and unsupported cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import geometric_mean as gm, median

from matrix import CODES, cases as inventory, np
from project_b import cases
from summarize_project_a import check, group, ms, read, table

SUITES = ("grid", "rows", "values", "dense", "large")
OUTCOMES = ("exact", "both-raise", "axis-suffix", "stable-zero", "unsupported")


def signature(r):
    return r["hash"], r["flags"], r["strides"], r["stock"], r["result"]


def records(src, tag, stage, net, suite, modes, expected=None):
    file = src / f"{tag}-{stage}-{net}-{suite}.jsonl"
    data = read(file) if expected or expected is None or file.exists() else []
    plan = list(cases(suite))
    ids = sorted(expected) if expected is not None else list(range(len(plan)))
    check(sorted(r["id"] for r in data) == ids, file)
    for r in data:
        c = plan[r["id"]]
        ctx = (file, r["id"])
        check(all(r[k] == (list(v) if k == "shape" else v) for k, v in c._asdict().items()), ctx)
        check(r["stock"] in OUTCOMES and all(r[m] == r["stock"] for m in modes), (ctx, r))
        if r["stock"] in ("exact", "stable-zero"):
            check(r["result"]["dtype"] == CODES[c.dtype], ctx)
        if stage not in ("check", "trace"):
            count = 3 if suite == "large" else 7
            if stage.startswith("long"):
                count = 13
            if stage.startswith("control") or stage.startswith("hot"):
                count = 7 if suite == "large" else 31
            check(r["stock"] == "exact" and len(r["rounds"]) == count, ctx)
            check(all(set(q) == {"stock", "baseline", "np"} for q in r["rounds"]), ctx)
        if stage == "trace":
            check(r["stock"] == "exact" and "mask" in r, ctx)
        if r["stock"] == "unsupported":
            check(c.layout == "swapped", ctx)
        if r["stock"] == "stable-zero":
            check(c.mode == "sort:-1:default:sort" and c.profile == "special", ctx)
    return {r["id"]: r for r in data}


def case_info(host, net, suite, r):
    _, axis, kind, form = r["mode"].split(":")
    return dict(host=host, net=net, suite=suite, id=r["id"], dtype=r["dtype"],
                reference={"char": "uint16 proxy", "decimal": "float64 proxy"}.get(r["dtype"], "NumPy"),
                shape="x".join(map(str, r["shape"])) or "scalar", layout=r["layout"],
                axis=axis, kind=kind, form=form, profile=r["profile"], flags="".join(
                    ch if v else "-" for ch, v in zip("CFOWA", r["flags"])),
                strides=" ".join(map(str, r["strides"])), input_sha256=r["hash"])


def timing(host, net, suite, runs):
    out = case_info(host, net, suite, runs[0])
    check(all(signature(r) == signature(runs[0]) for r in runs), out)
    for key, side in (("numpy", "np"), ("before", "baseline"), ("after", "stock")):
        out[key + "_ms"] = gm(ms(r, side) for r in runs)
    gains = [ms(r, "baseline") / ms(r, "stock") for r in runs]
    out.update(before_npy_ns=out["numpy_ms"] / out["before_ms"], after_npy_ns=out["numpy_ms"] / out["after_ms"],
               saved_ms=out["before_ms"] - out["after_ms"], gain=gm(gains),
               median_gain=gm(ms(r, "baseline", median) / ms(r, "stock", median) for r in runs),
               orders=len(runs), gain1=gains[0], gain2=gains[1] if len(gains) == 2 else "",
               repeat_loss=int(len(gains) == 2 and max(gains) < 0.95))
    return out


def alert(r):
    return r["repeat_loss"] or (r["orders"] == 2 and min(r["gain1"], r["gain2"]) < 0.80
                                and r["gain1"] * r["gain2"] < 0.88)


def pair(src, host, tag, net, suite):
    runs = [records(src, tag, stage, net, suite, ["baseline"])
            for stage in (("first",) if suite == "large" else ("first", "repeat"))]
    items = [timing(host, net, suite, [order[i] for order in runs]) for i in sorted(runs[0])]
    return runs[0], items, {r["id"] for r in items if alert(r)}


def select(src, tag, dest):
    for net in (8, 10):
        for suite in SUITES[:-1]:
            _, _, ids = pair(src, "", tag, net, suite)
            (dest / f"long-{net}-{suite}.ids").write_text(" ".join(map(str, sorted(ids))))
            print(net, suite, len(ids))


def width(mask):
    v = (mask | (mask >> 4)) & 15
    return 32 << v.bit_length() if v else 0


def row_traces(src, host, net, tag, checks):
    before, after = (records(src, name, "trace", net, "rows", []) for name in ("start", tag))
    for i, r in sorted(after.items()):
        check(signature(before[i]) == signature(r) == signature(checks[i]), (host, net, i))
        a, b = before[i]["mask"], r["mask"]
        yield dict(**case_info(host, net, "rows", r), before_mask=a, after_mask=b,
                   before_bits=width(a), after_bits=width(b))


def traces(src, host, net, tag, matrix):
    def gather(name):
        file = src / f"{name}-audit{net}.jsonl"
        rows = read(file)
        check(len(rows) == len(matrix) and {r["id"] for r in rows} == set(matrix), file)
        check(all("trace-stock-change" not in r for r in rows), file)
        return {r["id"]: r for r in rows}

    before, after = gather("start"), gather(tag)
    for i, c in matrix.items():
        a, b = before[i], after[i]
        check(signature(a) == signature(b), (host, net, i, a, b))
        yield dict(host=host, net=net, id=i, function=c.op, dtype=c.dtype, layout=c.layout,
                   before_mask=a["trace-stock"], after_mask=b["trace-stock"],
                   before_bits=width(a["trace-stock"]), after_bits=width(b["trace-stock"]), check=b["stock"])


def control_ids(src, host, net, tag, suite):
    _, rs, ids = pair(src, host, tag, net, suite)
    if suite == "large":
        return {r["id"] for r in rs if r["gain"] < 0.95 or r["median_gain"] < 0.95}
    a, b = [records(src, tag, stage, net, suite, ["baseline"], ids) for stage in ("longA", "longB")]
    followups = [timing(host, net, suite, [a[i], b[i]]) for i in sorted(ids)]
    return {r["id"] for r in followups if alert(r) or r["gain"] < 0.95 or r["median_gain"] < 0.95}


def controls(src, host, net, tag, suite, first):
    ids = control_ids(src, host, net, tag, suite)
    yield from reversed_pair(src, host, net, tag, suite, first, ids, "control")


def reversed_pair(src, host, net, tag, suite, first, ids, label):
    if not ids:
        return
    a, b = [records(src, tag, label + order, net, suite, ["baseline"], ids) for order in ("A", "B")]
    for i in sorted(ids):
        check(signature(first[i]) == signature(a[i]), (host, net, suite, i))
        # B reverses worker startup positions as well as traversal and side order.
        for q in b[i]["rounds"]:
            q["stock"], q["baseline"] = q["baseline"], q["stock"]
        yield timing(host, net, suite, [a[i], b[i]])


def aggregate(data, *keys):
    for key, rows in group(data, *keys).items():
        out = dict(zip(keys, key), cases=len(rows))
        for metric in ("before_npy_ns", "after_npy_ns", "gain", "median_gain"):
            out[metric] = gm(r[metric] for r in rows)
        out.update(ahead_before=sum(r["before_npy_ns"] > 1 for r in rows),
                   ahead_after=sum(r["after_npy_ns"] > 1 for r in rows),
                   losses=sum(r["repeat_loss"] for r in rows))
        yield out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("src", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--tag", default="v8")
    cli.add_argument("--select", action="store_true", help="Write the retiming IDs for one host")
    cli.add_argument("--select-controls", action="store_true", help="Select final controls after the longer retimings")
    cli.add_argument("--controls", action="store_true", help="Validate the swapped-process controls")
    cli.add_argument("--hotspot", action="store_true", help="Check the additional 1K floating-point runs")
    args = cli.parse_args()
    check(np.__version__ == "2.5.4", np.__version__)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.select:
        return select(args.src, args.tag, args.out)

    if args.select_controls:
        for net in (8, 10):
            for suite in SUITES:
                ids = control_ids(args.src, "", net, args.tag, suite)
                (args.out / f"control-{net}-{suite}.ids").write_text(" ".join(map(str, sorted(ids))))
                print(net, suite, len(ids), sorted(ids))
        return

    functions = "clip rint negative conjugate sort log10 expm1 cbrt arctan tan".split()
    matrix = {i: c for i, c in enumerate(inventory()) if c.profile == "grid" and c.op in functions}
    check(len(matrix) == 1950, len(matrix))
    parity, timings, followups, trace, short = [], [], [], [], []
    control, hotspot = [], []
    reference = {}
    for host in ("windows", "worker1"):
        src = args.src / host
        modes = ["stock", "baseline", "scalar"] + (["narrow"] if host == "windows" else [])
        for net in (8, 10):
            checks = {}
            for suite in ("edges", "intervals", "grid", "rows", "values"):
                checks[suite] = records(src, args.tag, "check", net, suite, modes)
                for i, r in sorted(checks[suite].items()):
                    sig = signature(r)
                    # ArgumentOutOfRangeException appends a platform newline.
                    normalized = json.dumps(sig, sort_keys=True).replace("\\r\\n", "\\n")
                    check(reference.setdefault((suite, i), normalized) == normalized, (host, net, suite, i))
                    parity.append(dict(**case_info(host, net, suite, r), verdict=r["stock"], modes=" ".join(modes),
                                       output_sha256=r["result"].get("digest", "")))
            for suite in SUITES:
                first, items, ids = pair(src, host, args.tag, net, suite)
                if suite in checks:
                    check(all(signature(r) == signature(checks[suite][i]) for i, r in first.items()), (host, net, suite))
                else:
                    for i, r in first.items():
                        sig = signature(r)
                        check(reference.setdefault((suite, i), sig) == sig, (host, net, suite, i))
                timings.extend(items)
                if args.controls:
                    control.extend(controls(src, host, net, args.tag, suite, first))
                if args.hotspot and suite == "dense":
                    floats = {i for i, r in first.items() if r["dtype"] in ("float32", "float64") and r["shape"] == [1000]}
                    check(len(floats) == 6, floats)
                    hotspot.extend(reversed_pair(src, host, net, args.tag, suite, first, floats, "hot"))
                if suite == "large":
                    continue
                reruns = [records(src, args.tag, stage, net, suite, ["baseline"], ids) for stage in ("longA", "longB")]
                for i in sorted(ids):
                    check(signature(first[i]) == signature(reruns[0][i]), (host, net, suite, i))
                    followups.append(timing(host, net, suite, [r[i] for r in reruns]))
            trace.extend(traces(src, host, net, args.tag, matrix))
            short.extend(row_traces(src, host, net, args.tag, checks["rows"]))

    valid = [r for r in timings if r["reference"] == "NumPy"]
    # Each size and input contributes once, even where three API spellings
    # share that exact input. Keep all forms separately in the raw tables.
    by_input = list(aggregate(valid, "host", "net", "dtype", "suite", "profile", "layout", "shape", "kind", "axis"))
    overall = []
    for dim in (["host", "net"], ["host", "net", "dtype"]):
        for key, rows in group(by_input, *dim).items():
            check(len(rows) == (507 if len(dim) == 2 else 39), key)
            metrics = ("before_npy_ns", "after_npy_ns", "gain", "median_gain")
            overall.append(dict(host=key[0], net=key[1], dtype=key[2] if len(dim) == 3 else "all",
                                inputs=len(rows), **{k: gm(r[k] for r in rows) for k in metrics}))
    slow = sorted((r for r in valid if r["after_npy_ns"] < 1), key=lambda r: r["after_npy_ns"])
    counts = []
    for (host, net, op), rows in group(trace, "host", "net", "function").items():
        counts.append(dict(host=host, net=net, function=op, cases=len(rows),
                           before=sum(r["before_bits"] > 0 for r in rows),
                           after=sum(r["after_bits"] > 0 for r in rows)))
    for name, rows in (
        ("timings", timings), ("overall", overall), ("rechecks", followups),
        ("controls", control), ("hotspot", hotspot), ("below-numpy", slow),
        ("summary", list(aggregate(valid, "host", "net", "suite"))),
        ("dtypes", list(aggregate(timings, "host", "net", "suite", "dtype"))),
        ("parity", parity), ("simd", trace), ("row-simd", short), ("coverage", counts)
    ):
        if rows:
            table(args.out / f"{name}.csv", rows)
        print(name, len(rows))
    print(Counter(r["verdict"] for r in parity))


if __name__ == "__main__":
    main()
