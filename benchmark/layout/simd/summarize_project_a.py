"""Validate and summarize project_a.py runs. Keep every measured cell and the exclusions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import geometric_mean as gm, median
from tempfile import TemporaryDirectory

from matrix import cases as audit_cases, np, prepare
from project_a import cases


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(s) for s in stream]


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def check(condition, context):
    if not condition:
        raise ValueError(context)


def signature(r):
    return r["hash"], r["flags"], r["strides"], r["reference"], r["result"], r["stock"]


def verdicts(path, suite, modes):
    rows = read(path)
    plan = list(cases(suite))
    check(sorted(r["id"] for r in rows) == list(range(len(plan))), path)
    for r in rows:
        c = plan[r["id"]]
        check(all(r[k] == (list(v) if k == "shape" else v) for k, v in c._asdict().items()), (path, r["id"]))
        if c.layout == "swapped":
            # Non-native views are rejected at construction, before a ufunc can run.
            check(r["stock"] == "setup" and r["result"].get("setup") == "NotSupportedException"
                  and "non-native byte order" in r["result"]["message"], (path, r["id"], r["result"]))
        else:
            check(r["stock"] in ("exact", "both-raise"), (path, r["id"], r["stock"]))
        check(all(r[m] == r["stock"] for m in modes), (path, r["id"], modes))
        check(not any(k.endswith("-change") for k in r), (path, r["id"], r["result"]))
    return {r["id"]: r for r in rows}


def compare_metadata(c, r, temp):
    # Keep NumPy scalars as scalars here. np.asarray would change their writeable flag.
    _, _, _, _, call = prepare(c, temp)
    result = r["result"]
    try:
        actual = call()
    except (TypeError, ValueError, OverflowError, IndexError) as exc:
        check(result.get("error") == type(exc).__qualname__.lstrip("_"), (c, type(exc), result))
        check(result["message"] == str(exc), (c, str(exc), result["message"]))
        return
    flags = "".join(tag if actual.flags[name] else "-" for tag, name in
                    zip("CFOWA", ("C_CONTIGUOUS", "F_CONTIGUOUS", "OWNDATA", "WRITEABLE", "ALIGNED")))
    check(flags == result["flags"], (c, flags, result))
    strides = [v * (2 if result["dtype"] == "Decimal" else 1) for v in actual.strides]
    check(strides == result["strides"], (c, strides, result))
    check(result["outputIdentity"] and result["unchanged"], (c, result))


def ms(row, key, reducer=min):
    return reducer(q[key][2] / q[key][3] / 1e6 for q in row["rounds"])


def measures(host, net, suite, runs):
    first = runs[0]
    check(all(signature(first) == signature(r) for r in runs), (host, net, first["id"]))
    item = dict(host=host, net=net, suite=suite, id=first["id"], function=first["op"], dtype=first["dtype"],
                shape="x".join(map(str, first["shape"])), layout=first["layout"], mode=first["mode"],
                reference={"char": "uint16 proxy", "decimal": "float64 proxy"}.get(first["dtype"], "NumPy"),
                check=first["stock"], passes=len(runs))
    if item["check"] == "both-raise":
        check(all("rounds" not in r for r in runs), (host, net, first["id"]))
        return item
    for side, name in [("np", "numpy"), ("baseline", "before"), ("stock", "after"), ("pool", "allocation")]:
        if side == "pool" and side not in first:
            item[name + "_ms"] = ""
        else:
            item[name + "_ms"] = gm(ms(r, side) for r in runs)
    item.update(before_npy_ns=item["numpy_ms"] / item["before_ms"],
                after_npy_ns=item["numpy_ms"] / item["after_ms"], gain=item["before_ms"] / item["after_ms"],
                median_gain=gm(ms(r, "baseline", median) / ms(r, "stock", median) for r in runs),
                gain_1=ms(first, "baseline") / ms(first, "stock"),
                gain_2=ms(runs[1], "baseline") / ms(runs[1], "stock") if len(runs) == 2 else "",
                repeat_loss=int(len(runs) == 2 and all(ms(r, "baseline") / ms(r, "stock") < 0.95 for r in runs)))
    return item


def aggregates(items, dtype=False):
    keys = ["host", "net", "suite", "function"] + (["dtype"] if dtype else [])
    good = [r for r in items if r["check"] == "exact" and r["suite"] != "large"
            and (dtype or r["reference"] == "NumPy")]
    for key, rows in group(good, *keys).items():
        out = dict(zip(keys, key), cases=len(rows))
        for metric in ("before_npy_ns", "after_npy_ns", "gain", "median_gain"):
            out[metric] = gm(r[metric] for r in rows)
        out.update(ahead_before=sum(r["before_npy_ns"] > 1 for r in rows),
                   ahead_after=sum(r["after_npy_ns"] > 1 for r in rows),
                   losses=sum(r["repeat_loss"] for r in rows))
        yield out


def needs_recheck(item):
    if item["check"] != "exact" or item["passes"] != 2:
        return False
    g1, g2 = item["gain_1"], item["gain_2"]
    return item["repeat_loss"] or (min(g1, g2) < 0.8 and g1 * g2 < 0.88)


def select(source, tag, out):
    for net in (8, 10):
        for suite in ("dense", "grid"):
            a, b = (verdicts(source / f"{tag}-{order}-{net}-{suite}.jsonl", suite, ("stock", "baseline"))
                    for order in ("first", "repeat"))
            ids = [str(i) for i in sorted(a) if needs_recheck(measures("", net, suite, [a[i], b[i]]))]
            (out / f"long-{net}-{suite}.ids").write_text(" ".join(ids))
            print(net, suite, len(ids))


def followups(source, tag, net, suite, reference, expected):
    """Longer runs for losses and possible noise. Never replace a screening measurement."""
    checks = []
    for order in ("retryA", "retryB"):
        file = source / f"{tag}-{order}-{net}-{suite}.jsonl"
        rows = read(file) if file.exists() else []
        for r in rows:
            check(signature(reference[r["id"]]) == signature(r), (file, r["id"]))
            check(r["baseline"] == r["stock"] == "exact" and "baseline-change" not in r, (file, r["id"]))
        checks.append({r["id"]: r for r in rows})
        check(len(checks[-1]) == len(rows), file)
    first, second = checks
    check(first.keys() == second.keys() == expected, (net, suite, first.keys() ^ expected))
    return [(first[i], second[i]) for i in sorted(first)]


def big_results(source, tag, host, net, trial):
    """The independent large-results probe records pool hits, faults and reversed build order."""
    def read_csv(file):
        with (source / f"{tag}-{file}").open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def stat(rows, column="ms", fn=min):
        return fn(float(r[column]) for r in rows)

    for order in ("main", "reverse"):
        data = read_csv(f"big-{order}-{net}.csv")
        twins = read_csv(f"big-{order}-np.csv")
        operations = {"clip", "rint", "negative", "conjugate", "negative_out"}
        check(len(twins) == len(operations) and {r["op"] for r in twins} == operations, (host, order))
        check(all(r["n"] == "10000000" for r in twins), (host, order))
        for twin in twins:
            op = twin["op"]
            sides = ("0", "1") if order == "main" else ("1", "0")
            a, b = [[r for r in data if r["op"] == op and r["side"] == side] for side in sides]
            check(len(a) == len(b) == 11, (net, order, op))
            check(all(r["n"] == twin["n"] for r in a + b), (net, order, op))
            numpy = float(twin["best"])
            yield dict(host=host, net=net, function=op, n=int(twin["n"]), trial=trial, order=order, numpy_ms=numpy,
                       before_ms=stat(a), after_ms=stat(b), before_npy_ns=numpy / stat(a),
                       after_npy_ns=numpy / stat(b), gain=stat(a) / stat(b),
                       median_gain=stat(a, fn=median) / stat(b, fn=median),
                       before_pool_hits=stat(a, "hits", median), after_pool_hits=stat(b, "hits", median),
                       before_faults=stat(a, "minflt", median) if host == "worker1" else "",
                       after_faults=stat(b, "minflt", median) if host == "worker1" else "")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Inputs under windows/ and worker1/")
    cli.add_argument("out", type=Path)
    cli.add_argument("--tag", default="c8")
    cli.add_argument("--confirm", help="Prefix for a second independent pair of large-result runs")
    cli.add_argument("--select", action="store_true", help="Write longer-run ID lists for one host")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    check(np.__version__ == "2.5.4", np.__version__)
    if args.select:
        select(args.root, args.tag, args.out)
        return
    np.seterr(all="ignore")
    checks, timings, traces, large, repeats = [], [], [], [], []
    matrix = list(audit_cases())
    known = {}
    for host in ("windows", "worker1"):
        source = args.root / host
        modes = ("stock", "baseline", "scalar") + (("narrow",) if host == "windows" else ())
        for net in (8, 10):
            def load(tag, suite):
                file = source / f"{args.tag}-{tag}-{net}-{suite}.jsonl"
                required = modes if tag == "checks" else ("stock", "baseline") + (() if suite == "grid" else ("pool",))
                return verdicts(file, suite, required)

            with TemporaryDirectory() as temp:
                for suite in ("grid", "edges", "views"):
                    results = load("checks", suite)
                    for i, case in enumerate(cases(suite)):
                        row = results[i]
                        k = suite, i
                        if k not in known:
                            if case.layout != "swapped":
                                compare_metadata(case, row, Path(temp))
                            known[k] = signature(row)
                        check(known[k] == signature(row), (host, net, k))
                    for (op, dtype, profile), rr in group(results.values(), "op", "dtype", "profile").items():
                        counts = Counter(r["stock"] for r in rr)
                        checks.append(dict(host=host, net=net, function=op, dtype=dtype, profile=profile,
                                           suite=suite, cases=len(rr), exact=counts["exact"], refused=counts["both-raise"],
                                           unsupported_view=counts["setup"],
                                           modes=" ".join(modes)))
            for suite in ("dense", "grid", "large"):
                runs = [load(t, suite) for t in (("first",) if suite == "large" else ("first", "repeat"))]
                alerts = set()
                for i in sorted(runs[0]):
                    if suite == "grid":
                        check(known[suite, i] == signature(runs[0][i]), (host, net, suite, i))
                    item = measures(host, net, suite, [r[i] for r in runs])
                    timings.append(item)
                    if needs_recheck(item):
                        alerts.add(i)
                if suite != "large":
                    for pair in followups(source, args.tag, net, suite, runs[0], alerts):
                        repeats.append(measures(host, net, suite, pair))
            large.extend(big_results(source, args.tag, host, net, 1))
            if args.confirm:
                large.extend(big_results(source, args.confirm, host, net, 2))
            trace = read(source / f"{args.tag}-audit{net}.jsonl")
            by_case = {c: i for i, c in enumerate(cases("grid"))}
            check({matrix[r["id"]] for r in trace} == set(by_case) and len(trace) == len(by_case), (host, net))
            for r in trace:
                c = matrix[r["id"]]
                check("trace-stock-change" not in r and signature(r) == known["grid", by_case[c]], (host, net, c))
                mask = r["trace-stock"]
                vector = (mask | (mask >> 4)) & 15
                traces.append(dict(host=host, net=net, function=c.op, dtype=c.dtype, layout=c.layout, mask=mask,
                                   width=32 << vector.bit_length() if vector else 0, check=r["stock"]))
    for name, items in [("parity", checks), ("timings", timings), ("simd", traces),
                        ("large", large), ("rechecks", repeats),
                        ("summary", list(aggregates(timings))), ("dtypes", list(aggregates(timings, True)))]:
        if items:
            table(args.out / f"{name}.csv", items)
        print(name, len(items))


if __name__ == "__main__":
    main()
