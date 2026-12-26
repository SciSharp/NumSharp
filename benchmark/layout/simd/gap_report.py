"""Summarize the journey5 replay. Times are per call, using the fastest warmed round."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import geometric_mean

from matrix import cases

PRIMARY = ("a-grid", "a-dense", "b-grid", "b-rows", "b-dense", "b-values",
           "c-grid", "c-dense", "d-grid", "d-dense")
EXTRA = ("a-large", "b-large", "c-broad", "c-repeat", "c-large", "d-broad", "d-repeat")
PROXIES = {"char", "decimal"}


def read(file):
    with file.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def timing(r):
    def best(key):
        return min(q[key][2] / q[key][3] for q in r["rounds"])
    if r["stock"] not in ("exact", "ulp") or r["baseline"] not in ("exact", "ulp"):
        raise ValueError(f"Unexpected timing for {r['op']} {r['dtype']} {r['id']}")
    ref, old, new = map(best, ("np", "baseline", "stock"))
    return dict(before=ref / old, after=ref / new, gain=old / new,
                numpy_us=ref / 1000, old_us=old / 1000, new_us=new / 1000)


def summarize(rows):
    data = dict(calls=len(rows))
    for k in ("before", "after", "gain"):
        data[k] = round(geometric_mean(r[k] for r in rows), 5)
    data.update(below_before=sum(r["before"] < 1 for r in rows),
                below_after=sum(r["after"] < 1 for r in rows),
                crossed_up=sum(r["before"] < 1 <= r["after"] for r in rows),
                crossed_down=sum(r["after"] < 1 <= r["before"] for r in rows))
    return data


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, group), **summarize(values)) for group, values in sorted(groups.items())]


def measurements(folder, host, net, run, suites):
    for suite in suites:
        filename = folder / f"{run.format(net=net)}-{suite}.jsonl"
        if not filename.exists() and run.endswith("confirm"):
            continue
        for r in read(filename):
            if r["dtype"] in PROXIES or "rounds" not in r:
                continue
            yield dict(host=host, net=net, project=suite[0].upper(), suite=suite[2:], id=r["id"],
                       function=r["op"], dtype=r["dtype"], layout=r["layout"], mode=r["mode"],
                       shape="x".join(map(str, r["shape"])), profile=r["profile"], hash=r["hash"],
                       **timing(r))


def key(r):
    return r["host"], str(r["net"]), r["project"], r["suite"], int(r["id"])


def compact(r):
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Lab directory with results/ and worker/results/")
    parser.add_argument("out", type=Path)
    parser.add_argument("--history", type=Path, help="Original project-gaps.csv or the previous backlog.csv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    primary, extras, controls, issues, census, cancellation = [], [], [], [], [], []
    matrix = list(cases())
    for host, folder in (("windows", args.root / "results"), ("worker1", args.root / "worker/results")):
        for net in ("8", "10"):
            first = list(measurements(folder, host, net, "p6-{net}-all", PRIMARY))
            second = list(measurements(folder, host, net, "p11-{net}-all", PRIMARY))
            check = list(measurements(folder, host, net, "p8-{net}-recheck", PRIMARY))
            followup = {key(r): r for r in measurements(folder, host, net, "p11-{net}-confirm", PRIMARY)}
            extras.extend(measurements(folder, host, net, "p11-{net}-extra", EXTRA))
            for file in sorted(folder.glob(f"p11-{net}-cancel-c-*.jsonl")):
                for r in read(file):
                    modes = ("stock", "narrow", "scalar") if host == "windows" else ("stock", "scalar")
                    if r["baseline"] != "value" or any(r[m] not in ("exact", "ulp") or m + "-change" in r for m in modes):
                        raise ValueError(f"Cancellation replay failed for {file} {r['id']}")
                    cancellation.append(dict(host=host, net=net, function=r["op"], suite=file.stem.split("-")[-1],
                                             id=r["id"], layout=r["layout"], hash=r["hash"], before=r["baseline_ulp"],
                                             after=r.get("stock_ulp", 0), status=r["stock"], modes="+".join(modes)))
            prev = {key(r): r for r in first}
            longer = {key(r): r for r in check}
            if len(prev) != 2297 or len(second) != 2297 or set(prev) != set(map(key, second)):
                raise ValueError(f"Incomplete comparison {host} .NET {net}")
            for r in second:
                a, b = prev[key(r)], longer.get(key(r))
                c = followup.get(key(r))
                if bool(c) != (r["after"] < 1 or r["gain"] < .82):
                    raise ValueError(f"Unexpected control selection for {key(r)}")
                for other in (a, b, c):
                    if other and any(other[k] != r[k] for k in ("function", "dtype", "layout", "hash", "mode", "shape")):
                        raise ValueError(f"Different inputs at {key(r)}")
                if r["after"] < 1 or r["gain"] < .82 or b:
                    controls.append(compact(dict(**r, first_ratio=a["after"], first_gain=a["gain"],
                                         control_ratio=b["after"] if b else "", control_gain=b["gain"] if b else "",
                                         confirm_ratio=c["after"] if c else "", confirm_gain=c["gain"] if c else "")))
            primary.extend(second)

            counts, differences = Counter(), Counter()
            audit = folder / f"p11-{net}-audit.jsonl"
            seen = set()
            for r in read(audit):
                i = r["id"]
                if i in seen:
                    raise ValueError(f"Duplicate {audit} {i}")
                seen.add(i)
                c = matrix[i]
                if c.dtype in PROXIES or c.rhs in PROXIES:
                    counts["proxy"] += 1
                    continue
                status = r["stock"]
                counts[status] += 1
                if status not in ("exact", "ulp", "tolerance", "order", "both-raise", "setup"):
                    differences[status, c.op, c.dtype] += 1
            if seen != set(range(len(matrix))):
                raise ValueError(f"Incomplete {audit}")
            census.append(dict(host=host, net=net, total=len(seen), **dict(sorted(counts.items()))))
            for (status, op, dtype), n in sorted(differences.items()):
                issues.append(dict(host=host, net=net, difference=status, function=op, dtype=dtype, cases=n))

    for name, fields in (("primary", ("host", "net")), ("projects", ("host", "net", "project")),
                         ("functions", ("host", "net", "function")), ("dtypes", ("host", "net", "function", "dtype"))):
        write(args.out / (name + ".csv"), aggregate(primary, fields))
    if len(cancellation) != 68:
        raise ValueError(f"Missing historical failures, found {len(cancellation)}")
    write(args.out / "timings.csv", [compact(r) for r in primary + extras])
    write(args.out / "cancellation.csv", cancellation)
    write(args.out / "controls.csv", controls)
    write(args.out / "audit.csv", issues)
    statuses = sorted(set().union(*(row.keys() for row in census)) - {"host", "net", "total"})
    write(args.out / "census.csv", [{k: row.get(k, 0) for k in ("host", "net", "total", *statuses)}
                                    for row in census])
    if args.history:
        index = {key(r): r for r in primary + extras}
        rows = []
        with args.history.open(encoding="utf-8-sig") as f:
            for old in csv.DictReader(f):
                r = index[key(old)]
                for field in ("function", "dtype", "layout"):
                    if r[field] != old[field]:
                        raise ValueError(f"Unmatched historical input {key(old)}")
                rows.append(compact(dict(**r, scope=old["scope"],
                                         historical=old.get("npy_ns_after", old.get("historical")))))
        if len(rows) != 1037 or len(set(map(key, rows))) != len(rows):
            raise ValueError("Expected 1,037 distinct historical cases")
        write(args.out / "backlog.csv", rows)
    print(summarize(primary))


if __name__ == "__main__":
    main()
