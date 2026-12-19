"""Score a pinned sweep. Reject a whole interleaved round when its monitor window is flagged."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import tempfile

from matrix import cases, TYPES


def save(path, data):
    fields = list(dict.fromkeys(k for item in data for k in item))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in data:
            w.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in r.items()})


def judge(rows, core, monitor):
    if not monitor:
        return
    from paired_rerun import judge_all  # worker2 bench-tools, on PYTHONPATH when grading a monitored run
    windows = []
    keys = []
    for r in rows:
        for k, w in enumerate(r.get("rounds", [])):
            windows.append(dict(id=str(len(keys)), core=core, fixed_mhz=0,
                                start=min(v[0] for v in w.values()), end=max(v[1] for v in w.values())))
            keys.append((r, k))
    rejected = Counter()
    if windows:
        verdicts = judge_all([str(monitor)], windows)
        if len(verdicts) != len(keys):
            raise ValueError("Incomplete interference check")
        for v in verdicts:
            r, k = keys[int(v["id"])]
            if v["flags"]:
                rejected.update(v["flags"])
                r.setdefault("reject", {})[k] = v["flags"]
    print(core, len(windows), dict(rejected), flush=True)


def score(r, c, core):
    item = dict(id=r["id"], **c._asdict(), core=core, flags=r["flags"], stock=r["stock"])
    item["shape"] = "x".join(map(str, c.shape)) or "scalar"
    item["proxy"] = int(c.dtype in TYPES or c.rhs in TYPES)
    if "rounds" not in r:
        item["status"] = "untimed"
        return item
    rejected = r.get("reject", {})
    valid = [x for k, x in enumerate(r["rounds"]) if k not in rejected]
    item.update(rounds=len(valid), rejected=json.dumps(rejected, separators=(",", ":")))
    if len(valid) < 3:
        item["status"] = "noise"
        return item
    for side in valid[0]:
        times = [w[side][2] / w[side][3] / 1e3 for w in valid]
        item[side + "_us"] = min(times)
        item[side + "_med"] = median(times)
    for kind in ("us", "med"):
        for a, b, key in [("np", "stock", "ratio"), ("stock", "wide", "wide_gain"),
                          ("scalar", "stock", "gain"), ("narrow", "stock", "avx_gain"),
                          ("no512", "stock", "isa_gain"), ("baseline", "stock", "revision_gain")]:
            if a in valid[0] and b in valid[0]:
                item[key + ("_med" if kind == "med" else "")] = item[a+"_"+kind] / item[b+"_"+kind]
    item["status"] = ("proxy" if item["proxy"] else
                      "floor" if min(item[s+"_us"] for s in valid[0]) < 1 else
                      "outlier" if item["ratio"] > 20 else "measured")
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--monitor", type=Path, help="worker2 bench_monitor.py log (.gz)")
    parser.add_argument("--cores", type=int, nargs="+", help="Physical CPU for each file index, AFTER rotation")
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--flat-arg", action="store_true")
    args = parser.parse_args()
    if args.monitor and not args.cores:
        parser.error("--monitor requires --cores")
    fixtures = list(cases(args.flat_arg))
    table = {}
    with tempfile.TemporaryDirectory() as temp:
        monitor = None
        if args.monitor:
            monitor = Path(temp, "monitor.jsonl")
            monitor.write_bytes(gzip.decompress(args.monitor.read_bytes()))
        for f in sorted(args.directory.glob("*.jsonl")):
            core = args.cores[int(f.stem)] if args.cores else ""
            with f.open(encoding="utf-8") as source:
                rows = [json.loads(t) for t in source]
            judge(rows, core, monitor)
            for r in rows:
                i = r["id"]
                if i in table:
                    raise ValueError(f"Duplicate ID {i}")
                table[i] = score(r, fixtures[i], core)
    if not table:
        raise ValueError("No data")
    ordered = [table[i] for i in sorted(table)]
    print(args.directory, len(table), Counter(r["status"] for r in ordered))
    save(args.directory.with_suffix(".csv"), ordered)
    if args.retry:
        args.retry.write_text(" ".join(str(r["id"]) for r in ordered if r["status"] == "noise"))


if __name__ == "__main__":
    main()
