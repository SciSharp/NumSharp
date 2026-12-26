"""Join the independent coverage, parity and timing evidence, preserving all exclusions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from audit import ACCEPT, OPTIONS
from grade import save
from matrix import cases, CODES, LAYOUTS, OPS, MORE, TYPES


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read(path, delimiter=","):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def width(mask):
    return 32 << mask.bit_length() if mask else 0


def route(row, mode):
    if row[mode] == "both-raise":
        return "E"
    if row[mode] == "setup":
        return "U"
    if row[mode] not in ACCEPT:
        return "!"
    if "trace-" + mode + "-change" in row:
        return "?"
    v = row["trace-" + mode]
    bits = width((v | v >> 4) & 15)
    if bits:
        return {64: "1", 128: "2", 256: "4", 512: "8"}[bits]
    if (v >> 8 | v >> 12) & 15:
        return "M"
    if v & 0x110000:
        return "F"
    return "-"


def entries(root):
    seen = Counter()
    ops = defaultdict(Counter)
    errors = Counter()
    path = root / "corpus.jsonl"
    if not path.exists():
        return seen
    for item in records(path):
        if item["error"]:
            errors[item["error"]] += 1
            continue
        seen.update(item["hits"])
        k = (item["Op"], item["dtype"] or "", item["Layout"] or "")
        ops[k]["calls"] += 1
        mask = item["mask"]
        bits = width((mask | (mask >> 4)) & 15)
        ops[k]["v" + str(bits)] += 1
    save(root / "corpus-ops.csv", [
        {"op": op, "first_dtype": t, "layout": layout, **counts}
        for (op, t, layout), counts in sorted(ops.items())])
    print("corpus", sum(v["calls"] for v in ops.values()), len({k[0] for k in ops}), len(seen), errors)
    return seen


def inventory(root, dest):
    seen = entries(root)
    tests = set()
    if (root / "unit-entries.txt").exists():
        tests = set(map(int, (root / "unit-entries.txt").read_text().split()))
    variants = defaultdict(list)
    for op in OPS + MORE:
        name = op.split(".")[0]
        owner = ("FourierModule" if "fft" in name else
                 "NDArray" if name in ("cast", "byteswap") else "np")
        variants["NumSharp." + owner, "astype" if name == "cast" else name].append(op)
    counts, sites = {}, {}
    for fw in (10, 8):
        api = list(read(root / f"vector{fw}.surface.tsv", "\t"))
        if fw == 10 and seen:
            if api != list(read(root / "entry10.surface.tsv", "\t")):
                raise ValueError("Entry index differs from traced surface")
        counts[fw] = Counter((a["type"], a["method"]) for a in api)
        sites[fw] = defaultdict(Counter)
        if fw == 10:
            hit = Counter((api[i]["type"], api[i]["method"]) for i in seen)
            if tests and api != list(read(root / "unittest.surface.tsv", "\t")):
                raise ValueError("Entry index differs from unit surface")
            unit = Counter((api[i]["type"], api[i]["method"]) for i in tests)
            combined = Counter((api[i]["type"], api[i]["method"]) for i in tests | set(seen))
        for x in read(root / f"vector{fw}.tsv", "\t"):
            bits = int(x["bits"])
            t = (x["type"], x["method"])
            sites[fw][t]["math" if bits & 65536 else "scalar" if bits & 131072 else
                         "transfer" if bits & 3840 else "vector"] += 1
        print("surface", fw, len(api), len({k[0] for k in counts[fw]}), len(counts[fw]),
              sum(sites[fw].values(), Counter()))
    keys = counts[10].keys() | counts[8].keys()
    if variants.keys() - keys:
        raise ValueError(variants.keys() - keys)
    result = []
    for t in sorted(keys):
        row = dict(type=t[0], method=t[1], overloads10=counts[10][t], overloads8=counts[8][t],
                   grid_names=" ".join(variants.get(t, [])), corpus_overloads_seen=hit[t] if seen else "",
                   test_overloads_seen=unit[t] if tests else "", unique_overloads_seen=combined[t])
        for fw in (10, 8):
            for category in ("vector", "transfer", "math", "scalar"):
                row[category+str(fw)] = sites[fw][t][category]
        result.append(row)
    save(dest / "simd-surface.csv", result)
    for name in ("NumSharp.np", None):
        q = [t for t in keys if not name or t[0] == name]
        print(name or "all", "groups", len(q), "grid", sum(t in variants for t in q),
              "entries", sum(t in hit for t in q), "union", sum(t in combined for t in q),
              "overloads", sum(combined[t] for t in q))


def load_timings(root, names):
    table = {}
    for name in names:
        path = root / (name + ".csv")
        if not path.exists():
            continue
        for row in read(path):
            i = int(row["id"])
            if i in table and table[i]["status"] != "noise":
                raise ValueError(f"Unexpected replacement of {i}")
            table[i] = row
    return table


def confirmations(root, dest):
    result = []
    for label, runs in [("focus", ["focus"]), ("controls", ["controls"]),
                        ("revision", ["revision"]), ("reverse", ["confirmab", "redo"]), ("longer", ["longer"])]:
        for row in load_timings(root, runs).values():
            result.append(dict(trial=label, **{k: v for k, v in row.items() if k not in ("rejected", "core")}))
    if result:
        save(dest / "simd-timings.csv", result)


def compare_runs(root, reference, names):
    fields = ("hash", "flags", "strides", "right", "reference", "stock", "result")
    def signature(row):
        return tuple(row.get(k) for k in fields)
    expected = {r["id"]: signature(r) for f in (root / reference).glob("*.jsonl") for r in records(f)}
    for name in names:
        if not (root / name).is_dir():
            continue
        seen = set()
        changed = []
        for f in (root / name).glob("*.jsonl"):
            for row in records(f):
                i = row["id"]
                if i in seen:
                    raise ValueError(f"Duplicate ID {i} in {name}")
                seen.add(i)
                if signature(row) != expected[i] or "baseline-change" in row:
                    changed.append(i)
        if name in ("stats", "baseline") and expected.keys() != seen:
            raise ValueError(f"Missing IDs in {name}")
        print(reference, name, len(seen), "changed", len(changed))
        if changed:
            raise ValueError(f"Changed inputs or results in {name} for IDs {changed[:20]}")


def audit(root, dest, folder, modes, timings):
    fixtures = list(cases())
    table = {}
    grid = defaultdict(dict)
    for path in sorted((root / folder).glob("*.jsonl")):
        for x in records(path):
            i = x["id"]
            c = fixtures[i]
            if i in table:
                raise ValueError(f"Duplicate ID {i}")
            out = x["result"]
            t = timings.get(i, {})
            if t and (t["stock"] != x["stock"] or t["op"] != c.op or t["flags"] != x["flags"]):
                raise ValueError(f"Measurement fixture mismatch {i}")
            r = dict(id=i, **c._asdict(), flags=x["flags"], strides=" ".join(map(str, x["strides"])),
                     reference=x["reference"], actual=out.get("dtype", out.get("error", out.get("setup", ""))),
                     check=x["stock"], proxy=int(c.dtype in TYPES or c.rhs in TYPES))
            r["shape"] = "x".join(map(str, c.shape)) or "scalar"
            r["output_flags"] = out.get("flags", "")
            r["changes"] = " ".join(k for k in modes if k+"-change" in x)
            for mode in modes:
                r["path_"+mode] = route(x, mode)
                r["bits_"+mode] = x["trace-"+mode]
            for k, v in t.items():
                if k not in r and k != "stock":
                    r[k] = v
            table[i] = r
            if c.profile in ("grid", "extra"):
                grid[c.op, c.dtype][c.layout] = r
    if len(table) != len(fixtures) or len(grid) != (len(OPS) + len(MORE)) * len(CODES):
        raise ValueError(f"Incomplete audit {folder}")
    rows = [table[i] for i in range(len(table))]
    save(root / (folder + "-details.csv"), rows)
    print(folder, len(rows), Counter(r["check"] for r in rows))
    summary = []
    for (op, dtype), states in sorted(grid.items()):
        samples = [states[k] for k in LAYOUTS]
        eligible = [x for x in samples if x.get("status") == "measured"]
        row = dict(op=op, dtype=dtype)
        for mode in modes:
            row[mode] = "".join(r["path_"+mode] for r in samples)
        row["timed"] = len(eligible)
        for key in ("ratio", "gain", "wide_gain"):
            if eligible and key in eligible[0]:
                row[key] = round(median(float(r[key]) for r in eligible), 4)
        summary.append(row)
    save((dest / "simd-grid.csv") if folder == "final" else root / (folder+"-grid.csv"), summary)
    for mode in modes:
        print(mode, Counter("".join(x[mode] for x in summary)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--desktop", action="store_true")
    args = p.parse_args()
    root, dest = args.root, args.dest
    dest.mkdir(exist_ok=True, parents=True)
    inventory(root, dest)
    compare_runs(root, "final", ["baseline", "stats", "retry", "focus", "controls", "revision", "confirmab", "redo", "longer"])
    audit(root, dest, "final", list(OPTIONS), load_timings(root, ["stats", "retry"]))
    confirmations(root, dest)
    if args.desktop:
        for fw in ("10", "8"):
            compare_runs(root, "final"+fw, ["wtime"+fw])
            audit(root, dest, "final"+fw, ["stock"], load_timings(root, ["wtime"+fw]))


if __name__ == "__main__":
    main()
