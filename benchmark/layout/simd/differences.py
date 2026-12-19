"""Recheck all changed outputs against raw baseline bits, separating NaN sign and payload."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from pathlib import Path
import tempfile

from audit import worker, OPTIONS, pin, NAMES, TYPES
from matrix import cases, np, prepare
from report import records


def difference(a, b):
    if a.dtype != b.dtype or a.size != b.size:
        return "dtype or size"
    if a.tobytes() == b.tobytes():
        return "same"
    if a.dtype.kind not in "fc":
        return "value"
    x, y = [u.ravel().view(u.real.dtype) for u in (a, b)]
    nx, ny = np.isnan(x), np.isnan(y)
    if not np.array_equal(nx, ny):
        return "NaN position"
    if x[~nx].tobytes() != y[~ny].tobytes():
        return "signed zero" if np.array_equal(x[~nx], y[~ny]) else "numeric"
    bits = np.dtype(f"u{x.itemsize}")
    delta = x[nx].view(bits) ^ y[ny].view(bits)
    sign = 1 << (8 * x.itemsize - 1)
    return "NaN sign" if np.all((delta == 0) | (delta == sign)) else "NaN payload"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--dll", required=True, type=Path)
    p.add_argument("--trace", required=True, type=Path)
    p.add_argument("--cpu", required=True, type=int)
    args = p.parse_args()
    pin([args.cpu])
    np.seterr(all="ignore")
    fixtures = list(cases())
    changed = {r["id"]: [k[:-7] for k in r if k.endswith("-change")]
               for f in args.source.glob("*.jsonl") for r in records(f)
               if any(k.endswith("-change") for k in r)}
    tally = Counter()
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, args.output.open("x", newline="") as out:
        path = Path(tmp)
        workers = {}
        for mode in OPTIONS:
            for prefix, dll in [("", args.dll), ("trace-", args.trace)]:
                workers[prefix+mode] = stack.enter_context(worker(dll, mode, path))[0]
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["id", "op", "dtype", "layout", "mode", "changed", "NumPy_vs_reference", "NumPy_vs_mode"])
        for i, modes in sorted(changed.items()):
            c = fixtures[i]
            request, _, _, _, call = prepare(c, path)
            expected = np.asarray(call())
            data = {}
            for key, send in workers.items():
                answer = send(request)
                if "digest" in answer:
                    # Only compare byte-compatible outputs here. Disagreements in metadata stay in the source file.
                    name = NAMES[answer["dtype"]]
                    dtype = np.dtype(TYPES.get(name, name))
                    data[key] = np.fromfile(path / "out.bin", dtype=dtype)
                if key not in modes:
                    continue
                ref = key[6:] if key.startswith("trace-") else "stock"
                if ref not in data or key not in data:
                    diff = ["no output", "", ""]
                else:
                    diff = [difference(data[ref], data[key]), difference(expected, data[ref]),
                            difference(expected, data[key])]
                w.writerow([i, c.op, c.dtype, c.layout, key, *diff])
                tally[key, diff[0]] += 1
    print(tally)


if __name__ == "__main__":
    main()
