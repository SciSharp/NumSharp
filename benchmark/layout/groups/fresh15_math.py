"""Per-element checks for ranked real unary and arctan2 streams, including 10M."""
import argparse
import csv
import hashlib
import tempfile
from pathlib import Path

from run import compare, np, pin, validate, worker
from fresh15 import GROUPS
from real_math import campaign, fixture
SCREEN = Path(__file__).resolve().parents[3] / "docs/plans/journey5-fresh15-screen.csv"


def check(path, send, case):
    _, op, dtype, _, (n,), k = case
    record = {}

    def compare_values(request, a, expected, actual):
        verdict = compare(op, a, expected, actual, k)
        record["numpy_digest"] = hashlib.sha256(expected.tobytes()).hexdigest()
        if verdict in ("ulp", "exact"):
            # compare() has already checked signs, signed zeros and nonfinite
            # classes. Walk the finite absolute bit differences in bounded blocks.
            count = peak = 0
            bits = np.dtype(f"u{expected.itemsize}")
            for i in range(0, n, 65536):
                x = expected[i:i + 65536]
                y = actual[i:i + 65536]
                mask = np.isfinite(x)
                x, y = x[mask].view(bits), y[mask].view(bits)
                distance = np.maximum(x, y) - np.minimum(x, y)
                peak = max(peak, int(distance.max(initial=0)))
                count += int(np.count_nonzero(distance))
            record.update(different_finite=count, max_ulp=peak)
        return verdict

    tag, _ = validate(case, path, send, record, fixture, audit_output=True, compare_result=compare_values)
    assert tag in ("exact", "ulp"), (case, tag, record)
    assert record["output_flags"] == record["numpy_flags"]
    assert record["output_strides"] == record["numpy_strides"]
    return dict(member=op, dtype=dtype, size=n, check=tag, output=record["actual"],
                input_hash=record["hash"][:16], right_hash=record.get("right", "")[:16],
                digest=record["digest"][:16], numpy_digest=record["numpy_digest"][:16],
                different_finite=record["different_finite"], max_ulp=record["max_ulp"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--screen", type=Path, default=SCREEN)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    pin(args.cpus)
    np.seterr(all="ignore")
    math = {op for g in ("Inverse hyperbolic", "Inverse trig", "Circular trig", "Hyperbolic", "Exponential", "Logarithms")
            for op in GROUPS[g]}
    with args.screen.open(encoding="utf8", newline="") as file:
        ranked = {(r["member"], r["dtype"], int(r["tier"])) for r in csv.DictReader(file)
                  if r["status"] == "ranked" and r["member"] in math}
    selected = [c for c in campaign() if c[0] == "official" and (c[1], c[2], c[4][0]) in ranked]
    assert len(selected) == len(ranked)
    # Keep all three input sizes for the same operation and dtype on one CPU set.
    subsets = sorted({(o, dt) for o, dt, n in ranked})[args.part::args.parts]
    with tempfile.TemporaryDirectory() as tmp, worker(args.dll.resolve(), Path(tmp)) as send, \
            args.output.open("x", newline="") as dst:
        writer = None
        for case in selected:
            if (case[1], case[2]) not in subsets:
                continue
            row = check(Path(tmp), send, case)
            if writer is None:
                writer = csv.DictWriter(dst, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            dst.flush()


if __name__ == "__main__":
    main()
