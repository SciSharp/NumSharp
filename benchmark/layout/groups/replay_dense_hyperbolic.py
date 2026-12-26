"""Compare previously checked NumSharp outputs to a second live NumPy version."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cases import np, state


def main():
    np.seterr(all="ignore")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--trig", action="store_true", help="Use sin, cos and arctan fixtures")
    family.add_argument("--angles", action="store_true", help="Use dense angle fixtures")
    args = parser.parse_args()
    if args.trig:
        from dense_angles import trig_campaign as campaign, fixture
    elif args.angles:
        from dense_angles import campaign, fixture
    else:
        from dense_hyperbolic import campaign, fixture
    paths = args.paths
    data = [{r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} for path in paths]
    failures = 0
    with TemporaryDirectory() as folder:
        for i, case in enumerate(campaign()):
            _, a, _, fn = fixture(case, Path(folder))
            inp = state(a, "float64")
            out = fn()
            f = out.flags
            result = np.asarray(out)
            expected = {k: inp[k] for k in ("shape", "strides", "flags", "hash")}
            expected.update(dtype="float64", actual=result.dtype.name, output=list(result.shape),
                            output_flags=[f.c_contiguous, f.f_contiguous, f.owndata, f.writeable, f.aligned],
                            output_strides=list(result.strides), digest=hashlib.sha256(result.tobytes()).hexdigest())
            for path, rows in zip(paths, data):
                row = rows[i]
                wrong = [k for k, value in expected.items() if row.get(k) != value]
                if wrong:
                    failures += 1
                    if failures < 21:
                        print(path.name, i, case, wrong)
            del a, out, result, fn
    n = i + 1
    if not data or any(len(rows) != n for rows in data):
        raise ValueError("Incomplete replay")
    print("NumPy", np.__version__, len(data)*n, "checks", failures, "mismatches")
    sys.exit(int(failures != 0))


if __name__ == "__main__":
    main()
