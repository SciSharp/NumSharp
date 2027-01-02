"""NumPy inputs and references for the six additional functions in five_math_probe.cs."""
import argparse
from pathlib import Path

import numpy as np

from five_math import edges, names, types
from numpy_twins import best_us, pin_affinity


groups = {
    "signed": ("arcsinh", "asinh", "tanh"),
    "above": ("arccosh", "acosh"),
    "unit": ("arctanh", "atanh"),
    "positive": ("log1p", "log2"),
}


def inputs(name, group, n, mode):
    rng = np.random.RandomState(42)
    dtype = np.dtype(types[name])
    if mode == "zeros":
        return np.zeros(n, dtype=dtype)
    if mode == "wide":
        # Cover every word, then sample the entire signed/unsigned bit
        # range for wider types. Exceed the cold 16-bit table threshold.
        if dtype.kind == "b":
            return (np.arange(n) % 2).astype(dtype)
        if dtype.itemsize <= 2:
            words = np.arange(65536, dtype="u2")
            rng.shuffle(words)
            return np.resize(words.astype("u" + str(dtype.itemsize)).view(dtype), n)
        return np.frombuffer(rng.bytes(n * dtype.itemsize), dtype)
    if mode == "edges" and name != "Decimal":
        return edges(name, group, n)
    if dtype.kind == "b":
        return rng.randint(0, 2, size=n).astype(dtype)
    if dtype.kind in "iu":
        # Casting uniform (-0.9, 0.9) to integer gives only zero. Exercise
        # both poles, invalid values and zero in the regular workload.
        lo, hi = {"signed": (-50, 50), "above": (1, 9),
                  "unit": (-3, 4), "positive": (1, 101)}[group]
        if dtype.kind == "u":
            lo = max(0, lo)
        return rng.randint(lo, hi, size=n).astype(dtype)
    lo, hi = {"signed": (-4, 4), "above": (1, 9),
              "unit": (-0.9, 0.9), "positive": (1, 101)}[group]
    if name == "Decimal":
        return rng.randint(int(lo * 1000), int(hi * 1000), size=n).astype("i4")
    x = rng.uniform(lo, hi, n)
    if dtype.kind == "c":
        x = x + 1j * rng.uniform(lo, hi, n)
    return x.astype(dtype)


def main(root, mode):
    pin_affinity()
    print("NumPy", np.__version__, flush=True)
    np.seterr(all="ignore")
    root.mkdir(exist_ok=True, parents=True)
    sizes = {"mixed": [1000, 100_000, 10_000_000], "smoke": [1000, 100_000],
             "edges": [65569], "runs": [100_000], "zeros": [100_000, 10_000_000],
             "wide": [1_048_579]}[mode]
    with (root / "cases.tsv").open("w", encoding="ascii") as cases:
        for name in (["Int32"] if mode == "zeros" else types):
            if mode == "wide" and np.dtype(types[name]).kind not in "biu":
                continue
            for group, ops in groups.items():
                if mode == "zeros" and group != "unit":
                    continue
                if mode == "runs":
                    x = np.repeat(inputs(name, group, 1563, mode), 64)[:sizes[-1]]
                else:
                    x = inputs(name, group, sizes[-1], mode)
                x.tofile(root / f"{name}-{group}.bin")
                if name == "Decimal":
                    x = x.astype("f8") / 1000
                for op in ops:
                    fn = getattr(np, op)
                    canonical = fn.__name__
                    assert getattr(np, canonical) is fn
                    ref = fn(x)
                    result = "Decimal" if name == "Decimal" else names[ref.dtype]
                    if canonical == op:
                        ref.tofile(root / f"{name}-{canonical}.ref")
                    for n in sizes:
                        a = x[:n]
                        y = fn(a)
                        assert y.shape == (n,) and y.dtype == ref.dtype
                        np.testing.assert_array_equal(y, ref[:n])
                        us = "" if mode in ("smoke", "edges") or name == "Decimal" else best_us(lambda: fn(a))
                        print(op, name, group, n, result, us, canonical, sep="\t", file=cases)
            cases.flush()
            print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=["mixed", "runs", "edges", "smoke", "zeros", "wide"], default="mixed")
    args = parser.parse_args()
    main(args.root, args.mode)
