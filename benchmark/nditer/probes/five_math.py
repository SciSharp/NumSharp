"""NumPy twin for five_math_probe.cs. Generate inputs, references and timings in DIR."""
import sys
from pathlib import Path

import numpy as np

from numpy_twins import best_us, pin_affinity


types = dict(Boolean="?", SByte="i1", Byte="u1", Int16="i2", UInt16="u2", Char="u2",
             Int32="i4", UInt32="u4", Int64="i8", UInt64="u8", Half="f2", Single="f4",
             Double="f8", Decimal="f8", Complex="c16")
names = {np.dtype(v): k for k, v in types.items() if k not in ("Char", "Decimal")}


def inputs(name, group, n):
    rng = np.random.RandomState(42)
    dtype = np.dtype(types[name])
    if dtype.kind in "iub":
        # Include every valid integer input to asin and acos.
        lo, hi = {"signed": (-50, 50), "unit": (-1, 2), "positive": (0, 10)}[group]
        if dtype.kind == "u":
            lo, hi = 0, 100 if group == "signed" else hi
        if dtype.kind == "b":
            lo, hi = 0, 2
        return rng.randint(lo, hi, size=n).astype(dtype)
    lo, hi = {"signed": (-50, 50), "unit": (-1, 1), "positive": (0, 10)}[group]
    if name == "Decimal":
        return rng.randint(lo * 1000, hi * 1000, size=n).astype("i4")
    x = rng.uniform(lo, hi, n)
    if dtype.kind == "c":
        x = x + 1j * rng.uniform(lo, hi, n)
    return x.astype(dtype)


def edges(name, group, n):
    t = np.dtype(types[name])
    if name == "Decimal":
        values = [-1000, -999, -1, 0, 1, 999, 1000]
        return np.resize(np.array(values, "i4"), n)
    if (t.kind in "iu" and t.itemsize <= 2) or name == "Half":
        return np.arange(n, dtype="u2").astype("u" + str(t.itemsize)).view(t)
    if t.kind in "iu":
        info = np.iinfo(t)
        values = [0, 1, 2, 126, 127, 128, 709, 710, 1023, 1024, 1025, info.max, info.max - 1]
        if t.kind == "i":
            values += [info.min, info.min + 1, -1025, -1024, -1023, -129, -128, -127, -2, -1]
        else:
            values += [info.max // 2 + 1]
    elif t.kind == "c":
        values = [complex(a, b) for a in [-1., -0., 0., 1.] for b in [-1., -0., 0., 1.]]
    elif t.kind == "b":
        values = [False, True]
    else:
        values = [-np.inf, -2., -1., -np.finfo(t).smallest_subnormal, -0., 0.,
                  np.finfo(t).smallest_subnormal, 1., 2., np.inf, np.nan, -np.nan]
    return np.resize(np.asarray(values, dtype=t), n)


def main(root, smoke, edge, runs):
    pin_affinity()
    print("NumPy", np.__version__, flush=True)
    np.seterr(all="ignore")
    root.mkdir(exist_ok=True, parents=True)
    sizes = [1000, 100_000] if smoke else [1000, 100_000, 10_000_000]
    if edge:
        sizes = [65569]
    if runs:
        sizes = [100000]
    with (root / "cases.tsv").open("w", encoding="ascii") as cases:
        for name in types:
            for group, ops in [("signed", ("angle", "sign")), ("unit", ("arcsin", "arccos")),
                               ("positive", ("expm1",))]:
                if edge:
                    x = edges(name, group, sizes[-1])
                elif runs:
                    x = np.repeat(inputs(name, group, 1563), 64)[:sizes[-1]]
                else:
                    x = inputs(name, group, sizes[-1])
                x.tofile(root / f"{name}-{group}.bin")
                if name == "Decimal":
                    x = x.astype("f8") / 1000
                for op in ops:
                    fn = getattr(np, op)
                    if name == "Boolean" and op == "sign":
                        for n in sizes:
                            try:
                                fn(x[:n])
                            except TypeError:
                                print(op, name, group, n, "Rejected", "", sep="\t", file=cases)
                            else:
                                raise AssertionError("bool sign")
                        continue
                    ref = fn(x)
                    result = names[ref.dtype]
                    if name == "Char" and op == "sign":
                        result = "Char"
                    if name == "Decimal" and op != "angle":
                        result = "Decimal"
                    ref.tofile(root / f"{name}-{op}.ref")
                    for n in sizes:
                        a = x[:n]
                        y = fn(a)
                        assert y.dtype == ref.dtype and y.shape == (n,)
                        np.testing.assert_array_equal(y, ref[:n])
                        # Decimal has no NumPy throughput reference.
                        us = "" if smoke or edge or name == "Decimal" else best_us(lambda: fn(a))
                        print(op, name, group, n, result, us, sep="\t", file=cases)
            cases.flush()
            print(name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--smoke" in sys.argv, "--edges" in sys.argv, "--runs" in sys.argv)
