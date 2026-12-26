"""Generate inputs and time the four NumPy selection APIs for partition_probe.cs."""
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from numpy_twins import best_us, pin_affinity


types = dict(Boolean="?", SByte="i1", Byte="u1", Int16="i2", UInt16="u2", Char="u2",
             Int32="i4", UInt32="u4", Int64="i8", UInt64="u8", Half="f2", Single="f4",
             Double="f8", Decimal="i4", Complex="c16")


def inputs(name, count):
    rng = np.random.RandomState(42)
    t = np.dtype(types[name])
    if name == "Decimal":
        return rng.randint(-50000, 50000, size=count).astype(t)
    if t.kind in "biu":
        lo, hi = {"b": (0, 2), "i": (-50, 50), "u": (0, 100)}[t.kind]
        return rng.randint(lo, hi, size=count).astype(t)
    x = rng.uniform(-50, 50, count)
    if t.kind == "c":
        x = x + 1j * rng.uniform(-50, 50, count)
    return x.astype(t)


def main(root, smoke, multi):
    pin_affinity()
    print("NumPy", np.__version__, flush=True)
    root.mkdir(exist_ok=True, parents=True)
    sizes = [1000, 100_000] if smoke else [1000, 100_000, 1_000_000, 10_000_000]
    if multi:
        sizes = [100_000]
    with (root / "cases.tsv").open("w", encoding="ascii") as output:
        for name in types:
            raw = inputs(name, sizes[-1])
            raw.tofile(root / (name + ".bin"))
            for n in sizes:
                a = raw[:n]
                middle = n // 2
                anchors = [3 * n // 4, n // 4, middle] if multi else [middle]
                k = anchors if multi else middle

                def inplace():
                    b = a.copy()
                    b.partition(k)
                    return b

                # Decimal is stored in thousandths. Its int32 coefficients
                # give an exact order reference, with no native timing ratio.
                ordered = np.sort(a)
                hashes, times = [], []
                for op, fn in [("partition", lambda: np.partition(a, k)), ("ndarray.partition", inplace),
                               ("argpartition", lambda: np.argpartition(a, k)),
                               ("ndarray.argpartition", lambda: a.argpartition(k))]:
                    result = fn()
                    if "arg" in op:
                        assert result.dtype == np.intp and result.min() >= 0 and result.max() < n
                        assert np.bincount(result, minlength=n).min() == 1
                        values = a[result]
                    else:
                        assert result.dtype == a.dtype
                        values = result
                    assert result.shape == a.shape
                    for pos in anchors:
                        assert values[pos] == ordered[pos]
                        assert (values[:pos] <= values[pos]).all() and (values[pos:] >= values[pos]).all()
                    hashes.append(sha256(memoryview(result)).hexdigest())
                    del values, result
                    times.append("" if smoke or name == "Decimal" else best_us(fn))
                assert hashes[0] == hashes[1] and hashes[2] == hashes[3]
                print(name, n, ordered[middle].tobytes().hex(), *times, hashes[0], hashes[2],
                      *(anchors if multi else []), sep="\t", file=output)
                del ordered
            output.flush()
            print(name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--smoke" in sys.argv, "--multi" in sys.argv)
