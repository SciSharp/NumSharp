"""Worker2 float16 families. Run python half_families.py DIR [--check] with NumPy 2.5.4."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from numpy_twins import best_us, pin_affinity


# Benchmark input ranges. Aliases are independent benchmark rows.
inputs = {
    "positive": "log log2 log10 log1p cbrt sqrt square",
    "small": "exp exp2 expm1",
    "angles": "sin cos tan",
    "unit": "arcsin arccos sinh cosh",
    "acosh": "arccosh acosh",
    "atanh": "arctanh atanh",
    "signed": "arctan tanh arcsinh asinh degrees rad2deg radians deg2rad absolute conj conjugate",
    "random": "abs imag iscomplex argmin argmax cumsum",
    "product": "cumprod",
}


def fixture(raw, name):
    return {
        "positive": lambda: raw * 100 + 1,
        "small": lambda: raw * 10,
        "angles": lambda: (raw * 4 - 2) * np.pi,
        "unit": lambda: raw * 2 - 1,
        "acosh": lambda: raw * 8 + 1,
        "atanh": lambda: raw * 1.8 - .9,
        "signed": lambda: raw * 8 - 4,
        "random": lambda: raw * 100 - 50,
        "product": lambda: raw * .5 + .5,
    }[name]().astype("f2")


def main(root, timing):
    pin_affinity()
    root.mkdir(exist_ok=True, parents=True)
    print(f"NumPy {np.__version__}", file=sys.stderr)
    np.seterr(all="ignore")
    raw = np.random.RandomState(42).rand(10_000_000)
    domain = np.arange(65536, dtype="u2").view("f2")
    rows = []
    for kind, names in inputs.items():
        x = fixture(raw, kind)
        x.tofile(root / (kind + ".bin"))
        for op in names.split():
            f = getattr(np, op)
            lookup = op not in ("argmin", "argmax", "cumsum", "cumprod", "iscomplex", "imag")
            if lookup:
                expected = f(domain)
                assert expected.dtype == domain.dtype
                expected.tofile(root / (op + ".ref"))
                rows.append((op, "domain", 262144, "Half", sha256(expected.tobytes() * 4).hexdigest(), ""))
            for n in (1000, 100_000, 10_000_000):
                a = x[:n]
                y = np.asarray(f(a))
                dtype = {"f2": "Half", "b1": "Boolean", "i8": "Int64"}[y.dtype.str[1:]]
                assert y.shape == (() if dtype == "Int64" else (n,))
                digest = sha256(y.tobytes()).hexdigest()
                if lookup:
                    assert digest == sha256(expected[a.view("u2")].tobytes()).hexdigest(), (op, n)
                else:
                    assert digest == sha256(np.asarray(f(a)).tobytes()).hexdigest()
                us = best_us(lambda: f(a)) if timing else ""
                rows.append((op, kind, n, dtype, digest, us))
    assert len({r[0] for r in rows}) == 39
    (root / "families.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in rows), encoding="ascii")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--check" not in sys.argv)
