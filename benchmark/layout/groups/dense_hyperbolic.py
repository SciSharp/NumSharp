"""Continuous float64 hyperbolic workloads and controls for confirm15.py."""
from pathlib import Path

from cases import LAYOUTS, np, prepare
from float64 import GROUPS, fixture as previous_fixture


def campaign():
    for op in GROUPS[4]:
        for n in (1_000, 100_000, 10_000_000):
            yield "official", op, "float64", "C", (n,), 0
        for layout in LAYOUTS:
            yield "normal", op, "float64", layout, (65, 1025), 0
        for shape in ((), (0,), (1,), (0, 7), (3, 0), (1, 1, 3), (3, 1, 4097), (7, 17, 67)):
            yield "shape", op, "float64", "C", shape, 0
        for n in (31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097):
            for layout in ("C", "offset", "unaligned", "reverse"):
                yield "tail", op, "float64", layout, (n,), 0
        for profile in ("positive", "negative", "near-zero", "near-one", "near-two", "split", "sparse",
                        "late", "bits", "payloads", "extreme", "repeated", "exp-bins", "log-bins"):
            for layout in ("C", "step", "reverse", "unaligned"):
                yield profile, op, "float64", layout, (65539,), 0


def fixture(case, path):
    profile, op, _, layout, shape, _ = case
    if profile == "official":
        return previous_fixture(case, path)

    def generate(dims, *args):
        rng = np.random.default_rng(12599)
        x = rng.uniform(-1., 1., dims)
        a = x * 4 if op == "arcsinh" else 1 + 8 * abs(x) if op == "arccosh" else x * .9 if op == "arctanh" else x

        def adjacent(points):
            bits = np.resize(np.asarray(points, dtype="float64"), dims).view(np.int64)
            v = (bits + rng.integers(-4096, 4097, dims)).view(np.float64)
            return v if op == "arccosh" else np.copysign(v, x)

        if profile == "positive":
            return abs(a)
        if profile == "negative":
            return -abs(a)
        if profile == "near-zero":
            return adjacent([2.**-54, 2.**-28, 2.**-19, 2.**-18])
        if profile == "near-one":
            return adjacent([.5, 1., np.nextafter(1., 0.)])
        if profile == "near-two":
            return adjacent([2., 2. + 2.**-19, 2.**28])
        if profile == "split":
            return adjacent([float.fromhex("0x1.62e43p-2"), np.log(2.) - .25, .4142136573791504])
        if profile == "exp-bins":
            return adjacent((np.arange(185) + .5) * (np.log(2.) / 128))
        if profile == "log-bins":
            u = (np.arange(28) + .5) * np.log(2.)
            return adjacent((np.cosh if op == "arccosh" else np.tanh if op == "arctanh" else np.sinh)(u))
        if profile == "bits":
            return np.frombuffer(rng.bytes(x.size * 8), dtype=np.float64).reshape(dims).copy()
        if profile == "payloads":
            return np.resize(np.array([0, 1, 2**63, 2**63+1, 0x7ff8000000004321, 0xfff8000000000001,
                                       0x7ff0000000004321, 0xfff0000000000001, 0x7ff0000000000000,
                                       0xfff0000000000000], dtype=np.uint64).view(np.float64), dims)
        if profile == "sparse":
            a[101::257] = np.nan
            a[107::311] = -np.inf
        if profile == "late":
            a[32768:32800] = -np.inf
        if profile == "extreme":
            return np.ldexp(x, rng.integers(-1074, 1024, dims))
        if profile == "repeated":
            return np.resize(a[:64], dims)
        return np.asarray(a)

    return prepare(case, path, generate)


def selections():
    groups = dict(check=[], dense=[], layouts=[], controls=[])
    for i, (profile, _, _, layout, shape, _) in enumerate(campaign()):
        groups["check"].append(i)
        if profile == "official":
            groups["dense"].append(i)
        elif profile == "normal":
            groups["layouts"].append(i)
        elif layout == "C" and (profile in ("positive", "negative", "near-zero", "sparse", "late", "bits",
                                            "repeated", "extreme") or profile == "tail" and shape[0] in (511, 512, 513)):
            groups["controls"].append(i)
    return groups


if __name__ == "__main__":
    for name, ids in selections().items():
        Path(name + ".txt").write_text(" ".join(map(str, ids)))
