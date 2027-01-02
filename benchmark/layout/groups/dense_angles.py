"""Continuous float64 trigonometric workloads for confirm15.py."""
import argparse
from pathlib import Path

from cases import LAYOUTS, np, prepare
from real_math import fixture as official_fixture

OPS = ("arcsin", "arccos", "tan")
TRIG = ("sin", "cos", "arctan")
TRIG_EXTRA = ("grid", "wide")
PROFILES = ("positive", "negative", "lower", "upper", "sorted", "tiny", "sparse",
            "late", "bits", "payloads", "extreme", "repeated", "folds", "cutoffs", "poles")


def campaign(ops=OPS, profiles=None):
    for op in ops:
        for n in (1_000, 100_000, 10_000_000):
            yield "official", op, "float64", "C", (n,), 0
        for layout in LAYOUTS:
            yield "normal", op, "float64", layout, (65, 1025), 0
        for shape in ((), (0,), (1,), (0, 7), (3, 0), (1, 1, 3), (3, 1, 4097), (7, 17, 67)):
            yield "shape", op, "float64", "C", shape, 0
        for n in (31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097):
            for layout in ("C", "offset", "unaligned", "reverse"):
                yield "tail", op, "float64", layout, (n,), 0
        for profile in profiles or PROFILES + (TRIG_EXTRA if op in TRIG else ()):
            for layout in ("C", "step", "reverse", "unaligned"):
                yield profile, op, "float64", layout, (65539,), 0


def trig_campaign():
    return campaign(TRIG)


def fixture(case, path):
    profile, op, _, _, _, _ = case
    if profile == "official":
        return official_fixture(case, path)

    def generate(dims, *args):
        rng = np.random.default_rng(12599)
        x = rng.uniform(-1., 1., dims)
        tan = op == "tan"
        circular = op in ("sin", "cos")
        a = x * (2 * np.pi) if tan or circular else x * 4 if op == "arctan" else x

        def adjacent(points):
            bits = np.resize(np.asarray(points, dtype=np.float64), dims).view(np.int64)
            return np.copysign((bits + rng.integers(-4096, 4097, dims)).view(np.float64), x)

        if profile == "wide":
            return 200 * x
        if profile == "grid":
            return adjacent((np.arange(256) + .5) / 32 if op == "arctan" else (np.arange(201) + .5) / 128)
        if profile == "positive":
            return abs(a)
        if profile == "negative":
            return -abs(a)
        if profile == "lower":
            return x * .49
        if profile == "upper":
            return np.copysign(.5 + abs(x) * .5, x)
        if profile == "sorted":
            return np.sort(a)
        if profile == "tiny":
            return adjacent([1e-30, 2.**-54, 2.**-28, 1e-8, 2.**-12])
        if profile == "folds":
            if op == "arctan":
                return adjacent([7/16, 11/16, 19/16, 39/16])
            return adjacent(np.arange(1, 21) * (np.pi / 8) if tan or circular else [.5, .625, .75, .921875, .984375])
        if profile == "cutoffs":
            if op == "arctan":
                return adjacent([1e-8, 1e-7, 8., 1e15])
            if circular:
                return adjacent([2.**-11, np.pi / 4 - 1e-12, np.pi / 2 + 2.**-11, 8.])
            return adjacent([.625, .68, np.pi / 2 - .68, 8.] if tan else [1e-6, .5, 1.])
        if profile == "poles":
            if op == "arctan":
                return adjacent([1., 1.5, 2.**56, 1e150])
            return adjacent([np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi, 5 * np.pi / 2] if tan or circular else [1.])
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


def selections(ops=OPS, profiles=None):
    groups = dict(check=[], dense=[], layouts=[], controls=[])
    for i, (profile, _, _, layout, shape, _) in enumerate(campaign(ops, profiles)):
        groups["check"].append(i)
        if profile == "official":
            groups["dense"].append(i)
        elif profile == "normal":
            groups["layouts"].append(i)
        elif layout == "C" and (profile in (profiles or PROFILES + TRIG_EXTRA) or profile == "tail" and shape[0] in (511, 512, 513)):
            groups["controls"].append(i)
    return groups


def trig_selections():
    return selections(TRIG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trig", action="store_true", help="Select sin, cos and arctan")
    for name, ids in selections(TRIG if parser.parse_args().trig else OPS).items():
        Path(name + ".txt").write_text(" ".join(map(str, ids)))
