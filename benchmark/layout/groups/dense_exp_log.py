"""Continuous exp, expm1 and log with signed-zero, class and ULP checks."""
from pathlib import Path

from cases import np, prepare
from dense_angles import campaign as common_campaign, selections as common_selections
from real_math import fixture as official_fixture

OPS = ("exp", "expm1", "log")
PROFILES = ("positive", "negative", "small", "band", "sorted", "tiny", "sparse",
            "late", "bits", "payloads", "extreme", "repeated", "folds", "cutoffs", "limit", "grid", "wide")


def campaign():
    return common_campaign(OPS, PROFILES)


def selections():
    return common_selections(OPS, PROFILES)


def fixture(case, path):
    profile, op, *_ = case
    if profile == "official":
        return official_fixture(case, path)

    def generate(dims, *args):
        rng = np.random.default_rng(71191)
        log = op == "log"
        x = rng.uniform(-1., 1., dims)
        a = 1 + abs(x) * 100 if log else 10 * x

        def adjacent(points):
            bits = np.resize(np.asarray(points, dtype=np.float64), dims).view(np.int64)
            return (bits + rng.integers(-4096, 4097, dims)).view(np.float64)

        if profile == "positive":
            return abs(a)
        if profile == "negative":
            return -abs(a)
        if profile == "small":
            return 1 + x * .05 if log else x * .34
        if profile == "band":
            return 1 + x * .075 if log else x * .54 - .15
        if profile == "sorted":
            return np.sort(a)
        if profile == "tiny":
            return np.copysign(adjacent([1e-30, 2.**-54, 2.**-28, 2.**-26]), x)
        if profile == "folds":
            points = [.6875, .9375, 1., 1.0625] if log else [-np.log(2.), np.log(1.5), -.3465735912322998, .3465735912322998]
            return adjacent(points)
        if profile == "cutoffs":
            return adjacent([.934, 1.066, 2.**-1022] if log else [-512., 512., -2.**-26, 2.**-26])
        if profile == "limit":
            return adjacent([2.**-1022, 2.**1023] if log else [-745.1332191019411, 709.782712893384])
        if profile == "grid":
            points = 1 + (np.arange(256) + .5) / 256 if log else (np.arange(2048) - 1023.5) * (np.log(2.) / 128)
            return adjacent(points)
        if profile == "bits":
            return np.frombuffer(rng.bytes(x.size * 8), dtype=np.float64).reshape(dims).copy()
        if profile == "payloads":
            return np.resize(np.array([0, 1, 2**63, 2**63+1, 0x7ff8000000004321, 0xfff8000000000001,
                                       0x7ff0000000004321, 0xfff0000000000001, 0x7ff0000000000000,
                                       0xfff0000000000000], dtype=np.uint64).view(np.float64), dims)
        if profile == "extreme":
            return np.ldexp(x, rng.integers(-1074, 1024, dims))
        if profile == "repeated":
            return np.resize(a[:64], dims)
        if profile == "wide":
            return np.ldexp(abs(x) + 1, rng.integers(-1022, 1024, dims)) if log else 700 * x
        if profile == "sparse":
            a[101::257] = np.nan
            a[107::311] = -np.inf
        if profile == "late":
            a[32768:32800] = -np.inf
        return np.asarray(a)

    return prepare(case, path, generate)


def compare(metrics):
    """Count all changed bits, bounding only existing expm1 rounding differences."""
    def check(request, a, expected, actual):
        x, y = expected.ravel(), actual.ravel()
        ulp = finite = nan = 0
        for j in range(0, x.size, 65536):
            u, v = x[j:j+65536], y[j:j+65536]
            delta = u.view(np.uint64) != v.view(np.uint64)
            if not delta.any():
                continue
            u, v = u[delta], v[delta]
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                return "nan-class"
            nan += int(np.isnan(u).sum())
            keep = ~np.isnan(u)
            u, v = u[keep], v[keep]
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                return "infinity"
            if (u == 0).any() or (v == 0).any() or not np.array_equal(np.signbit(u), np.signbit(v)):
                return "sign-or-zero"
            finite += u.size
            p, q = u.view(np.uint64), v.view(np.uint64)
            ulp = max(ulp, int(np.max(np.maximum(p, q) - np.minimum(p, q), initial=0)))
        metrics.update(max_ulp=ulp, different_finite=finite, different_nan=nan, numpy_version=np.__version__)
        # Both Windows engines can reach 3 ULP near log(1.5).
        # confirm15 also requires identical baseline output digests.
        if finite and (request["Op"] != "expm1" or ulp > 3):
            return "value"
        return "ulp" if finite or nan else "exact"

    return check


if __name__ == "__main__":
    for name, ids in selections().items():
        Path(name + ".txt").write_text(" ".join(map(str, ids)))
