"""Float64 follow-up to the worker2 screen. Case IDs are zero based."""
from cases import LAYOUTS, np, prepare, values
from fresh15 import fixture as ordered_fixture, compare as standard_compare
from atan2 import campaign as pair_campaign, fixture as pair_fixture

GROUPS = {
    2: ("arctan2", "arctan", "arcsin", "arccos", "tan"),
    3: ("fft.ifft2", "fft.fftn", "fft.fft2", "fft.rfftn", "fft.irfftn", "fft.rfft2", "fft.ihfft", "fft.irfft"),
    4: ("arcsinh", "arccosh", "arctanh", "sinh", "cosh"),
    5: ("sort", "sort_complex", "argsort", "partition", "setdiff1d"),
}


def compare(request, a, expected, actual):
    """Keep the default-order signed-zero difference visible and verify the project's stable tie rule."""
    verdict = standard_compare(request, a, expected, actual)
    if request["Op"] in ("sort", "sort_complex") and verdict == "zero":
        stable = np.sort(a, kind="stable").astype(expected.dtype)
        if stable.tobytes() == actual.tobytes():
            return "stable-zero"
    if request["Op"] == "partition" and verdict == "partition" and np.isnan(a).any():
        # NaN == NaN is false. Verify each row's full bit multiset, then
        # both half-open sides of the selection using NumPy's NaN-last order.
        if not np.array_equal(np.sort(a.view(np.uint64)), np.sort(actual.view(np.uint64))):
            return "permutation"
        k = request["K"]
        pivot = expected[..., k:k + 1]
        lo, hi = actual[..., :k], actual[..., k + 1:]
        if (np.array_equal(actual[..., k:k + 1], pivot, equal_nan=True)
                and np.all((lo <= pivot) | np.isnan(pivot))
                and np.all((hi >= pivot) | np.isnan(hi))):
            return "order"
    return verdict


def campaign():
    for priority, names in GROUPS.items():
        for op in names:
            def case(profile, shape, layout="C"):
                k = shape[-1] // 2 if shape and op == "partition" else 0
                return profile, op, "float64", layout, shape, k

            for layout in LAYOUTS:
                yield case("state", (17, 521) if priority != 3 else (31, 100), layout)
            for dims in [(), (0,), (1,), (0, 5), (5, 0), (1, 1, 33), (3, 1, 257), (5, 7, 9)]:
                yield case("edge", dims)
            for n in (31, 32, 33, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097):
                yield case("tail", (3, n))
            for layout in ("C", "reverse", "unaligned"):
                yield case("special", (7, 257), layout)
            if priority == 3:
                for n in (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25, 64, 81, 97, 128, 256, 316, 1000):
                    yield case("square", (n, n))
                for shape in ((65, 97), (128, 128), (128, 257), (512, 512), (11, 13, 17)):
                    for layout in ("F", "step", "reverse", "row", "column", "unaligned"):
                        yield case("batch", shape, layout)
            elif priority == 5:
                for n in (1000, 100000, 1000000):
                    yield case("official", (n,))
                for profile in ("constant", "late", "ascending", "descending", "clustered", "random"):
                    yield case(profile, (100000,))
            else:
                for n in (1000, 100000, 10000000):
                    yield case("official", (n,))
                for profile in ("periodic", "palette", "late-change", "extreme"):
                    for layout in ("C", "reverse", "step"):
                        yield case(profile, (33, 4097), layout)

    # In the benchmark's largest tier the single transforms take a million
    # points and the inverse transforms consume spectra of the real inputs.
    for op in GROUPS[3]:
        dims = {"fft.irfft": (500001,), "fft.ihfft": (1000000,), "fft.irfftn": (1000, 501)}
        dt = "complex128" if op in ("fft.ifft2", "fft.irfft", "fft.irfftn") else "float64"
        yield "screen", op, dt, "C", dims.get(op, (1000, 1000)), 0


def fixture(case, path):
    profile, op, dtype, layout, shape, k = case
    if profile == "screen":
        dims = (1000000,) if len(shape) == 1 else (1000, 1000)
        data = np.random.RandomState(42).random_sample(dims) * 100 - 50
        if op == "fft.ifft2":
            data = np.fft.fft2(data)
        elif op == "fft.irfftn":
            data = np.fft.rfft2(data)
        elif op == "fft.irfft":
            data = np.fft.rfft(data)
        return prepare(case, path, lambda *args: data)
    if op in GROUPS[5] and op != "partition":
        return ordered_fixture(case, path)
    if op == "arctan2" and profile == "official":
        return pair_fixture(case, path)
    if profile in ("state", "edge", "tail", "special", "batch", "square"):
        return prepare(case, path)

    def generate(dims, dtype, dist, special=False, seed=123):
        rng = np.random.RandomState(42 if seed == 123 else 43)
        if op == "partition":
            x = rng.random_sample(dims) * 100 - 50
            if profile == "constant":
                x.fill(1)
            if profile == "late":
                x[-1] = -0.
            if profile in ("ascending", "descending"):
                x.sort()
                if profile == "descending":
                    return x[::-1].copy()
            if profile == "clustered":
                return x / 2**29 + 1
            return x
        if profile == "official":
            discard = {"tan": 2, "arcsinh": 3, "arctan": 3, "arccosh": 5, "arctanh": 6}.get(op, 4)
            for _ in range(discard):
                rng.random_sample(dims)
            v = rng.random_sample(dims)
            if op == "tan":
                return (v * 4 - 2) * np.pi
            if op == "arccosh":
                return v * 8 + 1
            if op == "arctanh":
                return v * 1.8 - .9
            return v * 8 - 4 if op in ("arctan", "arcsinh") else v * 2 - 1
        if profile == "extreme":
            return np.ldexp(rng.random_sample(dims) * 2 - 1, rng.randint(-1050, 1024, dims))
        block = values((64,), dtype, dist, seed=seed)
        if profile == "palette":
            return block[rng.randint(0, 64, dims)]
        x = np.resize(block, dims)
        if profile == "late-change":
            x.flat[x.size // 2:] = rng.random_sample(x.size - x.size // 2)
        return x
    return prepare(case, path, generate)


def case_ids():
    """Map each run name to its case IDs in --float64 or --atan2."""
    from collections import defaultdict
    selections = defaultdict(list)
    for i, (profile, op, _, layout, shape, _) in enumerate(campaign()):
        p = next(p for p, ops in GROUPS.items() if op in ops)
        selections[f"check{p}"].append(i)
        if (profile in ("screen", "state", "official", "periodic", "palette", "late-change", "ascending", "descending",
                        "random", "clustered") or profile == "square" and shape[0] in (316, 1000)
                or profile == "batch" and shape == (128, 257)):
            selections[f"time{p}"].append(i)
    # Keep the wider dtype and broadcast matrix in the existing --atan2 suite.
    for i, (profile, _, dtype, layout, shape, _) in enumerate(pair_campaign()):
        selections["check-atan2"].append(i)
        if dtype == "float64" and (profile in ("layout", "broadcast", "official")
                                    or profile not in ("edge", "tail") and layout == "C"):
            selections["time-atan2"].append(i)
        if profile == "tail" and 31 <= shape[0] <= 129:
            selections["short-atan2"].append(i)
    return selections


if __name__ == "__main__":
    from pathlib import Path
    for name, ids in case_ids().items():
        Path(name + ".txt").write_text(" ".join(map(str, ids)))
