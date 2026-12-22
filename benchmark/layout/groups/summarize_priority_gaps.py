"""Recompute the worker2 priority report with the original nested weights."""
import csv
import math
from pathlib import Path

from rank import group, mean
from rank15 import LEVELS

ROOT = Path(__file__).resolve().parents[3] / "docs/plans"
FOCUS = {"Complex FFT", "Real FFT", "Powers and roots"}


def read(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def selection():
    top = {row["group"] for row in read("journey5-refresh-15-groups")
           if row["priority"] and int(row["priority"]) <= 15}
    ranked = [r for r in read("journey5-refresh-15-screen") if r["group"] in top and r["status"] == "ranked"]
    assert len(ranked) == 532
    return {r["pair"]: r for r in ranked}


def verify(rows, reference):
    assert len(rows) == len(reference) and {r["pair"] for r in rows} == reference.keys()
    for r in rows:
        original = reference[r["pair"]]
        for k in ("group", "member", "dtype", "tier", "operation"):
            assert str(r[k]) == original[k], (r["pair"], k)


def slices(rows):
    for name, family in sorted(group(rows, "group").items(), key=lambda x: int(x[1][0]["priority"])):
        yield name, "all", family
        for dtype, items in sorted(group(family, "dtype").items()):
            yield name, dtype, items


def screen(rows):
    verify(rows, selection())
    for name, dtype, items in slices(rows):
        scores = [mean(items, k, LEVELS) for k in
                  ("local_ratio", "worker2_ratio", "local_median", "worker2_median")]
        yield name, dtype, len(items), *scores


def replay(rows, focus=FOCUS, versions=("8", "10"), member=None):
    selected = {k: r for k, r in selection().items() if r["group"] in focus
                and (member is None or r["member"] == member)}
    assert {r["host"] for r in rows} == {"local", "worker2"}
    for host, subset in group(rows, "host").items():
        assert {str(r["runtime"]) for r in subset} == set(versions)
        for version, data in group(subset, "runtime").items():
            verify(data, selected)
            for row in data:
                old, new, numpy = (float(row[k]) for k in ("before_ns", "after_ns", "numpy_ns"))
                assert min(old, new, numpy) > 0
                for key, value in (("speedup", old / new), ("npy_ns_before", numpy / old),
                                   ("npy_ns_after", numpy / new)):
                    assert math.isclose(float(row[key]), value, rel_tol=1e-5, abs_tol=1e-6), row["pair"]
                assert min(int(row[k]) for k in ("clean_forward", "clean_reverse")) >= 3
                assert row["check"] in ("exact", "ulp", "tolerance", "order")
            for name, dtype, items in slices(data):
                scores = [mean(items, k, LEVELS) for k in
                          ("npy_ns_before", "npy_ns_after", "speedup", "forward", "reverse", "median")]
                yield host, version, name, dtype, len(items), *scores


STUDIES = (
    ("worker2-priority-gaps", "paired", FOCUS),
    ("worker2-priority-products", "paired", {"Tensor products", "Broadcast arithmetic"}),
    ("partition-journey5", "official", {"Partition"}),
)


def latest():
    """Keep the original screen for unmodified groups. Never mix hosts or dtypes."""
    scores = {}
    for study, source, focus in STUDIES:
        for host, version, name, dtype, n, before, after, speedup, *_ in replay(read(f"{study}-{source}"), focus):
            if version == "10":
                assert (host, name, dtype) not in scores
                scores[host, name, dtype] = n, before, after, speedup
    for name, dtype, n, local, worker, *_ in screen(read("worker2-priority-gaps-screen")):
        paired = ("worker2", name, dtype) in scores
        result = [name, dtype, n, "paired" if paired else "screen"]
        for host, base in [("local", local), ("worker2", worker)]:
            if paired:
                count, _, value, _ = scores.pop((host, name, dtype))
                assert count == n
            else:
                value = base
            result.append(value)
        yield tuple(result)
    assert not scores


def residuals():
    """Factor each worker2 shortfall into the two cross-host time ratios."""
    rows = read("worker2-priority-gaps-screen")
    matched = {}
    for study, source, _ in STUDIES:
        for r in read(f"{study}-{source}"):
            if r["runtime"] == "10":
                matched[r["pair"], r["host"]] = r
    for row in rows:
        for host in ("local", "worker2"):
            candidate = matched.get((row["pair"], host))
            if candidate:
                row[host + "_np_us"] = float(candidate["numpy_ns"]) / 1000
                row[host + "_ns_us"] = float(candidate["after_ns"]) / 1000
                row[host + "_ratio"] = float(candidate["npy_ns_after"])
        for lib in ("np", "ns"):
            row[lib] = float(row[f"worker2_{lib}_us"]) / float(row[f"local_{lib}_us"])
    for name, dtype, items in slices(rows):
        if dtype == "all":
            continue
        local, worker, numpy_time, ns_time = (
            mean(items, key, LEVELS) for key in ("local_ratio", "worker2_ratio", "np", "ns"))
        assert math.isclose(local * numpy_time / ns_time, worker, rel_tol=5e-6)
        if worker < 1:
            members = group(items, "member")
            slowest, score = min(((m, mean(part, "worker2_ratio", LEVELS))
                                  for m, part in members.items()), key=lambda pair: pair[1])
            yield name, dtype, local, worker, numpy_time, ns_time, slowest, score


if __name__ == "__main__":
    print("Screen — group, dtype, cases, Windows, worker2, Windows median, worker2 median")
    for row in screen(read("worker2-priority-gaps-screen")):
        print(*row[:3], *(f"{x:.4f}" for x in row[3:]))
    for stem, source, focus in STUDIES:
        for study, versions in [(source, ("8", "10")), ("replay", ("10",))]:
            print(study, "— host, runtime, group, dtype, cases, before, after, speedup, forward, reverse, median")
            for row in replay(read(f"{stem}-{study}"), focus, versions):
                print(*row[:5], *(f"{x:.4f}" for x in row[5:]))
    print("Separate cube-root follow-up — host, runtime, group, dtype, cases, before, after, speedup, forward, reverse, median")
    for row in replay(read("worker2-priority-roots-official"), {"Powers and roots"}, member="cbrt"):
        print(*row[:5], *(f"{x:.4f}" for x in row[5:]))
    print("Latest .NET 10 — group, dtype, cases, source, Windows, worker2")
    recorded = read("worker2-priority-gaps-latest")
    for row, entry in zip(latest(), recorded, strict=True):
        assert row[:4] == (entry["group"], entry["dtype"], int(entry["cases"]), entry["latest_source"])
        for score, key in zip(row[4:], ("latest_windows", "latest_worker2")):
            assert math.isclose(score, float(entry[key]), abs_tol=1e-8)
        print(*row[:4], *(f"{x:.4f}" for x in row[4:]))
    print("Remaining dtypes — group, dtype, Windows, worker2, NumPy W/L, NumSharp W/L, lowest member, score")
    for name, dtype, local, worker, nt, st, member, score in residuals():
        print(name, dtype, f"{local:.4f}", f"{worker:.4f}", f"{nt:.4f}", f"{st:.4f}", member, f"{score:.4f}")
