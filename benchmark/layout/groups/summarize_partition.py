"""Verify the partition workload membership and recompute the published ratios."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

from partitioning import campaign, original_key
from rank import group, mean
from rank15 import LEVELS

ROOT = Path(__file__).resolve().parents[3] / "docs/plans"
METRICS = ("npy_ns_before", "npy_ns_after", "speedup", "forward", "reverse", "median")


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def splits(name):
    rows = read("partition-journey5-" + name)
    hosts = group(rows, "host")
    assert set(hosts) == {"local", "worker2"}
    for host, data in hosts.items():
        versions = group(data, "runtime")
        assert set(versions) == ({"10"} if name == "replay" else {"8", "10"})
        for version, items in versions.items():
            yield host, version, items


def verify_times(items):
    for r in items:
        assert min(int(r[k]) for k in ("clean_forward", "clean_reverse")) >= 3
        assert r["check"] in {"exact", "order"}
        before, after, numpy = (float(r[k]) for k in ("before_ns", "after_ns", "numpy_ns"))
        assert min(before, after, numpy) > 0
        for key, ratio in zip(METRICS, (numpy / before, numpy / after, before / after)):
            assert math.isclose(float(r[key]), ratio, rel_tol=1e-5, abs_tol=1e-6), r["id"]


def selection():
    previous = {r["pair"]: r for r in read("worker2-priority-gaps-screen") if r["group"] == "Partition"}
    assert len(previous) == 36
    assert previous.keys() == {original_key(c) for c in campaign() if original_key(c)}
    return previous


def scores():
    previous = selection()
    reference = {}
    for study in ("official", "replay"):
        for host, version, items in splits(study):
            verify_times(items)
            assert len(items) == 36 and {r["pair"] for r in items} == previous.keys()
            for r in items:
                for key in ("member", "dtype", "tier", "operation", "input_shapes"):
                    assert r[key] == previous[r["pair"]][key]
                hashes = tuple(r[k].lower() for k in ("input_hash", "previous_hash", "output_hash"))
                if study == "official":
                    reference[host, version, r["pair"]] = hashes
                else:
                    assert reference[host, version, r["pair"]] == hashes
            for member, family in [("all", items), *group(items, "member").items()]:
                for dtype, rows in [("all", family), *group(family, "dtype").items()]:
                    yield (study, host, version, member, dtype, len(rows),
                           *(mean(rows, metric, LEVELS) for metric in METRICS))


def order_sensitivity():
    ids = {(h, v, r["id"]): r for h, v, rows in splits("official") for r in rows}
    for host, version, rows in splits("sensitivity"):
        for r in rows:
            first = ids.pop((host, version, r["id"]))
            assert all(first[k] == r[k] for k in ("pair", "dtype", "tier", "member"))
        for member, part in [("both", rows), *group(rows, "member").items()]:
            yield (host, version, member, *(mean(part, "npy_ns_" + k, LEVELS)
                                           for k in ("forward", "reverse", "median")))
    assert not ids


def loss(row, prefix=""):
    return max(float(row[prefix + k]) for k in METRICS[2:]) < 0.95


def control_breakdown():
    """Equal weight per control. Only compare native dtypes directly with NumPy."""
    controls = read("partition-journey5-stress") + read("partition-journey5-sweep")
    for host, data in group(controls, "host").items():
        for version, rows in group(data, "runtime").items():
            native = [r for r in rows if r["dtype"] not in ("decimal", "char")]
            views = [r for r in rows if r["profile"] == "views"]
            for key, subset in (("dtype", rows), ("layout", views), ("native", native)):
                sets = group(subset, key) if key != "native" else {"all": native}
                for name, items in sets.items():
                    for op, part in [("both", items), *group(items, "op").items()]:
                        comparable = [r for r in part if r["dtype"] not in ("decimal", "char")]
                        result = dict(host=host, runtime=version, dimension=key, bucket=name, op=op,
                                      cases=len(part), numpy_cases=len(comparable))
                        for k in METRICS:
                            sample = comparable if k.startswith("npy_ns") else part
                            result[k] = round(geometric_mean(float(r[k]) for r in sample), 6) if sample else ""
                        yield result


def check_controls():
    expected = {}
    for study, count in (("official", 36), ("stress", 342), ("sweep", 1156)):
        for host, version, rows in splits(study):
            assert len(rows) == count
            verify_times(rows)
            for row in rows:
                key = host, version, row["id"]
                assert key not in expected
                expected[key] = row
            if study != "official":
                for name, items in group(rows, "profile").items():
                    speedup = geometric_mean(float(r["speedup"]) for r in items)
                    print(host, version, name, len(items), f"{speedup:.3f}")
    flagged = {k for k, r in expected.items() if loss(r)}
    for host, version, rows in splits("recheck"):
        verify_times(rows)
        for r in rows:
            key = host, version, r["id"]
            first = expected.pop(key)
            for k in ("input_hash", "previous_hash", "output_hash"):
                assert first[k] == r[k]
            assert loss(first) == bool(int(r["flagged"]))
            assert loss(r) == bool(int(r["repeat_loss"]))
            if r["prototype_loss"]:
                assert loss(r, "prototype_") == bool(int(r["prototype_loss"]))
            flagged.discard(key)
        print(host, version, "rechecked", len(rows), "repeat losses", sum(map(loss, rows)))
    assert not flagged, flagged
    for row, published in zip(control_breakdown(), read("partition-journey5-controls"), strict=True):
        assert {k: str(v) for k, v in row.items()} == published


if __name__ == "__main__":
    inputs = list(campaign())
    for host, version, rows in splits("checks"):
        assert len(rows) == len(inputs) and {int(r["id"]) for r in rows} == set(range(len(inputs)))
        for r in rows:
            profile, op, dtype, layout, shape, k = inputs[int(r["id"])]
            assert (profile, op, dtype, layout, k) == (r["profile"], r["op"], r["dtype"], r["layout"], int(r["k"]))
            assert r["shape"] == ("x".join(map(str, shape)) or "scalar")
            assert r["check"] in {"exact", "order", "both-raise"}
            if profile in ("zero", "many"):
                assert not int(r["reordered"])
            if r["check"] == "both-raise":
                assert r["actual"] == r["expected"]
            if host == "local":
                assert r["numpy242"] == r["check"]
                assert r["scalar_check"] in {"exact", "order", "both-raise"}
                assert (r["scalar_check"] == "both-raise") == (r["check"] == "both-raise")
                assert r["scalar_previous_hash"] == r["scalar_output_hash"]
                assert bool(r["scalar_output_hash"]) == (r["scalar_check"] != "both-raise")
        print(host, version, Counter(r["check"] for r in rows))

    print("Study, host, runtime, operation, dtype, cases, before, after, speedup, forward, reverse, median")
    for row in scores():
        print(*row[:6], *(f"{v:.4f}" for v in row[6:]))
    print("NPY/NS after, by order and paired median")
    for row in order_sensitivity():
        print(*row[:3], *(f"{v:.4f}" for v in row[3:]))
    print("Matched controls, geometric mean of per-case speedups")
    check_controls()
