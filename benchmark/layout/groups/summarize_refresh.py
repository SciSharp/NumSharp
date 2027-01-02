"""Recompute group speedups for a frozen subset of the discovery screen."""
import argparse
import csv
import math
from pathlib import Path

from rank import group, mean
from rank15 import HOSTS, LEVELS
from survey_data import ROOT, open_table

METRICS = ("speedup", "npy_ns_before", "npy_ns_after", "forward", "reverse", "median")
TARGETS = ("Hyperbolic", "Complex FFT", "Real FFT")


def summarize(screen, rows, targets=TARGETS):
    """Keep both hosts, the original eligibility and the original aggregation weights."""
    expected = {r["pair"]: r for r in screen if r["group"] in targets and r["status"] == "ranked"}
    rows = list(rows)
    seen = set()
    for r in rows:
        key = r["host"], r["pair"]
        source = expected.get(r["pair"])
        if r["host"] not in HOSTS or key in seen or source is None:
            raise ValueError(f"Unexpected or duplicate replay {key}")
        seen.add(key)
        if any(r[k] != source[k] for k in ("member", "group", "operation", "dtype", "tier", "input_shapes")):
            raise ValueError(f"Workload changed for {key}")
        if r["check"] != source[r["host"] + "_check"] or min(int(r[k]) for k in ("clean_forward", "clean_reverse")) < 3:
            raise ValueError(f"Missing validation or too few rounds for {key}")
        if any(not 0 < float(r[m]) < math.inf for m in (*METRICS, "before_ns", "after_ns", "numpy_ns")):
            raise ValueError(f"Invalid timing for {key}")
        before, after, numpy = (float(r[k]) for k in ("before_ns", "after_ns", "numpy_ns"))
        for k, value in zip(METRICS, (before / after, numpy / before, numpy / after)):
            if not math.isclose(float(r[k]), value, rel_tol=2e-6, abs_tol=6e-7):
                raise ValueError(f"Inconsistent {k} for {key}")
    if len(seen) != len(HOSTS) * len(expected):
        raise ValueError("Every ranked pair must be present on both hosts")

    by_group = group(rows, "group")
    result = []
    for name in targets:
        cases = by_group[name]
        members = len(group(cases, "member"))
        if members < 2:
            raise ValueError(f"Too few members in {name}")
        stats = dict(group=name, members=members, cases=len(cases) // len(HOSTS))
        hosts = group(cases, "host")
        for metric in METRICS:
            scores = [mean(hosts[h], metric, LEVELS) for h in HOSTS]
            stats.update({h + "_" + metric: x for h, x in zip(HOSTS, scores)})
            stats["joint_" + metric] = math.sqrt(scores[0] * scores[1])
        result.append(stats)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=ROOT / "journey5-refresh-15-screen.csv")
    parser.add_argument("--effect", type=Path, default=ROOT / "journey5-refresh-15-effect.csv")
    args = parser.parse_args()
    with open_table(args.screen) as a, open_table(args.effect) as b:
        results = summarize(csv.DictReader(a), csv.DictReader(b))
    for r in results:
        print(f"{r['group']:16} {r['cases']:3} cases")
        for host in (*HOSTS, "joint"):
            print(f"  {host:7}  NPY/NS {r[host + '_npy_ns_before']:.3f} -> {r[host + '_npy_ns_after']:.3f}  "
                  f"speedup {r[host + '_speedup']:.3f}x")
