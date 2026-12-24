"""Check the post-partition screen and list its slow members and dtypes."""
import csv
import math
from pathlib import Path

from rank import group, mean
from rank15 import HOSTS, LEVELS, summarize

ROOT = Path(__file__).resolve().parents[3] / "docs/plans"
NAME = "journey5-fresh15"


def load(name):
    with (ROOT / (name + ".csv")).open(newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def checked():
    source = load(NAME + "-screen")
    old = {r["pair"]: r for r in load("journey5-refresh-15-screen")}
    assert len(source) == len(old) == 4163
    for row in source:
        prior = old.pop(row["pair"])
        for key in ("operation", "member", "group", "tier", "dtype", "input_shapes"):
            assert prior[key] == row[key], (row["pair"], key)
        assert row["status"] not in ("pending", "noise")
        if row["status"] not in ("ranked", "ceiling", "floor"):
            continue
        for host in HOSTS:
            assert row[host + "_check"] in ("exact", "order", "scalar", "tolerance", "ulp")
            assert int(row[host + "_rounds"]) >= 3
            ratio, numerator, denominator = (float(row[host + "_" + name]) for name in ("ratio", "np_us", "ns_us"))
            assert math.isclose(numerator / denominator, ratio, rel_tol=2e-9)
    assert not old
    return source


def priorities(rows):
    results = summarize(rows)
    medians = {r["group"]: r["priority"] for r in summarize(rows, "median")}
    with_ceiling = {r["group"]: r["priority"] for r in summarize(rows, ceiling=True)}
    for result in results:
        n, name = result["priority"], result["group"]
        if not n or n > 15:
            continue
        assert result["exposed"] >= 2
        items = [r for r in rows if r["status"] == "ranked" and r["group"] == name]
        yield dict(result, median_priority=medians[name], with_ceiling_priority=with_ceiling[name]), items


def breakdown(rows):
    for family, items in priorities(rows):
        for member, cases in [("all", items), *sorted(group(items, "member").items())]:
            for dtype, data in [("all", cases), *sorted(group(cases, "dtype").items())]:
                tab = dict(priority=family["priority"], group=family["group"], member=member,
                           dtype=dtype, cases=len(data))
                for host in HOSTS:
                    worst = min(data, key=lambda t: float(t[host + "_ratio"]))
                    tab[host] = round(mean(data, host + "_ratio", LEVELS), 8)
                    tab[host + "_slower"] = sum(float(t[host + "_ratio"]) < 1 for t in data)
                    tab[host + "_worst"] = worst["pair"]
                    tab[host + "_minimum"] = worst[host + "_ratio"]
                yield tab


if __name__ == "__main__":
    data = checked()
    for r, recorded in zip(breakdown(data), load(NAME + "-dtypes"), strict=True):
        assert {k: str(v) for k, v in r.items()} == recorded
    for score, group_rows in priorities(data):
        print(score["priority"], score["group"], len(group_rows),
              *(f"{score[key]:.3f}" for key in ("local", "worker2", "joint", "joint_capped")))
