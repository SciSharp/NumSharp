"""Summarize separate dtype and view timings, retaining non-comparable cases."""
from collections import Counter
from math import isclose

from fresh15 import GROUP, campaign
from fresh15_replay import METRICS, loss
from rank import group, mean
from rank15 import HOSTS
from summarize_fresh15 import NAME, load


def view_cases():
    return {i: case for i, case in enumerate(campaign())
            if case[0] in ("view", "constructor", "broadcast", "higher-rank")}


def rows_for(host, version):
    rows = load(f"{NAME}-layouts{version}")
    cases = view_cases()
    assert len(rows) == len(cases) == 19801
    replay = [r for r in load(NAME + "-replay") if r["runtime"] == str(version)]
    for build in ("baseline", "candidate"):
        expected, = {r[build] for r in replay}
        assert {r[host + "_" + build] for r in rows} == {expected}
    for row in rows:
        profile, op, dtype, layout, shape, k = cases.pop(int(row["id"]))
        assert (row["group"], row["member"], row["dtype"], row["profile"], row["layout"],
                row["shape"], int(row["k"])) == (GROUP[op], op, dtype, profile, layout, "x".join(map(str, shape)), k)
        data = {k.removeprefix(host + "_"): v for k, v in row.items() if k.startswith(host + "_")}
        case = {k: row[k] for k in ("id", "group", "member", "profile", "dtype", "layout", "shape", "k")}
        if data.get("speedup"):
            assert data["check"] in ("exact", "order", "tolerance", "ulp") and not data["correction"]
            assert min(int(data[k]) for k in ("n1", "n2")) >= 3
            a, b, c = (float(data[k]) for k in ("before_ns", "after_ns", "numpy_ns"))
            for metric, ratio in zip(METRICS, (c / a, c / b, a / b)):
                assert isclose(float(data[metric]), ratio, rel_tol=3e-6), (row["id"], metric)
            assert not loss(data) or data.get("repeat"), row["id"]
            if data.get("repeat"):
                assert min(int(data[k]) for k in ("repeat_n1", "repeat_n2")) >= 3
                speeds = [float(data[k]) for k in ("repeat", "repeat_forward", "repeat_reverse", "repeat_median")]
                assert (max(speeds) < 0.95) == bool(int(data["repeat_loss"]))
        yield case | data


def summarize(rows):
    good = [r for r in rows if r.get("speedup")]
    verdicts = Counter(r["check"] for r in rows if not r.get("speedup"))
    scores = {key: mean(good, key, ("group", "member", "dtype", "layout")) for key in METRICS} if good else {}
    return dict(total=len(rows), timed=len(good), excluded=dict(verdicts), **scores,
                below_numpy=sum(float(r["npy_ns_after"]) < 1 for r in good),
                regressions=sum(loss(r) for r in good),
                confirmed=sum(loss(r) and r.get("repeat_loss") == "1" for r in good))


if __name__ == "__main__":
    for version in (8, 10):
        for host in HOSTS:
            rows = list(rows_for(host, version))
            print(host, version, len(rows), "cases")
            print("all", summarize(rows))
            print("native", summarize([r for r in rows if r["dtype"] not in ("decimal", "char")]))
            for field in ("group", "dtype", "layout"):
                for name, items in sorted(group(rows, field).items()):
                    summary = summarize(items)
                    print(name, summary["timed"], summary["total"],
                          *(f"{summary.get(k, float('nan')):.3f}" for k in METRICS),
                          summary["regressions"], summary["confirmed"], summary["excluded"])
