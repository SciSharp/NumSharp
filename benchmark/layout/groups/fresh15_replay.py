"""Validate the paired measurements against the frozen post-partition priority list."""
from math import isclose
from rank import group, mean
from rank15 import HOSTS, LEVELS
from summarize_fresh15 import NAME, checked, load, priorities

METRICS = ("npy_ns_before", "npy_ns_after", "speedup", "forward", "reverse", "median")


def loss(row):
    return all(float(row[k]) < 0.95 for k in METRICS[2:])


def check_call(row, source):
    for key in ("group", "member", "tier", "dtype", "pair"):
        assert row[key] == source[key], (row["pair"], key)
    assert row["check"] in ("exact", "scalar", "close")
    assert row["digest"] and row["digest"] == row["previous_digest"]
    assert row["baseline"] != row["candidate"]
    if row.get("repeat"):
        assert min(int(row[f"repeat_clean_{k}"]) for k in ("forward", "reverse")) >= 3
        speeds = [float(row[k]) for k in ("repeat", "repeat_forward", "repeat_reverse", "repeat_median")]
        assert (max(speeds) < 0.95) == bool(int(row["repeat_loss"]))
    assert min(int(row[k]) for k in ("clean_forward", "clean_reverse")) >= 3
    old, new, numpy = (float(row[k]) for k in ("before_ns", "after_ns", "numpy_ns"))
    for field, expected in zip(METRICS, [numpy / old, numpy / new, old / new]):
        assert isclose(float(row[field]), expected, rel_tol=2e-8), (row["pair"], field)


def summarize(rows):
    record = {k: mean(rows, k, LEVELS) for k in METRICS}
    assert isclose(record["speedup"], record["npy_ns_after"] / record["npy_ns_before"], rel_tol=2e-8)
    return dict(cases=len(rows), **record,
                below_numpy=sum(float(r["npy_ns_after"]) < 1 for r in rows),
                regressions=sum(loss(r) for r in rows),
                repeated=sum(bool(r.get("repeat")) for r in rows),
                confirmed=sum(loss(r) and str(r.get("repeat_loss")) == "1" for r in rows))


def breakdown(rows, discovery):
    priorities_and_calls = list(priorities(discovery))
    calls = {r["pair"]: r for _, cases in priorities_and_calls for r in cases}
    assert len(calls) == 1034
    assert len(rows) == len(calls) * 4
    for build in ("baseline", "candidate"):
        assert len({r[build] for r in rows}) == 2
        for version in ("8", "10"):
            assert len({r[build] for r in rows if r["runtime"] == version}) == 1
    for host in HOSTS:
        for version in ("8", "10"):
            data = [r for r in rows if r["host"] == host and r["runtime"] == version]
            assert len(data) == len(calls) and {r["pair"] for r in data} == calls.keys()
            for row in data:
                check_call(row, calls[row["pair"]])
                assert not loss(row) or row.get("repeat"), row["pair"]
            by_group = group(data, "group")
            for score, _ in priorities_and_calls:
                name = score["group"]
                items = by_group[name]
                for op, variants in [("all", items), *sorted(group(items, "member").items())]:
                    for dtype, samples in [("all", variants), *sorted(group(variants, "dtype").items())]:
                        yield dict(host=host, runtime=version, priority=score["priority"], group=name,
                                   member=op, dtype=dtype, **summarize(samples))


if __name__ == "__main__":
    for r in breakdown(load(NAME + "-replay"), checked()):
        if r["member"] == r["dtype"] == "all":
            print(r["host"], r["runtime"], r["priority"], r["group"], r["cases"],
                  *(f"{r[k]:.3f}" for k in METRICS), r["below_numpy"], r["regressions"])
