"""Audit paired forward/reverse samples and export a dense float64 ledger."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

from summarize_float64 import read_run, require, timings


def records(folder, host, runtime, tag, selected, *, audit=None):
    baseline = candidate = None

    def read(name, reverse=False):
        stem = f"{tag}-{name}{'_b' if reverse else ''}-{runtime}"
        data = read_run(folder, stem, {stem: selected[name]})
        for r in data.values():
            require(r["passnum"] == int(reverse), stem + " direction")
            if name == "repeat":
                require(len(r["rounds"]) == 21, stem + " sample count")
            if audit is None:
                require(r["check"] == "exact", f"{stem} case {r['id']} differs from NumPy")
            else:
                audit(r, stem)
        return data

    def pack(items):
        return "x".join(map(str, items)) or "scalar"

    checked = read("check")
    paired = {}
    for name in selected:
        if name == "check":
            continue
        a, b = read(name), read(name, True)
        for i in a:
            require(i in checked and i not in paired, f"{name} duplicate or missing check {i}")
            paired[i] = a[i], b[i]

    for i, check in sorted(checked.items()):
        if baseline is None:
            baseline, candidate = check["engines"]["previous"], check["engines"]["cs"]
        require(check["engines"] == {"previous": baseline, "cs": candidate}, "Mixed engine versions")
        t = timings(check, None)
        forward = reverse = ""
        if i in paired:
            a, b = paired[i]
            for run in (a, b):
                require(check["cpus"] == run["cpus"] and check["engines"] == run["engines"],
                        f"Different affinity or engines for {i}")
            forward, reverse = (timings(check, run)["gain"] for run in (a, b))
            t = timings(check, dict(a, rounds=a["rounds"] + b["rounds"]))
        t.pop("timed_engine")
        yield dict(host=host, runtime=runtime, id=i, op=check["op"], profile=check["profile"],
                   dtype=check["dtype"], layout=check["layout"], shape=pack(check["shape"]),
                   strides=pack(check["strides"]), flags="".join(str(int(x)) for x in check["flags"]),
                   output_strides=pack(check["output_strides"]),
                   output_flags="".join(str(int(x)) for x in check["output_flags"]),
                   numpy=check["check"], baseline_match=1, input_hash=check["hash"][:16],
                   digest=check["digest"], baseline=baseline[:12], candidate=candidate[:12],
                   forward=forward, reverse=reverse, **t)


def add_repeats(folder, host, runtime, tag, rows, *, audit=None):
    """Keep all first measurements and validate the separate longer runs."""
    ids = [r["id"] for r in rows if r["gain"] and r["gain"] < .95]
    repeats = {}
    if ids:
        selected = dict(check=[r["id"] for r in rows], repeat=ids)
        for r in records(folder, host, runtime, tag, selected, audit=audit):
            if r["gain"]:
                require(r["rounds"] == 42, "Expected 21 samples in each order")
                repeats[r["id"]] = r
        require(set(repeats) == set(ids), "Missing repeat")
    for r in rows:
        extra = repeats.get(r["id"], {})
        for key in ("old_ms", "new_ms", "gain", "median_gain", "forward", "reverse", "rounds"):
            r["repeat_" + key] = extra.get(key, "")


def summarize(rows):
    cases = [r for r in rows if r["gain"]]
    stats = [geometric_mean(r[k] for r in cases)
             for k in ("before", "after", "gain", "median_gain", "forward", "reverse")]
    return len(cases), *stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Results root with one local and one worker1 directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", default="h2")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--trig", action="store_true", help="Use sin, cos and arctan fixtures")
    family.add_argument("--angles", action="store_true", help="Use the dense angles selections")
    parser.add_argument("--repeats", action="store_true", help="Include repeat timings for all initial gains below 0.95")
    args = parser.parse_args()
    if args.trig:
        from dense_angles import trig_selections as selections
    elif args.angles:
        from dense_angles import selections
    else:
        from dense_hyperbolic import selections
    data = []
    print("host runtime profile count before after gain median forward reverse")
    for host in ("worker1", "local"):
        for fx in ("8", "10"):
            rows = list(records(args.root / host, host, fx, args.tag, selections()))
            if args.repeats:
                add_repeats(args.root / host, host, fx, args.tag, rows)
            data.extend(rows)
            for profile in ("official", "normal", "controls"):
                group = [r for r in rows if r["gain"] and
                         (r["profile"] if r["profile"] in ("official", "normal") else "controls") == profile]
                count, *stats = summarize(group)
                print(host, fx, profile, count, *(f"{t:.4f}" for t in stats))
            for r in rows:
                if r["gain"] and max(r[k] for k in ("gain", "median_gain", "forward", "reverse")) < .95:
                    print("repeat", host, fx, r["id"], r["op"], r["profile"], r["layout"], round(r["gain"], 3))
    for fx in ("8", "10"):
        engines = {(r["baseline"], r["candidate"]) for r in data if r["runtime"] == fx}
        require(len(engines) == 1, f"Different builds across hosts on .NET {fx}")
    print(len(data), "checks", Counter(r["numpy"] for r in data))
    print(sum(bool(r["gain"]) for r in data), "paired timings")
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()} for row in data)


if __name__ == "__main__":
    main()
