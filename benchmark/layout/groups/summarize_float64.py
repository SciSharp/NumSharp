"""Verify full float64 paired runs and export the case ledger for docs/plans."""
import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from float64 import case_ids

VERDICTS = {"exact", "ulp", "tolerance", "order", "stable-zero", "both-raise"}
IDENTITY = ("profile", "op", "dtype", "layout", "k", "shape", "strides", "flags", "hash", "right")
RESULT = ("check", "actual", "output", "digest", "output_flags", "output_strides", "numpy_error", "managed_error")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_run(folder, name, ids):
    path = folder / (name + ".jsonl")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        i = raw["id"]
        label = f"{path} case {i}"
        require(i not in rows and raw["check"] in VERDICTS, label)
        for key in ("dtype", "shape", "strides", "flags", "hash", "right"):
            require(raw.get(key) == raw["previous"].get(key), label + " input " + key)
        require(not raw.get("changed") and all(raw.get(k) == raw["previous"].get(k) for k in RESULT), label)
        if raw["check"] != "both-raise":
            require(raw.get("digest") and raw.get("actual"), label + " missing output")
            require(raw["output_flags"] == raw["numpy_flags"], label + " flags")
            require(raw["output_strides"] == raw["numpy_strides"], label + " strides")
        else:
            require(raw["numpy_error"] and raw["managed_error"] != "none", label + " error")
        rows[i] = raw
    require(rows.keys() == set(ids[name]), f"Incomplete selection in {path}")
    return rows


def timings(raw, timed):
    cols = ["npy_ms", "old_ms", "new_ms", "gain", "before", "after", "median_gain", "rounds", "timed_engine", "cpus"]
    if timed is None:
        return dict.fromkeys(cols, "")
    require(all(raw.get(k) == timed.get(k) for k in IDENTITY + RESULT), f"Changed input or output, case {raw['id']}")
    require(raw["engines"]["previous"] == timed["engines"]["previous"], "Changed baseline")
    samples = timed["rounds"]
    require(len(samples) >= 7, "Insufficient timed rounds")

    def ms(side):
        require(all(r[side]["calls"] > 0 for r in samples), f"Invalid sample size in {side}")
        values = [r[side]["ns"] / r[side]["calls"] / 1e6 for r in samples]
        require(all(isfinite(x) and x > 0 for x in values), f"Bad timing in {side}")
        return values

    py, old, new = map(ms, ("np", "previous", "cs"))
    values = (min(py), min(old), min(new), min(old) / min(new), min(py) / min(old), min(py) / min(new),
              median(old) / median(new), len(samples), timed["engines"]["cs"][:12], "+".join(map(str, timed["cpus"])))
    return dict(zip(cols, values))


def records(root):
    ids = case_ids()
    for host in ("worker1", "local"):
        for fx in ("8", "10"):
            folder = root / host / fx
            for phase in ("-atan2", "2", "3", "4", "5"):
                checked = read_run(folder, "check" + phase, ids)
                timed = read_run(folder, "time" + phase, ids)
                if phase == "-atan2":
                    short = read_run(folder, "short-atan2", ids)
                    require(not timed.keys() & short.keys(), "Duplicate timing")
                    timed.update(short)
                require(timed.keys() <= checked.keys(), "Unchecked timing")
                for i, r in sorted(checked.items()):
                    verdict = r["check"]
                    match = "" if verdict == "both-raise" else 1
                    yield dict(host=host, runtime=fx, phase=phase.lstrip("-"), id=i, profile=r["profile"],
                               function=r["op"], dtype=r["dtype"], layout=r["layout"],
                               shape="x".join(map(str, r["shape"])) or "scalar", k=r["k"],
                               numpy=verdict, same_baseline=1, flag_match=match, stride_match=match,
                               numpy_error=r.get("numpy_error", ""), managed_error=r.get("managed_error", ""),
                               input_hash=r["hash"][:16], right_hash=r.get("right", "")[:16],
                               digest=r.get("digest", ""), engine=r["engines"]["cs"][:12],
                               old_engine=r["engines"]["previous"][:12], **timings(r, timed.get(i)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Contains {worker1,local}/{8,10}/<selection>.jsonl")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(records(args.root))
    print(len(rows), "checks", Counter(r["numpy"] for r in rows))
    print(sum(bool(r["gain"]) for r in rows), "timed cases")
    print("Host runtime phase profile count old-NPY/NS new-NPY/NS gain median-gain")
    for host, fx, phase, profile in sorted({(r["host"], r["runtime"], r["phase"], r["profile"])
                                           for r in rows if r["gain"]}):
        sample = [r for r in rows if r["gain"] and (r["host"], r["runtime"], r["phase"], r["profile"])
                  == (host, fx, phase, profile)]
        scores = (geometric_mean(r[k] for r in sample) for k in ("before", "after", "gain", "median_gain"))
        print(host, fx, phase, profile, len(sample), *(f"{v:.4f}" for v in scores))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
