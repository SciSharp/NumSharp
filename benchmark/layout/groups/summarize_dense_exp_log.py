"""Verify exp, expm1 and log runs against two NumPy versions and a frozen baseline."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from dense_exp_log import OPS, LOG_FAMILY, selections
from summarize_dense_hyperbolic import add_repeats, records, summarize
from summarize_float64 import IDENTITY, RESULT, read_run, require, timings


def audit(row, stem, version="2.5.4"):
    label = f"{stem} case {row['id']}"
    require(not row.get("changed") and row["digest"] == row["previous"]["digest"], label + " changed output")
    for key in ("max_ulp", "different_finite", "different_nan", "numpy_version", "check"):
        require(row[key] == row["previous"][key], label + " baseline " + key)
    require(row["numpy_version"] == version, label + " NumPy version")
    finite, nan = row["different_finite"], row["different_nan"]
    require(0 <= finite and 0 <= nan, label + " invalid counts")
    limit = {"expm1": 3, "exp2": 1, "log1p": 2}.get(row["op"], 0)
    require(0 <= row["max_ulp"] <= limit and bool(finite) == bool(row["max_ulp"]), label + " ULP")
    require(row["check"] == ("ulp" if finite or nan else "exact"), label + " NumPy check")


def paired(folder, host, runtime, tag, repeats=False, confirm=False, ops=OPS):
    ids = selections(ops)
    rows = list(records(folder, host, runtime, tag, ids, audit=audit))
    if repeats:
        add_repeats(folder, host, runtime, tag, rows, audit=audit)

    def read(name, selected):
        stem = f"{tag}-{name}-{runtime}"
        return read_run(folder, stem, {stem: ids[selected]})

    checked = read("check", "check")
    pinned = read("pinned", "check")
    if confirm:
        forward, reverse = read("confirm-dense", "dense"), read("confirm-dense_b", "dense")
    for row in rows:
        i = row["id"]
        current, other = checked[i], pinned[i]
        label = f"{host} .NET {runtime} case {i}"
        audit(other, label, "2.4.2")
        require(other["passnum"] == 0, label + " replay direction")
        for key in IDENTITY + RESULT + ("engines", "cpus"):
            require(current.get(key) == other.get(key), label + " replay " + key)
        row["pinned_numpy"] = other["check"]
        for k in ("max_ulp", "different_finite", "different_nan"):
            row[k], row["pinned_" + k] = current[k], other[k]
        if confirm:
            result = {}
            if i in forward:
                for direction, sample in enumerate((forward[i], reverse[i])):
                    audit(sample, label)
                    require(sample["passnum"] == direction and len(sample["rounds"]) == 9, label + " confirmation")
                    require(sample["engines"] == current["engines"] and sample["cpus"] == current["cpus"],
                            label + " confirmation setup")
                    timings(current, sample)
                result = timings(current, dict(forward[i], rounds=forward[i]["rounds"] + reverse[i]["rounds"]))
            for key in ("old_ms", "new_ms", "npy_ms", "gain", "median_gain", "after", "rounds"):
                row["confirm_" + key] = result.get(key, "")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing local and worker1")
    parser.add_argument("output", type=Path)
    parser.add_argument("--log-family", action="store_true")
    parser.add_argument("--tag", default="e3")
    parser.add_argument("--confirm", action="store_true", help="Check the independent dense confirmation")
    parser.add_argument("--repeats", action="store_true", help="Include the longer repeats below 0.95")
    args = parser.parse_args()
    data = []
    print("host runtime profile count before after gain median forward reverse")
    for host in ("worker1", "local"):
        for fx in ("8", "10"):
            rows = paired(args.root / host, host, fx, args.tag, args.repeats, args.confirm,
                          LOG_FAMILY if args.log_family else OPS)
            data.extend(rows)
            for profile in ("official", "normal", "controls"):
                group = [r for r in rows if r["gain"] and
                         (r["profile"] if r["profile"] in ("official", "normal") else "controls") == profile]
                count, *stats = summarize(group)
                print(host, fx, profile, count, *(f"{t:.4f}" for t in stats))
    for fx in ("8", "10"):
        hashes = {(r["baseline"], r["candidate"]) for r in data if r["runtime"] == fx}
        require(len(hashes) == 1, f"Different builds across hosts on .NET {fx}")
    print(len(data), "checks per version", Counter(r["numpy"] for r in data),
          Counter(r["pinned_numpy"] for r in data))
    print(sum(bool(r["gain"]) for r in data), "paired timings")
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
        writer.writeheader()
        for row in data:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
