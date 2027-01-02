"""Publish only measurements that passed the output checks. Every ratio is peer / NDExpr."""

import csv
import importlib.util
import json
import statistics
from pathlib import Path

from graph_bench import TRAIN_LABELS


def load_status():
    spec = importlib.util.spec_from_file_location(
        "graph_profiles", Path(__file__).resolve().parents[1] / "scripts" / "merge-backend-profiles.py")
    profiles = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profiles)
    return profiles.performance_status


performance_status = load_status()


def scores(rows, peers):
    """Use the intersection of the requested peers, including for the win count."""
    ratios = []
    for row in rows:
        by_engine = row["engines"]
        if all(by_engine.get(p, {}).get("best_ms") for p in ["ndexpr", *peers]):
            best = min(by_engine[p]["best_ms"] for p in peers)
            ratio, _, band = performance_status(best, by_engine["ndexpr"]["best_ms"])
            if band not in ("no_data", "negligible", "failed"):
                ratios.append(ratio)
    return len(ratios), sum(r > 1 for r in ratios), statistics.geometric_mean(ratios) if ratios else None


def publish(directory: Path, metadata, rows):
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(metadata, track_labels={"forward": "Forward", **TRAIN_LABELS})
    (directory / "graph_results.json").write_text(
        json.dumps(dict(metadata=metadata, rows=rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / "graph_results.tsv").open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, delimiter="\t")
        out.writerow(("case", "dtype", "n", "engine", "build_ms", "first_ms", "best_ms", "median_ms",
                      "peer_over_ndexpr", "input_shapes"))
        for r in rows:
            ns = r["engines"]["ndexpr"].get("best_ms")
            for engine, t in r["engines"].items():
                ratio = t["best_ms"] / ns if ns and "best_ms" in t else ""
                out.writerow([r["case"], r["dtype"], r["n"], engine, t["build"], t["first"],
                              t.get("best_ms", ""), t.get("median_ms", ""), ratio, json.dumps(r.get("input_shapes"))])

    md = ["# Expression graphs · development measurements", "",
          f"{metadata['host']} · {metadata['cpu']} · {metadata['source'][:12]} · {metadata['depth']} · "
          f"{len(rows)} verified cases", "",
          " · ".join(f"{key} {version}" for key, version in metadata["versions"].items()), "",
          f"CPU mask {hex(metadata['mask']) if metadata['mask'] else 'unbound'} · {metadata['clock']}", ""]
    if metadata["depth"] != "pass":
        template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
        encoded = json.dumps(dict(metadata=metadata, rows=rows), allow_nan=False).replace("<", r"\u003c")
        (directory / "graph_results.html").write_text(
            template.replace("__GRAPH_DATA__", encoded), encoding="utf-8")
        peers = [k for k in metadata["versions"] if k != "ndexpr"]
        md += ["A ratio above 1 means NDExpr ran faster. Ratios use the best warm window for each engine. "
               "The geometric mean covers credible matched cases. The paired worker1 report is separate.", "",
               "| Peer | Comparable | NDExpr wins | Peer / NDExpr |", "|---|---:|---:|---:|"]
        for track in metadata["track_labels"]:
            group = [r for r in rows if (r["case"] if r["case"] in TRAIN_LABELS else "forward") == track]
            if not group:
                continue
            for name in peers:
                n, wins, avg = scores(group, [name])
                if n:
                    md.append(f"| {track} · {name} | {n} | {wins} | {avg:.2f}× |")
        if "numexpr" in peers:
            md.extend(["", "NumExpr has no mean primitive in this suite. MSE is excluded from its comparisons."])
        md += ["", "## Warm execution", "",
               "| Case | Type | Size tier | NDExpr ms | " + " | ".join(f"{k} / NDExpr" for k in peers) + " |",
               "|---|---|---:|---:|" + "---:|" * len(peers)]
        for r in rows:
            data = r["engines"]
            ns = data["ndexpr"]["best_ms"]
            cells = [f"{data[p]['best_ms']/ns:.2f}×" if p in data else "—" for p in peers]
            md.append(f"| {r['case']} | {r['dtype']} | {r['n']:,} | {ns:.6g} | " + " | ".join(cells) + " |")
        md += ["", "The TSV includes input shapes, setup, first execution and warm medians. "
               "Matrix products and MLPs use a batch of ceil(N/64) with eight features and eight outputs in the first layer. "
               "Softmax and cross-entropy use ceil(N/8) rows of eight logits. "
               "Workers reuse their process, so a first execution may reuse previously compiled kernels. "
               "The JSON keeps every timing window."]
    else:
        (directory / "graph_results.html").unlink(missing_ok=True)
        md += ["The execution check passed. Timing comparisons are disabled at this depth."]
    (directory / "graph_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
