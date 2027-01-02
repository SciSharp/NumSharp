"""Distribute audit cases across disjoint CPU sets, rotating cores on the return pass."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from matrix import cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cpus", nargs="+", required=True, help="One or more disjoint sets such as 2,4 6,8")
    p.add_argument("--ids", type=Path)
    p.add_argument("--flat-arg", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--resume", action="store_true")
    # Split the child flags explicitly so --modes and --cpus cannot consume one another.
    args = sys.argv[1:]
    j = args.index("--") if "--" in args else len(args)
    cfg = p.parse_args(args[:j])
    extra = args[j+1:]
    if not extra:
        p.error("Pass -- followed by audit.py options")
    cpus = [list(map(int, s.split(","))) for s in cfg.cpus]
    if len({c for part in cpus for c in part}) != sum(map(len, cpus)):
        p.error("CPU sets must be disjoint")
    selected = set(map(int, cfg.ids.read_text().split())) if cfg.ids else None
    tasks = [[] for _ in cpus]
    for i, c in enumerate(cases(cfg.flat_arg)):
        if selected is not None and i not in selected:
            continue
        tasks[i % len(cpus)].append(i)
    cfg.folder.mkdir(parents=True, exist_ok=cfg.resume)
    start = time.monotonic()
    workers = []
    for index, items in enumerate(tasks):
        if not items:
            continue
        ids = cfg.folder / f"{index}.txt"
        ids.write_text(" ".join(map(str, items)))
        assignment = cpus[(index + int(cfg.reverse)) % len(cpus)]
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("audit.py")),
               str(ids.with_suffix(".jsonl")), "--ids", str(ids), "--cpus", *map(str, assignment), *extra]
        if cfg.reverse:
            cmd.append("--reverse")
        if cfg.flat_arg:
            cmd.append("--flat-arg")
        if cfg.resume:
            cmd.append("--resume")
        print(index, assignment, len(items), flush=True)
        with ids.with_suffix(".log").open("a") as log:
            workers.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    codes = [w.wait() for w in workers]
    print(cfg.folder, "seconds", round(time.monotonic() - start, 1), "exits", codes, flush=True)
    if any(codes) or not workers:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
