"""Isolate selected group cases, optionally alongside an older Release engine."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import time

# run.py fixes the thread counts before importing NumPy.
from run import cases, np, pin, prepare, validate, worker

COMPARABLE = {"exact", "ulp", "order", "tolerance"}


def time_rounds(fn, sides, reverse, rounds, ms):
    def batch(side, n):
        start = time.time()
        if side == "np":
            tick = time.perf_counter_ns()
            for _ in range(n):
                fn()
            elapsed = time.perf_counter_ns() - tick
            return dict(start=start, end=time.time(), ns=elapsed, calls=n)
        result = sides[side](n)
        return dict(start=start, end=time.time(), ns=result["ns"], calls=n,
                    managed_bytes=result["managedBytes"])

    order = ["np", *sides]
    if reverse:
        order.reverse()
    counts = dict.fromkeys(order, 1)
    for target in (0.5, ms, ms):
        for side in order:
            n = counts[side]
            ns = batch(side, n)["ns"]
            counts[side] = min(1_000_000, max(1, round(target * 1e6 * n / max(ns, 1))))
    samples = []
    for i in range(rounds):
        j = i % len(order)
        samples.append({s: batch(s, counts[s]) for s in order[j:] + order[:j]})
    return samples


def run(args):
    pin(args.cpus)
    pinned_check = (args.partitions or args.real_math or args.fresh15 or (args.dense_exp_log or args.dense_log_family)) and args.check_only and np.__version__ == "2.4.2"
    if np.__version__ != "2.5.4" and not pinned_check:
        raise RuntimeError("Use the study's NumPy 2.5.4 environment")
    np.seterr(all="ignore")
    prepare_case, compare_result = prepare, None
    population = cases(survey=True)
    focused = ((args.dense_exp_log or args.dense_log_family) or args.float64 or args.dense_hyperbolic or args.dense_angles or args.dense_trig or args.asin or args.exponential or args.logarithms or args.hyperbolic or args.radix
               or args.atan2 or args.implementation or args.priorities or args.products or args.partitions or args.real_math or args.fresh15)
    if focused:
        if (args.dense_exp_log or args.dense_log_family):
            from dense_exp_log import LOG_FAMILY, OPS, campaign as dense_campaign, fixture, compare
            def campaign():
                return dense_campaign(LOG_FAMILY if args.dense_log_family else OPS)
        elif args.dense_trig:
            from dense_angles import trig_campaign as campaign, fixture
        elif args.dense_angles:
            from dense_angles import campaign, fixture
        elif args.dense_hyperbolic:
            from dense_hyperbolic import campaign, fixture
        elif args.float64:
            from float64 import campaign, fixture, compare as compare_result
        elif args.fresh15:
            from fresh15 import campaign, fixture, compare as compare_result
        elif args.real_math:
            from real_math import campaign, fixture
        elif args.partitions:
            from partitioning import campaign, fixture, compare as compare_result
        elif args.products:
            from products import campaign, fixture
        elif args.priorities:
            from priorities import campaign, fixture
        elif args.asin:
            from asin import campaign, fixture
        elif args.exponential:
            from exponential import campaign, fixture
        elif args.logarithms:
            from logarithms import campaign, fixture
        elif args.hyperbolic:
            from hyperbolic import campaign, fixture
        elif args.radix:
            from radix import campaign, fixture
        elif args.atan2:
            from atan2 import campaign, fixture
        else:
            from implementation15 import campaign, fixture
        population = campaign()
        prepare_case = fixture
    selected = set(map(int, args.ids.read_text().split()))
    rows = [(i, c) for i, c in enumerate(population) if i in selected]
    if not rows or len(rows) != len(selected):
        raise ValueError("Unknown or missing case ID")
    engines = {"cs": args.dll.resolve()}
    if args.previous:
        engines["previous"] = args.previous.resolve()
        if engines["cs"].read_bytes() != engines["previous"].read_bytes():
            raise ValueError("Use identical probe assemblies with the two engines")
    if args.reverse:
        rows.reverse()
        engines = dict(reversed(list(engines.items())))
    hashes = {k: hashlib.sha256(v.with_name("NumSharp.dll").read_bytes()).hexdigest()
              for k, v in engines.items()}
    with ExitStack() as stack:
        dst = stack.enter_context(args.output.open("x"))
        paths = {k: Path(stack.enter_context(tempfile.TemporaryDirectory())) for k in engines}
        workers = {k: stack.enter_context(worker(v, paths[k])) for k, v in engines.items()}
        for i, case in rows:
            profile, op, dtype, layout, shape, k = case
            record = dict(id=i, profile=profile, op=op, layout=layout, k=k, cpus=args.cpus,
                          passnum=int(args.reverse), engines=hashes)
            results = {}
            calls = {}
            for name, send in workers.items():
                results[name] = {}
                tag, calls[name] = validate(case, paths[name], send, results[name], prepare_case,
                                            audit_output=(args.priorities or args.products or args.partitions or args.real_math
                                                          or args.fresh15 or args.float64 or args.atan2 or args.dense_hyperbolic
                                                          or args.dense_angles or args.dense_trig or (args.dense_exp_log or args.dense_log_family)),
                                            compare_result=compare(results[name]) if (args.dense_exp_log or args.dense_log_family) else compare_result)
                results[name]["check"] = tag
            record.update(results["cs"])
            timed = {}
            if record["check"] in COMPARABLE:
                timed["cs"] = workers["cs"]
            if "previous" in engines:
                old = results["previous"]
                record["previous"] = old
                for field in ("hash", "right", "shape", "strides", "flags", "dtype"):
                    if old.get(field) != record.get(field):
                        raise ValueError((i, field))
                if focused:
                    fields = ("check", "actual", "digest", "output", "output_flags", "output_strides",
                              "error", "managed_error", "observed")
                    if args.partitions and old["check"] in COMPARABLE and record["check"] in COMPARABLE:
                        # Each engine passed the full permutation and rank checks.
                        # NaN payloads, duplicates and unselected order can affect the digest.
                        record["reordered"] = old["digest"] != record["digest"]
                        if profile not in ("many", "zero"):
                            fields = tuple(k for k in fields if k not in ("check", "digest"))
                    changed = [field for field in fields if old.get(field) != record.get(field)]
                    if changed:
                        record["changed"] = changed
                        timed.clear()
                if timed and old["check"] in COMPARABLE:
                    timed["previous"] = workers["previous"]
            if timed and not args.check_only:
                record["rounds"] = time_rounds(calls["cs"], timed, args.reverse, args.rounds, args.ms)
            print(json.dumps(record, separators=(",", ":")), file=dst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--ms", type=float, default=15)
    parser.add_argument("--reverse", action="store_true")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--dense-log-family", action="store_true", help="Measure float64 exp2, log2, log10 and log1p")
    suites.add_argument("--dense-exp-log", action="store_true", help="Measure float64 exp, expm1 and log")
    suites.add_argument("--dense-trig", action="store_true", help="Check float64 sin, cos and arctan kernels and views")
    suites.add_argument("--dense-angles", action="store_true", help="Check float64 arcsin, arccos and tan kernels and views")
    suites.add_argument("--dense-hyperbolic", action="store_true", help="Check dense double hyperbolic kernels and views")
    suites.add_argument("--float64", action="store_true", help="Run the float64 follow-up cases")
    suites.add_argument("--implementation", action="store_true", help="Include the follow-up kernel cases")
    suites.add_argument("--asin", action="store_true", help="Run the float64 arcsin campaign")
    suites.add_argument("--atan2", action="store_true", help="Run the dense arctan2 campaign")
    suites.add_argument("--radix", action="store_true", help="Run the Fourier prime-radix campaign")
    suites.add_argument("--fresh15", action="store_true", help="Exercise each priority across dtypes and layout flags")
    suites.add_argument("--real-math", action="store_true", help="Run unary math and arctan2 on both hosts")
    suites.add_argument("--partitions", action="store_true", help="Run the partition and argpartition cases")
    suites.add_argument("--products", action="store_true", help="Run the tensor product and broadcast cases")
    suites.add_argument("--priorities", action="store_true", help="Run the Fourier, powers and roots workloads")
    suites.add_argument("--exponential", action="store_true", help="Run the exponential group and edge cases")
    suites.add_argument("--logarithms", action="store_true", help="Run the logarithm group and edge cases")
    suites.add_argument("--hyperbolic", action="store_true", help="Run the unit-interval hyperbolic cases")
    parser.add_argument("--check-only", action="store_true", help="Validate both engines without timing")
    run(parser.parse_args())
