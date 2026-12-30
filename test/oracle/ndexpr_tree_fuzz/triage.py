"""
triage.py - sorts replay.cs's results into the differences the oracle documents, and prints the rest.

Usage:
    python triage.py <results.jsonl>... [--show=<bucket substring>|ALL] [--n=<examples per bucket>]

A sweep's value is its UNEXPLAINED bucket. The other buckets are the differences that the evaluate tier of the oracle
documents (MisalignedRegistry.cs, its policy for np.evaluate): nothing is excused here that is not excused there.
The eleven bugs that the first sweeps found (2026-11-21, test/NumSharp.Tests/OpenBugs.NDExprReview.cs) are fixed, so their
buckets are gone: a case of theirs that turns up again is UNEXPLAINED, a regression. While a new bug is open, give it a
bucket of its own and name its pin beside it; delete both with the fix.

The buckets are heuristics over a result line (class, tree text, operands, keywords). They err on the side of
explaining too little: a case that fits no rule is printed.

What stays UNEXPLAINED without being a bug, off the reference host: gen.py records the answers of the NumPy that runs it, and
NumSharp's kernels follow the win-amd64 wheel on an AVX2 CPU. NumPy on Linux takes glibc's log1p, hypot and float32 functions and, on
an AVX-512 CPU, other loops: a last digit that a cast to a wider dtype or an fmod blows up, the sign of a zero in fmin, an integer
1 / 0. Even the sign of a NaN from log1p(x) for x < -1 can reach a finite result through copysign. Set
NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" for gen.py there and check the remaining cases on the reference host.
Old corpora may also include negative-decimal integer rounding past the dtype's range. Regenerate with the pinned NumPy.
"""
import collections
import json
import re
import sys

# The nodes whose results may differ from NumPy's by up to 2 ULP (MisalignedRegistry's EvaluateLibmOps, E2), and the combinators
# that are built from them. Everything else in the grammar has to give NumPy's bits.
LIBM = {"sqrt", "cbrt", "exp", "exp2", "expm1", "log", "log2", "log10", "sin", "cos", "tan", "sinh", "cosh", "tanh",
        "asin", "acos", "atan", "asinh", "acosh", "atanh", "deg2rad", "rad2deg", "pow", "atan2", "div", "recip", "logaddexp2",
        "sigmoid", "swish", "softplus", "gelu", "elu", "hardsigmoid"}


def nodes_of(expr):
    """
    The node names a tree uses.

    Args:
        expr: The tree in the prefix grammar.

    Returns:
        The set of names followed by an opening parenthesis.
    """
    return set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\(", expr or ""))


def bucket(j):
    """
    Classify a case's difference from NumPy.

    Args:
        j: The result line of replay.cs.

    Returns:
        None for a case with nothing to explain, else the bucket's name ("UNEXPLAINED" when no rule fits).
    """
    cls = j["cls"]
    expr = j.get("expr") or ""
    red = j.get("red") or ""
    ops = j.get("ops") or ""
    exp = j.get("exp") or ""
    # the weights of an average are a tree of their own, printed with the reduction
    names = nodes_of(expr) | nodes_of(red.split("w=", 1)[1] if "w=" in red else "")
    is_complex = "complex128" in ops or "complex128" in exp or "lc:" in expr or "cast_complex128" in expr
    if cls in ("ok", "ok-nanbits", "err-both"):
        return None
    if cls == "ulp<=2" and names & LIBM:
        return "known: libm within 2 ULP (E2)"
    if cls == "ulp<=16" and "expm1" in names:
        return "known: expm1 within 3 ULP (E3)"
    if is_complex and cls in ("ulp<=2", "ulp<=16", "ulp-big", "nan-vs-num", "zero-sign", "value"):
        return "known: complex libm / power / min and max of NaNs (E4, E5)"
    if "float16" in ops + exp and names & {"mod", "floordiv"} and cls != "dtype" and not cls.startswith("err"):
        return "known: mod / floor_divide of float16 (W1-A)"
    return "UNEXPLAINED"


def route_bucket(j, diff):
    """
    Classify one route's difference from the default route.

    Args:
        j: The result line.
        diff: One entry of its "vdiff" list, "<route>:<what differs>".

    Returns:
        The bucket's name.
    """
    route, what = diff.split(":", 1)
    if route == "nostream":
        return "known: the non-streamed fold (a test switch, not a user route)"
    if what.startswith("nan-bits") and "spacing" in nodes_of(j.get("expr")):
        return "known: the payload np.spacing leaves on a NaN (QB-13, OpenBugs.ParityQb.cs)"
    if what.startswith("nan-bits") and "complex128" in (j.get("ops") or "") + (j.get("exp") or ""):
        return "known: which NaN a complex operation keeps (OpenBugs.NaNOperandOrder.cs)"
    return "UNEXPLAINED-ROUTE"


def main():
    """Print the bucket histogram, the crashed cases, and the examples of the buckets --show selects."""
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
    show = opts.get("show", "UNEXPLAINED")
    examples = int(opts.get("n", "12"))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    histogram = collections.Counter()
    kept = collections.defaultdict(list)
    crashes = []
    total = 0
    for name in files:
        pending = None
        for line in open(name, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            if "start" in j:
                # a marker still pending when the next one arrives had no result line: the process died in that case
                if pending is not None:
                    crashes.append((name, pending))
                pending = j
                continue
            pending = None
            total += 1
            b = bucket(j)
            if b:
                histogram[b] += 1
                kept[b].append(j)
            for diff in j.get("vdiff") or []:
                rb = route_bucket(j, diff)
                histogram["route: " + rb] += 1
                kept["route: " + rb].append(j)
        if pending is not None:
            crashes.append((name, pending))

    print(f"{total} results, {total - sum(n for b, n in histogram.items() if not b.startswith('route: '))} as in NumPy")
    for b, count in histogram.most_common():
        print(f"  {count:6d}  {b}")
    print(f"process-fatal cases (a start marker with no result): {[(f, p['id'], p['start']) for f, p in crashes]}")
    for b, items in kept.items():
        if show != "ALL" and show not in b:
            continue
        print(f"\n=== {b}: {len(items)}")
        for j in items[:examples]:
            print(f"  [{j['id']}] {j['cls']} :: {(j.get('detail') or '')[:330]}")
            print(f"      expr={j.get('expr')}")
            print(f"      ops={j.get('ops')} red={j.get('red')} kw={j.get('kw')} exp={j.get('exp')}")
            if j.get("vdiff"):
                print(f"      vdiff={[v[:260] for v in j['vdiff']]}")


if __name__ == "__main__":
    main()
