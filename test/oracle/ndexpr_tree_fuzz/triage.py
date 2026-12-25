"""
triage.py - sorts replay.cs's results into the differences already understood, and prints the rest.

Usage:
    python triage.py <results.jsonl>... [--show=<bucket substring>|ALL] [--n=<examples per bucket>]

A sweep's value is its UNEXPLAINED bucket: every other bucket is a documented excuse of the evaluate tier
(MisalignedRegistry's E1-E5) or an open bug with a pin in test/NumSharp.Tests/OpenBugs.NDExprReview.cs, named in
PINS below. When a pin is fixed, delete its bucket here: its cases then turn up as UNEXPLAINED if the fix regresses.

The buckets are heuristics over a result line (class, tree text, operands, keywords). They err on the side of
explaining too little: a case that fits no rule is printed.
"""
import collections
import json
import re
import sys

# The transcendental and arithmetic nodes whose float results the evaluate tier allows within 2 ULP of NumPy.
LIBM = {"sqrt", "cbrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "sinh", "cosh",
        "tanh", "asin", "acos", "atan", "asinh", "acosh", "atanh", "deg2rad", "rad2deg", "pow", "atan2", "div", "recip",
        "logaddexp", "logaddexp2", "hypot", "angle", "sigmoid", "swish", "softplus", "gelu", "elu", "hardsigmoid",
        "isclose", "lerp", "leakyrelu", "steptoward", "mod", "floordiv", "fmod", "mul", "square", "abs", "sub", "add"}

# The combinators that use one argument at two places of their tree (a literal there is typed once).
SHARED_ARGUMENT = ("maxmagnitude", "steptoward", "lerp", "median3", "threshold", "between", "isclose", "leakyrelu",
                   "elu", "swish", "gelu", "softplus", "samesign", "majority3", "xnor", "nand", "implies", "coalesce",
                   "nanto")

# Bucket -> the pin that holds it open (OpenBugsNDExprReviewTests).
PINS = {
    "param-before-array-cast": "ZeroDimOperandBeforeAnArray_WithACastResult_IsTheUncastResultCast",
    "unread-parameter": "Average_ZeroDimOperandInOneOfItsTrees_Computes",
    "average-axis-rank": "Average_AxisIsTakenInTheBroadcastRank",
    "empty-axis-minmax": "MinMax_AlongAnEmptyAxis_RaiseNumPysValueError",
    "empty-axis-mean": "Mean_AlongAnEmptyAxis_IsNaN",
    "clip-three-input": "Clip_IsOneThreeInputUfunc",
    "clip-python-int": "Clip_PythonIntBoundOutsideTheDtype_IsDropped",
    "shared-literal": "OneLiteralNodeInTwoDtypeContexts_IsTypedPerUse",
    "real-imag-literal": "RealAndImagOfALiteral_StayWeak",
    "integer-axis-mean-order": "Mean_AlongAnAxisOfAnIntegerBlock_IsNumPysPairwiseSum",
    "keeporder-intermediate": "KeepOrderLayout_ThroughABroadcastOperandsIntermediate_IsNumPys",
}


def nodes_of(expr):
    """
    The node names a tree uses.

    Args:
        expr: The tree in the prefix grammar.

    Returns:
        The set of names followed by an opening parenthesis.
    """
    return set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\(", expr or ""))


def has_zero_dim(j):
    """
    Whether a case has a 0-d operand (a hoisted parameter).

    Args:
        j: The result line.

    Returns:
        True when an operand's shape is ().
    """
    return "()" in (j.get("ops") or "")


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
    kw = j.get("kw") or ""
    det = j.get("detail") or ""
    ops = j.get("ops") or ""
    exp = j.get("exp") or ""
    names = nodes_of(expr)
    is_complex = "complex128" in ops or "complex128" in exp or "lc:" in expr or "cast_complex128" in expr
    if cls in ("ok", "ok-nanbits", "err-both"):
        return None
    if cls in ("HANG", "HARNESS"):
        return "UNEXPLAINED"
    if "SIMD width" in det:
        return "unread-parameter"
    if cls == "err-ns-only":
        if "does not support the Half" in det:
            return "known: float16 statistics refused"
        if "OverflowError" in det and "clip(" in expr + red:
            return "clip-python-int"
        if "AxisError" in det and "average" in red:
            return "average-axis-rank"
        return "UNEXPLAINED"
    if cls == "err-np-only":
        if "zero-size array to reduction" in det and "ax=None" not in red:
            return "empty-axis-minmax"
        return "UNEXPLAINED"
    if cls == "nan-vs-num" and red.startswith("mean") and "ax=None" not in red and "np=NaN" in det:
        return "empty-axis-mean"
    if re.search(r"(real|imag)\(l[ifbcuh]:", expr):
        return "real-imag-literal"
    if "clip(" in expr + red and cls in ("dtype", "zero-sign"):
        return "clip-three-input"
    if cls == "layout":
        return "keeporder-intermediate"
    if has_zero_dim(j) and ("dtype:" in kw or "out:" in kw):
        return "param-before-array-cast"
    if any(re.search(name + r"\(.*l[ifu]:", expr) for name in SHARED_ARGUMENT):
        return "shared-literal"
    if is_complex and cls in ("ulp<=2", "ulp<=16", "ulp-big", "nan-vs-num", "zero-sign", "value"):
        return "known: complex libm / power (E4)"
    if cls == "ulp<=2" and names & LIBM:
        return "known: libm within 2 ULP (E2)"
    if "float16" in exp and any(k in red for k in ("sum", "prod", "mean")):
        return "known: float16 fold (E1)"
    if red.startswith(("var", "std")) and "ax=None" not in red and cls.startswith("ulp"):
        return "known: Var / Std along an axis of a non-C child"
    if red.startswith("mean") and "ax=None" not in red and cls.startswith("ulp") and re.search(r"\bu?int(8|16|32|64)|bool", ops):
        return "integer-axis-mean-order"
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
    kw = j.get("kw") or ""
    if has_zero_dim(j) and ("dtype:" in kw or "out:" in kw):
        return "param-before-array-cast"
    if "SIMD width" in what:
        return "unread-parameter"
    if "AxisError" in what and "average" in (j.get("red") or ""):
        return "average-axis-rank"
    if route == "nostream":
        return "known: the non-streamed fold (a test switch, not a user route)"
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
                if rb != b:
                    histogram["route: " + rb] += 1
                    kept["route: " + rb].append(j)
        if pending is not None:
            crashes.append((name, pending))

    print(f"{total} results")
    for b, count in histogram.most_common():
        pin = PINS.get(b.replace("route: ", ""))
        print(f"  {count:6d}  {b}" + (f"   [pin: {pin}]" if pin else ""))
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
