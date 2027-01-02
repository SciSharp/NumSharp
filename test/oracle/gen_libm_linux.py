"""Recompute host-specific complex sqrt and logaddexp references on glibc x86-64."""
import json
from pathlib import Path
import platform

import numpy as np
import numpy_pin


def operand(spec):
    dtype = np.dtype(spec["dtype"])
    a = np.ndarray(spec["shape"], dtype, bytes.fromhex(spec["buffer"]),
                   dtype.itemsize * spec["offset"], tuple(s * dtype.itemsize for s in spec["strides"]))
    return np.asmatrix(a) if spec.get("matrix") else a


def capture(corpus):
    answers = {}
    for tier in ("unary", "specials", "logic", "matrix_operand", "relayout", "random_smoke", "tail"):
        with (corpus / (tier + ".jsonl")).open(encoding="utf8") as stream:
            for line in stream:
                if '"sqrt"' not in line and '"logaddexp' not in line:
                    continue
                case = json.loads(line)
                op, expected = case["op"], case["expected"]
                root = op == "sqrt" and expected.get("dtype") == "complex128"
                logs = op in ("logaddexp", "logaddexp2") and expected.get("dtype") in ("float32", "float64")
                if not root and not logs:
                    continue
                assert not case["params"]
                with np.errstate(all="ignore"):
                    y = getattr(np, op)(*(operand(s) for s in case["operands"]))
                assert y.shape == tuple(expected["shape"]) and y.dtype.name == expected["dtype"]
                raw = y.tobytes().hex()
                if raw != expected["buffer"]:
                    assert case["id"] not in answers
                    answers[case["id"]] = raw
    return answers


if __name__ == "__main__":
    numpy_pin.require(np, "gen_libm_linux.py")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or platform.libc_ver()[0] != "glibc":
        raise SystemExit("Requires Linux x64 with glibc")
    root = Path(numpy_pin.REPO_ROOT) / "test/NumSharp.Tests.Oracle/Fuzz"
    refs = capture(root / "corpus")
    if not refs:
        raise RuntimeError("No platform-specific cases found")
    (root / "libm.linux-x64.json").write_text(json.dumps(refs, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(f"Captured {len(refs)} results with NumPy {np.__version__}")
