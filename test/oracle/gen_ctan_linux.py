"""Record the Linux x64 NumPy ctan bytes for the otherwise portable oracle tiers."""
import json
from pathlib import Path
import platform

import numpy as np
import numpy_pin


def capture(corpus):
    references = {}
    for tier in ("specials", "matrix_operand", "relayout", "random_smoke"):
        with (corpus / (tier + ".jsonl")).open(encoding="utf8") as stream:
            for line in stream:
                if '"tan"' not in line:
                    continue
                row = json.loads(line)
                if row["op"] != "tan" or row["operands"][0]["dtype"] != "complex128":
                    continue
                src = row["operands"][0]
                size = np.dtype(np.complex128).itemsize
                data = np.ndarray(src["shape"], np.complex128, bytes.fromhex(src["buffer"]),
                                  size * src["offset"], tuple(size * s for s in src["strides"]))
                if tier == "matrix_operand":
                    data = np.asmatrix(data)
                with np.errstate(all="ignore"):
                    answer = np.tan(data)
                assert answer.shape == tuple(row["expected"]["shape"])
                assert answer.dtype.name == row["expected"]["dtype"]
                assert row["id"] not in references
                references[row["id"]] = answer.tobytes().hex()
    return references


if __name__ == "__main__":
    numpy_pin.require(np, "gen_ctan_linux.py")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or platform.libc_ver()[0] != "glibc":
        raise SystemExit("Requires Linux x64 with glibc")
    root = Path(numpy_pin.REPO_ROOT) / "test/NumSharp.Tests.Oracle/Fuzz"
    results = capture(root / "corpus")
    if not results:
        raise RuntimeError("Missing complex128 tangent cases")
    (root / "ctan.linux-x64.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n",
                                              encoding="utf8")
    print(f"Captured {len(results)} complex tangent results with NumPy {np.__version__}")
