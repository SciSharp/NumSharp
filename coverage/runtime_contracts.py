"""Reviewed NumPy APIs whose returned objects belong to the Python runtime."""

from __future__ import annotations

from typing import Any


GENERIC_ALIAS_OWNERS = (
    "bool", "char.chararray", "datetime64", "dtype", "finfo", "iinfo", "ma.MaskedArray",
    "ma.mrecords.MaskedRecords", "matrix", "memmap", "ndarray", "number", "recarray",
)

RANDOM_NATIVE_OWNERS = ("BitGenerator", "MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64")
RANDOM_NATIVE_CONTRACTS = {
    "capsule": "A CPython PyCapsule named BitGenerator wraps the Cython generator's embedded bitgen_t "
               "(numpy/random/bit_generator.pyx, BitGenerator.__init__).",
    "ctypes": "Python ctypes pointer and function objects expose the Cython generator's embedded bitgen_t "
              "(numpy/random/_common.pyx, prepare_ctypes).",
    "cffi": "Python CFFI address and callable objects expose the Cython generator's embedded bitgen_t "
            "(numpy/random/_common.pyx, prepare_cffi).",
}

RUNTIME_CONTRACTS = {
    **{f"numpy.{owner}.__class_getitem__":
       "Python type subscription returns types.GenericAlias with the Python class as __origin__ and Python types as "
       "__args__. C# expresses typed arrays through NDArray<T>."
       for owner in GENERIC_ALIAS_OWNERS},
    **{f"numpy.random.{owner}.{name}": text for owner in RANDOM_NATIVE_OWNERS
       for name, text in RANDOM_NATIVE_CONTRACTS.items()},
}


def attach_runtime_contracts(rows: list[dict[str, Any]]) -> None:
    """Identify the reviewed rows after NumSharp member matching and reject stale entries."""
    unmatched = RUNTIME_CONTRACTS.keys() - {row["id"] for row in rows}
    if unmatched:
        raise ValueError("Unknown reviewed Python runtime contracts: " + ", ".join(sorted(unmatched)))
    for row in rows:
        note = RUNTIME_CONTRACTS.get(row["id"])
        if note is None:
            continue
        if row["status"] != "missing" or row.get("applicability") == "not_applicable" or row.get("inherited_repeat"):
            raise ValueError(f"A reviewed runtime contract now has another resolution: {row['id']}")
        row["applicability"] = "python_runtime"
        row["runtime_contract"] = note
