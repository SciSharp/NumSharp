"""Reviewed NumPy APIs that depend directly on the Python runtime or distribution."""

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

ARRAY_SIZEOF_OWNERS = ("ndarray", "matrix", "memmap", "recarray", "char.chararray", "ma.MaskedArray",
                       "ma.mrecords.MaskedRecords")
SCALAR_SIZEOF_OWNERS = ("generic", "record")
OBJECT_SLOTS = ("__buffer__", "__call__", "__delitem__", "__release_buffer__")

RUNTIME_CONTRACTS = {
    **{f"numpy.{owner}.__class_getitem__":
       "Python type subscription returns types.GenericAlias with the Python class as __origin__ and Python types as "
       "__args__. C# expresses typed arrays through NDArray<T>."
       for owner in GENERIC_ALIAS_OWNERS},
    **{f"numpy.random.{owner}.{name}": text for owner in RANDOM_NATIVE_OWNERS
       for name, text in RANDOM_NATIVE_CONTRACTS.items()},
    **{f"numpy.{owner}.__sizeof__":
       "Reports CPython tp_basicsize, the npy_intp shape/stride allocations and an owned array payload "
       "(numpy/_core/src/multiarray/methods.c, array_sizeof). NumSharp exposes logical payload bytes through nbytes."
       for owner in ARRAY_SIZEOF_OWNERS},
    **{f"numpy.{owner}.__sizeof__":
       "Reports the Python scalar object's tp_basicsize and variable-size slots plus the scalar payload "
       "(numpy/_core/src/multiarray/scalartypes.c.src, gentype_sizeof)."
       for owner in SCALAR_SIZEOF_OWNERS},
    **{f"numpy.object_.{slot}":
       "The historical CPython slot forwards to the Python object pointer. Public scalar construction and array "
       "access expose the original Python object, which handles the operation itself (scalartypes.c.src, "
       "object_arrtype_new and object_arrtype_* slots)."
       for slot in OBJECT_SLOTS},
    "numpy.generic.__buffer__": "The base CPython buffer slot only handles user-defined NumPy C scalar subclasses "
                                "registered with a custom dtype; concrete built-in scalar buffers use separate slots "
                                "(scalartypes.c.src, gentype_arrtype_getbuffer).",
    "numpy.ctypeslib.as_ctypes_type": "Converts dtype to a CPython ctypes class, including synthesized Array, "
                                     "Structure and Union classes (numpy/ctypeslib/_ctypeslib.py).",
    "numpy.ctypeslib.ndpointer": "Returns a cached ctypes pointer subclass for Python ctypes argtypes/from_param and "
                                "restype conversion (numpy/ctypeslib/_ctypeslib.py).",
    "numpy.get_include": "Locates the installed Python distribution's NumPy C API header files "
                         "(numpy/_utils_impl.py, get_include).",
    "numpy.f2py.get_include": "Locates the installed Python distribution's fortranobject.c and fortranobject.h helpers "
                              "for CPython extension builds (numpy/f2py/__init__.py).",
    "numpy.f2py.run_main": "Runs NumPy's f2py parser and emits CPython extension and Fortran wrapper sources; "
                           "the returned dependency map points to installed NumPy helpers (numpy/f2py/f2py2e.py).",
    "numpy.test": "Runs pytest for the installed Python NumPy package and returns the Python test run's status "
                  "(numpy/_pytesttester.py, PytestTester).",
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
