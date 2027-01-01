"""Verify the Python-specific parts of reviewed runtime contracts against the NumPy pin."""

import contextlib
import importlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import warnings

import generate_coverage as coverage
from runtime_contracts import (ARRAY_SIZEOF_OWNERS, GENERIC_ALIAS_OWNERS, OBJECT_SLOTS, RANDOM_NATIVE_OWNERS, RUNTIME_CONTRACTS,
                               attach_runtime_contracts)


class RuntimeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np = coverage.load_numpy()

    def test_generic_alias_objects(self):
        for owner in GENERIC_ALIAS_OWNERS:
            with self.subTest(owner=owner), warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                if owner == "ma.mrecords.MaskedRecords":
                    subject = importlib.import_module("numpy.ma.mrecords").MaskedRecords
                else:
                    subject = self.np
                    for part in owner.split("."):
                        subject = getattr(subject, part)
                alias = subject.__class_getitem__(int)
                self.assertIs(type(alias), types.GenericAlias)
                self.assertIs(alias.__origin__, subject)
                self.assertEqual((int,), alias.__args__)

    def test_native_random_exports(self):
        import ctypes

        capsule_is_valid = ctypes.pythonapi["PyCapsule_IsValid"]
        capsule_is_valid.argtypes = ctypes.py_object, ctypes.c_char_p
        capsule_is_valid.restype = ctypes.c_int
        capsule_address = ctypes.pythonapi["PyCapsule_GetPointer"]
        capsule_address.argtypes = ctypes.py_object, ctypes.c_char_p
        capsule_address.restype = ctypes.c_void_p
        base = self.np.random.BitGenerator
        with self.assertRaises(NotImplementedError):
            base(1)
        has_cffi = importlib.util.find_spec("cffi") is not None
        for owner in RANDOM_NATIVE_OWNERS:
            generator_type = getattr(self.np.random, owner)
            if generator_type is base:
                continue
            with self.subTest(owner=owner):
                for name in ("capsule", "ctypes", "cffi"):
                    self.assertIs(getattr(base, name), getattr(generator_type, name))
                generator = generator_type(42)
                self.assertEqual(1, capsule_is_valid(generator.capsule, b"BitGenerator"))
                native = generator.ctypes
                self.assertIsInstance(native.state, ctypes.c_void_p)
                self.assertIsInstance(native.next_uint64, ctypes._CFuncPtr)
                self.assertEqual(native.bit_generator.value, capsule_address(generator.capsule, b"BitGenerator"))
                if has_cffi:
                    import cffi

                    ffi = cffi.FFI()
                    external = generator.cffi
                    self.assertEqual(native.state_address, external.state_address)
                    self.assertEqual("pointer", ffi.typeof(external.state).kind)
                    self.assertEqual("function", ffi.typeof(external.next_uint64).kind)
                    self.assertEqual(native.bit_generator.value, int(ffi.cast("uintptr_t", external.bit_generator)))
                else:
                    with self.assertRaises(ImportError):
                        _ = generator.cffi

    def test_object_slots_are_bound_to_python_receivers(self):
        np = self.np

        class CallablePayload:
            def __call__(self):
                return 42

        callable_value = CallablePayload()
        store = {"key": 1}
        buffer = bytearray(b"abc")
        for value in (callable_value, store, buffer):
            scalar = np.empty((), dtype="O")
            scalar[()] = value
            self.assertIs(scalar[()], value)
            self.assertIs(scalar.item(), value)
        self.assertIs(np.object_(callable_value), callable_value)
        self.assertIs(np.object_(store), store)
        self.assertEqual(42, callable_value())
        del store["key"]
        self.assertFalse(store)
        with memoryview(buffer) as exported:
            self.assertEqual(b"abc", exported.tobytes())

        for slot, payload, args in zip(OBJECT_SLOTS, (buffer, callable_value, store, buffer), ((0,), (), ("key",), (None,))):
            with self.subTest(slot=slot), self.assertRaisesRegex(TypeError, "descriptor.*numpy.object_"):
                getattr(np.object_, slot)(payload, *args)
        with self.assertRaises(TypeError):
            object.__new__(np.object_)

    def test_base_generic_buffer_differs_from_a_concrete_scalar_slot(self):
        scalar = self.np.int32(37)
        self.assertIsNot(self.np.int32.__buffer__, self.np.generic.__buffer__)
        with self.assertRaisesRegex(TypeError, "only exported as a buffer without format"):
            self.np.generic.__buffer__(scalar, 0x0004)
        with scalar.__buffer__(0x0004) as exported:
            self.assertFalse(exported.ndim)
            self.assertEqual(scalar.itemsize, exported.itemsize)

    def test_sizeof_uses_cpython_layout_and_array_ownership(self):
        np = self.np
        base = np.arange(6, dtype="int16").reshape(2, 3).copy()
        rec = np.rec.fromarrays([base], names="x")
        records = importlib.import_module("numpy.ma.mrecords").fromarrays([base.ravel()], names="x")
        masked = np.ma.array(base, mask=(base == 0), copy=True)
        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            mapped = np.memmap(Path(root) / "mapped", dtype="int16", mode="w+", shape=base.shape)
            specimens = (base, np.asmatrix(base), mapped, rec, np.char.array(["a", "b"]), masked, records)
            for owner, array in zip(ARRAY_SIZEOF_OWNERS, specimens):
                with self.subTest(owner=owner):
                    self.assertIs(type(array).__sizeof__, np.ndarray.__sizeof__)
                    expected = type(array).__basicsize__ + 2 * array.ndim * np.dtype(np.intp).itemsize
                    if array.flags.owndata:
                        expected += array.nbytes
                    self.assertEqual(expected, array.__sizeof__())
            self.assertEqual(base.nbytes, base.__sizeof__() - base[::-1].__sizeof__())
            del specimens, mapped
        for scalar in (np.int16(1), rec[0, 0]):
            self.assertIs(type(scalar).__sizeof__, np.generic.__sizeof__)
            self.assertEqual(type(scalar).__basicsize__ + scalar.itemsize, scalar.__sizeof__())

    def test_ctypes_runtime_class_contracts(self):
        import ctypes

        np = self.np
        descriptor = np.dtype({"names": ["value"], "formats": ["<i4"], "offsets": [4], "itemsize": 8})
        native = np.ctypeslib.as_ctypes_type(descriptor)
        self.assertTrue(issubclass(native, ctypes.Structure))
        self.assertEqual(4, native.value.offset)
        self.assertEqual(8, ctypes.sizeof(native))
        nested = np.ctypeslib.as_ctypes_type(np.dtype(("int16", (2, 3))))
        self.assertTrue(issubclass(nested, ctypes.Array))
        self.assertTrue(issubclass(nested._type_, ctypes.Array))
        pointer = np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, shape=(3,), flags="C_CONTIGUOUS")
        self.assertTrue(issubclass(pointer, ctypes.c_void_p))
        self.assertIs(pointer, np.ctypeslib.ndpointer(dtype=np.int16, ndim=1, shape=(3,), flags="C_CONTIGUOUS"))
        values = np.array([1, 2, 3], dtype=np.int16)
        self.assertEqual(values.ctypes.data, pointer.from_param(values).data)
        with self.assertRaisesRegex(TypeError, "shape"):
            pointer.from_param(values[:2])

    def test_installed_python_build_and_test_contracts(self):
        np = self.np
        self.assertTrue((Path(np.get_include()) / "numpy" / "arrayobject.h").is_file())
        f2py = importlib.import_module("numpy.f2py")
        include = Path(f2py.get_include())
        self.assertTrue((include / "fortranobject.c").is_file())
        self.assertTrue((include / "fortranobject.h").is_file())
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            build = Path(root)
            source = build / "sample.f"
            source.write_text("      subroutine sample(a)\n      integer a\n      a = a + 1\n      end\n", encoding="ascii")
            generated = f2py.run_main(["-m", "sample", "--build-dir", root, str(source)])["sample"]
            self.assertIn(str(include / "fortranobject.c"), map(str, generated["csrc"]))
            self.assertIn(str(include / "fortranobject.h"), map(str, generated["h"]))
            self.assertIn("Python.h", (build / "samplemodule.c").read_text(encoding="utf-8"))
        calls = []

        def pytest_main(arguments):
            calls.append(arguments)
            return 0 if len(calls) == 1 else 1

        with patch.dict(sys.modules, {"pytest": types.SimpleNamespace(main=pytest_main)}), contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(np.test(label="fast", doctests=True, durations=5), True)
            self.assertIs(np.test(label="full", tests=["numpy.linalg"]), False)
        self.assertIn("--doctest-modules", calls[0])
        self.assertIn("--durations=5", calls[0])
        self.assertEqual(["--pyargs", "numpy"], calls[0][-2:])
        self.assertEqual(["--pyargs", "numpy.linalg"], calls[1][-2:])

    def test_runtime_rows_keep_their_support_status_and_remain_catalogued(self):
        rows = [dict(id=id, origin="numpy", in_default_scope=False, extended=True, kind="method", status="missing")
                for id in RUNTIME_CONTRACTS]
        attach_runtime_contracts(rows)
        for row in rows:
            self.assertTrue(coverage.is_catalogued_api(row), row["id"])
            self.assertFalse(coverage.is_api_row(row), row["id"])
            self.assertEqual("missing", row["status"], row["id"])
            self.assertEqual("python_runtime", coverage.excluded_from_percentages(row), row["id"])
            self.assertEqual(RUNTIME_CONTRACTS[row["id"]], row["runtime_contract"], row["id"])
        with self.assertRaisesRegex(ValueError, "Unknown reviewed Python runtime contracts"):
            attach_runtime_contracts(rows[1:])
        rows[0]["status"] = "available"
        with self.assertRaisesRegex(ValueError, "runtime contract now has another resolution"):
            attach_runtime_contracts(rows)
