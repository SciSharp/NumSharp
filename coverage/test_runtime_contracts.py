"""Verify the Python-specific parts of reviewed runtime contracts against the NumPy pin."""

import importlib
import importlib.util
import types
import unittest
import warnings

import generate_coverage as coverage
from runtime_contracts import (GENERIC_ALIAS_OWNERS, RANDOM_NATIVE_OWNERS, RUNTIME_CONTRACTS,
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
