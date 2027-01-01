"""Regression gate for object-member inventory (the pinned NumPy of numpy-version.txt + built inventory tool).

Run after building NumSharp.Tools.ApiInventory:
    python -m unittest discover -s coverage -p test_object_surfaces.py
"""

from __future__ import annotations

import importlib
import inspect
import json
import operator
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

import generate_coverage as coverage
from generate_coverage import PINNED_NUMPY_VERSION
from numpy_documentation import documentation_url
from object_surfaces import (REFUSED_PROTOCOLS, REVIEWED_PROTOCOL_ADAPTERS, class_member_rows,
                             enrich_object_classes, object_surface_rows, protocol_credit, scalar_type_rows,
                             ufunc_method_rejection, ufunc_protocol_methods)


ROOT = Path(__file__).resolve().parents[1]


def signature(obj, name):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return (inspect.getdoc(obj) or name).splitlines()[0]


class ObjectSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if np.__version__ != PINNED_NUMPY_VERSION:
            raise RuntimeError(f"Object inventory tests require NumPy {PINNED_NUMPY_VERSION} (numpy-version.txt).")
        completed = subprocess.run(
            ["dotnet", "run", "--project", str(ROOT / "coverage/NumSharp.Tools.ApiInventory"),
             "--configuration", "Release", "--framework", "net8.0", "--no-build", "--no-restore"],
            cwd=ROOT, check=True, text=True, capture_output=True,
        )
        cls.inventory = json.loads(completed.stdout)
        # The generator's own namespace list, so these rows are exactly the artifact's rows.
        cls.rows = object_surface_rows(
            np, cls.inventory, set(), root=ROOT,
            source_base_url="https://github.com/SciSharp/NumSharp/blob/master/",
            signature=signature, documentation_url=documentation_url,
            ufunc_namespaces=coverage.UFUNC_PROTOCOL_NAMESPACES,
        )
        cls.by_id = {row["id"]: row for row in cls.rows}

    def test_unique_extended_rows_have_explicit_object_ownership(self):
        self.assertEqual(len(self.rows), len(self.by_id))
        self.assertTrue(all(row["extended"] and row["object_surface"] for row in self.rows))
        self.assertTrue(all(not row["in_default_scope"] for row in self.rows))
        self.assertTrue(all(row["object_type"].startswith("numpy.") for row in self.rows))
        for row in self.rows:
            if row["status"] == "available":
                self.assertTrue(row["numsharp_signatures"], row["id"])
                self.assertTrue(row["numsharp_source_urls"], row["id"])
                self.assertTrue(all((ROOT / path).is_file() for path in row["numsharp_source_paths"]))

    def test_instance_only_fields_and_callable_attributes(self):
        for row_id in ("numpy.finfo.bits", "numpy.finfo.eps", "numpy.finfo.nmant",
                       "numpy.iinfo.dtype", "numpy.iinfo.bits", "numpy.ndarray.flags.writeable",
                       "numpy.lib.npyio.NpzFile.files", "numpy.polynomial.polynomial.Polynomial.coef",
                       "numpy.polynomial.polynomial.Polynomial.symbol", "numpy.vectorize.pyfunc"):
            self.assertEqual("property", self.by_id[row_id]["kind"], row_id)
        self.assertEqual("property", self.by_id["numpy.dtype.type"]["kind"])
        self.assertEqual("available", self.by_id["numpy.finfo.eps"]["status"])
        # The inventory can discover and match an instance-only NumPy field set in iinfo's __init__.
        self.assertEqual("property", self.by_id["numpy.iinfo.key"]["kind"])
        self.assertEqual("available", self.by_id["numpy.iinfo.key"]["status"])

    def test_modern_rng_exact_owner_mapping_and_genuine_gaps(self):
        expected = {
            "numpy.random.Generator.normal": "NumSharp.Generator.normal",
            "numpy.random.RandomState.normal": "NumSharp.NumPyRandom.normal",
            "numpy.random.SeedSequence.generate_state": "NumSharp.SeedSequence.generate_state",
            "numpy.random.PCG64.state": "NumSharp.PCG64.state",
            "numpy.random.PCG64.advance": "NumSharp.PCG64.advance",
            "numpy.random.PCG64.random_raw": "NumSharp.PCG64.random_raw",
            "numpy.random.MT19937.random_raw": "NumSharp.MT19937.random_raw",
            "numpy.random.Philox.advance": "NumSharp.Philox.advance",
            "numpy.random.PCG64DXSM.jumped": "NumSharp.PCG64DXSM.jumped",
            "numpy.random.SFC64.state": "NumSharp.SFC64.state",
            "numpy.random.Generator.spawn": "NumSharp.Generator.spawn",
            "numpy.nditer.iternext": "NumSharp.np.NDIterator.iternext",
        }
        for row_id, target in expected.items():
            self.assertEqual(target, self.by_id[row_id]["numsharp_target"])
            self.assertEqual("available", self.by_id[row_id]["status"], row_id)
        # The C-level interop handles have no managed counterpart: genuine, deliberate gaps.
        for row_id in ("numpy.random.PCG64.ctypes", "numpy.random.Philox.cffi",
                       "numpy.random.SFC64.capsule", "numpy.random.BitGenerator.ctypes"):
            self.assertEqual("missing", self.by_id[row_id]["status"], row_id)

    def test_random_protocols_have_managed_owner_and_source(self):
        for owner in ("BitGenerator", "MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64",
                      "Generator", "RandomState", "SeedSequence"):
            members = {"__setstate__", "__reduce__"}
            if owner != "SeedSequence":
                members.add("__getstate__")
            if owner in ("Generator", "RandomState"):
                members.add("__repr__")
            for member in sorted(members):
                row = self.by_id[f"numpy.random.{owner}.{member}"]
                self.assertEqual("available", row["status"], row["id"])
                self.assertTrue(row["numsharp_target"].endswith("." + member), row["id"])
                self.assertTrue(row["numsharp_source_paths"], row["id"])

    def test_matrix_members_map_to_ndmatrix(self):
        # numpy.matrix is NumSharp.NDMatrix (src/NumSharp.Core/Matrixlib): its own members, the ndarray members
        # it re-declares to return a matrix, and the ones it inherits unchanged all resolve on that owner.
        expected = {
            "numpy.matrix.T": "NumSharp.NDMatrix.T",
            "numpy.matrix.H": "NumSharp.NDMatrix.H",
            "numpy.matrix.I": "NumSharp.NDMatrix.I",
            "numpy.matrix.A1": "NumSharp.NDMatrix.A1",
            "numpy.matrix.getA": "NumSharp.NDMatrix.getA",
            "numpy.matrix.sum": "NumSharp.NDMatrix.sum",
            "numpy.matrix.reshape": "NumSharp.NDMatrix.reshape",
        }
        for row_id, target in expected.items():
            self.assertEqual(target, self.by_id[row_id]["numsharp_target"], row_id)
            self.assertEqual("available", self.by_id[row_id]["status"], row_id)

    def test_unrelated_top_level_or_ndarray_member_is_not_credited(self):
        # Only a method on the matching ufunc host credits an object member.
        self.assertEqual("NumSharp.NDUFunc.outer", self.by_id["numpy.ufunc.outer"]["numsharp_target"])
        self.assertIsNone(self.by_id["numpy.random.PCG64.ctypes"]["numsharp_target"])
        # NpzFile's members carry NumPy's names since API-parity batch 13: keys() is NumSharp's own method and files an
        # exact match, no spelling adapter.
        self.assertEqual("available", self.by_id["numpy.lib.npyio.NpzFile.keys"]["status"])
        self.assertEqual("exact", self.by_id["numpy.lib.npyio.NpzFile.files"]["availability"])

    def test_masked_array_and_vectorize_members_credit_their_numsharp_owners(self):
        """numpy.ma.MaskedArray maps to NDMaskedArray and numpy.vectorize to Vectorized.

        Each credit comes from NDMaskedArray's members, including its Python-named methods, C# operators,
        indexer and ToString.
        """
        masked = [row for row in self.rows if row["object_type"] == "numpy.ma.MaskedArray" and row["kind"] != "class"]
        named = [row for row in masked if not row.get("python_protocol")]
        credited = [row for row in named if row["status"] == "available"]
        self.assertEqual(94, len(named))
        member_aliases = {"get_fill_value": "GetFillValue", "set_fill_value": "SetFillValue",
                          "get_imag": "GetImag", "get_real": "GetReal"}
        for row in credited:
            target = member_aliases.get(row["name"], row["name"])
            self.assertEqual("NumSharp.NDMaskedArray." + target, row["numsharp_target"], row["id"])
            self.assertTrue(row["numsharp_source_paths"], row["id"])
        protocols = [row for row in masked if row.get("python_protocol")]
        self.assertEqual(86, len(protocols))
        available = [row for row in protocols if row["status"] == "available"]
        for row in available:
            self.assertIn(row["availability"], ("alias", "exact"), row["id"])
            self.assertTrue(row["numsharp_target"].startswith("NumSharp.NDMaskedArray."), row["id"])
            self.assertTrue(row["numsharp_source_paths"], row["id"])
        for name in ("flags", "toflex", "torecords", "setflags", "get_real", "get_imag", "ctypes", "dump", "dumps"):
            self.assertEqual("available", self.by_id[f"numpy.ma.MaskedArray.{name}"]["status"], name)
        self.assertEqual("NumSharp.NDMaskedArray.sharedmask",
                         self.by_id["numpy.ma.MaskedArray.sharedmask"]["numsharp_target"])
        self.assertEqual("NumSharp.NDMaskedArray.filled", self.by_id["numpy.ma.MaskedArray.filled"]["numsharp_target"])
        self.assertEqual("NumSharp.Vectorized.signature", self.by_id["numpy.vectorize.signature"]["numsharp_target"])
        self.assertEqual("NumSharp.Vectorized.pyfunc", self.by_id["numpy.vectorize.pyfunc"]["numsharp_target"])

    def test_ufunc_methods_are_read_from_the_ufunc_type(self):
        """The per-export method list is numpy.ufunc's public methods, not a hand-written list.

        The hand-written list had five names and missed resolve_dtypes; properties stay out
        because each is one contract for every ufunc (numpy.ufunc.<property> rows carry them).
        """
        methods = ufunc_protocol_methods(np)
        self.assertEqual(("accumulate", "at", "outer", "reduce", "reduceat", "resolve_dtypes"), methods)
        for prop in ("identity", "nin", "nout", "nargs", "ntypes", "types", "signature"):
            self.assertNotIn(prop, methods)
            self.assertIn(f"numpy.ufunc.{prop}", self.by_id)
        self.assertTrue(all(callable(getattr(np.add, method)) for method in methods))

    def test_all_106_ufunc_exports_have_every_ufunc_method_including_aliases(self):
        """Every top-level ufunc export (aliases included) has a row per ufunc method."""
        targets = {
            "numpy.add.outer": "NumSharp.np.ufunc.add.outer",
            "numpy.subtract.outer": "NumSharp.np.ufunc.subtract.outer",
            "numpy.multiply.outer": "NumSharp.np.ufunc.multiply.outer",
            "numpy.true_divide.outer": "NumSharp.np.ufunc.true_divide.outer",
            "numpy.floor_divide.outer": "NumSharp.np.ufunc.floor_divide.outer",
            "numpy.power.outer": "NumSharp.np.ufunc.power.outer",
            "numpy.float_power.outer": "NumSharp.np.ufunc.float_power.outer",
            "numpy.remainder.outer": "NumSharp.np.ufunc.remainder.outer",
            "numpy.fmod.outer": "NumSharp.np.ufunc.fmod.outer",
            "numpy.maximum.outer": "NumSharp.np.ufunc.maximum.outer",
            "numpy.minimum.outer": "NumSharp.np.ufunc.minimum.outer",
            "numpy.fmax.outer": "NumSharp.np.ufunc.fmax.outer",
            "numpy.fmin.outer": "NumSharp.np.ufunc.fmin.outer",
            "numpy.equal.outer": "NumSharp.np.ufunc.equal.outer",
            "numpy.not_equal.outer": "NumSharp.np.ufunc.not_equal.outer",
            "numpy.less.outer": "NumSharp.np.ufunc.less.outer",
            "numpy.less_equal.outer": "NumSharp.np.ufunc.less_equal.outer",
            "numpy.greater.outer": "NumSharp.np.ufunc.greater.outer",
            "numpy.greater_equal.outer": "NumSharp.np.ufunc.greater_equal.outer",
            "numpy.logical_and.outer": "NumSharp.np.ufunc.logical_and.outer",
            "numpy.logical_or.outer": "NumSharp.np.ufunc.logical_or.outer",
            "numpy.logical_xor.outer": "NumSharp.np.ufunc.logical_xor.outer",
            "numpy.bitwise_and.outer": "NumSharp.np.ufunc.bitwise_and.outer",
            "numpy.bitwise_or.outer": "NumSharp.np.ufunc.bitwise_or.outer",
            "numpy.bitwise_xor.outer": "NumSharp.np.ufunc.bitwise_xor.outer",
            "numpy.left_shift.outer": "NumSharp.np.ufunc.left_shift.outer",
            "numpy.right_shift.outer": "NumSharp.np.ufunc.right_shift.outer",
            "numpy.gcd.outer": "NumSharp.np.ufunc.gcd.outer",
            "numpy.lcm.outer": "NumSharp.np.ufunc.lcm.outer",
            "numpy.hypot.outer": "NumSharp.np.ufunc.hypot.outer",
            "numpy.arctan2.outer": "NumSharp.np.ufunc.arctan2.outer",
            "numpy.logaddexp.outer": "NumSharp.np.ufunc.logaddexp.outer",
            "numpy.logaddexp2.outer": "NumSharp.np.ufunc.logaddexp2.outer",
            "numpy.nextafter.outer": "NumSharp.np.ufunc.nextafter.outer",
            "numpy.copysign.outer": "NumSharp.np.ufunc.copysign.outer",
            "numpy.heaviside.outer": "NumSharp.np.ufunc.heaviside.outer",
            "numpy.divmod.outer": "NumSharp.np.ufunc.divmod.outer",
            "numpy.logical_and.reduce": "NumSharp.np.ufunc.logical_and.reduce",
            "numpy.logical_and.accumulate": "NumSharp.np.ufunc.logical_and.accumulate",
            "numpy.logical_and.reduceat": "NumSharp.np.ufunc.logical_and.reduceat",
            "numpy.logical_or.reduce": "NumSharp.np.ufunc.logical_or.reduce",
            "numpy.logical_or.accumulate": "NumSharp.np.ufunc.logical_or.accumulate",
            "numpy.logical_or.reduceat": "NumSharp.np.ufunc.logical_or.reduceat",
            "numpy.logical_xor.reduce": "NumSharp.np.ufunc.logical_xor.reduce",
            "numpy.logical_xor.accumulate": "NumSharp.np.ufunc.logical_xor.accumulate",
            "numpy.logical_xor.reduceat": "NumSharp.np.ufunc.logical_xor.reduceat",
            "numpy.bitwise_and.reduce": "NumSharp.np.ufunc.bitwise_and.reduce",
            "numpy.bitwise_and.accumulate": "NumSharp.np.ufunc.bitwise_and.accumulate",
            "numpy.bitwise_and.reduceat": "NumSharp.np.ufunc.bitwise_and.reduceat",
            "numpy.bitwise_or.reduce": "NumSharp.np.ufunc.bitwise_or.reduce",
            "numpy.bitwise_or.accumulate": "NumSharp.np.ufunc.bitwise_or.accumulate",
            "numpy.bitwise_or.reduceat": "NumSharp.np.ufunc.bitwise_or.reduceat",
            "numpy.bitwise_xor.reduce": "NumSharp.np.ufunc.bitwise_xor.reduce",
            "numpy.bitwise_xor.accumulate": "NumSharp.np.ufunc.bitwise_xor.accumulate",
            "numpy.bitwise_xor.reduceat": "NumSharp.np.ufunc.bitwise_xor.reduceat",
            "numpy.fmax.reduce": "NumSharp.np.ufunc.fmax.reduce",
            "numpy.fmax.accumulate": "NumSharp.np.ufunc.fmax.accumulate",
            "numpy.fmax.reduceat": "NumSharp.np.ufunc.fmax.reduceat",
            "numpy.fmin.reduce": "NumSharp.np.ufunc.fmin.reduce",
            "numpy.fmin.accumulate": "NumSharp.np.ufunc.fmin.accumulate",
            "numpy.fmin.reduceat": "NumSharp.np.ufunc.fmin.reduceat",
            "numpy.add.reduce": "NumSharp.np.ufunc.add.reduce",
            "numpy.add.accumulate": "NumSharp.np.ufunc.add.accumulate",
            "numpy.multiply.reduce": "NumSharp.np.ufunc.multiply.reduce",
            "numpy.multiply.accumulate": "NumSharp.np.ufunc.multiply.accumulate",
            "numpy.multiply.reduceat": "NumSharp.np.ufunc.multiply.reduceat",
            "numpy.maximum.reduce": "NumSharp.np.ufunc.maximum.reduce",
            "numpy.maximum.reduceat": "NumSharp.np.ufunc.maximum.reduceat",
            "numpy.minimum.reduce": "NumSharp.np.ufunc.minimum.reduce",
            "numpy.minimum.reduceat": "NumSharp.np.ufunc.minimum.reduceat",
            "numpy.subtract.at": "NumSharp.np.ufunc.subtract.at",
            "numpy.multiply.at": "NumSharp.np.ufunc.multiply.at",
            "numpy.true_divide.at": "NumSharp.np.ufunc.true_divide.at",
            "numpy.remainder.at": "NumSharp.np.ufunc.remainder.at",
            "numpy.minimum.at": "NumSharp.np.ufunc.minimum.at",
            "numpy.fmax.at": "NumSharp.np.ufunc.fmax.at",
            "numpy.fmin.at": "NumSharp.np.ufunc.fmin.at",
            "numpy.logical_and.at": "NumSharp.np.ufunc.logical_and.at",
            "numpy.logical_or.at": "NumSharp.np.ufunc.logical_or.at",
            "numpy.logical_xor.at": "NumSharp.np.ufunc.logical_xor.at",
            "numpy.bitwise_and.at": "NumSharp.np.ufunc.bitwise_and.at",
            "numpy.bitwise_or.at": "NumSharp.np.ufunc.bitwise_or.at",
            "numpy.bitwise_xor.at": "NumSharp.np.ufunc.bitwise_xor.at",
            "numpy.negative.at": "NumSharp.np.ufunc.negative.at",
            "numpy.absolute.at": "NumSharp.np.ufunc.absolute.at",
            "numpy.square.at": "NumSharp.np.ufunc.square.at",
            "numpy.add.at": "NumSharp.np.ufunc.add.at",
            "numpy.add.reduceat": "NumSharp.np.ufunc.add.reduceat",
            "numpy.maximum.at": "NumSharp.np.ufunc.maximum.at",
            "numpy.maximum.accumulate": "NumSharp.np.ufunc.maximum.accumulate",
            "numpy.minimum.accumulate": "NumSharp.np.ufunc.minimum.accumulate",
        }
        for name in (
            "positive", "sign", "reciprocal", "invert", "logical_not", "sqrt", "cbrt", "exp",
            "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos",
            "tan", "arcsin", "arccos", "arctan", "isfinite", "isinf", "isnan", "signbit",
            "floor", "ceil", "trunc", "rint",
        ):
            targets[f"numpy.{name}.at"] = f"NumSharp.np.ufunc.{name}.at"
        for name in (
            "arccosh", "arcsinh", "arctanh", "bitwise_count", "conjugate", "cosh", "deg2rad", "degrees",
            "fabs", "isnat", "rad2deg", "radians", "sinh", "spacing", "tanh",
        ):
            for method in ("at", "resolve_dtypes"):
                targets[f"numpy.{name}.{method}"] = f"NumSharp.np.ufunc.{name}.{method}"
        for name in (
            "add", "subtract", "multiply", "true_divide", "floor_divide", "power", "float_power", "remainder",
            "fmod", "maximum", "minimum", "fmax", "fmin", "equal", "not_equal", "less", "less_equal",
            "greater", "greater_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or",
            "bitwise_xor", "left_shift", "right_shift", "gcd", "lcm", "hypot", "arctan2", "logaddexp",
            "logaddexp2", "nextafter", "copysign", "heaviside", "divmod",
            "positive", "sign", "reciprocal", "invert", "logical_not", "sqrt", "cbrt", "exp", "exp2", "expm1",
            "log", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin", "arccos", "arctan",
            "isfinite", "isinf", "isnan", "signbit", "floor", "ceil", "trunc", "rint", "negative",
            "absolute", "square", "modf", "frexp", "matmul", "matvec", "vecdot", "vecmat",
        ):
            targets[f"numpy.{name}.resolve_dtypes"] = f"NumSharp.np.ufunc.{name}.resolve_dtypes"
        new_binary_at = (
            "floor_divide", "power", "float_power", "fmod", "equal", "not_equal", "less", "less_equal", "greater",
            "greater_equal", "left_shift", "right_shift", "gcd", "lcm", "hypot", "arctan2", "logaddexp",
            "logaddexp2", "nextafter", "copysign", "heaviside",
        )
        for name in new_binary_at:
            targets[f"numpy.{name}.at"] = f"NumSharp.np.ufunc.{name}.at"
        for name in ("subtract", "true_divide", "remainder", *new_binary_at):
            for method in ("reduce", "accumulate", "reduceat"):
                targets[f"numpy.{name}.{method}"] = f"NumSharp.np.ufunc.{name}.{method}"
        for method in ("at", "outer", "reduce", "resolve_dtypes"):
            targets[f"numpy.ldexp.{method}"] = f"NumSharp.np.ufunc.ldexp.{method}"
        aliases = {
            "abs": "absolute", "acos": "arccos", "acosh": "arccosh", "asin": "arcsin",
            "asinh": "arcsinh", "atan": "arctan", "atan2": "arctan2", "atanh": "arctanh",
            "bitwise_invert": "invert", "bitwise_not": "invert", "bitwise_left_shift": "left_shift",
            "bitwise_right_shift": "right_shift", "conj": "conjugate", "divide": "true_divide",
            "mod": "remainder", "pow": "power",
        }
        for alias, owner in aliases.items():
            self.assertIs(getattr(np, alias), getattr(np, owner))
            for method in ufunc_protocol_methods(np):
                target = targets.get(f"numpy.{owner}.{method}")
                if target:
                    targets[f"numpy.{alias}.{method}"] = target
        exports = {name for name, obj in vars(np).items() if not name.startswith("_") and isinstance(obj, np.ufunc)}
        self.assertEqual(106, len(exports))
        for name in exports:
            for method in ufunc_protocol_methods(np):
                row = self.by_id[f"numpy.{name}.{method}"]
                self.assertEqual("ufunc", row["surface"])
                self.assertEqual(f"{name}.{method}", row["name"])
                self.assertEqual("numpy." + name, row["object_type"])
                self.assertEqual(documentation_url("ufunc", method, "method"), row["documentation_url"])
                target = targets.get(row["id"])
                self.assertEqual(target, row["numsharp_target"], row["id"])
                self.assertEqual("available" if target else "missing", row["status"], row["id"])

    def test_submodule_ufunc_exports_have_every_ufunc_method(self):
        """Ufuncs exported by a compared submodule (numpy.strings, numpy.char) are protocol owners too.

        Scanning only numpy's top level left numpy.strings.str_len.at or numpy.char.add.reduce
        out of the catalog although they are the same protocol as numpy.add.reduce.
        """
        expected_exports = {"strings": 17, "char": 11}
        for path, surface in coverage.UFUNC_PROTOCOL_NAMESPACES:
            module = coverage.resolve_submodule(np, path)
            names = getattr(module, "__all__", None) or dir(module)
            ufuncs = sorted({name for name in names
                             if not name.startswith("_") and isinstance(getattr(module, name, None), np.ufunc)})
            self.assertEqual(expected_exports.get(surface, 0), len(ufuncs), surface)
            for name in ufuncs:
                for method in ufunc_protocol_methods(np):
                    row = self.by_id[f"numpy.{surface}.{name}.{method}"]
                    self.assertEqual(surface, row["surface"])
                    self.assertEqual(f"numpy.{surface}.{name}", row["object_type"])
                    self.assertEqual("Universal function objects", row["category"])
        # Applicability follows the ufunc's shape exactly as it does for top-level ufuncs, and
        # "conditional" means the dtype still decides: a variable-width StringDType reduction
        # concatenates, while fixed-width <U1 fails dtype resolution (the result needs <U2).
        self.assertEqual("conditional", self.by_id["numpy.strings.add.reduce"]["applicability"])
        for alias in ("numpy.strings.add", "numpy.char.add", "numpy.strings.greater", "numpy.strings.equal"):
            owner = "numpy." + alias.rpartition(".")[2]
            for method in ufunc_protocol_methods(np):
                self.assertEqual(self.by_id[f"{owner}.{method}"]["numsharp_target"],
                                 self.by_id[f"{alias}.{method}"]["numsharp_target"])
        self.assertEqual("abc", np.strings.add.reduce(np.array(["a", "b", "c"], dtype=np.dtypes.StringDType())))
        with self.assertRaises(TypeError):
            np.strings.add.reduce(np.array(["a", "b", "c"]))
        self.assertEqual("not_applicable", self.by_id["numpy.strings.isalpha.reduce"]["applicability"])
        for name in ("str_len", "isalnum", "isalpha", "isdecimal", "isdigit", "islower", "isnumeric",
                     "isspace", "istitle", "isupper"):
            self.assertIs(getattr(np.strings, name), getattr(np.char, name))
            for method in ("at", "resolve_dtypes"):
                target = f"NumSharp.np.ufunc.strings.{name}.{method}"
                for module in ("strings", "char"):
                    self.assertEqual(target, self.by_id[f"numpy.{module}.{name}.{method}"]["numsharp_target"])
        self.assertIsNot(np.char.equal, np.strings.equal)
        self.assertNotIn("numpy.char.equal.at", self.by_id)
        with self.assertRaises(ValueError):
            np.strings.isalpha.reduce(np.array(["a", "b"]))

    def test_masked_ufunc_wrappers_have_rows_for_the_methods_they_implement(self):
        """numpy.ma's masked ufunc wrappers get a row per ufunc method they actually implement.

        NumPy gives each wrapper class only part of the protocol and removes some per instance
        (numpy.ma sets the comparisons' reduce to None), so a row exists only for a callable method.
        """
        rows = {row["id"]: row for row in self.rows if row["id"].startswith("numpy.ma.")
                and row["name"].rpartition(".")[2] in ufunc_protocol_methods(np)
                and row["object_type"] != "numpy.ma.MaskedArray"}
        self.assertEqual(49, len(rows))
        self.assertEqual(19, len({row["object_type"] for row in rows.values()}))
        expected = {"add": {"reduce", "accumulate", "outer"}, "equal": {"accumulate", "outer"},
                    "maximum": {"reduce", "outer"}, "minimum": {"reduce", "outer"},
                    "hypot": {"reduce", "accumulate", "outer"}, "less": {"accumulate", "outer"}}
        for name, methods in expected.items():
            found = {row["name"].rpartition(".")[2] for row in rows.values() if row["object_type"] == f"numpy.ma.{name}"}
            self.assertEqual(methods, found, name)
        for absent in ("numpy.ma.equal.reduce", "numpy.ma.maximum.accumulate", "numpy.ma.divide.reduce",
                       "numpy.ma.sqrt.at", "numpy.ma.add.at", "numpy.ma.add.resolve_dtypes"):
            self.assertNotIn(absent, self.by_id, absent)
        implemented = {
            "add": ("reduce", "accumulate", "outer"),
            "multiply": ("reduce", "accumulate", "outer"),
            "maximum": ("reduce", "outer"),
            "minimum": ("reduce", "outer"),
            "logical_and": ("reduce", "accumulate", "outer"),
            "logical_or": ("reduce", "accumulate", "outer"),
            "logical_xor": ("reduce", "accumulate", "outer"),
            "bitwise_and": ("reduce", "accumulate", "outer"),
            "bitwise_or": ("reduce", "accumulate", "outer"),
            "bitwise_xor": ("reduce", "accumulate", "outer"),
            "subtract": ("reduce", "accumulate", "outer"),
            "hypot": ("reduce", "accumulate", "outer"),
            "arctan2": ("reduce", "accumulate", "outer"),
            "equal": ("accumulate", "outer"),
            "not_equal": ("accumulate", "outer"),
            "less": ("accumulate", "outer"),
            "less_equal": ("accumulate", "outer"),
            "greater": ("accumulate", "outer"),
            "greater_equal": ("accumulate", "outer"),
        }
        targets = {f"numpy.ma.{name}.{method}": f"NumSharp.np.ufunc.ma.{name}.{method}"
                   for name, methods in implemented.items() for method in methods}
        self.assertEqual(set(rows), set(targets))
        for row_id, row in rows.items():
            target = targets.get(row_id)
            self.assertEqual(target, row["numsharp_target"], row_id)
            self.assertEqual("available" if target else "missing", row["status"], row_id)
            self.assertEqual(("conditional", "ma"), (row["applicability"], row["surface"]), row_id)
        # The rows describe NumPy's real behaviour.
        data = np.ma.array([1, 2, 3], mask=[False, True, False])
        self.assertEqual(4, np.ma.add.reduce(data))
        self.assertEqual([1, 1, 4], np.ma.add.accumulate(data).filled(1).tolist())
        self.assertEqual(3, np.ma.maximum.reduce(data))
        self.assertIsNone(np.ma.equal.reduce)
        self.assertFalse(hasattr(np.ma.maximum, "accumulate"))

    def test_resolve_dtypes_applies_to_every_ufunc_shape(self):
        """resolve_dtypes has no shape rule: NumPy resolves it for unary, multi-output and core-signature ufuncs."""
        f8 = np.dtype("float64")
        cases = {"add": (f8, f8, None), "sqrt": (f8, None), "divmod": (f8, f8, None, None),
                 "matmul": (f8, f8, None)}
        for name, dtypes in cases.items():
            self.assertEqual("conditional", self.by_id[f"numpy.{name}.resolve_dtypes"]["applicability"], name)
            self.assertIsNone(ufunc_method_rejection(getattr(np, name), "resolve_dtypes"))
            self.assertEqual(len(dtypes), len(getattr(np, name).resolve_dtypes(dtypes)), name)
        # A method without a reviewed rule is never rejected by guesswork.
        self.assertIsNone(ufunc_method_rejection(np.matmul, "not_a_ufunc_method"))

    def test_numpy_protocol_applicability_does_not_claim_invalid_calls(self):
        for row_id in ("numpy.sqrt.reduce", "numpy.matmul.at", "numpy.divmod.reduce", "numpy.modf.at",
                       "numpy.ldexp.accumulate", "numpy.ldexp.reduceat"):
            self.assertEqual("not_applicable", self.by_id[row_id]["applicability"])
        for row_id in ("numpy.add.reduce", "numpy.sqrt.at", "numpy.divmod.outer"):
            self.assertEqual("conditional", self.by_id[row_id]["applicability"])
        # In particular, outer supports multiple outputs; reductions do not.
        self.assertEqual(2, len(np.divmod.outer([1, 2], [1, 2])))
        with self.assertRaises(ValueError):
            np.divmod.reduce([1, 2])
        with self.assertRaisesRegex(TypeError, "not compatible with ldexp.accumulate"):
            np.ldexp.accumulate(np.array([1, 2], dtype="i4"))
        with self.assertRaisesRegex(TypeError, "not compatible with ldexp.reduceat"):
            np.ldexp.reduceat(np.array([1, 2], dtype="i4"), [0])

    def test_every_method_carries_its_overloads_as_data(self):
        """Schema 7: each method lists every overload with its parameters, the input signature parity compares.

        Before schema 7 an overload existed only as display text, so nothing could tell ``np.transpose(a, premute)``
        from NumPy's ``transpose(a, axes=None)``; a mismatch here would make signature_parity compare a member
        against overloads it does not have.
        """
        default_kinds = set()
        for collection in ("modules", "objectTypes"):
            for type_name, entry in self.inventory[collection].items():
                for member in entry.get("methods") or []:
                    overloads = member.get("overloads")
                    self.assertIsInstance(overloads, list, f"{type_name}.{member['name']}")
                    # One entry per overload, the same overloads the display text lists.
                    self.assertEqual(sorted(member["signatures"]), sorted(o["signature"] for o in overloads),
                                     f"{type_name}.{member['name']}")
                    for overload in overloads:
                        for parameter in overload["parameters"]:
                            self.assertTrue({"name", "type", "optional", "isParams"} <= parameter.keys())
                            # An optional parameter states its default and how to read it; a required one neither.
                            self.assertEqual(parameter["optional"], "defaultKind" in parameter,
                                             f"{type_name}.{member['name']}: {parameter}")
                            default_kinds.add(parameter.get("defaultKind"))
        self.assertTrue({"null", "bool", "number", "string", "char", "enum"} <= default_kinds)
        methods = {m["name"]: m for m in self.inventory["modules"]["np"]["methods"]}
        # A C# params array is NumPy's *args: signature_parity matches it by the flag, not the name.
        self.assertTrue(any(o["parameters"] and o["parameters"][-1]["isParams"]
                            for o in methods["broadcast_arrays"]["overloads"]))
        # np.clip's where= defaults to null, NumSharp's spelling of NumPy's where=True.
        where = next(p for o in methods["clip"]["overloads"] for p in o["parameters"] if p["name"] == "where")
        self.assertEqual(("null", "null"), (where["default"], where["defaultKind"]))
        # [OverloadResolutionPriority] is read by name (net8.0 compiles NumSharp's polyfill of the attribute):
        # np.random's bare-null-seed overloads carry 1.
        rng = next(m for m in self.inventory["modules"]["np.random"]["methods"] if m["name"] == "default_rng")
        self.assertIn(1, [o.get("overloadResolutionPriority") for o in rng["overloads"]])

    def test_object_inventory_includes_inherited_declaration_ownership(self):
        """Object types list inherited members with their declaring types, and their operators (schema 6+)."""
        self.assertEqual(7, self.inventory["schemaVersion"])
        # Schema 6: every type carries its operators, each overload with its operand types and declaring type.
        self.assertTrue(all(isinstance(entry.get("operators"), list) for entry in self.inventory["objectTypes"].values()))
        ndarray_add = next(op for op in self.inventory["objectTypes"]["NumSharp.NDArray"]["operators"]
                           if op["name"] == "op_Addition")
        self.assertIn(["NumSharp.NDArray", "NumSharp.NDArray"], [o["parameterTypes"] for o in ndarray_add["overloads"]])
        self.assertTrue(all(o["declaringType"] == "NumSharp.NDArray" for o in ndarray_add["overloads"]))
        matrix_add = next(op for op in self.inventory["objectTypes"]["NumSharp.NDMatrix"]["operators"]
                          if op["name"] == "op_Addition")
        # FlattenHierarchy hands NDMatrix NDArray's static operators too; the declaring type tells them apart.
        self.assertEqual({"NumSharp.NDArray", "NumSharp.NDMatrix"}, {o["declaringType"] for o in matrix_add["overloads"]})
        generic_array = self.inventory["objectTypes"]["NumSharp.Generic.NDArray`1"]
        inherited = next(member for member in generic_array["methods"] if member["name"] == "reshape")
        self.assertIn("NumSharp.NDArray", inherited["declaringTypes"])
        self.assertFalse(any(member["name"] == "GetType" for member in generic_array["methods"]))

    def test_ndarray_protocols_credit_csharp_operators_indexers_and_casts(self):
        """ndarray's Python protocols are credited by NDArray's own members, operators, indexer and casts.

        A protocol NumSharp spells with a member of the protocol's name is exact; one C# spells with an operator,
        a cast or ToString is an alias. Python operators without a C# symbol (//, **, @, abs) and the in-place
        protocols, which C#'s compound assignment does not implement (`a += b` rebinds `a`), stay missing.
        """
        expected = {
            "__add__": ("alias", "op_Addition"), "__radd__": ("alias", "op_Addition"),
            "__rsub__": ("alias", "op_Subtraction"), "__truediv__": ("alias", "op_Division"),
            "__mod__": ("alias", "op_Modulus"), "__xor__": ("alias", "op_ExclusiveOr"),
            "__lshift__": ("alias", "op_LeftShift"), "__lt__": ("alias", "op_LessThan"),
            "__eq__": ("alias", "op_Equality"), "__neg__": ("alias", "op_UnaryNegation"),
            "__invert__": ("alias", "op_OnesComplement"), "__int__": ("alias", "op_Explicit"),
            "__float__": ("alias", "op_Explicit"), "__complex__": ("alias", "op_Explicit"),
            "__bool__": ("alias", "op_Explicit"), "__str__": ("alias", "ToString"), "__repr__": ("alias", "ToString"),
            "__getitem__": ("exact", "__getitem__"), "__setitem__": ("exact", "__setitem__"),
            "__len__": ("exact", "__len__"), "__iter__": ("exact", "__iter__"), "__contains__": ("exact", "__contains__"),
            "__dlpack__": ("exact", "__dlpack__"), "__dlpack_device__": ("exact", "__dlpack_device__"),
            "__abs__": ("exact", "__abs__"), "__index__": ("exact", "__index__"),
            "__floordiv__": ("exact", "__floordiv__"), "__rfloordiv__": ("exact", "__rfloordiv__"),
            "__pow__": ("exact", "__pow__"), "__rpow__": ("exact", "__rpow__"),
            "__divmod__": ("exact", "__divmod__"), "__rdivmod__": ("exact", "__rdivmod__"),
            **{slot: ("exact", slot) for slot in (
                "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__", "__ipow__",
                "__iand__", "__ior__", "__ixor__", "__ilshift__", "__irshift__", "__imatmul__", "__matmul__", "__rmatmul__",
                "__array__", "__array_wrap__", "__copy__", "__deepcopy__", "__format__",
            )},
        }
        for name, (availability, member) in expected.items():
            row = self.by_id[f"numpy.ndarray.{name}"]
            self.assertEqual(("available", availability, "NumSharp.NDArray." + member),
                             (row["status"], row["availability"], row["numsharp_target"]), name)
            self.assertTrue(row["python_protocol"], name)
            self.assertTrue(row["numsharp_source_paths"], name)
            self.assertEqual("ndarray", row["surface"], name)
        for owner in ("ndarray", "matrix", "char.chararray", "memmap", "recarray",
                      "ma.MaskedArray", "ma.mrecords.MaskedRecords"):
            for member in ("__array_interface__", "__array_namespace__", "__array_struct__"):
                row = self.by_id[f"numpy.{owner}.{member}"]
                self.assertEqual("available", row["status"], row["id"])
                self.assertTrue(row["numsharp_target"].endswith("." + member), row["id"])
        # A protocol NumPy fills only to refuse, and one NumPy declares absent.
        self.assertEqual("not_applicable", self.by_id["numpy.ndarray.__delitem__"]["applicability"])
        self.assertNotIn("numpy.ndarray.__hash__", self.by_id)
        # The invented ids of the hand-written interop list are gone.
        self.assertFalse(any(row_id.startswith("numpy.ndarray.interop.") for row_id in self.by_id))

    def test_array_operator_slots_and_memmap_operator_credits(self):
        binary = "add and divmod floordiv lshift matmul mod mul or pow rshift sub truediv xor".split()
        operators = {f"__{prefix}{name}__" for prefix in ("", "r") for name in binary}
        operators.update(f"__i{name}__" for name in binary if name != "divmod")
        operators.update(f"__{name}__" for name in "abs eq ge gt invert le lt ne neg pos".split())
        for owner in ("ndarray", "matrix", "memmap", "recarray", "char.chararray", "ma.MaskedArray"):
            for slot in operators:
                row_id = f"numpy.{owner}.{slot}"
                self.assertEqual("available", self.by_id[row_id]["status"], row_id)
        self.assertEqual("alias", self.by_id["numpy.memmap.__add__"]["availability"])
        self.assertEqual("NumSharp.NDMemmap.op_Addition", self.by_id["numpy.memmap.__add__"]["numsharp_target"])

    def test_reflected_protocols_credit_a_named_method_or_matching_operator(self):
        """poly1d declares its reflected addition protocol and credits reflected product through an operator."""
        self.assertEqual("available", self.by_id["numpy.poly1d.__add__"]["status"])
        self.assertEqual("NumSharp.poly1d.__radd__", self.by_id["numpy.poly1d.__radd__"]["numsharp_target"])
        self.assertEqual(("available", "NumSharp.poly1d.op_Multiply"),
                         (self.by_id["numpy.poly1d.__rmul__"]["status"], self.by_id["numpy.poly1d.__rmul__"]["numsharp_target"]))
        self.assertEqual("available", self.by_id["numpy.matrix.__radd__"]["status"])  # operator +(object, NDMatrix)
        # NDArray has only operator <<(NDArray, NDArray) and (NDArray, object), but converts every C# scalar
        # implicitly, so `5 << a` compiles and __rlshift__ is credited; poly1d converts nothing to itself.
        self.assertEqual("available", self.by_id["numpy.ndarray.__rlshift__"]["status"])
        self.assertIn("converted implicitly", self.by_id["numpy.ndarray.__rlshift__"]["notes"])
        self.assertEqual(np.poly1d([1, 2]) + 2, 2 + np.poly1d([1, 2]))  # NumPy: polyadd from either side

    def test_matrix_and_masked_array_protocols_follow_their_own_types(self):
        """Named operator protocols are credited to the class implementing them."""
        for name in ("__mul__", "__imul__", "__pow__", "__ipow__", "__rmul__", "__rpow__", "__array_priority__"):
            row = self.by_id[f"numpy.matrix.{name}"]
            self.assertEqual(("available", "exact", "NumSharp.NDMatrix." + name),
                             (row["status"], row["availability"], row["numsharp_target"]), name)
        self.assertEqual("NumSharp.NDMatrix.op_Addition", self.by_id["numpy.matrix.__add__"]["numsharp_target"])
        for name in ("__eq__", "__ne__", "__lshift__", "__pos__"):
            row = self.by_id[f"numpy.ma.MaskedArray.{name}"]
            self.assertEqual(("available", "exact", "NumSharp.NDMaskedArray." + name),
                             (row["status"], row["availability"], row["numsharp_target"]), name)
        self.assertEqual("NumSharp.NDMaskedArray.op_LessThan", self.by_id["numpy.ma.MaskedArray.__lt__"]["numsharp_target"])

    def test_reviewed_protocol_adapters_credit_only_what_numsharp_documents(self):
        """Every reviewed adapter credits its row; a ToString that ports repr() never credits __str__."""
        # The adapters of a class-member owner (numpy.dtypes.StringDType, credited against DType) credit rows of
        # class_member_rows, not of the object surfaces.
        class_row = {"id": "numpy.dtypes.StringDType", "origin": "numpy", "kind": "class", "name": "StringDType",
                     "category": "Dtype classes", "disposition": "candidate"}
        by_id = {**self.by_id, **{row["id"]: row for row in class_member_rows(
            np, [class_row], set(), self.inventory, root=ROOT, source_base_url="https://example.test/",
            signature=signature, documentation_url=documentation_url, types_by_simple_name={})}}
        for (owner, name), (member, _fragment, _evidence) in REVIEWED_PROTOCOL_ADAPTERS.items():
            row = by_id[f"numpy.{owner}.{name}"]
            self.assertEqual(("available", "alias"), (row["status"], row["availability"]), row["id"])
            self.assertTrue(row["numsharp_target"].endswith("." + member), row["id"])
            self.assertIn("Reviewed protocol adapter", row["notes"], row["id"])
            self.assertTrue(row["numsharp_source_paths"], row["id"])
        for row_id, target in (("numpy.finfo.__str__", "NumSharp.finfo.__str__"),
                               ("numpy.poly1d.__str__", "NumSharp.poly1d.__str__"),
                               ("numpy.random.Generator.__repr__", "NumSharp.Generator.__repr__"),
                               ("numpy.nditer.__next__", "NumSharp.np.NDIterator.__next__"),
                               ("numpy.ndindex.__next__", "NumSharp.np.NDIndex.__next__")):
            self.assertEqual(target, self.by_id[row_id]["numsharp_target"], row_id)
        self.assertEqual("missing", self.by_id["numpy.lib.npyio.NpzFile.__iter__"]["status"])
        self.assertEqual("NumSharp.np.FlatIterator.next", self.by_id["numpy.flatiter.__next__"]["numsharp_target"])

    def test_protocol_credit_rules_on_synthetic_types(self):
        """The general C# spellings, on a synthetic type: what each rule accepts and what it refuses."""
        owner = "NumSharp.Owner"

        def op(name, params, ret=owner, declaring=owner):
            return {"name": name, "overloads": [{"signature": f"{ret} {name}()", "returnType": ret,
                                                 "parameterTypes": params, "declaringType": declaring}]}

        def grouped(entries):
            # The inventory lists each CLR operator name once, with all its overloads.
            merged = {}
            for entry in entries:
                merged.setdefault(entry["name"], []).extend(entry["overloads"])
            return [{"name": name, "overloads": overloads} for name, overloads in merged.items()]

        inventory = {"methods": [], "properties": [], "operators": grouped([
            op("op_Addition", [owner, owner]),
            op("op_Subtraction", ["double", owner]),
            # A base type's cast applies to the owner; a cast TO the owner converts nothing from it.
            op("op_Explicit", ["NumSharp.Base"], "int", "NumSharp.Base"),
            op("op_Implicit", ["double"], owner),
            # A cast the owner declares FROM another type converts nothing from the owner.
            op("op_Explicit", ["NumSharp.Other"], "double"),
            # A base type's operator returns the base class, so it does not implement the owner's protocol.
            op("op_Multiply", ["NumSharp.Base", "NumSharp.Base"], "NumSharp.Base", "NumSharp.Base"),
        ])}

        def credit(name, type_inventory=inventory):
            return protocol_credit("synthetic", name, owner, type_inventory)

        self.assertEqual("op_Addition", credit("__add__").member)
        # Only (Owner, Owner): Python calls __radd__ for another left type, which converts implicitly here (the
        # op_Implicit from double), so C# binds the owner's operator; without that conversion it would not.
        self.assertEqual("op_Addition", credit("__radd__").member)
        without_conversion = {**inventory, "operators": [entry for entry in inventory["operators"]
                                                         if entry["name"] != "op_Implicit"]}
        self.assertIsNone(credit("__radd__", without_conversion))
        self.assertEqual("op_Subtraction", credit("__rsub__").member)  # (double, Owner)
        self.assertIsNone(credit("__sub__"))
        self.assertEqual("op_Explicit", credit("__int__").member)
        self.assertIsNone(credit("__float__"))
        self.assertIsNone(credit("__mul__"))
        self.assertIsNone(credit("__iadd__"))  # no C# spelling writes into the left operand
        self.assertIsNone(credit("__getitem__"))  # no indexer
        indexed = {"properties": [{"name": "Item", "kind": "property", "signatures": ["int Item[int i] { get; }"]}]}
        self.assertEqual("Item", credit("__getitem__", indexed).member)
        self.assertIsNone(credit("__setitem__", indexed))  # a getter-only indexer cannot assign
        # numpy.matrix's casts are NDArray's, inherited (C# applies a base class's conversion to a subclass).
        row = self.by_id["numpy.matrix.__int__"]
        self.assertEqual(("available", "NumSharp.NDMatrix.op_Explicit"), (row["status"], row["numsharp_target"]))
        self.assertTrue(row["numsharp_source_paths"])

    def test_a_stale_reviewed_adapter_fails_the_run(self):
        """A reviewed adapter whose NumSharp member disappeared raises instead of silently reading missing."""
        with self.assertRaisesRegex(ValueError, "REVIEWED_PROTOCOL_ADAPTERS"):
            protocol_credit("poly1d", "__call__", "NumSharp.poly1d", {"methods": [], "properties": [], "operators": []})
        with self.assertRaisesRegex(ValueError, "REVIEWED_PROTOCOL_ADAPTERS"):
            protocol_credit("ndarray", "__repr__", "NumSharp.NDArray",
                            {"methods": [{"name": "ToString", "kind": "method", "signatures": ["string ToString()"]}]})

    def test_refused_protocols_are_refused_by_numpy(self):
        """Every REFUSED_PROTOCOLS entry is a protocol NumPy rejects for every call, checked on a real instance."""
        with tempfile.TemporaryDirectory() as folder:
            mapped = np.memmap(Path(folder) / "m.bin", dtype=np.int64, mode="w+", shape=(3,))
            structured = np.zeros(2, dtype=[("a", "i4"), ("b", "f8")])
            # numpy.matrix warns on construction (PendingDeprecationWarning, the class NumPy discourages); the test
            # needs one instance, not the warning in the run's output.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PendingDeprecationWarning)
                matrix = np.matrix([[1, 2]])
            instances = {
                "ndarray": np.arange(3), "matrix": matrix, "recarray": structured.view(np.recarray),
                "char.chararray": np.char.array(["a", "b"]), "memmap": mapped,
                "ma.MaskedArray": np.ma.array([1, 2], mask=[0, 1]),
                "ma.mrecords.MaskedRecords": importlib.import_module("numpy.ma.mrecords").fromarrays([[1, 2], [3.0, 4.0]]),
                "record": np.rec.array(structured)[0], "flatiter": np.arange(3).flat,
                "nditer": np.nditer(np.arange(3), op_flags=[["readwrite"]]), "ndarray.flags": np.arange(3).flags,
                "void": structured[0], "dtypes.StringDType": np.dtypes.StringDType(),
            }
            orderings = {"__lt__": operator.lt, "__le__": operator.le, "__gt__": operator.gt, "__ge__": operator.ge}
            record_unary = {"__pos__": np.positive, "__neg__": np.negative, "__invert__": np.invert}
            for (owner, name) in REFUSED_PROTOCOLS:
                if name == "__class_getitem__":
                    value = getattr(np, owner)
                    for key in (int, np.float32, (), (int, str)):
                        with self.assertRaisesRegex(TypeError, r"^There are no type variables left in numpy\.", msg=(owner, key)):
                            value.__class_getitem__(key)
                elif name == "__delitem__":
                    for key in (0, "a", "WRITEABLE", Ellipsis):
                        with self.assertRaises((ValueError, TypeError, KeyError, AttributeError), msg=(owner, key)):
                            del instances[owner][key]
                elif owner == "record" and name in record_unary:
                    self.assertTrue(all("V" not in loop.split("->")[0] for loop in record_unary[name].types))
                    for dtype in (structured.dtype, np.dtype([]), 3):
                        record = np.zeros(1, dtype=(np.record, dtype))[0]
                        self.assertIs(type(record), np.record)
                        self.assertEqual("V", record.dtype.kind)
                        with self.assertRaises(TypeError, msg=(owner, name, dtype)):
                            getattr(record, name)()
                else:
                    with self.assertRaises(TypeError, msg=(owner, name)):
                        orderings[name](instances[owner], instances[owner])
                if f"numpy.{owner}.{name}" in self.by_id:
                    self.assertEqual("not_applicable", self.by_id[f"numpy.{owner}.{name}"]["applicability"], owner)
            # Release the memmap before the folder is removed: Windows refuses to delete a mapped file.
            instances.clear()
            del mapped

    def test_class_members_credit_the_type_matched_numsharp_type(self):
        """A class's members are credited against the NumSharp type of its simple name, case-sensitively.

        The three AxisError members resolve to their own exported NumSharp declarations with source evidence.
        """
        class_row = {"id": "numpy.exceptions.AxisError", "origin": "numpy", "kind": "class", "name": "AxisError",
                     "category": "Exceptions & warnings", "disposition": "candidate"}
        common = dict(root=ROOT, source_base_url="https://example.test/", signature=signature,
                      documentation_url=documentation_url)
        real = {row["id"]: row for row in class_member_rows(
            np, [class_row], set(), self.inventory, types_by_simple_name={"AxisError": "NumSharp.AxisError"}, **common)}
        self.assertEqual({"numpy.exceptions.AxisError.axis", "numpy.exceptions.AxisError.ndim",
                          "numpy.exceptions.AxisError.__str__"}, set(real))
        for id, row in real.items():
            self.assertEqual(("available", "exact", "NumSharp.AxisError." + id.rsplit(".", 1)[1]),
                             (row["status"], row["availability"], row["numsharp_target"]))
            self.assertIn("src/NumSharp.Core/Exceptions/AxisError.cs", row["numsharp_source_paths"])
        stand_in = {row["id"]: row for row in class_member_rows(
            np, [class_row], set(), self.inventory, types_by_simple_name={"AxisError": "NumSharp.DType"}, **common)}
        ndim = stand_in["numpy.exceptions.AxisError.ndim"]
        self.assertEqual(("available", "exact", "NumSharp.DType.ndim"),
                         (ndim["status"], ndim["availability"], ndim["numsharp_target"]))
        self.assertTrue(any("DType" in path for path in ndim["numsharp_source_paths"]))
        self.assertEqual("missing", stand_in["numpy.exceptions.AxisError.axis"]["status"])

    def test_class_member_near_misses_are_reported_never_credited(self):
        """A missing class member whose NumSharp type spells it with other letter case reports the twin; the row stays
        missing (NumPy's ``e.axis`` does not compile against ``Axis``)."""
        class_row = {"id": "numpy.exceptions.AxisError", "origin": "numpy", "kind": "class", "name": "AxisError",
                     "category": "Exceptions & warnings", "disposition": "candidate"}
        synthetic = {"objectTypes": {"NumSharp.Synthetic": {"methods": [], "fields": [], "operators": [], "properties": [
            {"name": "Axis", "kind": "property", "signatures": ["int Axis { get; }"], "obsolete": False}]}}}
        rows = {row["id"]: row for row in class_member_rows(
            np, [class_row], set(), synthetic, root=ROOT, source_base_url="https://example.test/", signature=signature,
            documentation_url=documentation_url, types_by_simple_name={"AxisError": "NumSharp.Synthetic"})}
        axis = rows["numpy.exceptions.AxisError.axis"]
        self.assertEqual(("missing", ["NumSharp.Synthetic.Axis"]), (axis["status"], axis["case_insensitive_matches"]))
        self.assertIn("Case-insensitive near-miss (NOT counted", axis["notes"])
        self.assertNotIn("case_insensitive_matches", rows["numpy.exceptions.AxisError.ndim"])

    def test_string_dtype_members_are_dtype_members(self):
        """np.dtypes.StringDType(...) returns a DType, so StringDType's own members are credited against NumSharp.DType
        (CLASS_MEMBER_OWNERS); its orderings, which NumPy refuses, are not, though DType declares < and >."""
        class_row = {"id": "numpy.dtypes.StringDType", "origin": "numpy", "kind": "class", "name": "StringDType",
                     "category": "Dtype classes", "disposition": "candidate"}
        rows = {row["id"]: row for row in class_member_rows(
            np, [class_row], set(), self.inventory, root=ROOT, source_base_url="https://example.test/",
            signature=signature, documentation_url=documentation_url, types_by_simple_name={})}
        for name, target in (("na_object", "na_object"), ("coerce", "coerce"), ("__eq__", "op_Equality"),
                             ("__ne__", "op_Inequality"), ("__hash__", "GetHashCode"), ("__repr__", "ToString"),
                             ("__str__", "ToString"), ("__reduce__", "__reduce__")):
            row = rows[f"numpy.dtypes.StringDType.{name}"]
            self.assertEqual(("available", "NumSharp.DType." + target), (row["status"], row["numsharp_target"]), name)
            self.assertTrue(row["numsharp_source_paths"], name)
        for name in ("__lt__", "__le__", "__gt__", "__ge__"):
            row = rows[f"numpy.dtypes.StringDType.{name}"]
            self.assertEqual(("missing", "not_applicable"), (row["status"], row["applicability"]), name)

    def test_mapped_array_surfaces_credit_their_inherited_members(self):
        """An array surface with a CLR type credits inherited members against that type."""
        for owner in ("numpy.ndarray", "numpy.matrix", "numpy.char.chararray", "numpy.ma.MaskedArray", "numpy.memmap",
                      "numpy.recarray", "numpy.record", "numpy.ma.mrecords.MaskedRecords"):
            self.assertFalse([row["id"] for row in self.rows
                              if row.get("object_type") == owner and row.get("inherited_repeat")], owner)
        self.assertEqual("NumSharp.NDMemmap.flush", self.by_id["numpy.memmap.flush"]["numsharp_target"])
        self.assertEqual("available", self.by_id["numpy.memmap.sum"]["status"])
        for row_id in ("numpy.recarray.field", "numpy.recarray.reshape", "numpy.record.pprint",
                       "numpy.ma.mrecords.MaskedRecords.filled", "numpy.ma.mrecords.MaskedRecords.harden_mask"):
            self.assertEqual("available", self.by_id[row_id]["status"], row_id)

    def test_scalar_type_members_are_credited_against_ndarray(self):
        """A NumPy scalar is a read-only 0-d NDArray: a scalar-type member is credited against NDArray by name or by
        ndarray's protocol spellings; a refused protocol and a member NDArray lacks stay missing; without an
        inventory (the catalog-only callers) nothing is credited."""
        common = dict(signature=signature, documentation_url=documentation_url)
        rows = {row["id"]: row for row in scalar_type_rows(
            np, set(), inventory=self.inventory, root=ROOT, source_base_url="https://example.test/", **common)}
        item = rows["numpy.generic.item"]
        self.assertEqual(("available", "exact", "NumSharp.NDArray.item"),
                         (item["status"], item["availability"], item["numsharp_target"]))
        self.assertTrue(item["numsharp_source_paths"])
        add = rows["numpy.double.__add__"]
        self.assertEqual(("available", "alias", "NumSharp.NDArray.op_Addition"),
                         (add["status"], add["availability"], add["numsharp_target"]))
        power = rows["numpy.generic.__pow__"]
        self.assertEqual(("available", "exact", "NumSharp.NDArray.__pow__"),
                         (power["status"], power["availability"], power["numsharp_target"]))
        for owner, members in (("integer", ("is_integer", "numerator", "denominator")),
                               ("intc", ("bit_count",)),
                               ("double", ("is_integer", "as_integer_ratio"))):
            for name in members:
                row = rows[f"numpy.{owner}.{name}"]
                self.assertEqual(("available", "NumSharp.NDArray." + name), (row["status"], row["numsharp_target"]))
        refused = rows["numpy.void.__delitem__"]
        self.assertEqual(("missing", "not_applicable"), (refused["status"], refused["applicability"]))
        self.assertTrue(all(row["disposition"] == "candidate" for row in rows.values()))
        bare = scalar_type_rows(np, set(), **common)
        self.assertEqual(set(rows), {row["id"] for row in bare})
        self.assertTrue(all(row["status"] == "missing" for row in bare))
        with self.assertRaisesRegex(ValueError, "NumSharp.NDArray"):
            scalar_type_rows(np, set(), inventory={"objectTypes": {}}, root=ROOT, **common)

    def test_preexisting_flatiter_class_is_enriched_without_changing_scope(self):
        flatiter = {
            "id": "numpy.flatiter", "origin": "numpy", "kind": "class", "status": "missing",
            "support": "missing", "availability": "missing", "in_default_scope": False,
            "surface": "np", "category": "Types", "notes": "Existing namespace class row.",
        }
        excluded = [
            {**flatiter, "id": "numpy.lib.Arrayterator"},
            {**flatiter, "id": "numpy.dtype", "status": "unsupported", "support": "unsupported"},
            {**flatiter, "id": "numpy.flatiter.base", "kind": "property"},
        ]
        snapshots = [dict(row) for row in excluded]
        count = enrich_object_classes([flatiter, *excluded], self.inventory, ROOT,
                                      "https://github.com/SciSharp/NumSharp/blob/master/")
        self.assertEqual(1, count)
        self.assertEqual("available", flatiter["status"])
        self.assertEqual("NumSharp.np.FlatIterator", flatiter["numsharp_target"])
        self.assertIn("src/NumSharp.Core/Indexing/FlatIterator.cs", flatiter["numsharp_source_paths"])
        self.assertFalse(flatiter["in_default_scope"])
        self.assertEqual("np", flatiter["surface"])
        self.assertEqual("Types", flatiter["category"])
        self.assertTrue(flatiter["notes"].startswith("Existing namespace class row."))
        self.assertEqual(snapshots, excluded)

    def test_seeded_numpy_global_random_state_is_unchanged(self):
        before = np.random.get_state()
        # Duplicate IDs must be suppressed across prior module/class scans.
        seen = set(self.by_id)
        additional = object_surface_rows(
            np, self.inventory, seen, root=ROOT, source_base_url="https://example.test/",
            signature=signature, documentation_url=documentation_url,
            ufunc_namespaces=coverage.UFUNC_PROTOCOL_NAMESPACES,
        )
        after = np.random.get_state()
        self.assertEqual([], additional)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])


if __name__ == "__main__":
    unittest.main()
