"""Tests for the paired dense exp, expm1 and log measurements."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cases import LAYOUTS, np
from dense_exp_log import LOG_FAMILY, OPS, campaign, compare, fixture, selections
from summarize_dense_exp_log import audit, paired


class DenseExpLogTests(unittest.TestCase):
    def test_selections_and_inputs(self):
        cases = list(campaign())
        ids = selections()
        self.assertEqual(list(range(456)), ids["check"])
        timed = ids["dense"] + ids["layouts"] + ids["controls"]
        self.assertEqual(108, len(timed))
        self.assertEqual(108, len(set(timed)))
        with tempfile.TemporaryDirectory() as tmp:
            for op in OPS:
                self.assertEqual(set(LAYOUTS), {cases[i][3] for i in ids["layouts"] if cases[i][1] == op})
                self.assertEqual({(1000,), (100000,), (10000000,)},
                                 {cases[i][4] for i in ids["dense"] if cases[i][1] == op})
                case = next(cases[i] for i in ids["dense"] if cases[i][1] == op)
                _, source, _, call = fixture(case, Path(tmp))
                rng = np.random.RandomState(42)
                if op == "log":
                    expected = rng.random_sample(1000) * 100 + 1
                else:
                    rng.random_sample(1000)
                    expected = rng.random_sample(1000) * 10
                np.testing.assert_array_equal(source, expected)
                np.testing.assert_array_equal(call(), getattr(np, op)(expected))

    def test_log_family_selections_and_inputs(self):
        cases = list(campaign(LOG_FAMILY))
        ids = selections(LOG_FAMILY)
        self.assertEqual(list(range(608)), ids["check"])
        timed = ids["dense"] + ids["layouts"] + ids["controls"]
        self.assertEqual(144, len(timed))
        self.assertEqual(len(timed), len(set(timed)))
        with tempfile.TemporaryDirectory() as tmp:
            for op in LOG_FAMILY:
                self.assertEqual(set(LAYOUTS), {cases[i][3] for i in ids["layouts"] if cases[i][1] == op})
                self.assertEqual({(1000,), (100000,), (10000000,)},
                                 {cases[i][4] for i in ids["dense"] if cases[i][1] == op})
                case = next(cases[i] for i in ids["dense"] if cases[i][1] == op)
                _, source, _, call = fixture(case, Path(tmp))
                rng = np.random.RandomState(42)
                if op == "exp2":
                    rng.random_sample(1000)
                    expected = rng.random_sample(1000) * 10
                else:
                    expected = rng.random_sample(1000) * 100 + 1
                np.testing.assert_array_equal(source, expected)
                np.testing.assert_array_equal(call(), getattr(np, op)(expected))

    def test_log_family_ulp_limits_and_records(self):
        for op, limit in (("log2", 0), ("log10", 0), ("exp2", 1), ("log1p", 2)):
            for n in range(4):
                raw = {}
                current = np.array([1.])
                actual = (current.view(np.uint64) + np.uint64(n)).view(np.float64)
                tag = compare(raw)({"Op": op}, None, current, actual)
                raw.update(digest="same", check=tag, numpy_version="2.5.4")
                row = dict(raw, id=3, op=op, previous=dict(raw))
                with self.subTest(op=op, ulp=n):
                    if n > limit:
                        self.assertEqual("value", tag)
                        with self.assertRaises(ValueError):
                            audit(row, "bad")
                    else:
                        self.assertEqual("ulp" if n else "exact", tag)
                        audit(row, "ok")

    def test_original_family_ulp_bound(self):
        metrics = {}
        check = compare(metrics)
        a = np.array([0.4999999999997291])
        b = np.array([0.49999999999972927])
        self.assertEqual("ulp", check({"Op": "expm1"}, None, a, b))
        self.assertEqual((1, 3), (metrics["different_finite"], metrics["max_ulp"]))
        for op in ("exp", "log"):
            self.assertEqual("value", check({"Op": op}, None, a, np.nextafter(a, b)))
        self.assertEqual("value", check({"Op": "expm1"}, None, a, np.nextafter(b, 1.0)))

    def test_specials(self):
        metrics = {}
        check = compare(metrics)

        def verdict(a, b):
            return check({"Op": "expm1"}, None, np.array([a]), np.array([b]))

        self.assertEqual("sign-or-zero", verdict(-0., 0.))
        self.assertEqual("infinity", verdict(-np.inf, np.inf))
        self.assertEqual("nan-class", verdict(np.nan, 0.))
        self.assertEqual("ulp", verdict(np.nan, -np.nan))
        self.assertEqual(1, metrics["different_nan"])
        self.assertEqual("exact", verdict(-0., -0.))

    def test_failed_or_changed_checks_are_never_accepted(self):
        metrics = dict(max_ulp=1, different_finite=8, different_nan=0, numpy_version="2.5.4",
                       check="ulp", digest="a")
        row = dict(metrics, previous=dict(metrics), id=2, op="expm1")
        audit(row, "ok")
        for field, value in (("op", "log"), ("digest", "b"), ("changed", ["digest"]),
                             ("check", "exact"), ("different_finite", 9), ("max_ulp", 2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit(dict(row, **{field: value}), "bad")
        with self.assertRaises(ValueError):
            audit(row, "wrong replay environment", "2.4.2")

    def test_confirmation_uses_the_frozen_pair_and_both_orders(self):
        sample = dict(id=0, op="exp", previous={}, check="exact", digest="d", max_ulp=0,
                      different_finite=0, different_nan=0, cpus=[2, 4], engines=dict(cs="b", previous="a"),
                      numpy_version="2.5.4", passnum=0, dtype="float64", actual="float64",
                      flags=[True], shape=[1000], strides=[8], output_strides=[8], numpy_strides=[8],
                      output_flags=[True], numpy_flags=[True])
        sample["previous"] = {k: v for k, v in sample.items() if k != "previous"}
        rounds = [dict(np=dict(ns=40, calls=1), cs=dict(ns=10, calls=1), previous=dict(ns=20, calls=1))] * 9
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pinned = dict(sample, numpy_version="2.4.2", previous=dict(sample["previous"], numpy_version="2.4.2"))
            for name, row in (("check", sample), ("pinned", pinned), ("confirm-dense", dict(sample, rounds=rounds)),
                              ("confirm-dense_b", dict(sample, rounds=rounds, passnum=1))):
                (folder / f"e3-{name}-8.jsonl").write_text(json.dumps(row))
            with patch("summarize_dense_exp_log.selections", return_value=dict(check=[0], dense=[0])), \
                    patch("summarize_dense_exp_log.records", return_value=[dict(id=0)]):
                row, = paired(folder, "local", "8", "e3", confirm=True)
                self.assertEqual(2, row["confirm_gain"])
                self.assertEqual(18, row["confirm_rounds"])
                (folder / "e3-confirm-dense_b-8.jsonl").write_text(json.dumps(dict(sample, rounds=rounds)))
                with self.assertRaises(ValueError):
                    paired(folder, "local", "8", "e3", confirm=True)
