"""Regression checks for the continuous-input float64 benchmarks."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import dense_angles
from dense_hyperbolic import LAYOUTS, campaign, fixture, np, selections
from summarize_dense_hyperbolic import add_repeats, summarize


class DenseFloat64StudyTests(unittest.TestCase):
    def test_dense_angles(self):
        ids = dense_angles.selections()
        cases = list(dense_angles.campaign())
        self.assertEqual(list(range(432)), ids["check"])
        chosen = ids["dense"] + ids["layouts"] + ids["controls"]
        self.assertEqual(102, len(chosen))
        self.assertEqual(102, len(set(chosen)))
        with tempfile.TemporaryDirectory() as folder:
            for op in dense_angles.OPS:
                self.assertEqual({(1000,), (100000,), (10000000,)},
                                 {cases[i][4] for i in ids["dense"] if cases[i][1] == op})
                self.assertEqual(set(LAYOUTS), {cases[i][3] for i in ids["layouts"] if cases[i][1] == op})
            for i in ids["layouts"]:
                case = cases[i]
                with self.subTest(op=case[1], layout=case[3]):
                    _, source, _, call = dense_angles.fixture(case, Path(folder))
                    self.assertEqual(np.float64, source.dtype)
                    self.assertTrue(np.isfinite(call()).all())
                    if case[3] in ("C", "step", "reverse", "F", "T", "unaligned"):
                        self.assertGreater(np.unique(source).size, source.size * .99)

    def test_trig_ids_and_official_streams(self):
        cases = list(dense_angles.trig_campaign())
        groups = dense_angles.trig_selections()
        self.assertEqual(list(range(456)), groups["check"])
        timed = groups["dense"] + groups["layouts"] + groups["controls"]
        self.assertEqual(108, len(timed))
        self.assertEqual(108, len(set(timed)))
        with tempfile.TemporaryDirectory() as folder:
            for op in dense_angles.TRIG:
                self.assertEqual(set(LAYOUTS), {cases[i][3] for i in groups["layouts"] if cases[i][1] == op})
                self.assertEqual({(1000,), (100000,), (10000000,)},
                                 {cases[i][4] for i in groups["dense"] if cases[i][1] == op})
                case = next(cases[i] for i in groups["dense"] if cases[i][1] == op)
                _, source, _, call = dense_angles.fixture(case, Path(folder))
                rng = np.random.RandomState(42)
                for _ in range(3 if op == "arctan" else 2):
                    rng.random_sample(1000)
                values = rng.random_sample(1000)
                expected = values * 8 - 4 if op == "arctan" else (values * 4 - 2) * np.pi
                np.testing.assert_array_equal(source, expected)
                np.testing.assert_array_equal(call(), getattr(np, op)(expected))

    def test_repeats_preserve_the_first_pair_and_reject_missing_rows(self):
        rows = [dict(id=0, gain=""), dict(id=1, gain=.94), dict(id=2, gain=.95)]
        with patch("summarize_dense_hyperbolic.records", return_value=[dict(id=1, gain=1.01, rounds=42)]) as read:
            add_repeats(Path("."), "local", "8", "a3", rows)
            self.assertEqual({"check": [0, 1, 2], "repeat": [1]}, read.call_args.args[-1])
            self.assertEqual(.94, rows[1]["gain"])
            self.assertEqual(["", 1.01, ""], [r["repeat_gain"] for r in rows])
        with patch("summarize_dense_hyperbolic.records", return_value=[]), self.assertRaises(ValueError):
            add_repeats(Path("."), "local", "8", "a3", rows)

    def test_profiles_and_ids(self):
        ids = selections()
        cases = list(campaign())
        self.assertEqual(list(range(len(cases))), ids["check"])
        self.assertEqual(700, len(cases))
        chosen = ids["dense"] + ids["layouts"] + ids["controls"]
        self.assertEqual(len(set(chosen)), len(chosen))
        self.assertEqual(135, len(chosen))
        for op in ("arcsinh", "arccosh", "arctanh", "sinh", "cosh"):
            self.assertEqual(set(LAYOUTS), {cases[i][3] for i in ids["layouts"] if cases[i][1] == op})
            self.assertEqual({(1000,), (100000,), (10000000,)},
                             {cases[i][4] for i in ids["dense"] if cases[i][1] == op})

    def test_views_keep_in_domain_values_and_nonrepeating_inputs(self):
        with tempfile.TemporaryDirectory() as folder, np.errstate(all="ignore"):
            for case in campaign():
                if case[0] != "normal":
                    continue
                with self.subTest(op=case[1], layout=case[3]):
                    _, source, _, call = fixture(case, Path(folder))
                    self.assertEqual(np.float64, source.dtype)
                    self.assertTrue(np.isfinite(call()).all())
                    if case[3] in ("C", "step", "reverse", "F", "T", "unaligned"):
                        self.assertGreater(np.unique(source).size, source.size * .99)

    def test_summaries_require_both_directions_and_do_not_count_untimed_checks(self):
        def timing(t):
            return dict.fromkeys(("before", "after", "gain", "median_gain", "forward", "reverse"), t)
        result = summarize([timing(4.), timing(.25), timing("")])
        self.assertEqual(2, result[0])
        for value in result[1:]:
            self.assertAlmostEqual(1., value)
