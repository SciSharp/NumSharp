"""Regression checks for the continuous-input hyperbolic benchmark."""
import tempfile
import unittest
from pathlib import Path

from dense_hyperbolic import LAYOUTS, campaign, fixture, np, selections
from summarize_dense_hyperbolic import summarize


class DenseHyperbolicStudyTests(unittest.TestCase):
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
