"""Coverage, comparison and paired timing checks for the float64 replay."""
import unittest

from float64 import GROUPS, LAYOUTS, campaign, case_ids, compare, np
from summarize_float64 import timings


class Float64StudyTests(unittest.TestCase):
    def test_coverage_and_distinct_selections(self):
        rows = list(campaign())
        ids = case_ids()
        self.assertEqual(23, len({r[1] for r in rows}))
        for p, names in GROUPS.items():
            checked = ids[f"check{p}"]
            self.assertLess(set(ids[f"time{p}"]), set(checked))
            for op in names:
                layouts = {rows[i][3] for i in checked if rows[i][:2] == ("state", op)}
                self.assertEqual(set(LAYOUTS), layouts)
        self.assertFalse(set(ids["time-atan2"]) & set(ids["short-atan2"]))
        self.assertEqual(8, sum(r[0] == "screen" for r in rows))

    def test_nan_pivot_requires_the_correct_rank_and_bit_multiset(self):
        a = np.array([[3., 1., np.nan, -0., np.nan]])
        selected = np.array([[1., -0., 3., np.nan, np.nan]])
        request = {"Op": "partition", "K": 3}
        expected = np.sort(a)
        self.assertEqual("order", compare(request, a, expected, selected))
        wrong_sign = selected.copy()
        wrong_sign[0, 1] = 0.
        self.assertEqual("permutation", compare(request, a, expected, wrong_sign))
        self.assertEqual("partition", compare(request, a, expected, selected[:, ::-1]))

    def test_stable_zero_checks_the_whole_output(self):
        a = np.array([0., 1., -0., 2.])
        stable = np.sort(a, kind="stable")
        expected = np.array([-0., 0., 1., 2.])
        request = {"Op": "sort", "K": 0}
        self.assertEqual("stable-zero", compare(request, a, expected, stable))
        stable[-1] = 3.
        self.assertNotEqual("stable-zero", compare(request, a, expected, stable))

    def test_time_and_check_inputs_and_results_must_match(self):
        check = dict(id=1, hash="left", right="right", digest="out", engines={"cs": "new", "previous": "old"})
        sample = {key: dict(ns=duration, calls=2) for key, duration in [("previous", 40), ("cs", 20), ("np", 60)]}
        run = dict(check, rounds=[sample] * 7, cpus=[2, 4])
        self.assertAlmostEqual(2, timings(check, run)["gain"])
        self.assertAlmostEqual(3, timings(check, run)["after"])
        for change in [dict(right="different"), dict(digest="different"), dict(rounds=[sample] * 6),
                       dict(engines={"cs": "new", "previous": "different"})]:
            with self.assertRaises(ValueError):
                timings(check, run | change)
