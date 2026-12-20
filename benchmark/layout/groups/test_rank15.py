"""Small regression checks for the cross-host ranking and sampling rules."""
import unittest

from rank15 import summarize


def pair(name, member, ratio, other=None, dtype="float32", tier="1000", status="ranked"):
    return dict(group=name, member=member, operation=member, dtype=dtype, tier=tier,
                local_ratio=ratio, worker2_ratio=ratio if other is None else other, status=status)


class SurveyTests(unittest.TestCase):
    def test_variants_and_dtypes_are_nested(self):
        rows = [pair("a", "one", 0.25)] * 4 + [pair("a", "one", 1., dtype="float64"),
                                               pair("a", "two", 2.)]
        item, = summarize(rows)
        self.assertAlmostEqual(item["joint"], 1.)
        self.assertAlmostEqual(item["joint_capped"], 0.5**0.5)
        self.assertEqual(item["members"], 2)
        self.assertIsNone(item["priority"])

    def test_cap_each_host_before_averaging(self):
        rows = [pair("a", "one", 0.25, 4.), pair("a", "two", 4., 0.25)]
        item, = summarize(rows)
        self.assertAlmostEqual(item["joint"], 1.)
        self.assertAlmostEqual(item["joint_capped"], 0.5)
        self.assertEqual(item["priority"], 1)

    def test_view_of_overall_results_is_independent(self):
        rows = [pair("a", "one", 0.8), pair("a", "two", 0.8),
                pair("b", "one", 0.1, 16.), pair("b", "two", 16., 0.1)]
        b, a = summarize(rows)
        self.assertEqual(b["priority"], 1)
        self.assertEqual(a["joint_rank"], 1)
        self.assertGreater(b["joint"], 1.)

    def test_require_two_members_after_exclusions(self):
        rows = [pair("a", "one", 0.1), pair("a", "one", 0.1, tier="100000"),
                pair("a", "two", 0.05, status="floor"), pair("a", "three", 28., status="ceiling")]
        self.assertEqual(summarize(rows), [])
        item, = summarize(rows, ceiling=True)
        self.assertEqual(item["cases"], 3)
        self.assertIsNone(item["priority"])

    def test_reject_invalid_observation(self):
        for x in (0., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                summarize([pair("a", "one", x)])


if __name__ == "__main__":
    unittest.main()
