"""Check the coverage and the aggregation rules of the post-partition survey."""
import unittest

from fresh15 import CODES, GROUP
from fresh15_layouts import summarize, view_cases
from fresh15_replay import METRICS, check_call, loss


class FreshSurveyTests(unittest.TestCase):
    def test_each_member_covers_the_whole_dtype_switch(self):
        rows = view_cases()
        self.assertEqual(19801, len(rows))
        self.assertEqual(15, len(set(GROUP.values())))
        self.assertEqual(15, len(CODES))
        self.assertEqual({(op, t) for op in GROUP for t in CODES},
                         {(op, t) for _, op, t, *_ in rows.values()})

    def test_layouts_and_both_broadcast_directions(self):
        rows = list(view_cases().values())
        for t in CODES:
            layouts = {r[3] for r in rows if r[0] == "view" and r[2] == t}
            self.assertTrue({"C", "F", "T", "row", "column", "step", "reverse", "outer-reverse",
                             "offset", "readonly", "align-off", "scalar-broadcast"} <= layouts)
            self.assertEqual(t != "decimal", "unaligned" in layouts)
            self.assertEqual({1, 2}, {r[5] for r in rows if r[0] == "broadcast" and r[2] == t})
            self.assertEqual({3, 4}, {len(r[4]) for r in rows if r[0] == "higher-rank" and r[2] == t})

    def test_untimed_rows_cannot_move_the_geometric_mean(self):
        def timed(name, value):
            return dict(group=name, member="fn", dtype="float32", layout="step", check="exact",
                        **dict.fromkeys(METRICS, value))

        items = [timed("a", .25)] * 4 + [timed("b", 4.)] + [dict(check="both-raise")]
        summary = summarize(items)
        self.assertAlmostEqual(1., summary["speedup"])
        self.assertEqual({"both-raise": 1}, summary["excluded"])
        self.assertEqual(4, summary["regressions"])
        self.assertFalse(loss(timed("a", .5) | {"reverse": 1.01}))

    def test_changed_results_sparse_samples_and_stale_ratios_are_rejected(self):
        case = dict(group="Arithmetic", member="multiply", dtype="uint64", tier="1000", pair="a*b")
        valid = dict(case, check="exact", digest="value", previous_digest="value", baseline="a",
                     candidate="b", clean_forward=8, clean_reverse=5, before_ns=20, after_ns=10,
                     numpy_ns=40, npy_ns_before=2, npy_ns_after=4, speedup=2)
        check_call(valid, case)
        for change in (dict(digest="changed"), dict(clean_reverse=2), dict(speedup=1), dict(dtype="int64")):
            with self.assertRaises(AssertionError):
                check_call(valid | change, case)
