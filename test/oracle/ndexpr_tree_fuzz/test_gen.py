"""Regression tests for the NumPy answers recorded by the random expression generator."""
import unittest

import numpy as np

from gen import reduce_into, round_in_range


class ReferenceTests(unittest.TestCase):
    def test_float16_mean_sums_into_the_output_before_dividing(self):
        x = np.array([[2048, 1, 0], [2048, 1, 0]], dtype=np.float16)
        natural = np.mean(x, axis=1, keepdims=True)
        base = np.full((2, 2), -1, dtype=np.float16)
        reduce_into(x, {"kind": "mean", "axis": 1, "keepdims": True}, natural, base[:, 1:])
        np.testing.assert_array_equal(natural, [[683], [683]])
        np.testing.assert_array_equal(base, [[-1, 682.5], [-1, 682.5]])

    def test_reduction_keeps_ddof_and_functions_without_out(self):
        x = np.array([1., 2., 3.])
        out = np.empty(())
        reduce_into(x, {"kind": "var", "axis": None, "keepdims": False, "ddof": 1}, np.var(x, ddof=1), out)
        self.assertEqual(out.item(), 1.)
        for kind, natural in (("average", np.average(x)), ("count_nonzero", np.count_nonzero(x))):
            reduce_into(x, {"kind": kind}, natural, out)
            self.assertEqual(out.item(), natural)

    def test_integer_round_only_redraws_out_of_range_results(self):
        for dtype in (np.uint32, np.uint64):
            x = np.array([1, np.iinfo(dtype).max], dtype=dtype)
            self.assertIsNone(round_in_range(x, -1))
            np.testing.assert_array_equal(round_in_range(x, 0), x)
        x = np.array([4294967294], dtype=np.uint32)
        np.testing.assert_array_equal(round_in_range(x, -1), [4294967290])
        x = np.array([np.iinfo(np.int64).min], dtype=np.int64)
        np.testing.assert_array_equal(round_in_range(x, -1), x)


if __name__ == "__main__":
    unittest.main()
