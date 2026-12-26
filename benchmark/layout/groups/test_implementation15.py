"""Guard workload numbering and the input generators used by the paired timings."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from implementation15 import campaign, cases, fixture
from summarize_implementation import HOSTS, METRICS, summarize


class ImplementationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(campaign())

    def test_partition_replay(self):
        from cases import CODES, LAYOUTS
        from partitioning import campaign as selections, fixture as inputs, original_key

        rows = list(selections())
        self.assertEqual(len(rows), 3874)
        self.assertEqual(len(set(rows)), len(rows))
        # The original survey included method calls for float64 and int32 only.
        expected = {
            f"{api}.{op}|{dtype}|{size}"
            for api, dtypes in (("np", ("float32", "float64", "int32", "int64")), ("a", ("float64", "int32")))
            for op in ("partition", "argpartition")
            for dtype in dtypes
            for size in (1000, 100000, 10000000)
        }
        self.assertEqual(expected, {original_key(c) for c in rows if original_key(c)})
        self.assertEqual(len(expected), 36)
        for op in ("partition", "argpartition"):
            for profile in ("views", "axis0", "flat", "many"):
                self.assertEqual({c[2:4] for c in rows if c[:2] == (profile, op)},
                                 {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")})
        hashes = {"float32": "b7e2ab0eec2e2cf2", "float64": "9bdf8b077ed4ed47",
                  "int32": "debb5093e5ef362d", "int64": "170e16bc6317241a"}
        with tempfile.TemporaryDirectory() as folder:
            for case in rows[:36]:
                if case[4] == (1000,):
                    _, a, _, _ = inputs(case, Path(folder))
                    self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], hashes[case[2]])

    def test_partition_validation(self):
        import numpy as np
        from partitioning import compare

        a = np.array([4., 2., -0., 0., 6., 8.])
        r = {"Op": "partition", "K": 3}
        expected = np.sort(a)
        self.assertEqual(compare(r, a, expected, np.array([2., 0., -0., 4., 8., 6.])), "order")
        self.assertEqual(compare(r, a, expected, np.array([2., 0., 0., 4., 8., 6.])), "permutation")
        self.assertEqual(compare(r, a, expected, np.array([6., 0., -0., 4., 8., 2.])), "partition")
        r["Op"] = "argpartition"
        self.assertEqual(compare(r, a, np.argpartition(a, 3), np.array([1, 2, 2, 0, 4, 5])), "indices")

    def test_product_replay(self):
        from cases import CODES, LAYOUTS
        from products import campaign as products, fixture as inputs

        rows = list(products())
        self.assertEqual(len(rows), 1674)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual(sum(c[0].startswith("official") for c in rows), 96)
        for op in ("matmul", "add", "multiply"):
            self.assertEqual({c[2:4] for c in rows if c[1] == op and c[0] in ("product", "broadcast")},
                             {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")})
        with tempfile.TemporaryDirectory() as folder:
            for i, expected in ((0, "2d8ebb9ff0b012b2"), (16, "2a265fe4bfa8e9cc"), (48, "c1f9c0ea011073e4"),
                                (64, "4ca8b022d0bd5a03"), (71, "6165d3786759560f"), (79, "aec5c1006d64f428")):
                request, a, b, _ = inputs(rows[i], Path(folder))
                self.assertEqual(request["Op"], rows[i][1])
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], expected)
                self.assertEqual(request["Right"], b.shape)

    def test_priority_replay(self):
        from cases import CODES, LAYOUTS
        from priorities import campaign as priorities, fixture as inputs

        rows = list(priorities())
        self.assertEqual(len(rows), 5594)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual(sum(c[0].startswith("official") for c in rows), 145)
        for op in ("reciprocal", "sqrt", "cbrt", "square", "fft.fft", "fft.ifft", "fft.rfft", "fft.irfft"):
            self.assertEqual({c[2:4] for c in rows if c[1] == op and c[0] in ("views", "narrow")},
                             {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")})
        with tempfile.TemporaryDirectory() as folder:
            for i, expected in ((0, "8b5a011913af06b9"), (6, "8e5eb5c5538c0129"), (24, "8b5a011913af06b9"),
                                (48, "debb5093e5ef362d"), (72, "8b5a011913af06b9"), (85, "2d8ebb9ff0b012b2"),
                                (109, "9bdf8b077ed4ed47"), (134, "9e416d28346affa4")):
                request, a, _, _ = inputs(rows[i], Path(folder))
                self.assertEqual(request["Op"], rows[i][1])
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], expected)

    def test_asin_replay(self):
        from asin import campaign as inverse_sine, fixture as inputs
        from cases import CODES, LAYOUTS
        import numpy as np

        rows = list(inverse_sine())
        self.assertEqual(len(rows), 625)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual({r[2:4] for r in rows if r[0] == "layout"},
                         {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")})
        self.assertEqual([r[4][0] for r in rows[:3]], [1000, 100000, 10000000])
        with tempfile.TemporaryDirectory() as folder:
            for i, expected in ((0, "ce48db4cb3391316"), (1, "c24f4ed485ab8bf8"),
                                (3, "3249e6cc36508017"), (6, "a7323a41a35b410c"), (9, "fc19b19971194257")):
                _, a, _, _ = inputs(rows[i], Path(folder))
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], expected)
            for profile in ("late", "near-half", "near-one", "nan-payloads"):
                case = next(c for c in rows if c[0] == profile and c[3] == "step")
                _, a, _, _ = inputs(case, Path(folder))
                self.assertEqual(a.strides, (16,))
                self.assertEqual(a.base.size, a.size * 2 - 1)
                if profile == "late":
                    self.assertEqual(a[32768], 2.)
                    self.assertTrue(np.isneginf(a[32799]))
                elif profile == "nan-payloads":
                    self.assertEqual(a.view("u8")[36], 0x7ff0000000000011)
                else:
                    pivot = 1. if profile == "near-one" else .5
                    self.assertLess(np.min(np.abs(a)), pivot)
                    self.assertGreater(np.max(np.abs(a)), pivot)

    def test_atan2_replay(self):
        from atan2 import campaign as angles, fixture as inputs
        from cases import CODES, LAYOUTS

        rows = list(angles())
        self.assertEqual(len(rows), 462)
        self.assertEqual(len(set(rows)), len(rows))
        self.assertEqual([r[4][0] for r in rows[:3]], [1000, 100000, 10000000])
        self.assertEqual({r[2:4] for r in rows if r[0] == "layout"},
                         {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")})
        with tempfile.TemporaryDirectory() as folder:
            _, a, b, _ = inputs(rows[0], Path(folder))
            self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], "79e01b0971825cdb")
            self.assertEqual(hashlib.sha256(b.tobytes()).hexdigest()[:16], "0fdcb55ea4948d7f")
            late = next(r for r in rows if r[0] == "late-bailout" and r[3] == "C")
            _, a, b, _ = inputs(late, Path(folder))
            self.assertEqual((a == 0).sum(), 32)
            self.assertTrue((b[32768:32800] == 0).all())

    def test_exponential_replay(self):
        import exponential
        import numpy as np
        from cases import CODES, LAYOUTS

        rows = list(exponential.campaign())
        self.assertEqual(len(rows), 1665)
        self.assertEqual(len(set(rows)), len(rows))
        ops = ("exp", "exp2", "expm1")
        self.assertEqual([c for c in rows if c[0] == "official"],
                         [("official", op, dtype, "C", (n,), 0) for op in ops
                          for dtype in ("int32", "float16", "float32", "float64")
                          for n in (1000, 100000, 10000000)])
        views = {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")}
        with tempfile.TemporaryDirectory() as folder:
            for i, op in enumerate(ops):
                self.assertEqual({r[2:4] for r in rows if r[:2] == ("views", op)}, views)
                for index, digest in ((1, "63086b9588ab6022"), (4, "5324df34b4aa1545"),
                                      (7, "4f3aaed2187d1eaf"), (10, "7faa2fc933f7458c")):
                    _, a, _, _ = exponential.fixture(rows[i * 12 + index], Path(folder))
                    self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], digest)
            case = next(r for r in rows if r[:4] == ("threshold", "exp2", "float32", "step"))
            _, x, _, _ = exponential.fixture(case, Path(folder))
            self.assertEqual(x.base.size, 2 * x.size - 1)
            for edge in (-150, -149, 128):
                for side in (-np.inf, np.inf):
                    self.assertTrue(np.any(x == np.nextafter(np.float32(edge), np.float32(side))))

    def test_logarithm_replay(self):
        import logarithms
        from cases import CODES, LAYOUTS

        rows = list(logarithms.campaign())
        self.assertEqual(len(rows), 2220)
        self.assertEqual(len(set(rows)), len(rows))
        ops = ("log", "log2", "log10", "log1p")
        self.assertEqual([c for c in rows if c[0] == "official"],
                         [("official", op, dtype, "C", (n,), 0) for op in ops
                          for dtype in ("int32", "float16", "float32", "float64")
                          for n in (1000, 100000, 10000000)])
        views = {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")}
        with tempfile.TemporaryDirectory() as folder:
            for i, op in enumerate(ops):
                self.assertEqual({r[2:4] for r in rows if r[:2] == ("views", op)}, views)
                for index, digest in ((1, "4c277789912e15a6"), (4, "6413649d6d9e763b"),
                                      (7, "a04b57e8c196dddc"), (10, "304869741fa017f1")):
                    _, a, _, _ = logarithms.fixture(rows[i * 12 + index], Path(folder))
                    self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], digest)
            for r in rows:
                if r[0] == "shape" and not r[4] and r[2] in ("float16", "float32", "float64"):
                    _, a, _, _ = logarithms.fixture(r, Path(folder))
                    self.assertEqual(a.shape, ())
                    self.assertTrue(a.flags.writeable)

    def test_prime_radix_and_hyperbolic_coverage(self):
        import hyperbolic
        import radix
        from cases import CODES, LAYOUTS

        views = {(d, l) for d in CODES for l in LAYOUTS} - {("decimal", "unaligned")}
        for suite, count, ops in ((radix, 1185, ("fft.fft", "fft.ifft", "fft.rfft", "fft.irfft")),
                                  (hyperbolic, 1779, ("sinh", "cosh", "tanh"))):
            rows = list(suite.campaign())
            self.assertEqual(len(rows), count)
            self.assertEqual(len(set(rows)), count)
            for op in ops:
                self.assertEqual({r[2:4] for r in rows if r[:2] == ("views", op)}, views)

    def test_refresh_seeds_and_boundaries(self):
        import hyperbolic
        import radix
        import numpy as np

        fft = list(radix.campaign())
        hyp = list(hyperbolic.campaign())
        with tempfile.TemporaryDirectory() as folder:
            for case, digest in ((fft[0], "2a265fe4bfa8e9cc"), (fft[2], "de89f3897b52a8c5"),
                                 (fft[8], "4ca8b022d0bd5a03")):
                _, a, _, _ = radix.fixture(case, Path(folder))
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], digest)
            for case in (hyp[1], hyp[298]):
                _, a, _, _ = hyperbolic.fixture(case, Path(folder))
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], "c24f4ed485ab8bf8")
            # The survey advances the seeded stream one extra time for
            # the unit interval. Tanh uses the preceding values in [-4, 4).
            for index, digest in ((601, "3facf294cd500edc"), (1195, "badc7f8c0dd451e1"),
                                  (1198, "7bbecc09e3502523"), (1201, "6053e647ed4d50f2"),
                                  (1204, "715f772d4a2ecf5a")):
                _, a, _, _ = hyperbolic.fixture(hyp[index], Path(folder))
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], digest)
            self.assertEqual({(r[1], r[2], r[4][0]) for r in hyp if r[0] == "official"},
                             {(op, dtype, n) for op in ("sinh", "cosh", "tanh")
                              for dtype in ("int32", "float16", "float32", "float64")
                              for n in (1000, 100000, 10000000)})
            for profile, pos in (("first", 0), ("middle", 32771), ("last", 65536)):
                case = next(r for r in hyp if r[0] == profile and r[3] == "C")
                _, a, _, _ = hyperbolic.fixture(case, Path(folder))
                self.assertEqual(np.flatnonzero(np.isnan(a)).tolist(), [pos])

    def test_preserve_survey_ids(self):
        self.assertEqual(list(cases(survey=True)), self.rows[:7693])
        self.assertEqual(len(self.rows), 13279)

    def test_discovery_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, digest in ((7693, "3a4990f9066ca332"), (7696, "8b5a011913af06b9")):
                _, a, _, _ = fixture(self.rows[index], Path(folder))
                self.assertEqual(a.size, 1000)
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:16], digest)

    def test_stepped_half_data_reaches_the_end_of_the_buffer(self):
        with tempfile.TemporaryDirectory() as folder:
            _, a, _, _ = fixture(self.rows[8957], Path(folder))
            self.assertEqual(a.dtype.name, "float16")
            self.assertEqual(a.strides, (4,))
            self.assertEqual(int(a.view("u2")[-1]), 65535)
            self.assertEqual(a.base.size, a.size * 2 - 1)


class AggregationTests(unittest.TestCase):
    @staticmethod
    def sample(index, op, gain, wave="speed"):
        row = dict(wave=wave, op=op, group="functions", runtime=10, id=index)
        for host in HOSTS:
            row[host + "_rounds"] = 14
            row[host + "_check"] = "exact"
            for metric in METRICS:
                row[host + "_" + metric] = gain
        return row

    def test_logarithm_scores_hold_population_and_samples_fixed(self):
        from logarithms import campaign as logarithm_cases
        from summarize_logarithms import summarize as score
        from rank15 import HOSTS as hosts

        rows, screen = [], []
        for i, (profile, op, dtype, _, (size,), _) in enumerate(list(logarithm_cases())[:48]):
            pair = f"np.{op}|{dtype}|{size}"
            ranked = dtype != "float16" and i not in (6, 13)
            screen.append(dict(group="Logarithms", member=op, pair=pair, dtype=dtype, tier=size,
                               status="ranked" if ranked else "floor"))
            for host in hosts:
                for runtime in ("8", "10"):
                    rows.append(dict(host=host, runtime=runtime, profile=profile, operation=op,
                                     dtype=dtype, shape=size, baseline="identical", numpy_254="exact",
                                     clean_forward=3, clean_reverse=3, input_hash=pair,
                                     before_ns=4, after_ns=2 if ranked else 1, numpy_ns=8))
        totals = [r for r in score(rows, screen) if r[3] == "total"]
        self.assertEqual(len(totals), 8)
        for _, _, group, _, count, before, after, gain in totals:
            self.assertEqual(count, 34 if group == "ranked" else 48)
            self.assertAlmostEqual(before, 2)
            self.assertAlmostEqual(after, 4 if group == "ranked" else 4 * 2 ** (14 / 48))
            self.assertAlmostEqual(gain, after / before)
        for change in (dict(input_hash="different"), dict(clean_reverse=2),
                       dict(baseline="changed"), dict(numpy_254="value")):
            with self.assertRaises(ValueError):
                list(score([*rows[:-1], dict(rows[-1], **change)], screen))
        with self.assertRaises(ValueError):
            list(score(rows[:-1], screen))

    def test_duplicate_measurements_do_not_change_operation_weights(self):
        rows = [self.sample(1, "a", 4), self.sample(2, "a", 4), self.sample(3, "b", 1),
                self.sample(1, "a", 100, "again"), self.sample(4, "b", 9)]
        rows[-1]["worker2_check"] = "value"
        result, = summarize(rows, {"functions": 1})
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(float(result["windows_gain"]), 2.0)
        self.assertEqual(result["worker2_wins"], 2)

    def test_missing_rounds_and_repeated_primary_ids_fail(self):
        row = self.sample(1, "a", 3)
        with self.assertRaises(ValueError):
            list(summarize([row, row], {"functions": 1}))
        row["worker2_rounds"] = 4
        with self.assertRaises(ValueError):
            list(summarize([row], {"functions": 1}))
