"""CPU checks of the three pre-specified readings on synthetic family tables with known effects."""
import math
import unittest

import numpy as np

from tools.order_followup import ch_followup as fu
from tools.order_followup import ch_dataswitch_report as dr, ch_scales_report as sr, ch_spectral_report as pr

FAMILIES = [f"vt{i:02d}" for i in range(16)]
TREATED = ("vt00", "vt01", "vt02", "vt03", "vt08", "vt09", "vt10", "vt11")
ORDERS = ((0, 5), (0, 7), (2, 6), (2, 8))
K = len(fu.KEYS)


def wiggle(*index, size=.2):
    """Small deterministic noise, so that intervals have width and no random stream is involved."""
    n = 16 * K
    seed = sum((i + 1) * 7919 * (j + 3) for j, i in enumerate(index))
    return size * np.sin(np.arange(n) * 0.37 + seed * 1.3).reshape(16, K)


class Helpers(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(fu.verdict(-2, -3, -1, -1), fu.VERDICTS[0])
        self.assertEqual(fu.verdict(-2, -3, 1, -1), fu.VERDICTS[1])
        self.assertEqual(fu.verdict(2, -1, 3, -1), fu.VERDICTS[2])
        self.assertEqual(fu.verdict(2, 1, 3, -1), fu.VERDICTS[3])
        self.assertEqual(fu.verdict(2, 1, 3, +1), fu.VERDICTS[0])

    def test_intervals_cover_a_constant_shift(self):
        x = np.stack([3 + wiggle(o, size=.5)[:, :2] for o in range(4)])
        lo, hi = fu.intervals(x)[0]
        self.assertLess(lo, x[:, :, 0].mean())
        self.assertGreater(hi, x[:, :, 0].mean())
        self.assertGreater(lo, 2)
        with self.assertRaises(ValueError):
            fu.intervals(x[:3])


class Scales(unittest.TestCase):
    def tables(self, first, am_ma):
        data = {}
        for r, s in ORDERS:
            for m in (0, 1):
                base = 50 + wiggle(s, m, size=2.)
                for p in "AM":
                    data[341, p, r, s, m] = (base + first * (p == "M") + wiggle(s, m, ord(p)), .006)
                for t in (405, 682):
                    for a in "AM":
                        for b in "AM":
                            shift = first * (a == "M") + (am_ma / 2) * ((a + b == "AM") - (a + b == "MA"))
                            data[t, a + b, r, s, m] = (base + shift + wiggle(s, m, t, ord(a), ord(b)), .002)
        return data

    def test_predictions_and_rule(self):
        orders, means, diffs = sr.contrasts(self.tables(first=-5., am_ma=-1.))
        self.assertEqual(orders, sorted(ORDERS))
        got = sr.read_predictions(diffs)
        # AM - MA holds minus the first-half effect plus the path term: +5 - 1.
        self.assertAlmostEqual(got["P3"]["mean"], 4., delta=.3)
        # The first-half main effect averages over the second half: -5 + 1 / 2.
        self.assertAlmostEqual(got["P1"]["mean"], -4.5, delta=.3)
        self.assertEqual({got[p]["verdict"] for p in ("P1", "P2", "P3", "P4", "P5")}, {fu.VERDICTS[0]})
        self.assertEqual(sr.overall(got, {"130m": got}), "replicated")
        _, _, flat = sr.contrasts(self.tables(first=0., am_ma=0.))
        null = sr.read_predictions(flat)
        self.assertNotIn(fu.VERDICTS[0], {null[p]["verdict"] for p in sr.PRIMARY})
        self.assertIn(sr.overall(null, {"130m": null}), ("partial", "not replicated"))
        _, _, flipped = sr.contrasts(self.tables(first=+5., am_ma=0.))
        against = sr.read_predictions(flipped)
        self.assertEqual(against["P1"]["verdict"], fu.VERDICTS[3])
        self.assertEqual(sr.overall(against, {"130m": against}), "not replicated")
        # One contradicting scale blocks the word "replicated" even when the pool supports it.
        self.assertEqual(sr.overall(got, {"130m": got, "520m": against}), "partial")


class DataSwitch(unittest.TestCase):
    def tables(self, repaired):
        """First-half Muon costs 5 points on the original text. The new text adds 3 in treated families."""
        data = {}
        treated = np.array([f in TREATED for f in FAMILIES])[:, None]
        for r, s in ORDERS:
            for m in (0, 1):
                base = 50 + wiggle(s, m, size=2.)
                for a in "AM":
                    data[341, a, "", "", r, s, m] = (base - 5 * (a == "M") + wiggle(s, m, ord(a)), [.006] * 4)
                    for b in "AM":
                        for text in dr.DATA:
                            for t in (405, 682):
                                first = -5. * (a == "M") * np.ones((16, 1))
                                extra = np.zeros((16, 1))
                                if text == "div":
                                    extra = 3. * treated - .5 * ~treated
                                    if repaired:
                                        first = first * ~treated
                                table = base + first + extra - 1. * (b == "M") + wiggle(s, m, t, ord(a), ord(b), len(text))
                                data[t, a, b, text, r, s, m] = (table, [.002] * 4)
        return data

    def test_repaired(self):
        orders, means, diffs, index = dr.analyze(self.tables(True), FAMILIES, TREATED)
        self.assertEqual([len(index[g]) for g in dr.SETS], [8, 8, 16])
        for measure in dr.PRIMARY:
            self.assertAlmostEqual(dr.read(diffs, index, "treated", "first|orig_682", measure)["mean"], -5., delta=.3)
            self.assertAlmostEqual(dr.read(diffs, index, "treated", "repair_682", measure)["mean"], 5., delta=.4)
            self.assertAlmostEqual(dr.read(diffs, index, "untreated", "repair_682", measure)["mean"], 0., delta=.4)
            # The data effect in treated families is 3 after AdamW and 3 + 5 after Muon.
            self.assertAlmostEqual(dr.read(diffs, index, "treated", "data_682", measure)["mean"], 5.5, delta=.3)
            self.assertAlmostEqual(dr.read(diffs, index, "all", "second|orig_682", measure)["mean"], -1., delta=.3)
        got = dr.verdicts(diffs, index)
        self.assertTrue(got["treated"]["gate_open"])
        self.assertFalse(got["untreated"]["gate_open"])
        for measure in dr.PRIMARY:
            self.assertEqual(got["treated"]["measures"][measure]["verdict"], "repaired")
            self.assertTrue(got["untreated"]["measures"][measure]["verdict"].startswith("not readable"))

    def test_locked_in(self):
        orders, means, diffs, index = dr.analyze(self.tables(False), FAMILIES, TREATED)
        got = dr.verdicts(diffs, index)
        self.assertTrue(got["treated"]["gate_open"])
        for measure in dr.PRIMARY:
            self.assertEqual(got["treated"]["measures"][measure]["verdict"], "locked in")
            self.assertAlmostEqual(got["treated"]["measures"][measure]["repair"]["mean"], 0., delta=.4)

    def test_rejects_unbalanced_orders(self):
        data = {k: v for k, v in self.tables(True).items() if k[5] != 8}
        with self.assertRaises(ValueError):
            dr.analyze(data, FAMILIES, TREATED)


class Spectral(unittest.TestCase):
    NODES = (155, 248, 341, 434, 527, 620, 682)
    RATES = (3e-4, 5e-4, 1e-3)
    MOVED = {"adamw": {1e-4: 20.}, "muon": dict(zip(RATES, (10., 18., 40.))), "p05": dict(zip(RATES, (9.5, 17., 37.))),
             "p1": dict(zip(RATES, (9., 16., 35.))), "p0": {5e-4: 19.}}

    def records(self, offset, slope):
        out = {}
        for r, s in ((0, 1), (2, 2)):
            for m in (0, 1):
                base = 50 + wiggle(s, m, size=2.)
                for arm, rates in self.MOVED.items():
                    for lr, moved in rates.items():
                        final = base + offset.get(arm, 0.) + slope * math.log(moved) + wiggle(s, m, len(arm), int(lr * 1e4), size=.1)
                        nodes = {n: (final * n / 682, .5 * math.exp(-n / 60. * (1 + 1e3 * lr)), moved * n / 682)
                                 for n in self.NODES}
                        out[f"k{r}-s{s}-m{m}-{arm}-lr{lr:g}"] = dict(
                            exp=dict(arm=arm, lr=lr, rotation=r, seed=s, mirror=m, block="core"), nodes=nodes)
        return out

    def test_crossing(self):
        table = np.ones((16, K))
        nodes = {100: (0 * table, .04, 1.), 200: (2 * table, .02, 2.), 300: (4 * table, .005, 4.), 400: (9 * table, 1e-9, 5.)}
        c = pr.crossing(nodes)
        self.assertEqual((c["status"], c["left"], c["right"]), ("crossed", 200, 300))
        self.assertAlmostEqual(c["weight"], .5)
        self.assertAlmostEqual(c["step"], 250.)
        self.assertTrue(np.allclose(c["table"], 3.))
        self.assertAlmostEqual(c["moved"], 3.)
        self.assertEqual(pr.crossing({100: (table, .005, 1.), 200: (table, .001, 2.)})["status"], "before first readout")
        self.assertEqual(pr.crossing({100: (table, .5, 1.), 200: (table, .1, 2.)})["status"], "not reached")
        # A loss of exactly zero on the right is floored, not passed to the logarithm.
        c = pr.crossing({100: (table, .1, 1.), 200: (table, 0., 2.)})
        self.assertTrue(0 < c["weight"] < 1)

    def test_displacement_reading(self):
        a, b = np.zeros((16, K)), np.ones((16, K))
        got = pr.at_displacement([(10., a), (40., b)], 20.)
        self.assertTrue(np.allclose(got, .5))
        self.assertIsNone(pr.at_displacement([(10., a), (40., b)], 41.))
        self.assertIsNone(pr.at_displacement([(10., a), (40., b)], 9.))
        self.assertTrue(np.allclose(pr.at_displacement([(10., a), (40., b)], 40.), 1.))
        line = [(d, 2 - 3 * math.log(d) * b) for d in (10., 18., 40.)]
        self.assertTrue(np.allclose(pr.slope(line), -3.))

    def test_spectral_shape(self):
        orders, full, arms, by, cells, diffs = pr.analyze(self.records(dict(p1=4., p05=2.), slope=.05), 682)
        self.assertEqual((len(orders), len(full)), (2, 2))
        got = pr.verdict(diffs)
        for measure in pr.PRIMARY:
            self.assertEqual(got[measure]["verdict"], "spectral shape")
            self.assertAlmostEqual(got[measure]["shape"]["mean"], 4., delta=.3)
            self.assertAlmostEqual(got[measure]["middle"]["mean"], 2., delta=.3)
            self.assertEqual(got[measure]["shape"]["resampled"], "families, one order per rotation")
        # At a fixed rate the same offsets appear, since the slope is flat.
        self.assertAlmostEqual(pr.read(diffs, "final:p1-muon@0.0005", "Rebind")["mean"], 4., delta=.3)
        self.assertAlmostEqual(pr.read(diffs, "final:muon@0.0005-adamw", "Rebind")["mean"], 0., delta=.3)
        # A single rate cannot be placed at another displacement.
        self.assertIsNone(pr.read(diffs, "at_adamw:p0-adamw", "Rebind"))

    def test_step_size(self):
        orders, full, arms, by, cells, diffs = pr.analyze(self.records(dict(p1=-.3, p05=-.2), slope=-3.), 682)
        got = pr.verdict(diffs)
        for measure in pr.PRIMARY:
            self.assertEqual(got[measure]["verdict"], "step size")
            self.assertAlmostEqual(got[measure]["size"]["mean"], -3., delta=.3)
        # The raw fixed-rate comparison is confounded by displacement, the matched one is not.
        self.assertAlmostEqual(pr.read(diffs, "final:p1-muon@0.001", "Rebind")["mean"], -.3 - 3 * math.log(35 / 40), delta=.3)
        self.assertAlmostEqual(pr.read(diffs, "at_adamw:p1-muon", "Rebind")["mean"], -.3, delta=.3)

    def test_both_and_neither(self):
        both = pr.verdict(pr.analyze(self.records(dict(p1=4., p05=2.), slope=-3.), 682)[5])
        none = pr.verdict(pr.analyze(self.records(dict(p1=-.3, p05=-.2), slope=.05), 682)[5])
        for measure in pr.PRIMARY:
            self.assertEqual(both[measure]["verdict"], "spectral shape and step size both matter")
            self.assertEqual(none[measure]["verdict"], "no ordered effect of either")

    def test_partial_results_are_read_without_the_missing_arm(self):
        records = {k: v for k, v in self.records(dict(p1=4., p05=2.), slope=.05).items() if v["exp"]["arm"] != "p05"}
        diffs = pr.analyze(records, 682)[5]
        self.assertIsNone(pr.read(diffs, "at_adamw:p05-muon", "Rebind"))
        self.assertEqual(pr.verdict(diffs)["Rebind"]["verdict"], "not readable yet")
        one = {k: v for k, v in self.records(dict(p1=4., p05=2.), slope=.05).items() if v["exp"]["rotation"] == 0}
        got = pr.read(pr.analyze(one, 682)[5], "at_adamw:p1-muon", "Rebind")
        self.assertEqual(got["resampled"], "families only")


if __name__ == "__main__":
    unittest.main()
