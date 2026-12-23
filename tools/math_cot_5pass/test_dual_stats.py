"""CPU checks for the frozen dual-query design and its paired bootstrap."""

import json
import math
import unittest
from itertools import product

import numpy as np

if __package__:
    from . import dual_stats as stats
else:
    import dual_stats as stats


def panel():
    for seed, condition, source in product(stats.SEEDS, stats.CONDITIONS, stats.SOURCES):
        family = stats.SOURCES.index(source)
        tier = 341 if condition == "uniform" else stats.TIERS[(family + int(condition[1])) % 4]
        for parent, fmt, arm, side in product(stats.PARENTS, stats.FORMATS, stats.ARMS, stats.SIDES):
            yield dict(format=fmt, seed=seed, condition=condition, arm=arm, source=source,
                       parent=parent, tier=tier, side=side, joint=1, single=1, foil=0, trace=1)


def miss(row):
    row.update(joint=0, single=0.5, foil=0.5, trace=0)


class DualStatsTests(unittest.TestCase):
    def test_block_correction_and_rotation_balance(self):
        rows = list(panel())
        for row in rows:
            if (row["condition"] == "r0" and row["format"] == "natural"
                    and row["side"] == "swapped" and row["arm"] == "muon"):
                miss(row)
        result = stats.summarize(rows, draws=99)
        json.dumps(result, allow_nan=False)
        # A single rotation fails for each seed. Apply the correction to
        # blocks of 256 or 64 before averaging the four rotations.
        pooled = result["pooled"]["trained"]
        self.assertEqual(result["pooled"]["n_blocks"], 12)
        self.assertEqual(result["uniform"]["n_blocks"], 3)
        for key in ("natural", "natural_minus_equations"):
            self.assertAlmostEqual(pooled[key]["interaction_log_odds"], -math.log(513) / 2)
            self.assertEqual(pooled[key]["interaction_ci95_pp"], [-25., -25.])
        self.assertEqual(pooled["equations"]["interaction_log_odds"], 0.)
        for tier in result["tiers"].values():
            np.testing.assert_allclose(tier["trained"]["natural"]["interaction_ci95_log_odds"],
                                       [-math.log(129) / 2] * 2)
        rates = pooled["natural"]["rates_pct"]
        self.assertEqual(rates["joint"]["muon"], [100., 75.])
        self.assertEqual(rates["single"]["muon"], [100., 87.5])
        self.assertEqual(rates["foil"]["muon"], [0., 12.5])
        self.assertEqual(rates["trace"]["muon"], [100., 75.])
        text = stats.markdown(result)
        for phrase in ("Natural minus equations", "Training minus new names", "Uniform (341)",
                       "-25.00 [-25.00, -25.00]", "100.00 / 87.50", "equivalence"):
            self.assertIn(phrase, text)

    def test_tier_and_uniform_signs(self):
        rows = list(panel())
        for row in rows:
            if row["tier"] == 1280 and row["arm"] == "adamw" and row["side"] == "swapped":
                miss(row)
            if row["tier"] == 341 and row["arm"] == "muon" and row["side"] == "new_swapped":
                miss(row)
        result = stats.summarize(rows, draws=20)
        high = result["tiers"]["1280"]["trained"]["natural"]
        self.assertEqual(high["interaction_pp"], 100.)
        self.assertEqual(result["pooled"]["trained"]["natural"]["interaction_pp"], 25.)
        self.assertEqual(result["high_minus_low"]["trained"]["natural"]["interaction_pp"], 100.)
        self.assertEqual(result["uniform"]["new"]["natural"]["interaction_pp"], -100.)
        diff = result["pooled_minus_uniform"]["trained_minus_new"]["natural"]
        self.assertEqual(diff["interaction_ci95_pp"], [-75., -75.])

    def test_paired_draws_cross_seeds_and_families(self):
        rows = list(panel())
        for row in rows:
            if row["arm"] == "muon" and row["side"].endswith("swapped"):
                if row["seed"] == stats.SEEDS[0] or row["source"] in stats.SOURCES[:8]:
                    miss(row)
        result = stats.summarize(rows, draws=1200)
        self.assertEqual(result, stats.summarize(reversed(rows), draws=1200))
        pooled = result["pooled"]
        trained = pooled["trained"]
        self.assertAlmostEqual(trained["natural"]["interaction_pp"], -200 / 3)
        lo, hi = trained["natural"]["interaction_ci95_pp"]
        self.assertEqual(lo, -100.)  # All three seed draws can be the first seed.
        self.assertGreater(hi, -50.)  # Also requires variation across families.
        for key in ("interaction_ci95_pp", "interaction_ci95_log_odds"):
            self.assertEqual(trained["natural_minus_equations"][key], [0., 0.])
            self.assertEqual(pooled["trained_minus_new"]["equations"][key], [0., 0.])
            np.testing.assert_allclose(result["pooled_minus_uniform"]["trained"]["natural"][key],
                                       [0., 0.], atol=1e-12)

    def test_incomplete_and_invalid_records(self):
        rows = list(panel())
        self.assertEqual(len(rows), 61440)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            stats.summarize(rows[:-1], draws=5)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            stats.summarize([rows[0], rows[0]], draws=5)
        for change in (dict(parent=31), dict(seed=9), dict(source=1), dict(format="other"),
                       dict(tier=341), dict(tier=64), dict(arm="muon2"), dict(side="other"),
                       dict(single=0.75), dict(foil=np.nan), dict(joint=0), dict(foil=0.5),
                       dict(single=0.5, joint=0, trace=1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Invalid record"):
                stats.summarize([dict(rows[0], **change)], draws=5)
        for draws in (False, 0, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "draws"):
                stats.summarize(rows, draws=draws)


if __name__ == "__main__":
    unittest.main()
