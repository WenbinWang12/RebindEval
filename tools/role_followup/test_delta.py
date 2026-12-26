"""Small CPU-only checks for the paired update diagnostic."""
import json
import unittest

import numpy as np

if __package__:
    from . import delta
else:
    import delta


def record(family, basis, updates):
    return {"family_id": family, "gram": (basis.T @ basis).tolist(),
            "projection": {k: (basis.T @ v).tolist() for k, v in zip(delta.ARMS, updates)}}


class DeltaTests(unittest.TestCase):
    def test_normal_equations_match_explicit_stacked_design(self):
        rng = np.random.default_rng(290)
        design = rng.normal(size=(8, 12, 3))
        design[:, :, 2] += .7 * design[:, :, 1]
        updates = rng.normal(size=(2, 12))
        records = [record(i // 2, x, updates) for i, x in enumerate(design)]
        fits = delta.summarize(records, draws=80)
        for name, width in (("two_component", 2), ("three_component_with_noise", 3)):
            x = design.reshape(-1, 3)[:, :width]
            expected = np.linalg.lstsq(x, np.tile(updates.T, (8, 1)), rcond=None)[0]
            fit = fits[name]
            self.assertAlmostEqual(fit["gram_condition"], np.linalg.cond(x.T @ x))
            for i, arm in enumerate(delta.ARMS):
                self.assertAlmostEqual(fit[arm]["g"], expected[0, i])
                self.assertAlmostEqual(fit[arm]["h"], expected[1, i])
                self.assertAlmostEqual(fit[arm]["h_over_g"], expected[1, i] / expected[0, i])
                if width == 3:
                    self.assertAlmostEqual(fit[arm]["noise"], expected[2, i])
                else:
                    self.assertIsNone(fit[arm]["noise"])
            self.assertAlmostEqual(fit["delta_kappa"], fit["all"]["kappa"] - fit["none"]["kappa"])
        json.dumps(fits, allow_nan=False)

    def test_paired_family_resampling_and_signed_coefficients(self):
        # Each individual ratio varies strongly. Using different draws across
        # arms would generate an interval much wider than the true paired one.
        records = [record(str(i), np.eye(3), [[1., -i, 5.], [-2., 2*i+1., -3.]])
                   for i in range(16) for _ in range(16)]
        fits = delta.summarize(records)
        self.assertEqual(delta.DRAWS, 20000)
        for f in fits.values():
            self.assertEqual(f["none"]["h_over_g"], -7.5)
            self.assertEqual(f["all"]["h_over_g"], -8.)
            self.assertEqual(f["delta_kappa"], .5)
            np.testing.assert_allclose(f["ci95"], [.5, .5])
            self.assertEqual(f["failed_draws"], 0)

    def test_cluster_interval_and_failures(self):
        records = [record(i, np.eye(3), [[1., 1., 0.], [1., i*10., 0.]])
                   for i in range(2) for _ in range(16)]
        fit = delta.summarize(records, draws=300)["two_component"]
        self.assertEqual(fit["ci95"], [-1., 9.])
        for r in records[:16]:
            r["projection"]["none"][0] = 0.
        fits = delta.summarize(records, draws=300)
        self.assertGreater(fits["two_component"]["failed_draws"], 0)
        self.assertEqual(fits["two_component"]["failed_draws"],
                         fits["three_component_with_noise"]["failed_draws"])
        with self.assertRaises(ValueError):
            delta.summarize(records[:16], draws=10)

    def test_bad_gram_or_projection_rejected(self):
        for matrix in (np.zeros((3, 3)), np.zeros((2, 2)), np.full((3, 3), np.nan)):
            rec = record(0, np.eye(3), np.ones((2, 3)))
            rec["gram"] = matrix.tolist()
            with self.assertRaises(ValueError):
                delta.summarize([rec], draws=5)
        rec = record(0, np.eye(3), np.ones((2, 3)))
        rec["projection"]["all"][1] = np.inf
        with self.assertRaises(ValueError):
            delta.summarize([rec], draws=5)

    def test_anchor_checks(self):
        anchors = [dict(family_id=f"vt{i//16:02d}", id=i, parent_id=i, probe="M") for i in range(256)]
        delta._validate_anchors(anchors)
        with self.assertRaises(ValueError):
            delta._validate_anchors(anchors[:-1])
        anchors[-1]["parent_id"] = 0
        with self.assertRaises(ValueError):
            delta._validate_anchors(anchors)

    def test_complete_target_with_eos_and_offset_checks(self):
        class Tokenizer:
            eos_token_id = 7
            pad_token_id = 7

            def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation):
                assert not add_special_tokens and return_offsets_mapping and not truncation
                return dict(input_ids=[8, 9], offset_mapping=[(0, 1), (1, 3)])

        row = dict(prompt="A ", target="9", id="q")
        self.assertEqual(delta._encode(Tokenizer(), row, 3), ([8, 9, 7], 1))
        with self.assertRaises(ValueError):
            delta._encode(Tokenizer(), row, 2)
        with self.assertRaises(ValueError):
            delta._encode(Tokenizer(), dict(row, prompt="AB"), 3)
        with self.assertRaises(ValueError):
            delta._encode(Tokenizer(), dict(row, target="92"), 4)


if __name__ == "__main__":
    unittest.main()
