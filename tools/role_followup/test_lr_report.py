"""Statistical regression tests for the fixed learning-rate design."""
import importlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

package = __package__ or "tools.role_followup"
analysis = importlib.import_module(f"{package}.lr_report")
verifier = importlib.import_module(f"{package}.lr_verify")


def tracked_losses(values):
    return {step: {"step": step, "nll": loss} for step, loss in zip(analysis.STEPS, values)}


def projected_anchors():
    arms = analysis.ARMS
    records = []
    matrix = np.array([[4., 1., .2], [1., 2., .1], [.2, .1, 1.5]])
    for i in range(256):
        row = {
            "id": f"anchor_{i}", "family_id": analysis.FAMILIES[i // 16], "parent_id": f"parent_{i}",
            "swap_seeds": [20261225 + 11 * i + off for off in (1, 2)],
            "gram": matrix.tolist(),
            "projection": {arm: (matrix @ [2., .3 + j / 10 + i / 1000, -.1]).tolist()
                           for j, arm in enumerate(arms)},
        }
        records.append(row)
    return records, [analysis.identity(r) for r in records]


def evaluation(arm_index, step, nll):
    return {"step": step, "nll": nll, "checkpoint_sha256": f"digest-{arm_index}",
            "panels": {probe: {"means": {metric: [(arm_index + f + index) / n
                                               for f in range(16)] for index, metric in enumerate(analysis.METRICS)},
                               "valid_counts": [(arm_index + f) * (n / 16) / n for f in range(16)]}
                       for probe, n in analysis.SIZES.items()}}


class SpectralLRReportTests(unittest.TestCase):
    def test_crossing_uses_first_bracket_and_log_scale(self):
        trace = tracked_losses([1., .1, .001, .2, .0001])
        hit = analysis.fit_crossing(trace)
        self.assertEqual((hit["left_step"], hit["right_step"]), (20, 30))
        self.assertAlmostEqual(hit["fraction"], .5)
        self.assertAlmostEqual(hit["interpolated_step"], 25)
        self.assertNotIn("fraction", analysis.fit_crossing(tracked_losses([.005, .001])))
        self.assertEqual(analysis.fit_crossing(tracked_losses([1.] * 11))["status"], "not reached")
        self.assertEqual(analysis.fit_crossing(tracked_losses([1.] * 9))["status"], "unavailable")
        baseline_hit = analysis.fit_crossing(tracked_losses([1., .0001]))
        self.assertTrue(baseline_hit["uses_step_zero"])

    def test_shared_family_projection_and_abs_ratio(self):
        records, anchors = projected_anchors()
        norms = dict.fromkeys(analysis.ARMS, 2.)
        payload = {"records": records, "hidden_matrices": 224, "base_norm": 100.,
                   "update_norms": norms, "relative_update_norms": dict.fromkeys(analysis.ARMS, .02)}
        weights = analysis.bootstrap_weights(draws=25)
        draws, condition = analysis.projection_draws(payload, weights, anchors)
        independent, _ = verifier.projection_estimates(payload, weights, [list(x) for x in anchors])
        first, last = analysis.ARMS[0], analysis.ARMS[-1]
        noise = draws["three_component_with_noise"]
        np.testing.assert_allclose(noise[first]["g"], 2.)
        np.testing.assert_allclose(noise[first]["noise_coefficient"], -.1)
        np.testing.assert_allclose(noise[last]["kappa"] - noise[first]["kappa"], .55)
        np.testing.assert_allclose(noise[first]["kappa"], independent[first]["kappa_three"])
        self.assertGreater(condition["two_component"], 1.)
        self.assertGreater(np.std(noise[first]["kappa"]), 0.)

    def test_logodds_offsets_and_even_rounding(self):
        np.testing.assert_allclose(analysis.log_odds(np.array([.5, 1.5, 2.5]), 16),
                                   np.log(np.array([.5, 2.5, 2.5]) / np.array([16.5, 14.5, 14.5])))
        self.assertEqual(analysis.ordinal([.1, .2, .3], True), "reverse")
        self.assertEqual(analysis.ordinal([.1, .3, .2], True), "nonmonotone")

    def test_partial_does_not_silently_omit_arms_or_contrasts(self):
        inputs = {"baseline": evaluation(0, 0, .1), "arms": {}}
        for index, arm in enumerate(analysis.ARMS):
            epochs = {"20": evaluation(index + 1, 20, .001)} if index == 0 else {}
            inputs["arms"][arm] = {"epochs": epochs, "phase": "failed", "trained_steps": len(epochs) * 20}
        rows, equal, contrasts, blocks, primary = analysis.summarize(
            inputs, None, [], weights=analysis.bootstrap_weights(draws=25))
        self.assertEqual(len(rows), 12)
        self.assertEqual(equal[0]["status"], "crossed")
        self.assertEqual(equal[-1]["status"], "unavailable")
        self.assertTrue(all(row["status"] == "unavailable" for row in contrasts))
        self.assertEqual(blocks["k0-o23_lr3e-4"]["H3"]["ordering"], "unavailable")
        self.assertIsNone(primary["0"]["kappa_two"]["estimate"])

    def test_archived_300m_reference(self):
        path = (Path(__file__).resolve().parents[2]
                / "results/spectral_delta_kappa_20261227/raw/300m-adamw.json.gz")
        self.assertEqual(analysis.prior_check(path)["status"], "pass")


if __name__ == "__main__":
    unittest.main()
