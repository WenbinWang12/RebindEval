"""CPU-only checks for the independent three-arm Spectral projection."""
import unittest

import numpy as np

if __package__:
    from . import spectral_delta
else:
    import spectral_delta


ARMS = spectral_delta.SPECTRAL_ARMS


def synthetic_records(seed=81):
    rng = np.random.default_rng(seed)
    records = []
    designs = []
    targets = []
    for family in range(16):
        for question in range(16):
            basis = rng.normal(size=(12, 3))
            basis[:, 2] += 0.4 * basis[:, 1]
            updates = rng.normal(size=(3, 12))
            designs.append(basis)
            targets.append(updates.T)
            projections = {arm: basis.T @ update for arm, update in zip(ARMS, updates)}
            records.append(
                {
                    "family_id": f"vt{family:02d}",
                    "gram": (basis.T @ basis).tolist(),
                    "projection": projections,
                }
            )
    return records, np.concatenate(designs), np.concatenate(targets)


def family_varying_records():
    records = []
    for family in range(16):
        for question in range(16):
            h = {
                ARMS[0]: float(family + 1),
                ARMS[1]: float(2 * family + 1),
                ARMS[2]: float(0.5 * family),
            }
            records.append(
                {
                    "family_id": f"vt{family:02d}",
                    "gram": np.eye(3).tolist(),
                    "projection": {
                        arm: [1.0, h[arm], float(family - 7)] for arm in ARMS
                    },
                }
            )
    return records


class SpectralDeltaTests(unittest.TestCase):
    def test_question_statistics_include_three_losses_and_all_arm_projections(self):
        import torch

        original_gradient = spectral_delta._gradient
        gradients = [
            torch.tensor([1.0, 2.0]),
            torch.tensor([2.0, 0.0]),
            torch.tensor([0.0, 2.0]),
        ]
        losses = [torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)]
        calls = iter(zip(losses, gradients, strict=True))

        def fake_gradient(*_):
            loss, gradient = next(calls)
            return loss, (gradient,)

        spectral_delta._gradient = fake_gradient
        try:
            updates = {arm: [torch.tensor([float(index + 1), 1.0])] for index, arm in enumerate(ARMS)}
            encodings = [([1, 2], 1), ([2, 1], 1), ([1, 2], 1)]
            result = spectral_delta._question(None, [None], encodings, updates, "cpu")
        finally:
            spectral_delta._gradient = original_gradient
        self.assertEqual(result["loss"], [1.0, 2.0, 3.0])
        self.assertEqual(tuple(result["projection"]), ARMS)
        self.assertEqual(len(result["gram"]), 3)

    def test_three_arm_normal_equations_match_stacked_design(self):
        records, design, targets = synthetic_records()
        fits = spectral_delta.summarize(records, draws=40)
        for name, width in (("two_component", 2), ("three_component_with_noise", 3)):
            fit = fits[name]
            expected = np.linalg.lstsq(design[:, :width], targets, rcond=None)[0]
            for arm_index, arm in enumerate(ARMS):
                self.assertAlmostEqual(fit["arms"][arm]["g"], expected[0, arm_index])
                self.assertAlmostEqual(fit["arms"][arm]["h"], expected[1, arm_index])
                self.assertAlmostEqual(
                    fit["arms"][arm]["h_over_g"],
                    expected[1, arm_index] / expected[0, arm_index],
                )
                if width == 3:
                    self.assertAlmostEqual(
                        fit["arms"][arm]["noise_coefficient"], expected[2, arm_index]
                    )
                else:
                    self.assertIsNone(fit["arms"][arm]["noise_coefficient"])
        self.assertEqual(fits["two_component"]["failed_bootstrap_draws"], 0)

    def test_identical_arm_directions_have_zero_paired_contrast(self):
        records = family_varying_records()
        for record in records:
            record["projection"][ARMS[1]] = list(record["projection"][ARMS[0]])
            record["projection"][ARMS[2]] = list(record["projection"][ARMS[0]])
        fits = spectral_delta.summarize(records, draws=200)
        for fit in fits.values():
            for contrast in fit["contrasts"].values():
                self.assertEqual(contrast["estimate"], 0.0)
                np.testing.assert_allclose(contrast["ci95"], [0.0, 0.0])

    def test_swapping_endpoint_directions_reverses_paired_difference(self):
        records = family_varying_records()
        before = spectral_delta.summarize(records, draws=500, seed=7)
        for record in records:
            record["projection"][ARMS[0]], record["projection"][ARMS[2]] = (
                record["projection"][ARMS[2]],
                record["projection"][ARMS[0]],
            )
        after = spectral_delta.summarize(records, draws=500, seed=7)
        for method in before:
            left = before[method]["contrasts"]["p0_minus_p1"]
            right = after[method]["contrasts"]["p0_minus_p1"]
            self.assertAlmostEqual(right["estimate"], -left["estimate"])
            np.testing.assert_allclose(right["ci95"], [-left["ci95"][1], -left["ci95"][0]])


if __name__ == "__main__":
    unittest.main()
