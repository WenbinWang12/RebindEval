import tempfile
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import panel, report, score, sources, paired_kappa
else:
    import panel, report, score, sources, paired_kappa


class FollowupTests(unittest.TestCase):
    def test_name_interaction_and_cancelled_value_bias(self):
        # The first pair shifts by +2 despite never reversing a > b.
        z = [[[-3, -8, -1], [-5, -6, -1]], [[-7, -9, -1], [-6, -8, -1]],
             [[-4, -7, -1], [-7, -4, -1]]]
        q = score.metrics(z)
        np.testing.assert_allclose(q["attraction"], [2, 0, 3])
        np.testing.assert_allclose(q["preference"], [0, 0, 1])
        np.testing.assert_allclose(q["correct_margin"], [3.5, 6.5, 3])
        swapped = np.array(z)[:, ::-1, :][:, :, [1, 0, 2]]
        for k, v in score.metrics(swapped).items():
            np.testing.assert_allclose(v, q[k])
        with self.assertRaises(ValueError):
            score.metrics([[[0, 1, np.nan], [0, 1, 2]]])

    def test_parent_then_family_and_matched_macro(self):
        p = [dict(family_id=f, parent_id=k) for f, k in [(0, 0), (0, 0), (0, 1), (1, 2)]]
        m = report.family_means(p, [1, 3, 6, 8], [True]*4)
        self.assertEqual(m, {0: 4., 1: 8.})
        self.assertEqual(report.interval(m)["mean"], 6.)
        inputs = [dict(full=dict(metric=report.interval({0: x, 1: -x}))) for x in (1., -1.)]
        self.assertEqual(report.macro(inputs)["full"]["metric"]["ci95"], [0., 0.])

    def test_inventory(self):
        self.assertEqual(len(sources.GROUPS), 8)
        self.assertEqual(sum(len(sources.arms(g)) for g in sources.GROUPS), 34)
        self.assertEqual({b["sha256"]["tokenizer.json"] for b in sources.GROUPS.values()}, {panel.TOKENIZER})
        with self.assertRaises(ValueError):
            sources.source("1.2b-muon", "spectral_p1")
        with self.assertRaises(ValueError):
            sources.verify_export("130m-adamw", "none", {"status": "wrong", "cell": {}})

    def test_no_substring_replacements(self):
        self.assertEqual(panel.replace("rod = rod + rod. brod?", "rod", "zed"),
                         "zed = zed + zed. brod?")

    def test_step_zero_paired(self):
        # Orthogonal basis and correlated optimizer coefficients within family.
        rows = np.zeros((8, 5, 9))
        rows[:, :, :3], rows[:, :, 6] = 1., 1.
        rows[:, :, 7] = np.arange(8)[:, None] + [0., .25, .6, .7, .2]
        result = paired_kappa.paired(rows, ["a", "b"] * 4)
        np.testing.assert_allclose(result["contrasts"][0]["ci95"], [.5, .5])
        result["directions"]["raw_gradient"]["kappa_hat"] += 1
        with self.assertRaises(ValueError):
            paired_kappa.check_summary(dict(checkpoint="x", condition="z"), result, [])

    def test_packet_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "tiny.json.gz"
            report.save(dst, dict(a=3))
            with self.assertRaises(ValueError):
                report.save(dst, dict(a=float("nan")))
            self.assertEqual(report.load(dst), dict(a=3))


if __name__ == "__main__":
    unittest.main()
