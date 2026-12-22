"""CPU-only checks for matched GSM8K loss and training-compute comparisons."""
import math
import unittest

if __package__:
    from .compute_budget import cumulative, step_flops
    from .matched_plan import ANCHORS, TARGETS, cost_bracket, fit_bracket
else:
    from compute_budget import cumulative, step_flops
    from matched_plan import ANCHORS, TARGETS, cost_bracket, fit_bracket


CONFIG = dict(model_type="smollm3", hidden_size=2048, intermediate_size=11008,
              num_attention_heads=16, num_hidden_layers=36, num_key_value_heads=4,
              vocab_size=128256, tie_word_embeddings=True, attention_bias=False,
              sliding_window=None)


class BracketTests(unittest.TestCase):
    def test_first_downward_crossing_in_log_loss(self):
        probes = {0: .6, 10: .2, 20: .025, 30: .4, 40: .1}
        left, right, alpha = fit_bracket(probes, .1)
        self.assertEqual((left, right), (10, 20))
        self.assertAlmostEqual(alpha, 1 / 3)
        for target in (.3, .1, .03, .01, .003):
            left, right, alpha = fit_bracket({0: 1., 10: .001}, target)
            self.assertEqual((left, right), (0, 10))
            self.assertAlmostEqual(.001 ** alpha, target)

    def test_exact_and_unreachable(self):
        self.assertEqual(TARGETS, (.3, .1, .03, .01, .003))
        for target in TARGETS:
            self.assertEqual(fit_bracket({0: target}, target), (0, 0, 0.))
            self.assertEqual(fit_bracket({0: 1., 10: target}, target), (10, 10, 0.))
        self.assertIsNone(fit_bracket({0: .05, 10: .2, 20: .03}, .1))
        self.assertIsNone(fit_bracket({0: .4, 10: .2}, .1))

    def test_invalid_probes(self):
        for probes in ({10: .2}, {0: .2, 20: .05}, {0: .2, 10: 0.},
                       {0: -.1}, {0: math.nan}, {0: math.inf}):
            with self.subTest(probes=probes), self.assertRaises(ValueError):
                fit_bracket(probes, .1)

    def test_linear_cost_and_bounds(self):
        costs = [0, 10, 30, 60]
        for step, value in enumerate(costs):
            self.assertEqual(cost_bracket(costs, value), (step, step, 0.))
        self.assertEqual(cost_bracket(costs, 15), (1, 2, .25))
        for budget in (-1, 61):
            with self.assertRaises(ValueError):
                cost_bracket(costs, budget)
        with self.assertRaises(ValueError):
            cost_bracket([0, 10, 10, 20], 15)


class ComputeTests(unittest.TestCase):
    def test_sorted_padding_causal_attention_and_supervision(self):
        lengths = list(range(2, 66))
        mixed = lengths[::2] + lengths[1::2]
        result = step_flops(CONFIG, mixed, 128, 8, "adamw")
        self.assertEqual(result, step_flops(CONFIG, lengths, 128, 8, "adamw"))
        widths = (9, 17, 25, 33, 41, 49, 57, 65)
        dense = 6 * 2_812_280_832 * 8 * sum(widths)
        attention = 12 * 36 * 2048 * 8 * sum(w * (w + 1) // 2 for w in widths)
        head_per_token = 6 * 2048 * 128256
        self.assertEqual(result["model"], dense + attention + 128 * head_per_token)
        extra = step_flops(CONFIG, mixed, 129, 8, "adamw")
        self.assertEqual(extra["total"] - result["total"], head_per_token)
        self.assertLess(step_flops(CONFIG, mixed, 128, 1, "adamw")["total"], result["total"])
        self.assertGreater(step_flops(CONFIG, mixed, 128, 64, "adamw")["total"], result["total"])

    def test_optimizer_cost_once_per_update(self):
        a, m = (step_flops(CONFIG, [32] * 64, 1280, 8, arm) for arm in ("adamw", "muon"))
        self.assertEqual(a["model"], m["model"])
        self.assertEqual(a["optimizer"], 13 * (2_812_280_832 + 262_817_792))
        # Five NS iterations across 36 layers of two square, two KV and three MLP matrices.
        self.assertEqual(m["muon_ns_matmul"], 128_430_259_568_640)
        self.assertEqual(m["optimizer"], 13 * 262_817_792 + m["muon_ns_matmul"] + 73_477_914_624)
        for arm, result in (("adamw", a), ("muon", m)):
            self.assertEqual(result["total"], result["model"] + result["optimizer"])
            self.assertEqual(result, step_flops(CONFIG, [32] * 64, 1280, 1, arm))

    def test_common_budget_at_all_five_passes(self):
        order = [dict(ids=range(32), start=12)] * (500 * 64)
        a, m = (cumulative(CONFIG, order, arm) for arm in ("adamw", "muon"))
        for costs in (a, m):
            self.assertEqual((len(costs), costs[0]), (501, 0))
            self.assertTrue(all(x < y for x, y in zip(costs, costs[1:])))
        self.assertEqual(ANCHORS, (100, 200, 300, 400, 500))
        for step in ANCHORS:
            self.assertLess(a[step], m[step])
            left, right, alpha = cost_bracket(m, a[step])
            self.assertEqual(right, left + 1)
            self.assertLessEqual(right, step)
            self.assertAlmostEqual((m[left] + alpha * (m[right] - m[left])) / a[step], 1.)


if __name__ == "__main__":
    unittest.main()
