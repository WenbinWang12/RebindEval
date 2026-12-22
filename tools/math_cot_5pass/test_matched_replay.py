"""Exercise the full replay loop with integer weights and no PyTorch dependency."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import compute_budget, matched_plan
else:
    import compute_budget
    import matched_plan


class Model:
    def __init__(self):
        self.weights = {"step": 0}
        self.loads = []

    def state_dict(self):
        return self.weights  # A live view, so replay must actually copy its snapshot.

    def load_state_dict(self, weights, *, strict):
        if not strict:
            raise AssertionError("Expected a strict checkpoint restore")
        self.weights.update(weights)
        self.loads.append(self.weights["step"])


class ReplayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "runs" / "cell"
        self.out.mkdir(parents=True)
        (self.root / "config.json").write_text("{}", encoding="utf8")
        self.model = Model()
        self.calls = {"train": [], "test": []}
        self.panels = {"train": range(640), "test": range(1319)}
        self.change_micro_at = self.fail_test_at = None

    def update(self, loss_for, model, opts, batch, step, lr, eos, micro):
        self.assertEqual(model.weights["step"], step - 1)
        self.assertEqual(batch, range(64 * (step - 1), 64 * step))
        self.assertEqual(micro, 8)
        model.weights["step"] = step
        return dict(step=step, microbatch=4 if step == self.change_micro_at else micro)

    def evaluate(self, model, tokenizer, rows, out, tag, *, generate, batch_size, max_new_tokens):
        _, index, split = tag.split("_")
        step = int(index)
        self.assertEqual(model.weights["step"], step)
        self.assertIs(rows, self.panels[split])
        self.assertEqual((generate, batch_size, max_new_tokens), (split == "test", 64, 512))
        self.calls[split].append(step)
        if generate and step == self.fail_test_at:
            raise RuntimeError("Synthetic decode failure")
        # Two targets share [0, 10]. The next reuses step 10. Step 190 is also
        # a Muon budget endpoint, and the last crossing needs a restore at 500.
        nll = (.5 if step == 0 else .08 if step == 10 else .02 if step < 200
               else .009 if step < 500 else .002)
        return dict(n=len(rows), nll=nll, accuracy=.5 if generate else None)

    def replay(self, arm="muon"):
        fake_train = SimpleNamespace(BATCH=64, update=self.update, cpu_copy=deepcopy,
                                     evaluation=SimpleNamespace(evaluate=self.evaluate))
        path = Path(__file__).with_name("matched_train.py")
        spec = importlib.util.spec_from_file_location("_replay_under_test", path)
        runner = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, train=fake_train, torch=None, matched_plan=matched_plan,
                        compute_budget=compute_budget):
            spec.loader.exec_module(runner)

        def costs(layout, main, optimizer, micro):
            return [i * (7 if optimizer == "adamw" else 11) for i in range(501)]

        def save(path, obj):
            path.write_text(json.dumps(obj), encoding="utf8")

        args = SimpleNamespace(model=self.root, out_dir=self.out, optimizer=arm, mode="matched",
                               first="A", seed=runner.SEED, lr=runner.RATES[arm], eval_batch_size=64)
        cfg = dict(revision=runner.REVISION, main_steps=500, code_sha256={}, partition={})
        trainer = SimpleNamespace(save=save, loss_for=None)
        with patch.object(runner, "cumulative", costs), patch.object(runner, "source_hashes", return_value={}), \
                redirect_stdout(io.StringIO()):
            runner.replay(args, cfg, self.model, SimpleNamespace(eos_token_id=1),
                          self.panels, range(500 * 64), (), trainer)

    def check_complete(self, arm):
        self.replay(arm)
        done = json.loads((self.out / "COMPLETE.json").read_bytes())
        budget = json.loads((self.out / "budget.json").read_bytes())
        self.assertEqual(self.calls["train"], list(range(0, 501, 10)))
        self.assertEqual((self.model.weights["step"], done["steps"]), (500, 500))
        self.assertEqual({float(k): v[:2] for k, v in done["crossings"].items()},
                         {.3: [0, 10], .1: [0, 10], .03: [10, 20], .01: [190, 200], .003: [490, 500]})
        rate = 7 if arm == "adamw" else 11
        anchors = [100, 200, 300, 400, 500]
        self.assertEqual(budget["caps"], [7 * i for i in anchors])
        planned = set(anchors)
        for cap, (lo, hi, alpha) in zip(budget["caps"], budget["brackets"], strict=True):
            self.assertEqual((lo, hi), (cap // rate, (cap + rate - 1) // rate))
            self.assertAlmostEqual(rate * (lo + alpha * (hi - lo)), cap)
            planned.update((lo, hi))
        self.assertEqual(budget["planned_test_steps"], sorted(planned))
        expected = sorted(planned | {0, 10, 20, 190, 200, 490, 500})
        self.assertEqual(sorted(self.calls["test"]), expected)  # No repeated generation.
        self.assertEqual(done["tested"], expected)
        metrics = (self.out / "metrics.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual([json.loads(line)["flops"] for line in metrics], [rate * i for i in range(1, 501)])

    def test_muon_reuses_budget_endpoint(self):
        self.check_complete("muon")
        self.assertEqual(self.model.loads, [0, 10, 490, 500])

    def test_adamw_exact_budgets(self):
        self.check_complete("adamw")
        self.assertEqual(self.model.loads, [0, 10, 190, 200, 490, 500])

    def test_failed_left_decode_still_restores_current_weights(self):
        self.fail_test_at = 0
        with self.assertRaisesRegex(RuntimeError, "Synthetic decode failure"):
            self.replay()
        self.assertEqual(self.model.weights["step"], 10)
        self.assertFalse((self.out / "COMPLETE.json").exists())

    def test_microbatch_change_invalidates_budget(self):
        self.change_micro_at = 23
        with self.assertRaisesRegex(RuntimeError, "Microbatch"):
            self.replay()
        self.assertEqual(self.model.weights["step"], 23)
        self.assertFalse((self.out / "COMPLETE.json").exists())


if __name__ == "__main__":
    unittest.main()
