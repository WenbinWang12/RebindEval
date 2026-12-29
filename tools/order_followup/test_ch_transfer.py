"""Training-order, paired prompt, aggregation and inference checks without loading a checkpoint."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.order_followup import ch_transfer as ch, mixed_data, probes, target_train


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.q = Path(cls.tmp.name)
        cls.vt = cls.q / "order/vt"
        cls.vt.parent.mkdir()
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(cls.vt)],
                       check=True, stdout=subprocess.DEVNULL)
        cls.v1 = probes.load(cls.vt, "k0-o22")
        cls.designs = [mixed_data.design(cls.v1["families"], m) for m in (0, 1)]
        cls.rows = mixed_data.train_rows(cls.v1, cls.designs[0], 0)[0]
        cls.ids = target_train.reorder(cls.v1["schedule"], 0, target_train.SEEDS[0])
        cls.p = ch.panel(cls.q, 0, 0, cls.rows, cls.ids)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_prompts_and_full_displacement(self):
        items = self.p["transfer"]
        self.assertEqual(self.p["audit"]["transfer_sha256"],
                         "9bd465978d7bc88a1213ccd07cab983ed6fedb6100d0fb664c6d02612804d158")
        self.assertEqual(len(items), 512)
        for a, b in zip(items[::2], items[1::2], strict=True):
            self.assertEqual((a["arm"], b["arm"]), ch.ARMS)
            for key in ("parent_id", "family_id", "answer", "order_index"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(sorted(a["names"]), sorted(b["names"]))
            for d in self.designs:
                family = d[a["family_id"]]
                self.assertIn(a["names"], family["maps"])
                for slot, name in enumerate(b["names"]):
                    self.assertNotIn(slot, family["held"][name])
        for k in (0, 2):
            v = probes.load(self.vt, f"k{k}-o22")
            for m, d in enumerate(self.designs):
                rows = mixed_data.train_rows(v, d, m)[0]
                for seed in target_train.SEEDS[k//2:4:2]:
                    ids = target_train.reorder(v["schedule"], k, seed)
                    p = ch.panel(self.q, k, m, rows, ids)
                    self.assertEqual(p["transfer"], items)
                    self.assertEqual(p["monitor"], [rows[r["id"][:-2]] for r in v["M"]])
                    self.assertTrue(all(min(c) > 0 for c in p["audit"]["common_map_counts_at_fork"].values()))

    def test_reject_wrong_mirror_and_missing_exposure(self):
        with self.assertRaisesRegex(ValueError, "training design"):
            ch.panel(self.q, 0, 1, self.rows, self.ids)
        with self.assertRaisesRegex(ValueError, "map at fork"):
            ch.panel(self.q, 0, 0, self.rows, self.ids, seen_by=1)

    def test_generation_pairing_mode_and_family_weights(self):
        tok = SimpleNamespace(padding_side="right", pad_token=None)
        model = SimpleNamespace(training=True)
        model.train = lambda b: setattr(model, "training", b)

        def generate(model, tokenizer, rows, batch):
            model.training = False
            tokenizer.padding_side = "left"
            tokenizer.pad_token = "EOS"
            return [ch.infer.generation_record(r, r["target"] if r["arm"] == "seen" else "", True)
                    for r in rows]

        with patch.object(ch.infer, "generate", generate):
            result = ch.evaluate(model, tok, self.p)
        self.assertTrue(model.training)
        self.assertEqual((tok.padding_side, tok.pad_token), ("right", None))
        self.assertEqual(result["macro"]["rebind_minus_seen"]["valid"], -1)
        self.assertEqual(result["macro"]["rebind_minus_seen"]["answer"], -1)
        self.assertTrue(json.dumps(result, allow_nan=False))
        rows = result["predictions"][:6]
        rows[-2].update(family_id="other", valid=False)
        rows[-1].update(family_id="other")
        self.assertEqual(ch.summarize(rows)["rebind_minus_seen"]["valid"], -.5)
        for bad in (rows[:-1], rows + rows[:2]):
            with self.assertRaises(ValueError):
                ch.summarize(bad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_monitor_eos_and_macro(self):
        import torch

        class Tokenizer:
            pad_token_id, eos_token_id = 0, 2

            def __call__(self, text, **kwargs):
                return dict(input_ids=[int(c) for c in text],
                            offset_mapping=[(i, i+1) for i in range(len(text))])

        class Model(torch.nn.Module):
            device = torch.device("cpu")

            def forward(self, input_ids, **kwargs):
                logits = torch.zeros((*input_ids.shape, 3))
                logits[:, :, 1] = 1.
                return SimpleNamespace(logits=logits)

        model = Model()
        panel = {"monitor": [dict(prompt="00", target=t, family_id=f)
                             for t, f in (("1", "a"), ("11", "a"), ("0", "b"))]}
        expected = math.log(2 + math.e) - (.5 + 2/3) / 4
        self.assertAlmostEqual(ch.monitor(model, Tokenizer(), panel), expected, places=6)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
