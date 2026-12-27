import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import mixed, mixed_data, order, probes
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.order_followup import mixed, mixed_data, order, probes


class MixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "vt"
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(cls.data)],
                       check=True, stdout=subprocess.DEVNULL)
        cls.v1 = probes.load(cls.data, "k0-o22")
        cls.designs = [mixed_data.design(cls.v1["families"], m) for m in (0, 1)]
        cls.panels = [mixed_data.panel(cls.v1, d) for d in cls.designs]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_balance_and_frozen_schedule(self):
        plan = mixed.protocol()
        self.assertEqual(len(plan["jobs"]), 8)
        self.assertEqual(plan["base"]["pretrain"], "adamw")
        for v1 in (self.v1, probes.load(self.data, "k2-o22")):
            for mirror, d in enumerate(self.designs):
                rows, ids, audit = mixed_data.train_rows(v1, d, mirror)
                self.assertEqual(ids, [x["id"] for x in v1["schedule"]])
                self.assertEqual(len(rows), len(set(ids)))
                self.assertEqual({x["per_name"] for x in audit.values()}, {16, 64, 256, 5120})
                for rid in sorted(rows)[::37]:
                    self.assertTrue(order.valid(rows[rid], rows[rid]["target"]))
                    self.assertEqual(rows[rid]["answer"], v1["train"][rid]["answer"])

    def test_held_out_matched_swap_and_mirror(self):
        reverse = {r["id"]: r for r in self.panels[1]}
        exclusions = set()
        for m, rows in enumerate(self.panels):
            self.assertEqual(sum(r["panel"] == "matched" for r in rows), 4*256)
            for row in rows:
                self.assertTrue(order.valid(row, row["target"]))
                if row["panel"] != "matched":
                    continue
                if not row["both_always_path"]:
                    exclusions.add(row["family_id"])
                d = self.designs[m][row["family_id"]]
                for i, name in enumerate(row["names"]):
                    self.assertEqual(i not in d["held"][name],
                                     row["arm"].startswith("swap") and i in row["pair"])
                if not m:
                    op, kind = row["arm"].split("_")
                    other = "fixed" if kind == "rotating" else "rotating"
                    partner = reverse[row["parent_id"] + "/matched/" + op + "_" + other]
                    for key in ("pair", "prompt", "target", "answer"):
                        self.assertEqual(row[key], partner[key])
        self.assertEqual(exclusions, {"vt03"})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_sign_and_repeated_families(self):
        import numpy as np
        from tools.order_followup import mixed_report
        cells = {}
        for key in mixed.JOBS.values():
            x = {a: np.zeros((16, len(mixed_report.METRICS))) for a in mixed_data.MATCHED_ARMS}
            if key[-1] == "muon":
                x["swap_fixed"][:, 0] = -11
                x["swap_rotating"][:, 0] = -2
            cells[key] = x
        for excluded in (None, 3):
            result = mixed_report.intervals(cells, drop=excluded)
            r = result["all/muon_minus_adamw/fixed_minus_rotating"]["valid"]
            np.testing.assert_allclose([r["pp"], *r["ci95"]], [-9]*3)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "transformers")),
                         "optional CPU smoke needs the training environment")
    def test_cpu_step_both_optimizers(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        sys.path.insert(0, str(probes.VT))
        import train_surface as tr
        cfg = LlamaConfig(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2)
        enc = {"a": dict(input_ids=[1, 2, 3, 4], labels=[-100, -100, 3, 4]),
               "b": dict(input_ids=[1, 2, 3], labels=[-100, -100, 3])}
        for arm, lr in mixed.LR.items():
            model = LlamaForCausalLM(cfg).train()
            options = tr.TrainConfig(*([self.data]*4), optimizer=arm, main_lr=lr, aux_lr=3e-5)
            main, aux, _ = tr._optimizers(model, options)
            sched = [tr._scheduler(o, 48, 682) for o in (main, aux)]
            before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
            result = mixed.step_model(model, tr, [main, aux], sched, enc, ["a", "b"]*2, 0, "cpu", micro=2)
            self.assertEqual(result["target_tokens"], 6)
            self.assertGreater(result["grad_norm"], 0)
            self.assertFalse(torch.equal(before, model.model.layers[0].mlp.down_proj.weight))
