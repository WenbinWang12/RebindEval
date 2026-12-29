"""Tiny synthetic CPU parity tests with the unmodified E4F optimizers."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tools.e4f_code.vartrace.reuse.optim import MuonLM
    from tools.order_followup.ch_optim import Shadow, KEYS


def opts(ps):
    return (torch.optim.AdamW(ps, lr=1e-4, betas=(.9, .95), eps=1e-8,
                             weight_decay=0., foreach=False),
            MuonLM(ps, lr=1e-3))


def copy_params(ps):
    return [torch.nn.Parameter(p.detach().clone()) for p in ps]


@unittest.skipIf(torch is None, "PyTorch is required for optimizer tests")
class ShadowTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261228)
        self.ps = copy_params([torch.randn(7, 3) * .03, torch.randn(4, 5) * .03])
        self.a, self.m = opts(self.ps)
        self.eng = Shadow(self.a, self.m, "adamw")

    def test_native_and_grid(self):
        refs = [copy_params(self.ps), copy_params(self.ps)]
        native = [opts(refs[j])[j] for j in range(2)]
        schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lambda t: .97 ** t)
                      for o in [self.a, self.m] + native]
        # Switch parents to test both types of shadow state with and without probes.
        for i, active in enumerate([0, 0, 0, 1, 0, 1]):
            self.eng.arm = ("adamw", "muon")[active]
            self.eng.capture = i in (2, 5)
            start = copy_params(self.ps)
            for k, p in enumerate(self.ps):
                p.grad = torch.randn_like(p)
                for ref in refs:
                    ref[k].data.copy_(p.detach())
                    ref[k].grad = p.grad.clone()
            self.eng.step()
            for o in native:
                o.step()
            for s in schedulers:
                s.step()
            for p, q in zip(self.ps, refs[active]):
                self.assertTrue(torch.equal(p, q))
            if not self.eng.capture:
                continue
            state = torch.get_rng_state()

            def score(key):
                torch.randn(1)
                return [p.clone() for p in self.ps]
            records = self.eng.probe(score)
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            self.assertEqual(len(records), 12)
            self.assertEqual(set(KEYS), set(records))
            for key, row in records.items():
                self.assertTrue(row["audit"]["restored_exactly"])
                self.assertEqual(row["audit"]["step"], i+1)
                targets = refs[int(key.endswith("_m"))]
                for j, (p, target) in enumerate(zip(row["result"], targets)):
                    if key in ("a_diag_a", "m_ns_m"):
                        self.assertTrue(torch.equal(p, target))
                    self.assertAlmostEqual(float((p-start[j]).norm()), float((target-start[j]).norm()), places=7)
            for p, q in zip(self.ps, refs[active]):
                self.assertTrue(torch.equal(p, q))

    def test_suffix_matches_grid_and_resume(self):
        for _ in range(3):
            for p in self.ps:
                p.grad = torch.randn_like(p)
            self.eng.step()
        ps = copy_params(self.ps)
        a, m = opts(ps)
        a.load_state_dict(deepcopy(self.a.state_dict()))
        m.load_state_dict(deepcopy(self.m.state_dict()))
        suffix = Shadow(a, m, "no_ns")
        for p, q in zip(self.ps, ps):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        self.eng.capture = True
        self.eng.step()
        grid = self.eng.probe(lambda key: [p.clone() for p in self.ps])
        suffix.step()
        for p, q in zip(ps, grid["m_id_m"]["result"]):
            self.assertTrue(torch.equal(p, q))
        self.assertLess(suffix.last["max_norm_rel_error"], 1e-4)

    def test_zero_direction_and_callback_failure(self):
        for p in self.ps:
            p.grad = torch.zeros_like(p)
        self.eng.capture = True
        self.eng.step()
        rows = self.eng.probe(lambda key: key)
        for row in rows.values():
            self.assertEqual(row["audit"]["zero_directions"], 2)
            self.assertEqual(row["audit"]["update_norm"], 0)
        self.eng.capture = True
        for p in self.ps:
            p.grad = torch.randn_like(p)
        self.eng.step()
        parent = copy_params(self.ps)
        with self.assertRaises(ZeroDivisionError):
            self.eng.probe(lambda key: 1 / 0)
        for p, q in zip(parent, self.ps):
            self.assertTrue(torch.equal(p, q))
        self.assertFalse(self.eng.capture)
        self.eng.step()


if __name__ == "__main__":
    unittest.main()
