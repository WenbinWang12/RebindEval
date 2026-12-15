"""CPU tests for the E4c optimizers and trainer wiring."""
import math
from pathlib import Path
import sys
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_surface as tr  # noqa: E402
from reuse.optim import MuonLM  # noqa: E402
from reuse.optim_e4c import SpectralMuon, SwitchMuonAdamW, spectral_update  # noqa: E402


def tiny():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64))


class Spectral(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.g = torch.randn(16, 40, dtype=torch.float64).float()
        self.s = torch.linalg.svdvals(self.g)

    def test_p0_is_orthogonal_factor(self):
        u = spectral_update(self.g, 0.0)
        sv = torch.linalg.svdvals(u)
        self.assertTrue(torch.allclose(sv, torch.ones_like(sv), atol=1e-4))
        uu, _, vh = torch.linalg.svd(self.g, full_matrices=False)
        self.assertTrue(torch.allclose(u, uu @ vh, atol=1e-4))

    def test_frobenius_matched_and_shape(self):
        for p in (0.0, 0.5, 1.0):
            u = spectral_update(self.g, p)
            self.assertAlmostEqual(float(u.norm()), math.sqrt(16), places=3)
            sv = torch.linalg.svdvals(u)
            want = self.s ** p
            want = want * math.sqrt(16) / want.norm()
            self.assertTrue(torch.allclose(sv, want, atol=1e-3), p)

    def test_p1_is_normalised_direction(self):
        u = spectral_update(self.g, 1.0)
        self.assertTrue(torch.allclose(u, self.g * math.sqrt(16) / self.g.norm(), atol=1e-4))

    def test_anneal_schedule(self):
        w = torch.nn.Parameter(torch.randn(8, 12))
        opt = SpectralMuon([w], lr=1e-2, anneal_steps=4)
        for k in range(1, 7):
            w.grad = torch.randn_like(w)
            opt.step()
            self.assertAlmostEqual(opt.state[w]["last_power"], min(1.0, k / 4))


class Switch(unittest.TestCase):
    def test_before_switch_equals_muon_after_equals_adamw(self):
        torch.manual_seed(2)
        a = torch.nn.Parameter(torch.randn(12, 20))
        b = torch.nn.Parameter(a.detach().clone())
        sw = SwitchMuonAdamW([a], lr=1e-2, adamw_lr=3e-3, switch_step=3, warmup=0)
        mu = MuonLM([b], lr=1e-2, beta=.95, nesterov=True, ns_steps=5)
        grads = [torch.randn(12, 20) for _ in range(6)]
        for g in grads[:3]:
            a.grad, b.grad = g.clone(), g.clone()
            sw.step()
            mu.step()
        self.assertTrue(torch.equal(a, b))
        ref = torch.nn.Parameter(a.detach().clone())
        adam = torch.optim.AdamW([ref], lr=3e-3, betas=(.9, .95), eps=1e-8, weight_decay=0.0, foreach=False)
        for g in grads[3:]:
            a.grad, ref.grad = g.clone(), g.clone()
            sw.step()
            adam.step()
            self.assertTrue(torch.allclose(a, ref, atol=1e-7, rtol=0))

    def test_scheduler_factor_and_warmup(self):
        a = torch.nn.Parameter(torch.zeros(4, 6))
        sw = SwitchMuonAdamW([a], lr=1e-3, adamw_lr=1e-4, switch_step=1, warmup=4)
        sched = tr._scheduler(sw, 2, 10)
        self.assertAlmostEqual(sw.param_groups[0]["lr"] * sw.param_groups[0]["adamw_scale"], 1e-4 / 2)
        self.assertEqual(sched.get_last_lr()[0], 1e-3 / 2)


class TrainerWiring(unittest.TestCase):
    def cfg(self, **kw):
        return tr.TrainConfig(checkpoint=Path("c"), train=Path("t"), dev=Path("d"), out_dir=Path("o"), **kw)

    def test_spectral_and_switch_groups(self):
        model = tiny()
        main, aux, part = tr._optimizers(model, self.cfg(optimizer="spectral", main_lr=3e-4, spectral_power=0.5))
        self.assertIsInstance(main, SpectralMuon)
        self.assertEqual(main.param_groups[0]["power"], 0.5)
        self.assertEqual(len(main.param_groups[0]["params"]), 2 * 7)
        self.assertEqual(len(aux.param_groups), 1)
        main, aux, part = tr._optimizers(tiny(), self.cfg(optimizer="switch", main_lr=3e-4, switch_step=220,
                                                          switch_adamw_lr=3e-5))
        self.assertIsInstance(main, SwitchMuonAdamW)
        self.assertAlmostEqual(main.param_groups[0]["adamw_scale"], 0.1)
        self.assertEqual(main.param_groups[0]["switch_step"], 220)

    def test_existing_paths_unchanged(self):
        model = tiny()
        main, aux, _ = tr._optimizers(model, self.cfg(optimizer="muon", main_lr=1e-3))
        self.assertIsInstance(main, MuonLM)
        main, aux, _ = tr._optimizers(model, self.cfg(optimizer="adamw", main_lr=1e-4))
        self.assertIsInstance(main, torch.optim.AdamW)

    def test_cli(self):
        cfg = tr._parse_args(["--checkpoint", "c", "--train", "t", "--dev", "d", "--out-dir", "o",
                              "--surface-manifest", "m", "--expected-source-manifest", "e", "--optimizer", "switch",
                              "--switch-step", "220", "--switch-adamw-lr", "3e-5"])
        self.assertEqual((cfg.optimizer, cfg.switch_step, cfg.switch_adamw_lr), ("switch", 220, 3e-5))
        cfg = tr._parse_args(["--checkpoint", "c", "--train", "t", "--dev", "d", "--out-dir", "o",
                              "--surface-manifest", "m", "--expected-source-manifest", "e", "--optimizer", "spectral",
                              "--spectral-power", "1", "--spectral-anneal-steps", "682"])
        self.assertEqual((cfg.spectral_power, cfg.spectral_anneal_steps), (1.0, 682))


if __name__ == "__main__":
    unittest.main(verbosity=2)
