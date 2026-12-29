"""CPU checks for the spectral grid: the decomposition-free power-1 step, the schedule, the plan and resume."""
import contextlib
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs pytorch")
class SpectralGrid(unittest.TestCase):
    def test_unrotated_is_the_frozen_power_one_step(self):
        from tools.order_followup import probes  # puts the frozen trainer on sys.path
        from tools.order_followup.ch_spectral_optim import Unrotated
        from reuse.optim_e4c import SpectralMuon
        self.assertTrue(Path(sys.modules[SpectralMuon.__module__].__file__).is_relative_to(probes.VT))
        torch.manual_seed(0)
        for shape in ((12, 12), (6, 20), (20, 6)):
            a = torch.nn.Parameter(torch.randn(shape))
            b = torch.nn.Parameter(a.detach().clone())
            frozen, new = SpectralMuon([a], lr=.01, power=1.0), Unrotated([b], lr=.01)
            for step in range(6):
                before = b.detach().clone()
                g = torch.randn(shape) * 10. ** (step - 3)
                a.grad, b.grad = g.clone(), g.clone()
                frozen.step()
                new.step()
                torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(new.state[b]["momentum_buffer"], frozen.state[a]["momentum_buffer"])
                self.assertEqual(new.state[b]["step"], frozen.state[a]["step"])
                # The Frobenius norm of Muon's own step: lr * sqrt(rank) * shape factor.
                size = .01 * math.sqrt(min(shape)) * math.sqrt(max(1, shape[0] / shape[1]))
                self.assertAlmostEqual(float((b - before).norm()), size, places=5)
        z = torch.nn.Parameter(torch.ones(3, 4))
        z.grad = torch.zeros(3, 4)
        Unrotated([z], lr=.01).step()
        self.assertTrue(torch.equal(z, torch.ones(3, 4)))

    def test_factor_is_the_trainer_schedule(self):
        from tools.order_followup import ch_spectral as sp
        with patch.object(sys, "path", [str(sp.probes.VT), *sys.path]):
            import train_surface as tr
        for peak in (1e-4, 3e-4, 5e-4, 1e-3, sp.AUX):
            o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=peak)
            s = tr._scheduler(o, sp.WARMUP, sp.STEPS)
            for i in range(sp.STEPS):
                self.assertEqual(o.param_groups[0]["lr"], peak * sp.factor(i))
                o.step()
                s.step()
        self.assertAlmostEqual(sp.factor(47), 1.0)
        self.assertAlmostEqual(sp.factor(681), 0.1, places=4)

    def test_jobs(self):
        from tools.order_followup import ch_spectral as sp
        jobs = sp.jobs()
        self.assertEqual(len(jobs), 56)
        self.assertEqual(sum(e["block"] == "core" for e in jobs.values()), 40)
        for key, e in jobs.items():
            self.assertEqual(key, f"{sp.stem(e)}-{e['arm']}-lr{sp.TAG[e['lr']]}")
            self.assertEqual(e["rotation"], 2 * sp.ORDERS.index(e["seed"]))
        cells = {(e["arm"], e["lr"]) for e in jobs.values()}
        self.assertEqual(len(cells), 14)
        for arm in ("muon", "p05", "p1", "p025"):
            self.assertEqual({lr for a, lr in cells if a == arm}, set(sp.RATES))
        self.assertEqual({lr for a, lr in cells if a == "adamw"}, {1e-4})
        # Every cell has both mirrors of both orders, so every comparison is paired.
        for arm, lr in cells:
            self.assertEqual(sum(e["arm"] == arm and e["lr"] == lr for e in jobs.values()), 4)

    def test_resume_reproduces_an_uninterrupted_run(self):
        # 66 steps keep this quick with 224 matrices. Snapshots after every step, or only at the readouts.
        short = dict(STEPS=66, WARMUP=5, NODES=(15, 24, 33, 42, 51, 60, 66))
        for arm, lr in (("adamw", 1e-4), ("muon", 1e-3), ("p1", 5e-4), ("p05", 3e-4), ("p0", 5e-4), ("p025", 3e-4)):
            for seconds in (0, 10 ** 9):
                with self.subTest(arm=arm, save_seconds=seconds):
                    whole, calls = self._run(arm, lr, seconds, None, short)
                    resumed, again = self._run(arm, lr, seconds, 40, short)
                    for x, y in zip(whole, resumed, strict=True):
                        self.assertTrue(torch.equal(x, y))
                    self.assertEqual(calls, again)

    def test_full_length_run_with_interrupt(self):
        whole, calls = self._run("p1", 1e-3, 10 ** 9, None, {})
        resumed, again = self._run("p1", 1e-3, 10 ** 9, 400, {})
        for x, y in zip(whole, resumed, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(calls, again)

    def _run(self, arm, lr, seconds, interrupt, short):
        from tools.order_followup import ch_spectral as sp
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch = sp.ch
        with patch.object(sys, "path", [str(ch.probes.VT), *sys.path]):
            import train_surface as tr
            from reuse.optim_e4c import SpectralMuon
        examples = {i: dict(family_id=f"f{i % 16}", input_ids=[1, i + 2], labels=[1, i + 2]) for i in range(682)}
        encoded = {i: {k: row[k] for k in ("input_ids", "labels")} for i, row in examples.items()}
        ids = [i for i in range(682) for _ in range(64)]
        tok = SimpleNamespace(pad_token_id=0)
        panel = dict(rows=[{}] * 2048, transfer=[{}] * 512, monitor=[{}] * 256, sha256="toy")
        calls, models, state = [], [], dict(pending=interrupt)

        class Toy(torch.nn.Module):
            """224 hidden matrices and one auxiliary vector, as the partition check requires."""
            def __init__(self):
                super().__init__()
                self.hidden = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2, 3)) for _ in range(224)])
                self.bias = torch.nn.Parameter(torch.randn(2))

        def load(*a, **kw):
            torch.manual_seed(1)
            models.append(Toy())
            return models[-1]

        def make(model, config):
            def adam(ps, rate):
                return torch.optim.AdamW(ps, lr=rate, betas=(.9, .95), weight_decay=0., foreach=False)
            self.assertEqual((config.microbatch_size, config.global_batch_size, config.steps), (16, 64, sp.STEPS))
            hidden = list(model.hidden)
            if config.optimizer == "adamw":
                main = adam(hidden, config.main_lr)
            elif config.optimizer == "muon":
                main = MuonLM(hidden, lr=config.main_lr)
            else:
                self.assertEqual((config.optimizer, config.spectral_power), ("spectral", sp.POWER[arm]))
                main = SpectralMuon(hidden, lr=config.main_lr, power=config.spectral_power)
            return main, adam([model.bias], config.aux_lr), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, enc, batch, *args, **kwargs):
            n = sched[0].last_epoch
            self.assertEqual([s.last_epoch for s in sched], [n, n])
            self.assertEqual((batch, kwargs["micro"]), ([n] * 64, 16))
            if state["pending"] == n:
                state["pending"] = None
                raise InterruptedError("simulated handoff")
            rates = [o.param_groups[0]["lr"] for o in opts]
            for p in net.parameters():
                p.grad = p.detach().clone().add_(.1)
            for o in opts:
                o.step()
            for s in sched:
                s.step()
            return dict(train_loss=.1, grad_norm=1., target_tokens=1, lr=rates[0], aux_lr=rates[1])

        def pairs(model, tokenizer, grid, mirror, batch=32, decode=False):
            calls.append("pairs")
            return dict(sha256=grid["sha256"], mirror=mirror, rows=grid["rows"], by_family={},
                        pooled={"C": float(model.bias.sum())})

        def readout(path, label, model, tokenizer, grid, *args, **kwargs):
            calls.append(label)
            return dict(sha256=grid["sha256"], rows=grid["rows"], pooled={"C": float(model.bias.sum())}, by_family={})

        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            path = Path(temp)
            ch.run.save(path / "mixed/mixed/runs/k0-o22-m0-adamw/trained.json",
                        dict(target_tokens=sp.STEPS if not short else short["STEPS"], encoding_sha256=ch.D(encoded)))

            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(sp, "SAVE_SECONDS", seconds)
            for name, value in short.items():
                replace(sp, name, value)
            if short:
                replace(sp, "LABELS", tuple(f"step_{n}" for n in short["NODES"]))
            steps, nodes = sp.STEPS, sp.NODES
            replace(ch, "curriculum", lambda *a: (examples, ids))
            replace(ch, "get_panel", lambda *a, **kw: panel)
            replace(ch, "inference", torch.inference_mode)
            replace(ch.sources, "stage", lambda name, kind: (path, {"group": name}))
            replace(tr, "_load_tokenizer", lambda *a: tok)
            replace(tr, "encode_example", lambda r, *a, **kw: r)
            replace(tr, "_load_model", load)
            replace(tr, "_optimizers", make)
            replace(ch.run, "load_model", lambda *a: (Toy(), tok))
            replace(ch.mixed, "step_model", step)
            replace(ch, "readout", readout)
            replace(ch.ch_grid, "evaluate", pairs)
            replace(ch.ch_transfer, "monitor", lambda *a, **kw: .01)
            replace(ch.ch_transfer, "evaluate", lambda *a, **kw: dict(macro={}, predictions=[{}] * 512))
            replace(torch.cuda, "get_rng_state", lambda *a: torch.get_rng_state())
            replace(torch.cuda, "set_rng_state", lambda *a, **kw: None)
            replace(torch.cuda, "get_device_name", lambda *a: "dummy")
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.enter_context(patch.object(sys, "path", list(sys.path)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            exp = dict(arm=arm, lr=lr, seed=2026122801, mirror=0, rotation=0, block="core")
            key = f"k0-s2026122801-m0-{arm}-lr{sp.TAG[lr]}"
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            args = (path, path, path, {"base": {"group": "300m-adamw"}}, {"panels": {}}, key, path, "cpu", meta)
            if interrupt is not None:
                with self.assertRaises(InterruptedError):
                    sp.train(*args)
                # A snapshot of the last readout step exists. With frequent saves the run resumes at the failed step.
                self.assertTrue((path / "resume.pt").exists())
                saved = torch.load(path / "resume.pt", map_location="cpu", weights_only=True)["metrics"]
                self.assertEqual(len(saved), interrupt if seconds == 0 else max(n for n in nodes if n <= interrupt))
            result = sp.train(*args)
            for node, label in zip(sp.NODES, sp.LABELS):
                packet = ch.run.load(path / (label + ".json.gz"))
                self.assertEqual((packet["step"], packet["full"], len(packet["metrics"])), (node, node == steps, node))
                self.assertEqual(result[label]["step"], node)
                self.assertGreater(result[label]["displacement"]["norm"], 0)
                sp.check_rates(packet["metrics"], arm, lr)
            norms = [result[label]["displacement"]["norm"] for label in sp.LABELS]
            self.assertEqual(norms, sorted(norms))
        self.assertEqual(calls.count("pairs"), 6)
        self.assertEqual(calls.count(f"step_{steps}"), 1)
        return [p.detach().clone() for p in models[-1].parameters()], sorted(calls)


if __name__ == "__main__":
    unittest.main()
