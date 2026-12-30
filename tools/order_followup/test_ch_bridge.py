"""CPU checks of the momentum-by-division policies, their run loop and queue, and the registered reading."""
import contextlib
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.order_followup import ch_bridge_report as br
from tools.order_followup.test_ch_swap import SHAPES, apart, cosine, feed, grads, pair

try:
    import torch
except ImportError:
    torch = None

KAPPAS = (0.35, 0.6, 1.0, 1.7)


def moments(history):
    """AdamW's corrected moments and Muon's Nesterov momentum after these gradients, from their definitions."""
    m = v = buf = 0.
    for t, g in enumerate(history, 1):
        m, v, buf = .9 * m + .1 * g, .95 * v + .05 * g * g, .95 * buf + .05 * g
    return m / (1 - .9 ** t), (v / (1 - .95 ** t)).sqrt() + 1e-8, .05 * g + .95 * buf


def expected(arm, history):
    first, root, nesterov = moments(history)
    d = first if arm.startswith("a_") else nesterov
    return d / root if "_diag_" in arm else d


@unittest.skipIf(torch is None, "needs pytorch")
class Policies(unittest.TestCase):
    def test_the_first_arm_is_native_adamw(self):
        from tools.order_followup.ch_bridge_optim import ARMS, NATIVE, Bridged
        from tools.order_followup.ch_optim import Shadow
        self.assertEqual((NATIVE, tuple(ARMS)), (br.NATIVE, (br.NATIVE, *br.CHANGED)))
        ps, a, m = pair()
        engine = Bridged(a, m, NATIVE)
        qs, plain, _ = pair()
        rs, c, o = pair()
        shadow = Shadow(c, o, "adamw")
        for step in range(7):
            for x in (ps, qs, rs):
                feed(x, step)
            engine.step()
            plain.step()
            shadow.step()
            for p, q in zip(ps, qs, strict=True):
                self.assertTrue(torch.equal(p, q))
            last = engine.last
            self.assertEqual(set(last), {"adamw_length", "applied_length", "cosine", "length_error"})
            self.assertEqual((last["applied_length"], last["length_error"]), (last["adamw_length"], 0.))
            # The cosine is summed in FP32.
            self.assertTrue(1 - 1e-6 < last["cosine"] <= 1.)
        # Muon's momentum follows the same gradients, as under ch_optim.Shadow.
        self.assertEqual((int(a.state[ps[0]]["step"]), m.state[ps[0]]["step"]), (7, 7))
        for p, r in zip(ps, rs, strict=True):
            self.assertTrue(torch.equal(m.state[p]["momentum_buffer"], o.state[r]["momentum_buffer"]))
        self.assertIs(engine.param_groups, a.param_groups)

    def test_each_arm_takes_its_direction_at_the_factor_times_adamws_length(self):
        from tools.order_followup.ch_bridge_optim import ARMS, Bridged
        for arm in ARMS:
            for kappa in KAPPAS:
                with self.subTest(arm=arm, kappa=kappa):
                    ps, a, m = pair()
                    engine = Bridged(a, m, arm, kappa)
                    history = [[] for _ in ps]
                    for step in range(6):
                        before = [p.detach().clone() for p in ps]
                        feed(ps, step)
                        for h, g in zip(history, grads(step), strict=True):
                            h.append(g)
                        engine.step()
                        due = taken = 0.
                        for p, w, h in zip(ps, before, history, strict=True):
                            moved = w - p.detach()
                            # What AdamW moves from here: its rate times the divided first moment.
                            own = 1e-4 * expected("a_diag_a", h)
                            # A weight near 0.05 moves by about 1e-4, so its realized movement rounds at about 1e-5.
                            self.assertGreater(cosine(moved, expected(arm, h)), 1 - 1e-6)
                            self.assertAlmostEqual(float(moved.norm()) / (kappa * float(own.norm())), 1., delta=2e-4)
                            due, taken = due + float(own.norm()) ** 2, taken + float(moved.norm()) ** 2
                        last = engine.last
                        self.assertAlmostEqual(last["adamw_length"] / math.sqrt(due), 1., delta=1e-4)
                        self.assertAlmostEqual(last["applied_length"] / (kappa * last["adamw_length"]), 1., delta=1e-4)
                        self.assertLess(last["length_error"], 2e-4)
                        self.assertAlmostEqual(last["applied_length"] / math.sqrt(taken), 1., delta=1e-6)
                        self.assertTrue(-1 <= last["cosine"] <= 1)
                        if arm == "a_diag_a" or (arm == "m_diag_a" and not step):
                            # At the first step both momenta are the gradient, so the two divided directions are one.
                            self.assertGreater(last["cosine"], 1 - 1e-6)
                        else:
                            # The two momenta weigh the same few gradients a little differently.
                            self.assertLess(last["cosine"], 1 - 1e-4)

    def test_arms_are_the_registered_one_step_candidates(self):
        """One step from an AdamW history equals the candidate of the same name in ch_optim.Shadow."""
        from tools.order_followup.ch_bridge_optim import ARMS, Bridged
        from tools.order_followup.ch_optim import Shadow
        rs, c, o = pair()
        shadow = Shadow(c, o, "adamw")
        for step in range(5):
            feed(rs, step)
            shadow.step()
        start = [r.detach().clone() for r in rs]
        feed(rs, 5)
        shadow.capture = True
        shadow.step()
        want = {k: v["result"] for k, v in shadow.probe(lambda key: [r.detach().clone() for r in rs]).items()}
        for arm in ARMS:
            ps, a, m = pair()
            engine = Bridged(a, m, "a_diag_a")
            for step in range(5):
                feed(ps, step)
                engine.step()
            for p, w in zip(ps, start, strict=True):
                self.assertTrue(torch.equal(p, w))
            engine.arm = arm
            feed(ps, 5)
            engine.step()
            for p, w, x in zip(ps, start, want[arm], strict=True):
                if arm == "a_diag_a":
                    self.assertTrue(torch.equal(p, x))
                else:
                    self.assertLess(apart(p - w, x - w), 1e-5)
        # The four candidates are four different steps.
        for x, y in (("a_diag_a", "a_id_a"), ("a_diag_a", "m_diag_a"), ("a_id_a", "m_id_a"), ("m_diag_a", "m_id_a")):
            self.assertGreater(apart(want[x][0] - start[0], want[y][0] - start[0]), 1e-2)

    def test_the_factor_changes_the_length_and_nothing_else(self):
        from tools.order_followup.ch_bridge_optim import ARMS, Bridged
        for arm in ARMS:
            ends = {}
            for kappa in (1.0, 0.35, 1.7):
                ps, a, m = pair()
                engine = Bridged(a, m, "a_diag_a")
                for step in range(4):
                    feed(ps, step)
                    engine.step()
                start = [p.detach().clone() for p in ps]
                engine.arm, engine.kappa = arm, kappa
                feed(ps, 4)
                engine.step()
                ends[kappa] = [p.detach() - w for p, w in zip(ps, start, strict=True)]
            for kappa in (0.35, 1.7):
                for x, y in zip(ends[kappa], ends[1.0], strict=True):
                    self.assertLess(apart(x, kappa * y), 2e-4)

    def test_only_the_rate_of_adamw_enters(self):
        from tools.order_followup.ch_bridge_optim import ARMS, Bridged

        def run(arm, kappa, steps=5, **rates):
            ps, a, m = pair(**rates)
            engine = Bridged(a, m, arm, kappa)
            start = [p.detach().clone() for p in ps]
            for step in range(steps):
                feed(ps, step)
                engine.step()
            return [p.detach() - w for p, w in zip(ps, start, strict=True)]
        for arm in ARMS:
            usual = run(arm, 1.0)
            # Muon's rate cancels exactly: only its momentum is used.
            for x, y in zip(run(arm, 1.0, lr_m=2e-4), usual, strict=True):
                self.assertTrue(torch.equal(x, y))
            # Twice AdamW's rate at half the factor is the same path, up to rounding.
            for x, y in zip(run(arm, 0.5, lr_a=2e-4), usual, strict=True):
                self.assertLess(apart(x, y), 1e-3)
            for x, y in zip(run(arm, 1.0, lr_a=2e-4), usual, strict=True):
                self.assertGreater(apart(x, y), .5)

    def test_guards(self):
        from tools.order_followup import ch_bridge_optim as bo
        ps, a, m = pair()
        with self.assertRaises(ValueError):
            bo.Bridged(a, m, "m_ns_a")
        for bad in (0, -1., float("nan"), float("inf"), "1", True, None):
            with self.assertRaises(ValueError):
                bo.Bridged(a, m, "a_id_a", bad)
        self.assertEqual(bo.Bridged(a, m, "a_id_a", 2).kappa, 2.)
        engine = bo.Bridged(a, m, "m_id_a", 0.6)
        with self.assertRaises(ValueError):
            engine.step()
        # A matrix whose gradient is zero from the start moves under no rule, and that is no error.
        feed(ps, 0)
        ps[3].grad.zero_()
        kept = ps[3].detach().clone()
        engine.step()
        self.assertTrue(torch.equal(ps[3], kept))
        self.assertGreater(engine.last["applied_length"], 0)
        # A length to take without a direction cannot be honoured.
        feed(ps, 1)
        with patch.object(bo, "_nesterov", lambda muon, p: torch.zeros_like(p)), self.assertRaises(ValueError):
            engine.step()
        # The two states must have seen the same gradients.
        feed(ps, 2)
        m.state[ps[0]]["step"] += 1
        with self.assertRaises(ValueError):
            engine.step()
        # A nonfinite gradient stops the run, at the first step through Muon and later through the update itself.
        for after in (0, 2):
            ps, a, m = pair()
            engine = bo.Bridged(a, m, "a_id_a", 0.6)
            for step in range(after):
                feed(ps, step)
                engine.step()
            feed(ps, after)
            with torch.no_grad():
                ps[0].grad.fill_(float("nan"))
            with self.assertRaises(FloatingPointError):
                engine.step()


@unittest.skipIf(torch is None, "needs pytorch")
class Runs(unittest.TestCase):
    SHORT = dict(STEPS=66, WARMUP=5, NODES=(15, 24, 33, 42, 51, 60, 66))

    def test_schedule_and_jobs(self):
        from tools.order_followup import ch_bridge as bg, ch_bridge_optim as bo, ch_spectral as sp, ch_swap as sw
        self.assertEqual((bg.STEPS, bg.WARMUP, bg.AUX, bg.NODES), (sp.STEPS, sp.WARMUP, sp.AUX, sp.NODES))
        self.assertEqual([bg.factor(i) for i in range(bg.STEPS)], [sp.factor(i) for i in range(sp.STEPS)])
        self.assertEqual((bg.RATE, bg.BLOCKS, bg.WEIGHTS, bg.SPECTRUM), (1e-4, sw.BLOCKS, sw.WEIGHTS, sw.SPECTRUM))
        self.assertEqual(bg.KAPPAS, KAPPAS)
        # AdamW once, and every changed arm at every factor.
        self.assertEqual(bg.CELLS[0], (bo.NATIVE, 1.0))
        self.assertEqual(set(bg.CELLS[1:]), {(arm, k) for arm in br.CHANGED for k in KAPPAS})
        self.assertEqual(len(bg.CELLS), 13)
        self.assertTrue(set(bg.SMOKE) <= set(bg.CELLS) and {a for a, _ in bg.SMOKE} == set(bo.ARMS))
        jobs = bg.jobs()
        self.assertEqual(len(jobs), 104)
        self.assertEqual(sum(e["block"] == "core" for e in jobs.values()), 52)
        self.assertEqual({e["seed"] for e in jobs.values() if e["block"] == "core"}, set(sp.ORDERS))
        for key, e in jobs.items():
            self.assertEqual(key, f"{bg.stem(e)}-{e['arm']}-x{bg.tag(e['kappa'])}")
            self.assertEqual(bg.tag(e["kappa"]), br.tag(e["kappa"]))
            self.assertEqual((e["rotation"], e["lr"]), (2 * ((e["seed"] - 2026122801) % 2), 1e-4))
        self.assertIn("k0-s2026122801-m0-m_id_a-x0.35", jobs)
        self.assertIn("k2-s2026122804-m1-a_diag_a-x1", jobs)
        # Every order and mirror holds the thirteen cells, so every contrast is paired. Its orders are those of part D.
        for cell in {bg.stem(e) for e in jobs.values()}:
            self.assertEqual({(e["arm"], e["kappa"]) for e in jobs.values() if bg.stem(e) == cell}, set(bg.CELLS))
        self.assertEqual({bg.stem(e) for e in jobs.values()}, {sw.stem(e) for e in sw.jobs().values()})

    def test_resume_reproduces_an_uninterrupted_run(self):
        ends = {}
        for arm, kappa in (("a_diag_a", 1.0), ("a_id_a", 0.6), ("m_diag_a", 1.7), ("m_id_a", 0.35)):
            for seconds in (0, 10 ** 9):
                with self.subTest(arm=arm, save_seconds=seconds):
                    whole, calls = self._run(arm, kappa, seconds, None)
                    resumed, again = self._run(arm, kappa, seconds, 40)
                    for x, y in zip(whole, resumed, strict=True):
                        self.assertTrue(torch.equal(x, y))
                    self.assertEqual(calls, again)
                    ends[arm] = whole
        for x, y in (("a_diag_a", "a_id_a"), ("a_diag_a", "m_diag_a"), ("a_id_a", "m_id_a"), ("m_diag_a", "m_id_a")):
            self.assertFalse(all(torch.equal(p, q) for p, q in zip(ends[x], ends[y], strict=True)))
        other, _ = self._run("m_id_a", 1.0, 10 ** 9, None)
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(ends["m_id_a"], other, strict=True)))

    def test_full_length_run_with_interrupt(self):
        whole, calls = self._run("m_diag_a", 1.0, 10 ** 9, None, short={})
        resumed, again = self._run("m_diag_a", 1.0, 10 ** 9, 400, short={})
        for x, y in zip(whole, resumed, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(calls, again)

    def test_extras_never_cost_a_run(self):
        def fail(*a, **kw):
            raise OSError("no space left")

        def broken(*a, **kw):
            raise RuntimeError("no convergence")
        self._run("m_id_a", 0.6, 10 ** 9, None, keep=True)
        self._run("m_id_a", 0.6, 10 ** 9, None, keep=True, breaks=dict(keep_weights=fail))
        self._run("m_id_a", 0.6, 10 ** 9, None, breaks=dict(spectrum=broken))

    def _run(self, arm, kappa, seconds, interrupt, short=None, keep=False, breaks=None):
        from tools.order_followup import ch_bridge as bg
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch = bg.ch
        short = self.SHORT if short is None else short
        breaks = breaks or {}
        with patch.object(sys, "path", [str(ch.probes.VT), *sys.path]):
            import train_surface as tr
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
                # Weights near 0.02, as in the real hidden matrices.
                self.hidden = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2, 3) * .02) for _ in range(224)])
                self.bias = torch.nn.Parameter(torch.randn(2))

        def load(*a, **kw):
            torch.manual_seed(1)
            models.append(Toy())
            return models[-1]

        def make(model, config):
            def adam(ps, rate):
                return torch.optim.AdamW(ps, lr=rate, betas=(.9, .95), weight_decay=0., foreach=False)
            self.assertEqual((config.microbatch_size, config.global_batch_size, config.steps), (16, 64, bg.STEPS))
            self.assertEqual(config.main_lr, dict(adamw=1e-4, muon=1e-3)[config.optimizer])
            hidden = list(model.hidden)
            main = adam(hidden, config.main_lr) if config.optimizer == "adamw" else MuonLM(hidden, lr=config.main_lr)
            return main, adam([model.bias], config.aux_lr), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, enc, batch, *args, **kwargs):
            n = sched[0].last_epoch
            self.assertEqual([s.last_epoch for s in sched], [n, n, n])
            self.assertEqual((batch, kwargs["micro"], len(opts)), ([n] * 64, 16, 2))
            if state["pending"] == n:
                state["pending"] = None
                raise InterruptedError("simulated handoff")
            rates = [o.param_groups[0]["lr"] for o in opts]
            for i, p in enumerate(net.parameters()):
                # A pull towards a point of its own for every matrix, with a part that changes from step to step.
                p.grad = p.detach().clone().add_(.1 + .05 * math.sin(n + i))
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
                        dict(target_tokens=short.get("STEPS", bg.STEPS), encoding_sha256=ch.D(encoded)))

            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(bg, "SAVE_SECONDS", seconds)
            for name, value in short.items():
                replace(bg, name, value)
            if short:
                replace(bg, "LABELS", tuple(f"step_{n}" for n in short["NODES"]))
            for name, fn in breaks.items():
                replace(bg, name, fn)
            steps, nodes = bg.STEPS, bg.NODES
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
            exp = dict(arm=arm, kappa=kappa, lr=1e-4, seed=2026122801, mirror=0, rotation=0, block="core")
            key = f"k0-s2026122801-m0-{arm}-x{bg.tag(kappa)}"
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            args = (path, path, path, {"base": {"group": "300m-adamw"}}, {"panels": {}}, key, path, "cpu", meta)
            if interrupt is not None:
                with self.assertRaises(InterruptedError):
                    bg.train(*args, keep=keep)
                # A snapshot of the last readout step exists. With frequent saves the run resumes at the failed step.
                self.assertTrue((path / "resume.pt").exists())
                saved = torch.load(path / "resume.pt", map_location="cpu", weights_only=True)["metrics"]
                self.assertEqual(len(saved), interrupt if seconds == 0 else max(n for n in nodes if n <= interrupt))
                self.assertFalse((path / bg.WEIGHTS).exists() or (path / bg.SPECTRUM).exists())
            result = bg.train(*args, keep=keep)
            for node, label in zip(bg.NODES, bg.LABELS):
                packet = ch.run.load(path / (label + ".json.gz"))
                self.assertEqual((packet["step"], packet["full"], len(packet["metrics"])), (node, node == steps, node))
                self.assertEqual(result[label]["step"], node)
                self.assertGreater(result[label]["displacement"]["norm"], 0)
                self.assertEqual(len(packet["displacement"]["by_matrix"]), 224)
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in packet["displacement"]["by_matrix"])),
                                       packet["displacement"]["norm"])
                bg.check_rates(packet["metrics"], arm)
                for i, row in enumerate(packet["metrics"]):
                    # The logged rate is AdamW's in every arm: it sets the length.
                    self.assertEqual((row["arm"], row["lr"], row["aux_lr"]), (arm, 1e-4 * bg.factor(i), bg.AUX * bg.factor(i)))
                    audit = row["audit"]
                    self.assertEqual(set(audit), {"adamw_length", "applied_length", "cosine", "length_error"})
                    # The toy matrices have six entries near 0.02, so a step of 1e-6 rounds at about 1e-3.
                    self.assertLess(audit["length_error"], 5e-3)
                    self.assertAlmostEqual(audit["applied_length"] / audit["adamw_length"], kappa, delta=5e-3 * kappa)
            norms = [result[label]["displacement"]["norm"] for label in bg.LABELS]
            self.assertTrue(0 < norms[0] < norms[-1])
            final = models[-1]
            shape = ch.run.load(path / bg.SPECTRUM)
            self.assertEqual(result["spectrum"], "spectrum" not in breaks)
            if "spectrum" in breaks:
                self.assertIn("no convergence", shape["error"])
            else:
                self.assertEqual([r["name"] for r in shape["rows"]], [f"hidden.{i}" for i in range(224)])
                for r, moved in zip(shape["rows"], ch.run.load(path / (bg.LABELS[-1] + ".json.gz"))["displacement"]["by_matrix"]):
                    self.assertAlmostEqual(r["fro"], moved, places=6)
            if not keep:
                self.assertIsNone(result["weights"])
                self.assertFalse((path / bg.WEIGHTS).exists())
            elif "keep_weights" in breaks:
                self.assertIn("no space left", result["weights"]["error"])
            else:
                self.assertEqual(result["weights"]["bytes"], (path / bg.WEIGHTS).stat().st_size)
                kept = torch.load(path / bg.WEIGHTS, map_location="cpu", weights_only=True)
                self.assertEqual(set(kept), set(final.state_dict()))
                for name, value in final.state_dict().items():
                    self.assertTrue(torch.equal(kept[name], value))
        self.assertEqual(calls.count("pairs"), 6)
        self.assertEqual(calls.count(f"step_{steps}"), 1)
        return [p.detach().clone() for p in models[-1].parameters()], sorted(calls)


@unittest.skipIf(torch is None, "needs pytorch")
class Queue(unittest.TestCase):
    def test_which_failures_count_as_an_outcome(self):
        from tools.order_followup import ch_bridge as bg
        self.assertTrue(bg.diverged(ValueError("Invalid loss or missing gradient")))
        self.assertTrue(bg.diverged(RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite, "
                                                 "so it cannot be clipped.")))
        self.assertTrue(bg.diverged(FloatingPointError("Nonfinite hidden update")))
        for other in (RuntimeError("CUDA out of memory."), ValueError("Base checkpoint mismatch"),
                      ValueError("A matrix has a length to take and no direction"),
                      ValueError("Bad learning rate or optimizer state at 3")):
            self.assertFalse(bg.diverged(other))

    def test_blocks_failed_trainings_and_faults(self):
        from tools.order_followup import ch_bridge as bg
        ch = bg.ch
        jobs = bg.jobs()
        plan = dict(jobs=jobs)
        bad = "k0-s2026122801-m1-m_id_a-x1.7"
        seen, fault = [], {}

        def train(q, t, c, training, plan, key, path, device, meta, keep=False):
            seen.append(key)
            self.assertEqual((meta["key"], meta["experiment"], keep), (key, jobs[key], False))
            if key == bad:
                raise FloatingPointError("Nonfinite hidden update")
            if key in fault:
                raise fault[key]
            return dict(ok=True)

        def order(pairs):
            return [f"k{k}-s{s}-m{m}-{a}-x{bg.tag(x)}" for k, s in pairs for m in (0, 1) for a, x in bg.CELLS]
        core, extra = ((0, 2026122801), (2, 2026122802)), ((0, 2026122803), (2, 2026122804))
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            c = Path(temp)
            stack.enter_context(patch.dict(sys.modules, {"fcntl": SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_NB=4)}))
            for obj, name, fn in ((ch.tt, "checked", lambda t: {}), (bg, "build_plan", lambda c, t: plan),
                                  (ch.run, "setup", lambda: "cpu"), (bg, "train", train),
                                  (torch.cuda, "get_device_name", lambda *a: "dummy"), (torch.cuda, "empty_cache", lambda: None)):
                stack.enter_context(patch.object(obj, name, fn))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            bg.worker(c, c, c, plan, ["core"], False)
            # One order and mirror at a time, AdamW first, and nothing of the extension.
            self.assertEqual(seen, order(core))
            for key, e in jobs.items():
                self.assertEqual((c / "runs" / key / "done.json").exists(), e["block"] == "core" and key != bad)
                self.assertEqual((c / "runs" / key / "diverged.json").exists(), key == bad)
            self.assertIn("Nonfinite", ch.run.load(c / "runs" / bad / "diverged.json")["error"])
            # Nothing is run twice, a failed training is not retried, and the extension follows the core.
            seen.clear()
            bg.worker(c, c, c, plan, ["core", "extra"], False)
            self.assertEqual(seen, order(extra))
            # A fault of the machine stops the worker and leaves the run to be taken again.
            again = "k2-s2026122804-m0-a_id_a-x0.6"
            (c / "runs" / again / "done.json").unlink()
            fault[again] = RuntimeError("CUDA out of memory.")
            seen.clear()
            with self.assertRaises(RuntimeError):
                bg.worker(c, c, c, plan, ["core", "extra"], False)
            self.assertFalse((c / "runs" / again / "diverged.json").exists() or (c / "runs" / again / "done.json").exists())
            fault.clear()
            bg.worker(c, c, c, plan, ["core", "extra"], False)
            self.assertEqual(seen, [again, again])
            self.assertTrue((c / "runs" / again / "done.json").exists())


class Reading(unittest.TestCase):
    # Displacement at factor 1 over AdamW's, for the three changed arms.
    FAR = {"a_id_a": 1.5, "m_diag_a": 1.2, "m_id_a": 2.0}
    TWO = ((0, 2026122801), (2, 2026122802))
    FOUR = (*TWO, (0, 2026122803), (2, 2026122804))

    def records(self, effect=None, slope=-6., orders=TWO, far=None, skip=(), seen=None, noise=None):
        """Every measure falls by ``slope`` per e-fold of displacement, and an arm lies ``effect[arm]`` from AdamW at equal displacement."""
        out, families = {}, np.linspace(-2., 2., 16)
        effect, far = effect or {}, dict(self.FAR, **(far or {}))
        for r, s in orders:
            for m in (0, 1):
                base = 24. * (1 + .03 * m + .01 * r)
                cells = [(br.NATIVE, 1.0, base), *((a, k, base * far[a] * k) for a in br.CHANGED for k in KAPPAS)]
                for arm, kappa, d in cells:
                    if (arm, kappa, s, m) in skip:
                        continue
                    level = 30. + slope * math.log(d / 24.) + effect.get(arm, 0.)
                    table = np.full((16, len(br.ALL)), 50.)
                    for name, sign in br.MEASURES:
                        column = level + families
                        if noise and arm in noise:
                            column = column + noise[arm] * np.where(np.arange(16) % 2, 1., -1.)
                        table[:, br.ALL.index(name)] = column if sign < 0 else 100. - column
                    table[:, br.ALL.index("Seen")] = (seen or {}).get((arm, kappa), 95.)
                    steps = dict(adamw_path=100., path=100. * kappa, factor=kappa, cosine=.5, length_error=1e-6)
                    out[f"{arm}-{kappa}-{s}-{m}"] = dict(
                        exp=dict(arm=arm, kappa=kappa, rotation=r, seed=s, mirror=m, block="core" if (r, s) in self.TWO else "extra"),
                        nodes={682: (table, .01, d)}, steps=steps, shape=None)
        return out

    def reading(self, **kw):
        orders, cells, diffs, block, inside, equal = br.analyze(self.records(**kw), 682)
        return br.verdicts(block), cells, diffs, inside, equal

    def test_factorial_contrasts(self):
        got, cells, diffs, inside, equal = self.reading(effect=dict(a_id_a=-3., m_diag_a=-1., m_id_a=-5.))
        v = got["measures"]["Rebind"]
        want = {"gate": -5., "division": (-3. + (-5. + 1.)) / 2, "momentum": (-1. + (-5. + 3.)) / 2, "interaction": -5. + 3. + 1.,
                "division|adamw momentum": -3., "division|muon momentum": -4., "momentum|divided": -1., "momentum|not divided": -2.}
        self.assertEqual(set(want), set(br.CONTRASTS))
        for c in br.CONTRASTS:
            self.assertAlmostEqual(v[c]["mean"], want[c])
        # The two main effects add up to the gate exactly.
        self.assertAlmostEqual(v["division"]["mean"] + v["momentum"]["mean"], v["gate"]["mean"])
        self.assertAlmostEqual(v["share_of_division"], .7)
        self.assertEqual(v["gate"]["resampled"], "families, one order per rotation")
        self.assertEqual(got["orders"], [2026122801, 2026122802])
        # The class of part E rises where Rebind falls, and is read with the signs reversed.
        self.assertAlmostEqual(got["measures"][br.MEASURES[2][0]]["division"]["mean"], 3.5)
        # Each arm alone, and the slope that every arm shares.
        for arm, e in (("a_id_a", -3.), ("m_diag_a", -1.), ("m_id_a", -5.)):
            self.assertAlmostEqual(br.read(diffs[f"at_adamw:{arm} - adamw"], "Rebind")["mean"], e)
            self.assertAlmostEqual(br.read(diffs[f"slope:{arm}"], "Rebind")["mean"], -6.)
            self.assertAlmostEqual(br.read(diffs[f"final:{arm}@1 - adamw"], "Rebind")["mean"], e - 6. * math.log(self.FAR[arm]))
            self.assertAlmostEqual(got["levels"][arm]["Rebind"], got["levels"][br.NATIVE]["Rebind"] + e)
        # What was interpolated: the factor at which an arm moves as far as AdamW, and how far it moves at factor 1.
        self.assertEqual(inside["m_id_a"], dict(runs=4, read=4, brackets={"0.35-0.6": 4}, outside={},
                                                factor_at_adamw_displacement=inside["m_id_a"]["factor_at_adamw_displacement"]))
        for arm, far in self.FAR.items():
            self.assertAlmostEqual(inside[arm]["factor_at_adamw_displacement"], 1 / far)
            self.assertAlmostEqual(equal[arm]["mean"], far)
            self.assertEqual(sorted(equal[arm]["by_order"]), ["2026122801", "2026122802"])
        self.assertEqual(inside["a_id_a"]["brackets"], {"0.6-1": 4})
        self.assertEqual(br.low_fit(cells), [])

    def test_words(self):
        # An interpolated difference of exactly zero is zero only up to rounding, so the null cases use the other sign.
        cases = ((dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5), "division"),
                 (dict(a_id_a=.5, m_diag_a=-4., m_id_a=-3.5), "momentum"),
                 (dict(a_id_a=-2., m_diag_a=-2., m_id_a=-4.5), "division and momentum"),
                 (dict(a_id_a=.5, m_diag_a=.5, m_id_a=.5), "no gap in these runs"),
                 (dict(a_id_a=-4., m_diag_a=-4., m_id_a=4.), "no gap in these runs"))
        for effect, word in cases:
            got, *_ = self.reading(effect=effect)
            with self.subTest(effect=effect):
                self.assertEqual([got["measures"][m]["verdict"] for m, _ in br.MEASURES], [word] * 3)
                self.assertEqual(got["low_fit"], [])
        self.assertEqual(set(br.WORDS), {"no gap in these runs", "division and momentum", "division", "momentum", "not attributed"})
        got, *_ = self.reading(effect=dict(a_id_a=-2., m_diag_a=-2., m_id_a=-6.))
        self.assertEqual(got["measures"]["Rebind"]["together"], "more than the sum")
        got, *_ = self.reading(effect=dict(a_id_a=-4., m_diag_a=-4., m_id_a=-5.))
        self.assertEqual(got["measures"]["Rebind"]["together"], "less than the sum")
        self.assertEqual(got["measures"]["Rebind"]["verdict"], "division and momentum")

    def test_a_gap_that_neither_feature_carries_alone_is_not_attributed(self):
        got, *_ = self.reading(effect=dict(a_id_a=-3., m_diag_a=-3., m_id_a=-6.), noise=dict(a_id_a=9., m_diag_a=-9.))
        v = got["measures"]["Rebind"]
        self.assertEqual(v["verdict"], "not attributed")
        self.assertTrue(v["gate"]["hi95"] < 0 and v["division"]["hi95"] > 0 and v["momentum"]["hi95"] > 0)

    def test_rule_branches_and_predictions(self):
        def r(lo, hi):
            return dict(mean=(lo + hi) / 2, lo95=lo, hi95=hi)
        down, up, zero = r(-3, -1), r(1, 3), r(-1, 1)
        self.assertEqual(br.rule(down, down, zero, -1), "division")
        self.assertEqual(br.rule(up, zero, up, +1), "momentum")
        self.assertEqual(br.rule(down, down, down, -1), "division and momentum")
        self.assertEqual(br.rule(up, down, down, +1), "not attributed")
        self.assertEqual(br.rule(zero, down, down, -1), "no gap in these runs")
        self.assertEqual(br.rule(up, down, down, -1), "no gap in these runs")
        got, *_ = self.reading(effect=dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5))
        for measure, _ in br.MEASURES:
            self.assertEqual(got["measures"][measure]["predicted"], dict(gate="supported", division="supported"))
        got, *_ = self.reading(effect=dict(a_id_a=4., m_diag_a=-.5, m_id_a=3.5))
        self.assertEqual(got["measures"]["Rebind"]["predicted"], dict(gate="contradicted", division="contradicted"))
        # The gate can hold while the division goes the other way.
        got, *_ = self.reading(effect=dict(a_id_a=.5, m_diag_a=-4., m_id_a=-3.5))
        self.assertEqual(got["measures"]["Rebind"]["predicted"], dict(gate="supported", division="contradicted"))
        got, *_ = self.reading(effect=dict(a_id_a=-3., m_diag_a=-3., m_id_a=-6.), noise=dict(a_id_a=9., m_diag_a=-9.))
        self.assertEqual(got["measures"]["Rebind"]["predicted"],
                         dict(gate="supported", division="same direction, interval includes zero"))

    def test_an_arm_that_cannot_be_brought_to_adamws_displacement(self):
        effect = dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5)
        # Muon's momentum moves five times as far: even its smallest factor ends beyond AdamW.
        got, cells, diffs, inside, equal = self.reading(effect=effect, far=dict(m_id_a=5.))
        self.assertEqual([got["measures"][m]["verdict"] for m, _ in br.MEASURES], ["not readable"] * 3)
        self.assertEqual((got["orders"], got["low_fit"]), ([], []))
        self.assertEqual(inside["m_id_a"]["outside"], {"moved farther at every factor": 4})
        self.assertEqual((inside["m_id_a"]["read"], inside["m_id_a"]["factor_at_adamw_displacement"]), (0, None))
        self.assertIsNone(br.read(diffs["at_adamw:m_id_a - adamw"], "Rebind"))
        # The other arms are still written, each on its own.
        self.assertAlmostEqual(br.read(diffs["at_adamw:a_id_a - adamw"], "Rebind")["mean"], -4.)
        self.assertAlmostEqual(equal["m_id_a"]["mean"], 5.)
        # And one that moves too little at every factor.
        got, _, _, inside, _ = self.reading(effect=effect, far=dict(m_diag_a=.5))
        self.assertEqual(got["measures"]["Rebind"]["verdict"], "not readable")
        self.assertEqual(inside["m_diag_a"]["outside"], {"moved less far at every factor": 4})

    def test_missing_runs(self):
        effect = dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5)
        # Without its factor 0.35 in one mirror, Muon's momentum cannot be read in that order.
        got, _, diffs, inside, _ = self.reading(effect=effect, skip={("m_id_a", 0.35, 2026122801, 0)})
        self.assertEqual(got["orders"], [2026122802])
        self.assertEqual(got["measures"]["Rebind"]["gate"]["resampled"], "families only")
        self.assertEqual(got["measures"]["Rebind"]["verdict"], "division")
        self.assertEqual((inside["m_id_a"]["read"], inside["m_id_a"]["runs"]), (3, 4))
        self.assertEqual(br.read(diffs["at_adamw:a_id_a - adamw"], "Rebind")["orders"], [2026122801, 2026122802])
        # A factor that the interpolation does not use may be missing.
        got, *_ = self.reading(effect=effect, skip={("m_id_a", 1.7, 2026122801, 0), ("a_id_a", 0.35, 2026122802, 1)})
        self.assertEqual(got["orders"], [2026122801, 2026122802])
        self.assertAlmostEqual(got["measures"]["Rebind"]["division"]["mean"], -4.)
        # Without the AdamW run of an order nothing of that order is read.
        got, _, diffs, _, _ = self.reading(effect=effect, skip={(br.NATIVE, 1.0, 2026122802, 1)})
        self.assertEqual(got["orders"], [2026122801])
        self.assertEqual(br.read(diffs["final:m_id_a@1 - adamw"], "Rebind")["orders"], [2026122801])

    def test_low_fit(self):
        effect = dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5)
        # AdamW's first moment without the division is read between its factors 0.6 and 1.
        got, cells, *_ = self.reading(effect=effect, seen={("a_id_a", 0.6): 70., ("a_id_a", 1.0): 70.})
        self.assertEqual([got["measures"][m]["verdict"] for m, _ in br.MEASURES], [br.LOST] * 3)
        self.assertEqual(got["low_fit"], ["a_id_a"])
        self.assertAlmostEqual(got["seen"]["a_id_a"], 70.)
        self.assertEqual(br.low_fit(cells), ["a_id_a@0.6", "a_id_a@1"])
        # The contrasts are still written next to the word.
        self.assertAlmostEqual(got["measures"]["Rebind"]["division"]["mean"], -4.)
        # A low cell that the interpolation does not use is listed and does not change the word.
        got, cells, *_ = self.reading(effect=effect, seen={("a_id_a", 0.35): 60., ("m_id_a", 1.7): 60.})
        self.assertEqual((got["measures"]["Rebind"]["verdict"], got["low_fit"]), ("division", []))
        self.assertEqual(br.low_fit(cells), ["a_id_a@0.35", "m_id_a@1.7"])
        got, *_ = self.reading(effect=effect, seen={(br.NATIVE, 1.0): 70.})
        self.assertEqual((got["measures"]["Rebind"]["verdict"], got["low_fit"]), (br.LOST, [br.NATIVE]))

    def test_bracket(self):
        points = [(30., 1.0), (10., 0.35), (18., 0.6), (50., 1.7)]
        self.assertEqual(br.bracket(points, 9.), "moved farther at every factor")
        self.assertEqual(br.bracket(points, 51.), "moved less far at every factor")
        self.assertEqual(br.bracket(points[:1], 30.), "fewer than two factors")
        lo, hi, at = br.bracket(points, 24.)
        self.assertEqual((lo, hi), (0.6, 1.0))
        self.assertAlmostEqual(math.log(at / 0.6) / math.log(1.0 / 0.6), math.log(24. / 18.) / math.log(30. / 18.))
        self.assertEqual(br.bracket(points, 10.)[:2], (0.35, 0.6))
        self.assertAlmostEqual(br.bracket(points, 10.)[2], 0.35)
        self.assertAlmostEqual(br.bracket(points, 50.)[2], 1.7)
        # A displacement that does not grow with the factor is ordered by displacement, as the interpolation orders it.
        self.assertEqual(br.bracket([(10., 0.6), (12., 0.35), (30., 1.0)], 11.)[:2], (0.6, 0.35))

    def test_orders_of_the_registered_reading(self):
        jobs = {f"{a}-{k}-{s}-{m}": dict(arm=a, kappa=k, rotation=r, seed=s, mirror=m, block="core" if (r, s) in self.TWO else "extra")
                for r, s in self.FOUR for m in (0, 1) for a, k in ((br.NATIVE, 1.0), *((a, k) for a in br.CHANGED for k in KAPPAS))}
        plan = dict(jobs=jobs)
        self.assertEqual(len(jobs), 104)
        self.assertEqual(br.choose(plan, []), ("four orders", sorted(self.FOUR)))
        effect = dict(a_id_a=-4., m_diag_a=.5, m_id_a=-3.5)
        got, *_ = self.reading(effect=effect, orders=self.FOUR)
        self.assertEqual(got["orders"], [2026122801, 2026122803, 2026122802, 2026122804])
        self.assertEqual(got["measures"]["Rebind"]["gate"]["resampled"], "families and orders")
        self.assertEqual(got["measures"]["Rebind"]["verdict"], "division")
        # One extension run pending: the core is read, and the finished extension order is not mixed in.
        self.assertEqual(br.choose(plan, ["m_id_a-0.6-2026122803-1"]), ("core", sorted(self.TWO)))
        # One core run pending: provisional, on the orders that are whole.
        self.assertEqual(br.choose(plan, ["a_id_a-1.0-2026122802-0"]),
                         ("provisional", [(0, 2026122801), (0, 2026122803), (2, 2026122804)]))

    def test_lengths(self):
        records = self.records()
        taken, off = br.lengths(records)
        self.assertEqual((len(taken), off), (13, []))
        cell = taken["m_id_a@0.35"]
        self.assertEqual((cell["runs"], cell["stable_rank"]), (4, None))
        self.assertAlmostEqual(cell["factor"], 0.35)
        self.assertAlmostEqual(cell["straightness"], cell["displacement"] / 35.)
        # Rounding of one small matrix at one update is shown and not flagged. One run whose sum is off flags its cell.
        records["a_id_a-0.6-2026122801-0"]["steps"]["length_error"] = .01
        records["m_id_a-1.0-2026122802-1"]["steps"]["factor"] = 1.002
        for r in records.values():
            if (r["exp"]["arm"], r["exp"]["kappa"]) == ("m_diag_a", 1.7):
                r["steps"]["factor"] = 1.7005
                r["shape"] = dict(stable_rank=.25, entropy_rank=.5, top_share=.1)
        taken, off = br.lengths(records)
        self.assertEqual(off, ["m_id_a@1"])
        self.assertEqual(taken["a_id_a@0.6"]["length_error"], .01)
        self.assertAlmostEqual(taken["m_id_a@1"]["factor_error"], .002)
        self.assertAlmostEqual(taken["m_diag_a@1.7"]["factor_error"], .0005 / 1.7)
        self.assertAlmostEqual(taken["m_diag_a@1.7"]["stable_rank"], .25)


if __name__ == "__main__":
    unittest.main()
