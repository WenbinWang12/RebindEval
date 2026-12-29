"""CPU checks of the direction-by-length policies, the run loop with its resume, and the registered reading."""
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

from tools.order_followup import ch_followup as fu, ch_forms as forms, ch_swap_report as wr
from tools.order_followup import test_ch_followup as base
from tools.order_followup.test_ch_forms import widen

try:
    import torch
except ImportError:
    torch = None

SHAPES = ((12, 12), (6, 20), (20, 6), (3, 4))


def pair(lr_a=1e-4, lr_m=1e-3):
    """The same matrices under a native AdamW and a native Muon, as the trainer builds them."""
    from tools.e4f_code.vartrace.reuse.optim import MuonLM
    g = torch.Generator().manual_seed(7)
    ps = [torch.nn.Parameter(torch.randn(s, generator=g) * .05) for s in SHAPES]
    a = torch.optim.AdamW(ps, lr=lr_a, betas=(.9, .95), eps=1e-8, weight_decay=0., foreach=False)
    return ps, a, MuonLM(ps, lr=lr_m)


def grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator=g) * 10. ** (step % 3 - 1) for s in SHAPES]


def feed(ps, step):
    for p, x in zip(ps, grads(step), strict=True):
        p.grad = x.clone()


def cosine(x, y):
    return float((x * y).sum() / (x.norm() * y.norm()))


def apart(x, y):
    """Size of the difference of two displacements relative to the second."""
    return float((x - y).norm() / y.norm())


@unittest.skipIf(torch is None, "needs pytorch")
class Policies(unittest.TestCase):
    def test_native_arms_are_the_native_optimizers(self):
        from tools.order_followup.ch_optim import Shadow
        from tools.order_followup.ch_swap_optim import Crossed
        for arm in ("adamw", "muon"):
            ps, a, m = pair()
            engine = Crossed(a, m, arm)
            qs, b, n = pair()
            plain = b if arm == "adamw" else n
            rs, c, o = pair()
            shadow = Shadow(c, o, arm)
            for step in range(7):
                for x in (ps, qs, rs):
                    feed(x, step)
                engine.step()
                plain.step()
                shadow.step()
                for p, q, r in zip(ps, qs, rs, strict=True):
                    self.assertTrue(torch.equal(p, q))
                    self.assertTrue(torch.equal(p, r))
                own = engine.last["adamw_length" if arm == "adamw" else "muon_length"]
                self.assertAlmostEqual(engine.last["applied_length"], own, places=12)
                self.assertEqual(engine.last["length_error"], 0. if arm == "muon" else engine.last["length_error"])
            # The state of the optimizer that does not move the weights follows the same gradients.
            self.assertEqual(int(a.state[ps[0]]["step"]), 7)
            self.assertEqual(int(m.state[ps[0]]["step"]), 7)
            self.assertTrue(torch.equal(m.state[ps[0]]["momentum_buffer"], o.state[rs[0]]["momentum_buffer"]))
            self.assertIs(engine.param_groups, (a if arm == "adamw" else m).param_groups)

    def test_crossed_arms_take_one_direction_at_the_other_length(self):
        from tools.order_followup.ch_swap_optim import Crossed
        for arm, source in (("adir_mlen", "a"), ("mdir_alen", "m")):
            ps, a, m = pair()
            engine = Crossed(a, m, arm)
            # Two references that see the same gradients and are put on the weights of the run before each step.
            qs, b, _ = pair()
            rs, _, n = pair()
            for step in range(7):
                before = [p.detach().clone() for p in ps]
                with torch.no_grad():
                    for p, q, r in zip(ps, qs, rs, strict=True):
                        q.copy_(p)
                        r.copy_(p)
                for x in (ps, qs, rs):
                    feed(x, step)
                engine.step()
                b.step()
                n.step()
                total = dict(a=0., m=0., moved=0.)
                for p, w, q, r in zip(ps, before, qs, rs, strict=True):
                    da, dm, d = w - q.detach(), w - r.detach(), w - p.detach()
                    direction, length = (da, dm) if source == "a" else (dm, da)
                    # A weight near 0.05 moves by about 1e-4, so its realized movement rounds at about 1e-5.
                    self.assertGreater(cosine(d, direction), 1 - 1e-6)
                    self.assertAlmostEqual(float(d.norm()) / float(length.norm()), 1., delta=1e-4)
                    self.assertLess(cosine(d, length), 1 - 1e-3)
                    for k, v in (("a", da), ("m", dm), ("moved", d)):
                        total[k] += float(v.norm()) ** 2
                last = engine.last
                for k, v in (("adamw_length", "a"), ("muon_length", "m"), ("applied_length", "moved")):
                    self.assertAlmostEqual(last[k] / math.sqrt(total[v]), 1., delta=1e-6)
                self.assertLess(last["length_error"], 1e-4)
                self.assertTrue(-1 <= last["cosine"] <= 1 and 0 < last["ratio_min"] <= last["ratio_max"])
                ratios = [float((w - r.detach()).norm() / (w - q.detach()).norm()) for w, q, r in zip(before, qs, rs)]
                self.assertAlmostEqual(last["ratio_min"], min(ratios), delta=1e-4 * min(ratios))
                self.assertAlmostEqual(last["ratio_max"], max(ratios), delta=1e-4 * max(ratios))
                typical = math.exp(sum(abs(math.log(x)) for x in ratios) / len(ratios))
                self.assertAlmostEqual(last["ratio_typical"], typical, delta=1e-4 * typical)
                self.assertGreaterEqual(last["ratio_typical"], 1.)
            self.assertIs(engine.param_groups, (m if source == "a" else a).param_groups)

    def test_crossed_arms_are_the_registered_one_step_candidates(self):
        """One crossed step from a native history equals the matching candidate of ch_optim.Shadow."""
        from tools.order_followup.ch_optim import Shadow
        from tools.order_followup.ch_swap_optim import ARMS, Crossed
        keys = {"adamw": "a_diag_a", "muon": "m_ns_m", "adir_mlen": "a_diag_m", "mdir_alen": "m_ns_a"}
        for parent in ("adamw", "muon"):
            rs, c, o = pair()
            shadow = Shadow(c, o, parent)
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
                engine = Crossed(a, m, parent)
                for step in range(5):
                    feed(ps, step)
                    engine.step()
                engine.arm = arm
                feed(ps, 5)
                engine.step()
                for p, w, x in zip(ps, start, want[keys[arm]], strict=True):
                    if arm in ("adamw", "muon"):
                        self.assertTrue(torch.equal(p, x))
                    else:
                        # The candidate is built from the optimizer state, this one from the realized movement.
                        self.assertLess(apart(p - w, x - w), 1e-3)
                        self.assertGreater(cosine(p - w, x - w), 1 - 1e-6)

    def test_the_rate_of_the_direction_cancels(self):
        from tools.order_followup.ch_swap_optim import Crossed
        for arm, other in (("adir_mlen", dict(lr_a=7e-4)), ("mdir_alen", dict(lr_m=2e-4))):
            runs = []
            for rates in ({}, other):
                ps, a, m = pair(**rates)
                engine = Crossed(a, m, arm)
                start = [p.detach().clone() for p in ps]
                for step in range(4):
                    feed(ps, step)
                    engine.step()
                runs.append([p.detach() - w for p, w in zip(ps, start, strict=True)])
            for x, y in zip(*runs, strict=True):
                self.assertLess(apart(x, y), 1e-3)

    def test_guards(self):
        from tools.order_followup.ch_swap_optim import ARMS, Crossed
        self.assertEqual(tuple(ARMS), wr.ARMS)
        ps, a, m = pair()
        with self.assertRaises(ValueError):
            Crossed(a, m, "no_ns")
        engine = Crossed(a, m, "mdir_alen")
        with self.assertRaises(ValueError):
            engine.step()
        # A matrix whose gradient is zero from the start moves under neither rule, and that is no error.
        feed(ps, 0)
        ps[3].grad.zero_()
        kept = ps[3].detach().clone()
        engine.step()
        self.assertTrue(torch.equal(ps[3], kept))
        self.assertGreater(engine.last["applied_length"], 0)
        # A length to take without a direction cannot be honoured.
        feed(ps, 1)
        with patch.object(m, "step", lambda: None), self.assertRaises(ValueError):
            engine.step()
        # The frozen Muon refuses a nonfinite gradient, so the crossed step does too.
        feed(ps, 2)
        with torch.no_grad():
            ps[0].grad.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            engine.step()


@unittest.skipIf(torch is None, "needs pytorch")
class Runs(unittest.TestCase):
    SHORT = dict(STEPS=66, WARMUP=5, NODES=(15, 24, 33, 42, 51, 60, 66))

    def test_schedule_and_jobs(self):
        from tools.order_followup import ch_spectral as sp, ch_swap as sw
        self.assertEqual((sw.STEPS, sw.WARMUP, sw.AUX, sw.NODES), (sp.STEPS, sp.WARMUP, sp.AUX, sp.NODES))
        self.assertEqual([sw.factor(i) for i in range(sw.STEPS)], [sp.factor(i) for i in range(sp.STEPS)])
        self.assertEqual(sw.RATE, {"a": 1e-4, "m": 1e-3})
        jobs = sw.jobs()
        self.assertEqual(len(jobs), 32)
        self.assertEqual(sum(e["block"] == "core" for e in jobs.values()), 16)
        self.assertEqual({e["seed"] for e in jobs.values() if e["block"] == "core"}, set(sp.ORDERS))
        for key, e in jobs.items():
            self.assertEqual(key, f"{sw.stem(e)}-{e['arm']}")
            self.assertEqual(e["rotation"], 2 * ((e["seed"] - 2026122801) % 2))
        # Every order and mirror holds the four arms, so every contrast is paired.
        for cell in {sw.stem(e) for e in jobs.values()}:
            self.assertEqual({e["arm"] for e in jobs.values() if sw.stem(e) == cell}, set(sw.ARMS))

    def test_resume_reproduces_an_uninterrupted_run(self):
        ends = {}
        for arm in ("adamw", "muon", "adir_mlen", "mdir_alen"):
            for seconds in (0, 10 ** 9):
                with self.subTest(arm=arm, save_seconds=seconds):
                    whole, calls = self._run(arm, seconds, None)
                    resumed, again = self._run(arm, seconds, 40)
                    for x, y in zip(whole, resumed, strict=True):
                        self.assertTrue(torch.equal(x, y))
                    self.assertEqual(calls, again)
                    ends[arm] = whole
        for x, y in (("adamw", "muon"), ("adamw", "adir_mlen"), ("muon", "mdir_alen"), ("adir_mlen", "mdir_alen")):
            self.assertFalse(all(torch.equal(p, q) for p, q in zip(ends[x], ends[y], strict=True)))

    def test_full_length_run_with_interrupt(self):
        whole, calls = self._run("adir_mlen", 10 ** 9, None, short={})
        resumed, again = self._run("adir_mlen", 10 ** 9, 400, short={})
        for x, y in zip(whole, resumed, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(calls, again)

    def test_extras_never_cost_a_run(self):
        def fail(*a, **kw):
            raise OSError("no space left")

        def broken(*a, **kw):
            raise RuntimeError("no convergence")
        self._run("mdir_alen", 10 ** 9, None, keep=False)
        self._run("mdir_alen", 10 ** 9, None, breaks=dict(keep_weights=fail))
        self._run("mdir_alen", 10 ** 9, None, breaks=dict(spectrum=broken))

    def _run(self, arm, seconds, interrupt, short=None, keep=True, breaks=None):
        from tools.order_followup import ch_swap as sw
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch = sw.ch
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
                # Weights near 0.02, as in the real hidden matrices: a movement of 1e-5 then rounds at about 1e-4.
                self.hidden = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2, 3) * .02) for _ in range(224)])
                self.bias = torch.nn.Parameter(torch.randn(2))

        def load(*a, **kw):
            torch.manual_seed(1)
            models.append(Toy())
            return models[-1]

        def make(model, config):
            def adam(ps, rate):
                return torch.optim.AdamW(ps, lr=rate, betas=(.9, .95), weight_decay=0., foreach=False)
            self.assertEqual((config.microbatch_size, config.global_batch_size, config.steps), (16, 64, sw.STEPS))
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
                        dict(target_tokens=short.get("STEPS", sw.STEPS), encoding_sha256=ch.D(encoded)))

            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(sw, "SAVE_SECONDS", seconds)
            for name, value in short.items():
                replace(sw, name, value)
            if short:
                replace(sw, "LABELS", tuple(f"step_{n}" for n in short["NODES"]))
            for name, fn in breaks.items():
                replace(sw, name, fn)
            steps, nodes = sw.STEPS, sw.NODES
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
            exp = dict(arm=arm, seed=2026122801, mirror=0, rotation=0, block="core")
            key = f"k0-s2026122801-m0-{arm}"
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            args = (path, path, path, {"base": {"group": "300m-adamw"}}, {"panels": {}}, key, path, "cpu", meta)
            if interrupt is not None:
                with self.assertRaises(InterruptedError):
                    sw.train(*args, keep=keep)
                # A snapshot of the last readout step exists. With frequent saves the run resumes at the failed step.
                self.assertTrue((path / "resume.pt").exists())
                saved = torch.load(path / "resume.pt", map_location="cpu", weights_only=True)["metrics"]
                self.assertEqual(len(saved), interrupt if seconds == 0 else max(n for n in nodes if n <= interrupt))
                self.assertFalse((path / sw.WEIGHTS).exists() or (path / sw.SPECTRUM).exists())
            result = sw.train(*args, keep=keep)
            rate = dict(adamw=1e-4, muon=1e-3, adir_mlen=1e-3, mdir_alen=1e-4)[arm]
            for node, label in zip(sw.NODES, sw.LABELS):
                packet = ch.run.load(path / (label + ".json.gz"))
                self.assertEqual((packet["step"], packet["full"], len(packet["metrics"])), (node, node == steps, node))
                self.assertEqual(result[label]["step"], node)
                self.assertGreater(result[label]["displacement"]["norm"], 0)
                self.assertEqual(len(packet["displacement"]["by_matrix"]), 224)
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in packet["displacement"]["by_matrix"])),
                                       packet["displacement"]["norm"])
                sw.check_rates(packet["metrics"], arm)
                for i, row in enumerate(packet["metrics"]):
                    self.assertEqual(row["lr"], rate * sw.factor(i))
                    self.assertEqual(set(row["audit"]), set(wr.MEANS + wr.EXTREMES))
                    self.assertLess(row["audit"]["length_error"], 1e-3)
                    self.assertGreater(min(row["audit"][k] for k in ("adamw_length", "muon_length", "applied_length")), 0)
            # The toy weights settle near their optimum, so the distance from the start need not keep growing.
            norms = [result[label]["displacement"]["norm"] for label in sw.LABELS]
            self.assertTrue(0 < norms[0] < norms[-1])
            final = models[-1]
            shape = ch.run.load(path / sw.SPECTRUM)
            self.assertEqual(result["spectrum"], "spectrum" not in breaks)
            if "spectrum" in breaks:
                self.assertIn("no convergence", shape["error"])
            else:
                self.assertEqual([r["name"] for r in shape["rows"]], [f"hidden.{i}" for i in range(224)])
                for r, moved in zip(shape["rows"], ch.run.load(path / (sw.LABELS[-1] + ".json.gz"))["displacement"]["by_matrix"]):
                    self.assertAlmostEqual(r["fro"], moved, places=6)
                    self.assertTrue(1 - 1e-9 <= r["stable_rank"] <= 2 + 1e-9 and 1 - 1e-9 <= r["entropy_rank"] <= 2 + 1e-9)
                    self.assertLessEqual(r["top"], r["fro"] + 1e-12)
            if not keep:
                self.assertIsNone(result["weights"])
                self.assertFalse((path / sw.WEIGHTS).exists())
            elif "keep_weights" in breaks:
                self.assertIn("no space left", result["weights"]["error"])
            else:
                self.assertEqual(result["weights"]["sha256"], sw.file_sha(path / sw.WEIGHTS))
                self.assertEqual(result["weights"]["bytes"], (path / sw.WEIGHTS).stat().st_size)
                kept = torch.load(path / sw.WEIGHTS, map_location="cpu", weights_only=True)
                self.assertEqual(set(kept), set(final.state_dict()))
                for name, value in final.state_dict().items():
                    self.assertTrue(torch.equal(kept[name], value))
        self.assertEqual(calls.count("pairs"), 6)
        self.assertEqual(calls.count(f"step_{steps}"), 1)
        return [p.detach().clone() for p in models[-1].parameters()], sorted(calls)


class Reading(unittest.TestCase):
    NODES = (155, 248, 341, 434, 527, 620, 682)

    def records(self, effect, orders=((0, 1), (2, 2)), noise=None, skip=(), seen=None, flat=False):
        """Every arm shifted by ``effect[arm]`` on every registered measure. Class columns mirror Rebind.

        The measures grow in proportion to the step, or stay at their last value with ``flat``.
        """
        out = {}
        for r, s in orders:
            for m in (0, 1):
                start = 50 + base.wiggle(s, m, size=2.)
                for i, arm in enumerate(wr.ARMS):
                    if (arm, s, m) in skip:
                        continue
                    final = start + effect.get(arm, 0.) + base.wiggle(s, m, i, size=.1)
                    if noise and arm in noise:
                        final = final + noise[arm] * np.where(np.arange(16) % 2, 1., -1.)[:, None]
                    final[:, fu.KEYS.index("Seen")] = (seen or {}).get(arm, 95.)
                    # Training loss falls to 0.01 near steps 235, 313, 391 and 469, one arm after the other.
                    nodes = {n: (widen(final * (1. if flat else n / 682)), .5 * math.exp(-n / (60. + 20 * i)),
                                 10. * (i + 1) * n / 682) for n in self.NODES}
                    out[f"k{r}-s{s}-m{m}-{arm}"] = dict(exp=dict(arm=arm, rotation=r, seed=s, mirror=m, block="core"),
                                                        nodes=nodes)
        return out

    def verdict(self, effect, **kw):
        orders, readings = wr.analyze(self.records(effect, **kw), 682)
        return wr.verdicts(readings)

    def test_factorial_contrasts(self):
        effect = dict(muon=-9., adir_mlen=-2., mdir_alen=-4.)
        orders, readings = wr.analyze(self.records(effect), 682)
        self.assertEqual(orders, [(0, 1), (2, 2)])
        block = readings["final"]
        got = {c: wr.read(block, c, "Rebind")["mean"] for c in wr.CONTRASTS}
        want = {"native": -9., "direction": (-9 + 2 - 4) / 2, "length": (-9 + 4 - 2) / 2, "interaction": -9 + 2 + 4,
                "direction|adamw length": -4., "direction|muon length": -7., "length|adamw direction": -2.,
                "length|muon direction": -5.}
        for c in wr.CONTRASTS:
            self.assertAlmostEqual(got[c], want[c], delta=.3)
        # The two main effects add up to the native gap exactly.
        self.assertAlmostEqual(got["direction"] + got["length"], got["native"])
        # The class column mirrors Rebind.
        self.assertAlmostEqual(wr.read(block, "direction", forms.PRIMARY)["mean"], -got["direction"])
        self.assertEqual(wr.read(block, "native", "Rebind")["resampled"], "families, one order per rotation")

    def test_words(self):
        cases = ((dict(muon=-6., mdir_alen=-6.), "direction", "interval includes zero"),
                 (dict(muon=-6., adir_mlen=-6.), "length", "interval includes zero"),
                 (dict(muon=-6., adir_mlen=-3., mdir_alen=-3.), "direction and length", "interval includes zero"),
                 (dict(muon=-6.), "direction and length", "more than the sum"),
                 (dict(muon=-6., adir_mlen=-6., mdir_alen=-6.), "direction and length", "less than the sum"),
                 ({}, "no native gap in these runs", "interval includes zero"),
                 (dict(muon=+6., mdir_alen=+6.), "no native gap in these runs", "interval includes zero"))
        for effect, word, joint in cases:
            got = self.verdict(effect)["final"]
            for measure, _ in wr.MEASURES:
                with self.subTest(effect=effect, measure=measure):
                    self.assertEqual(got["measures"][measure]["verdict"], word)
                    self.assertEqual(got["measures"][measure]["together"], joint)
            self.assertEqual(got["low_fit"], [])
        share = self.verdict(dict(muon=-6., adir_mlen=-1.5, mdir_alen=-4.5))["final"]["measures"]["Rebind"]
        self.assertAlmostEqual(share["share_of_direction"], .75, delta=.05)

    def test_a_gap_that_neither_property_carries_alone_is_not_attributed(self):
        got = self.verdict(dict(muon=-6., adir_mlen=-3., mdir_alen=-3.), noise=dict(adir_mlen=9., mdir_alen=-9.))["final"]
        v = got["measures"]["Rebind"]
        self.assertEqual(v["verdict"], "not attributed")
        self.assertTrue(v["native"]["hi95"] < 0 and v["direction"]["hi95"] > 0 and v["length"]["hi95"] > 0)

    def test_rule_branches(self):
        def r(lo, hi):
            return dict(mean=(lo + hi) / 2, lo95=lo, hi95=hi)
        down, up, zero = r(-3, -1), r(1, 3), r(-1, 1)
        self.assertEqual(wr.rule(down, down, zero, -1), "direction")
        self.assertEqual(wr.rule(up, zero, up, +1), "length")
        self.assertEqual(wr.rule(up, down, down, +1), "not attributed")
        self.assertEqual(wr.rule(zero, down, down, -1), "no native gap in these runs")
        self.assertEqual(wr.rule(up, down, down, -1), "no native gap in these runs")
        self.assertEqual(wr.together(up, +1), "more than the sum")
        self.assertEqual(wr.together(up, -1), "less than the sum")
        self.assertEqual(wr.together(zero, -1), "interval includes zero")

    def test_equal_fit_and_low_fit(self):
        got = self.verdict(dict(muon=-6., mdir_alen=-6.), seen=dict(adir_mlen=70.), flat=True)
        self.assertEqual(got["final"]["low_fit"], ["adir_mlen"])
        # Every arm crosses the loss threshold between two readouts, so the second reading exists.
        self.assertEqual(got["equal_fit"]["orders"], [1, 2])
        for measure, _ in wr.MEASURES:
            self.assertEqual(got["equal_fit"]["measures"][measure]["verdict"], "direction")
        self.assertEqual(wr.fit_dependent(got), {m: False for m, _ in wr.MEASURES})
        # With measures that grow with the step, each arm is read at its own crossing: step tau * ln 50.
        got = self.verdict(dict(muon=-6., mdir_alen=-6.))
        self.assertEqual(got["final"]["measures"]["Rebind"]["verdict"], "direction")
        at = {arm: (60 + 20 * i) * math.log(50) / 682 for i, arm in enumerate(wr.ARMS)}
        v = got["equal_fit"]["measures"]["Rebind"]
        self.assertAlmostEqual(v["native"]["mean"], 44 * at["muon"] - 50 * at["adamw"], delta=.2)
        self.assertAlmostEqual(v["length|adamw direction"]["mean"], 50 * (at["adir_mlen"] - at["adamw"]), delta=.2)
        self.assertEqual(v["verdict"], "no native gap in these runs")
        self.assertTrue(wr.fit_dependent(got)["Rebind"])
        self.assertIsNone(wr.fit_dependent(dict(got, equal_fit=None)))
        late = self.records(dict(muon=-6.), flat=True)
        for r in late.values():
            if r["exp"]["arm"] == "adamw" and r["exp"]["seed"] == 1:
                r["nodes"] = {n: (t, 1., d) for n, (t, _, d) in r["nodes"].items()}
        readings = wr.analyze(late, 682)[1]
        self.assertEqual(readings["equal_fit"]["orders"], [(2, 2)])
        self.assertEqual(wr.read(readings["equal_fit"], "native", "Rebind")["resampled"], "families only")
        for r in late.values():
            r["nodes"] = {n: (t, 1., d) for n, (t, _, d) in r["nodes"].items()}
        self.assertIsNone(wr.analyze(late, 682)[1]["equal_fit"])

    def test_orders_of_the_registered_reading(self):
        four = ((0, 1), (2, 2), (0, 3), (2, 4))
        jobs = {f"k{r}-s{s}-m{m}-{a}": dict(arm=a, rotation=r, seed=s, mirror=m, block="core" if s < 3 else "extra")
                for r, s in four for m in (0, 1) for a in wr.ARMS}
        plan = dict(jobs=jobs)
        records = self.records(dict(muon=-6., mdir_alen=-6.), orders=four)
        self.assertEqual(wr.choose(plan, records, []), ("four orders", sorted(four), sorted(four)))
        orders, readings = wr.analyze(records, 682)
        self.assertEqual(wr.read(readings["final"], "native", "Rebind")["resampled"], "families and orders")
        # One extension run missing: the core is read, and the finished extension order is not mixed in.
        gone = "k0-s3-m1-muon"
        some = {k: v for k, v in records.items() if k != gone}
        basis, use, complete = wr.choose(plan, some, [gone])
        self.assertEqual((basis, use, complete), ("core", [(0, 1), (2, 2)], [(0, 1), (2, 2), (2, 4)]))
        # One core run missing: provisional, on the orders that are whole.
        gone = "k2-s2-m0-adir_mlen"
        some = {k: v for k, v in records.items() if k != gone}
        self.assertEqual(wr.choose(plan, some, [gone])[:2], ("provisional", [(0, 1), (0, 3), (2, 4)]))
        kept = {k: r for k, r in some.items() if (r["exp"]["rotation"], r["exp"]["seed"]) in wr.choose(plan, some, [gone])[1]}
        self.assertEqual(wr.read(wr.analyze(kept, 682)[1]["final"], "native", "Rebind")["resampled"], "families only")
        # An order with a missing arm is never read, whatever is passed in.
        self.assertEqual(wr.analyze(some, 682)[1]["final"]["orders"], [(0, 1), (0, 3), (2, 4)])

    def test_predictions_and_varied_factors(self):
        got = self.verdict(dict(muon=-6., mdir_alen=-6.))["final"]["measures"]
        for measure, _ in wr.MEASURES:
            self.assertEqual(got[measure]["predicted"], dict(native="supported", direction="supported"))
        got = self.verdict(dict(muon=+6., adir_mlen=+6.))["final"]["measures"]["Rebind"]["predicted"]
        self.assertEqual(got["native"], "contradicted")
        self.assertIn("interval includes zero", got["direction"])

        def records(cosine, typical):
            return {a: dict(exp=dict(arm=a), steps=dict(cosine=cosine.get(a, .3), adamw_length=2., muon_length=6.,
                                                        ratio_typical=typical.get(a, 3.))) for a in wr.ARMS}
        got = wr.varied(records({}, {}))
        self.assertEqual((got["direction"], got["length"]), (True, True))
        self.assertAlmostEqual(got["by_arm"]["muon"]["total_ratio"], 3.)
        self.assertEqual(wr.varied(records(dict(muon=.95), {}))["direction"], False)
        # The total lengths may differ while the lengths of a typical matrix do not, and the other way round.
        for typical, word in ((1.2, False), (1.25, False), (1.3, True), (4., True)):
            self.assertEqual(wr.varied(records({}, dict(adir_mlen=typical)))["length"], word)

    def test_rerun(self):
        records = self.records(dict(muon=-6.))
        others = {}
        for key, r in records.items():
            e = r["exp"]
            if e["arm"] in ("adamw", "muon"):
                lr = 1e-4 if e["arm"] == "adamw" else 1e-3
                shift = 2. if e["mirror"] else -2.
                others[key] = dict(exp=dict(e, lr=lr), nodes={682: (r["nodes"][682][0] - shift, 0., 0.)})
                others[key + "-low"] = dict(exp=dict(e, lr=3e-4), nodes={682: (r["nodes"][682][0] + 50., 0., 0.)})
        got = wr.rerun(records, others, 682)
        self.assertEqual(got["pairs"], 8)
        spread = got["spread"]["Rebind"]
        self.assertAlmostEqual(spread["mean"], 0.)
        self.assertAlmostEqual(spread["largest"], 2.)
        self.assertAlmostEqual(spread["sd_of_one_run"], math.sqrt(2.))
        self.assertIsNone(wr.rerun(records, {}, 682))


if __name__ == "__main__":
    unittest.main()
