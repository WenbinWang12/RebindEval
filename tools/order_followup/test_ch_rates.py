"""CPU checks of the rate ladder: the run loop with its resume, the queue, and the pre-specified reading."""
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

from tools.order_followup import ch_rates_report as rr

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs pytorch")
class Runs(unittest.TestCase):
    SHORT = dict(STEPS=66, WARMUP=5, NODES=(15, 24, 33, 42, 51, 60, 66))

    def test_schedule_and_jobs(self):
        from tools.order_followup import ch_rates as rt, ch_spectral as sp, ch_swap as sw
        self.assertEqual((rt.STEPS, rt.WARMUP, rt.AUX, rt.NODES, rt.ORDERS), (sp.STEPS, sp.WARMUP, sp.AUX, sp.NODES, sp.ORDERS))
        self.assertEqual([rt.factor(i) for i in range(rt.STEPS)], [sp.factor(i) for i in range(sp.STEPS)])
        self.assertEqual((rt.WEIGHTS, rt.SPECTRUM), (sw.WEIGHTS, sw.SPECTRUM))
        jobs = rt.jobs()
        self.assertEqual(len(jobs), 20)
        self.assertEqual(set(rt.CELLS), {("adamw", r) for r in rr.ADAMW} | {("muon", r) for r in rr.MUON})
        for key, e in jobs.items():
            self.assertEqual(key, f"{rt.stem(e)}-{e['arm']}-lr{rt.TAG[e['lr']]}")
            self.assertEqual(rt.TAG[e["lr"]], rr.tag(e["lr"]))
            self.assertEqual(e["rotation"], 2 * ((e["seed"] - 2026122801) % 2))
        # The cells shared with part C carry its keys, and every order and mirror holds all five cells.
        self.assertEqual({k for k, e in jobs.items() if (e["arm"], e["lr"]) in (("adamw", 1e-4), ("muon", 1e-3), ("muon", 5e-4))},
                         {k for k, e in sp.jobs().items() if (e["arm"], e["lr"]) in (("adamw", 1e-4), ("muon", 1e-3), ("muon", 5e-4))})
        for cell in {rt.stem(e) for e in jobs.values()}:
            self.assertEqual({(e["arm"], e["lr"]) for e in jobs.values() if rt.stem(e) == cell}, set(rt.CELLS))
        self.assertTrue(set(rt.SMOKE) <= set(rt.CELLS))

    def test_resume_reproduces_an_uninterrupted_run(self):
        ends = {}
        for cell in (("adamw", 2e-4), ("muon", 5e-4)):
            for seconds in (0, 10 ** 9):
                with self.subTest(cell=cell, save_seconds=seconds):
                    whole, calls = self._run(cell, seconds, None)
                    resumed, again = self._run(cell, seconds, 40)
                    for x, y in zip(whole, resumed, strict=True):
                        self.assertTrue(torch.equal(x, y))
                    self.assertEqual(calls, again)
                    ends[cell] = whole
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(*ends.values(), strict=True)))
        other, _ = self._run(("adamw", 3e-4), 10 ** 9, None)
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(ends["adamw", 2e-4], other, strict=True)))

    def test_full_length_run_with_interrupt(self):
        whole, calls = self._run(("adamw", 3e-4), 10 ** 9, None, short={})
        resumed, again = self._run(("adamw", 3e-4), 10 ** 9, 400, short={})
        for x, y in zip(whole, resumed, strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(calls, again)

    def test_extras_never_cost_a_run(self):
        def fail(*a, **kw):
            raise OSError("no space left")

        def broken(*a, **kw):
            raise RuntimeError("no convergence")
        self._run(("muon", 1e-3), 10 ** 9, None, keep=False)
        self._run(("muon", 1e-3), 10 ** 9, None, breaks=dict(keep_weights=fail))
        self._run(("adamw", 1e-4), 10 ** 9, None, breaks=dict(spectrum=broken))

    def _run(self, cell, seconds, interrupt, short=None, keep=True, breaks=None):
        from tools.order_followup import ch_rates as rt
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch = rt.ch
        arm, lr = cell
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
                self.hidden = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2, 3) * .02) for _ in range(224)])
                self.bias = torch.nn.Parameter(torch.randn(2))

        def load(*a, **kw):
            torch.manual_seed(1)
            models.append(Toy())
            return models[-1]

        def make(model, config):
            def adam(ps, rate):
                return torch.optim.AdamW(ps, lr=rate, betas=(.9, .95), weight_decay=0., foreach=False)
            self.assertEqual((config.microbatch_size, config.global_batch_size, config.steps), (16, 64, rt.STEPS))
            self.assertEqual((config.optimizer, config.main_lr, config.aux_lr), (arm, lr, rt.AUX))
            hidden = list(model.hidden)
            main = adam(hidden, config.main_lr) if config.optimizer == "adamw" else MuonLM(hidden, lr=config.main_lr)
            return main, adam([model.bias], config.aux_lr), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, enc, batch, *args, **kwargs):
            n = sched[0].last_epoch
            self.assertEqual([s.last_epoch for s in sched], [n, n])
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
                        dict(target_tokens=short.get("STEPS", rt.STEPS), encoding_sha256=ch.D(encoded)))

            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(rt, "SAVE_SECONDS", seconds)
            for name, value in short.items():
                replace(rt, name, value)
            if short:
                replace(rt, "LABELS", tuple(f"step_{n}" for n in short["NODES"]))
            for name, fn in breaks.items():
                replace(rt, name, fn)
            steps, nodes = rt.STEPS, rt.NODES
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
            key = f"k0-s2026122801-m0-{arm}-lr{rt.TAG[lr]}"
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            args = (path, path, path, {"base": {"group": "300m-adamw"}}, {"panels": {}}, key, path, "cpu", meta)
            if interrupt is not None:
                with self.assertRaises(InterruptedError):
                    rt.train(*args, keep=keep)
                # A snapshot of the last readout step exists. With frequent saves the run resumes at the failed step.
                self.assertTrue((path / "resume.pt").exists())
                saved = torch.load(path / "resume.pt", map_location="cpu", weights_only=True)["metrics"]
                self.assertEqual(len(saved), interrupt if seconds == 0 else max(n for n in nodes if n <= interrupt))
                self.assertFalse((path / rt.WEIGHTS).exists() or (path / rt.SPECTRUM).exists())
            result = rt.train(*args, keep=keep)
            for node, label in zip(rt.NODES, rt.LABELS):
                packet = ch.run.load(path / (label + ".json.gz"))
                self.assertEqual((packet["step"], packet["full"], len(packet["metrics"])), (node, node == steps, node))
                self.assertEqual(result[label]["step"], node)
                self.assertGreater(result[label]["displacement"]["norm"], 0)
                self.assertEqual(len(packet["displacement"]["by_matrix"]), 224)
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in packet["displacement"]["by_matrix"])),
                                       packet["displacement"]["norm"])
                rt.check_rates(packet["metrics"], arm, lr)
                for i, row in enumerate(packet["metrics"]):
                    self.assertEqual((row["arm"], row["lr"], row["aux_lr"]), (arm, lr * rt.factor(i), rt.AUX * rt.factor(i)))
            norms = [result[label]["displacement"]["norm"] for label in rt.LABELS]
            self.assertTrue(0 < norms[0] < norms[-1])
            final = models[-1]
            shape = ch.run.load(path / rt.SPECTRUM)
            self.assertEqual(result["spectrum"], "spectrum" not in breaks)
            if "spectrum" in breaks:
                self.assertIn("no convergence", shape["error"])
            else:
                self.assertEqual([r["name"] for r in shape["rows"]], [f"hidden.{i}" for i in range(224)])
                for r, moved in zip(shape["rows"], ch.run.load(path / (rt.LABELS[-1] + ".json.gz"))["displacement"]["by_matrix"]):
                    self.assertAlmostEqual(r["fro"], moved, places=6)
            if not keep:
                self.assertIsNone(result["weights"])
                self.assertFalse((path / rt.WEIGHTS).exists())
            elif "keep_weights" in breaks:
                self.assertIn("no space left", result["weights"]["error"])
            else:
                self.assertEqual(result["weights"]["bytes"], (path / rt.WEIGHTS).stat().st_size)
                kept = torch.load(path / rt.WEIGHTS, map_location="cpu", weights_only=True)
                self.assertEqual(set(kept), set(final.state_dict()))
                for name, value in final.state_dict().items():
                    self.assertTrue(torch.equal(kept[name], value))
        self.assertEqual(calls.count("pairs"), 6)
        self.assertEqual(calls.count(f"step_{steps}"), 1)
        return [p.detach().clone() for p in models[-1].parameters()], sorted(calls)


@unittest.skipIf(torch is None, "needs pytorch")
class Queue(unittest.TestCase):
    def test_which_failures_count_as_an_outcome(self):
        from tools.order_followup import ch_rates as rt
        self.assertTrue(rt.diverged(ValueError("Invalid loss or missing gradient")))
        self.assertTrue(rt.diverged(RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite, "
                                                 "so it cannot be clipped.")))
        self.assertTrue(rt.diverged(FloatingPointError("x")))
        for other in (RuntimeError("CUDA out of memory."), ValueError("Base checkpoint mismatch"), ValueError("Bad learning rate at 3")):
            self.assertFalse(rt.diverged(other))

    def test_a_failed_training_is_recorded_and_the_other_runs_go_on(self):
        from tools.order_followup import ch_rates as rt
        ch = rt.ch
        jobs = rt.jobs()
        plan = dict(jobs=jobs)
        bad = "k0-s2026122801-m1-adamw-lr3e-4"
        seen, fault = [], {}

        def train(q, t, c, training, plan, key, path, device, meta, keep=True):
            seen.append(key)
            self.assertEqual((meta["key"], meta["experiment"], keep), (key, jobs[key], True))
            if key == bad:
                raise ValueError("Invalid loss or missing gradient")
            if key in fault:
                raise fault[key]
            return dict(ok=True)
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            c = Path(temp)
            stack.enter_context(patch.dict(sys.modules, {"fcntl": SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_NB=4)}))
            for obj, name, fn in ((ch.tt, "checked", lambda t: {}), (rt, "build_plan", lambda c, t: plan),
                                  (ch.run, "setup", lambda: "cpu"), (rt, "train", train),
                                  (torch.cuda, "get_device_name", lambda *a: "dummy"), (torch.cuda, "empty_cache", lambda: None)):
                stack.enter_context(patch.object(obj, name, fn))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            rt.worker(c, c, c, plan, True)
            # One order and mirror at a time, the end points of part G first.
            self.assertEqual(seen, [f"k{k}-s{s}-m{m}-{a}-lr{rt.TAG[lr]}" for k, s in ((0, 2026122801), (2, 2026122802))
                                    for m in (0, 1) for a, lr in rt.CELLS])
            for key in jobs:
                self.assertEqual((c / "runs" / key / "done.json").exists(), key != bad)
                self.assertEqual((c / "runs" / key / "diverged.json").exists(), key == bad)
            self.assertIn("Invalid loss", ch.run.load(c / "runs" / bad / "diverged.json")["error"])
            # Nothing is run twice, and a failed training is not retried.
            seen.clear()
            rt.worker(c, c, c, plan, True)
            self.assertEqual(seen, [])
            # A fault of the machine stops the worker and leaves the run to be taken again.
            again = "k2-s2026122802-m0-muon-lr1e-3"
            (c / "runs" / again / "done.json").unlink()
            fault[again] = RuntimeError("CUDA out of memory.")
            with self.assertRaises(RuntimeError):
                rt.worker(c, c, c, plan, True)
            self.assertFalse((c / "runs" / again / "diverged.json").exists() or (c / "runs" / again / "done.json").exists())
            fault.clear()
            rt.worker(c, c, c, plan, True)
            self.assertTrue((c / "runs" / again / "done.json").exists())


class Reading(unittest.TestCase):
    NODES = (155, 248, 341, 434, 527, 620, 682)
    ADAMW = {1e-4: 24., 2e-4: 48., 3e-4: 72.}
    MUON = {5e-4: 27., 1e-3: 52.}

    def records(self, slope=-6., gap=-4., far=1., skip=(), seen=None):
        """Rebind falls by ``slope`` per e-fold of displacement. Muon lies ``gap`` from AdamW at equal displacement."""
        out, families = {}, np.linspace(-2., 2., 16)
        for r, s in ((0, 2026122801), (2, 2026122802)):
            for m in (0, 1):
                for arm, cells in (("adamw", self.ADAMW), ("muon", self.MUON)):
                    for lr, d in cells.items():
                        if (arm, lr, s, m) in skip:
                            continue
                        d = d * (far if (arm, lr) == ("muon", 1e-3) else 1.) * (1 + .03 * m + .01 * r)
                        level = 30. + slope * math.log(d / 24.) + (gap if arm == "muon" else 0.)
                        table = np.full((16, len(rr.ALL)), 50.)
                        for name, sign in rr.MEASURES:
                            table[:, rr.ALL.index(name)] = (level if sign < 0 else 100. - level) + families
                        table[:, rr.ALL.index("Seen")] = (seen or {}).get((arm, lr), 95.)
                        nodes = {n: (table, .5 * math.exp(-n / 60.), d * n / 682) for n in self.NODES}
                        out[f"{arm}-{lr}-{s}-{m}"] = dict(exp=dict(arm=arm, lr=lr, rotation=r, seed=s, mirror=m), nodes=nodes)
        return out

    def reading(self, **kw):
        orders, cells, diffs, moved, inside = rr.analyze(self.records(**kw), 682)
        return rr.verdicts(diffs), cells, moved, inside

    def test_words(self):
        # An interpolated gap of exactly zero is zero only up to rounding, so the null cases use the other sign.
        for slope, gap, word in ((-6., -4., "distance and family"), (0., -4., "family"), (-6., .5, "distance"),
                                 (0., 0., "neither shown"), (6., 4., "neither shown")):
            with self.subTest(slope=slope, gap=gap):
                got, *_ = self.reading(slope=slope, gap=gap)
                # The class of part E rises where Rebind falls, and is read with the signs reversed.
                self.assertEqual([got[m]["verdict"] for m, _ in rr.MEASURES], [word] * 3)
        self.assertEqual(set(rr.WORDS[:4]), {"distance and family", "family", "distance", "neither shown"})

    def test_values_and_predictions(self):
        got, cells, moved, inside = self.reading()
        c = got["Rebind"]["contrasts"]
        self.assertAlmostEqual(c[rr.SLOPE]["mean"], -6.)
        self.assertAlmostEqual(c[rr.GAP]["mean"], -4.)
        self.assertAlmostEqual(c[rr.GAP2]["mean"], -4.)
        self.assertAlmostEqual(c[rr.SLOPE2]["mean"], -6.)
        self.assertEqual(got["Rebind"]["read_from"], dict(slope=rr.SLOPE, gap=rr.GAP))
        self.assertAlmostEqual(c["final:muon@5e-4 - adamw@1e-4"]["mean"], -4. - 6. * math.log(27. / 24.))
        self.assertAlmostEqual(c["final:adamw@3e-4 - adamw@1e-4"]["mean"], -6. * math.log(3.))
        self.assertAlmostEqual(c["equal_fit:muon@1e-3 - adamw@1e-4"]["mean"], c["final:muon@1e-3 - adamw@1e-4"]["mean"])
        self.assertEqual(c[rr.SLOPE]["resampled"], "families, one order per rotation")
        self.assertEqual(set(got["Rebind"]["predicted"].values()), {"supported"})
        self.assertEqual(set(got[rr.MEASURES[2][0]]["predicted"].values()), {"supported"})
        self.assertAlmostEqual(got[rr.MEASURES[2][0]]["contrasts"][rr.GAP]["mean"], 4.)
        self.assertEqual(inside, {"5e-4": [4, 4], "1e-3": [4, 4]})
        self.assertAlmostEqual(moved["muon", 1e-3], 52. * 1.025)
        self.assertEqual(rr.low_fit(cells), [])
        opposite, *_ = self.reading(slope=6., gap=4.)
        self.assertEqual(set(opposite["Rebind"]["predicted"].values()), {"contradicted"})

    def test_a_gap_outside_the_range_of_adamw_is_read_at_the_lower_rate(self):
        got, _, _, inside = self.reading(far=2.)
        self.assertEqual(inside["1e-3"], [0, 4])
        self.assertIsNone(got["Rebind"]["contrasts"][rr.GAP])
        self.assertEqual(got["Rebind"]["predicted"][rr.GAP], "not readable")
        self.assertAlmostEqual(got["Rebind"]["contrasts"][rr.GAP2]["mean"], -4.)
        self.assertEqual((got["Rebind"]["verdict"], got["Rebind"]["read_from"]),
                         ("distance and family", dict(slope=rr.SLOPE, gap=rr.GAP2)))
        # The substitute decides the word, here against a family effect.
        other, *_ = self.reading(far=2., gap=.5)
        self.assertEqual((other["Rebind"]["verdict"], other["Rebind"]["read_from"]["gap"]), ("distance", rr.GAP2))

    def test_missing_runs_and_low_fit(self):
        got, cells, _, inside = self.reading(skip={("adamw", 3e-4, 2026122801, 0)}, seen={("adamw", 3e-4): 70.})
        c = got["Rebind"]["contrasts"]
        # The order that lost a run drops out of the slope, and of the gap where Muon lies beyond 2e-4.
        self.assertEqual((c[rr.SLOPE]["orders"], c[rr.SLOPE]["resampled"]), ([2026122802], "families only"))
        self.assertEqual(c[rr.GAP]["orders"], [2026122802])
        self.assertEqual(inside["1e-3"], [3, 4])
        self.assertEqual(c["final:muon@1e-3 - adamw@1e-4"]["orders"], [2026122801, 2026122802])
        # Both are then read from their substitutes, which keep the two orders.
        self.assertEqual(got["Rebind"]["read_from"], dict(slope=rr.SLOPE2, gap=rr.GAP2))
        self.assertEqual(c[rr.SLOPE2]["orders"], [2026122801, 2026122802])
        self.assertAlmostEqual(c[rr.SLOPE2]["mean"], -6.)
        self.assertEqual(got["Rebind"]["verdict"], "distance and family")
        self.assertEqual(rr.low_fit(cells), ["adamw@3e-4"])

    def test_one_order_alone_keeps_the_registered_contrasts(self):
        runs = {(a, lr, 2026122802, m) for a, cells in (("adamw", self.ADAMW), ("muon", self.MUON)) for lr in cells for m in (0, 1)}
        got, *_ = self.reading(skip=runs)
        self.assertEqual(got["Rebind"]["read_from"], dict(slope=rr.SLOPE, gap=rr.GAP))
        self.assertEqual(got["Rebind"]["contrasts"][rr.SLOPE]["orders"], [2026122801])
        self.assertEqual(got["Rebind"]["verdict"], "distance and family")

    def test_nothing_to_read(self):
        runs = {("adamw", lr, s, m) for lr in (2e-4, 3e-4) for s in (2026122801, 2026122802) for m in (0, 1)}
        got, *_ = self.reading(skip=runs)
        self.assertEqual([got[m]["verdict"] for m, _ in rr.MEASURES], ["not readable"] * 3)
        self.assertAlmostEqual(got["Rebind"]["contrasts"]["final:muon@1e-3 - adamw@1e-4"]["mean"], -4. - 6. * math.log(52. / 24.))


if __name__ == "__main__":
    unittest.main()
