"""CPU checks for the symmetric switch using real optimizer states and a 2x2 matrix."""
import contextlib
import io
from pathlib import Path
import random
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
class SymmetricSwitch(unittest.TestCase):
    def test_paired_forks_with_interrupt(self):
        for parent in ("adamw", "muon"):
            with self.subTest(parent=parent):
                self._exercise(parent)

    def test_scale_overrides(self):
        from tools.order_followup.ch_scales import MICRO
        for size, micro in MICRO.items():
            with self.subTest(size=size):
                self._exercise("adamw", size+"-adamw", micro)

    def _exercise(self, parent, group="300m-adamw", micro=16):
        from tools.order_followup import ch_symmetric as sym, ch_run as ch
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        with patch.object(sys, "path", [str(ch.probes.VT), *sys.path]):
            import train_surface as tr

        examples = {i: dict(family_id=f"f{i%16}", name_mapping_index=i%4,
                            input_ids=[1, i+2], labels=[1, i+2]) for i in range(682)}
        encoded = {i: {k: row[k] for k in ("input_ids", "labels")} for i, row in examples.items()}
        ids = [i for i in range(682) for _ in range(64)]
        tok = SimpleNamespace(pad_token_id=0)
        panel = dict(rows=[{}]*2048, transfer=[{}]*512, monitor=[{}]*256, sha256="toy")
        starts, schedule, calls, restored = [], {}, [], []

        def make(model, config):
            self.assertEqual(config.microbatch_size, micro)
            self.assertEqual(config.global_batch_size, 64)
            def adam(ps, lr):
                return torch.optim.AdamW(ps, lr=lr, betas=(.9, .95), weight_decay=0., foreach=False)
            if config.optimizer == "adamw":
                main = adam([model.weight], 1e-4)
            else:
                main = MuonLM([model.weight], lr=1e-3, beta=.95, nesterov=True,
                              ns_steps=5, weight_decay=0.)
            return main, adam([model.bias], 3e-5), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, enc, batch, *args, **kwargs):
            self.assertEqual(kwargs["micro"], micro)
            engine, aux = opts
            n = sched[0].last_epoch
            self.assertEqual([s.last_epoch for s in sched], [n]*3)
            self.assertEqual(batch, [n]*64)
            rates = tuple(o.param_groups[0]["lr"] for o in (engine.a, engine.m, aux))
            active = engine.param_groups[0]["lr"]
            self.assertEqual(active, rates[int(engine.arm == "muon")])
            if n < 341:
                self.assertEqual(engine.arm, parent)
            if n in (341, 463):
                a, m, u = engine.a.state[net.weight], engine.m.state[net.weight], aux.state[net.bias]
                for state in (a, m, u):
                    self.assertEqual(int(state["step"]), n)
                values = (net.weight, net.bias, a["exp_avg"], a["exp_avg_sq"],
                          m["momentum_buffer"], u["exp_avg"], u["exp_avg_sq"])
                state = tuple(x.detach().clone() for x in values)
                if n == 341:
                    starts.append((engine.arm, state))
                elif len(starts) >= 2:
                    # Interrupt the second suffix, then compare the full state on replay.
                    restored.append((engine.arm, state))
                    if len(restored) == 1:
                        raise InterruptedError("simulated handoff")
            key = (engine.arm, n)
            self.assertEqual(schedule.setdefault(key, rates), rates)
            for p in net.parameters():
                p.grad = p.detach().clone().add_(.1)
            for o in opts:
                o.step()
            for s in sched:
                s.step()
            return dict(train_loss=.1, grad_norm=1., target_tokens=1, lr=active, aux_lr=rates[2])

        def readout(path, label, model, tokenizer, grid, *args, **kwargs):
            calls.append(label)
            return dict(rows=grid["rows"], pooled={"C":float(model.weight.sum())}, by_family={})

        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            path = Path(temp)
            ref = path/f"mixed/mixed/runs/k0-o22-m0-{parent}/trained.json"
            ch.run.save(ref, dict(target_tokens=682, encoding_sha256=ch.D(encoded)))
            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(ch, "curriculum", lambda *a: (examples, ids))
            replace(ch, "get_panel", lambda *a, **kw: panel)
            replace(ch, "inference", torch.inference_mode)
            def stage(name, arm):
                self.assertEqual((name, arm), (group, "base"))
                return path, {"group":group}
            replace(ch.sources, "stage", stage)
            replace(tr, "_load_tokenizer", lambda *a: tok)
            replace(tr, "encode_example", lambda r,*a,**kw: r)
            replace(tr, "_load_model", lambda *a, **kw: torch.nn.Linear(2, 2))
            replace(tr, "_optimizers", make)
            replace(ch.run, "load_model", lambda *a: (torch.nn.Linear(2, 2), tok))
            replace(ch.mixed, "step_model", step)
            replace(ch, "readout", readout)
            replace(ch.ch_transfer, "monitor", lambda *a, **kw: .01)
            replace(ch.ch_transfer, "evaluate", lambda *a, **kw: dict(macro={}, predictions=[{}]*512))
            replace(torch.cuda, "get_rng_state", lambda *a: torch.get_rng_state())
            replace(torch.cuda, "set_rng_state", lambda *a, **kw: None)
            replace(torch.cuda, "get_device_name", lambda *a: "dummy")
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            stack.callback(random.setstate, random.getstate())
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.enter_context(patch.object(sys, "path", list(sys.path)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            key = f"k0-s2026122801-m0-{parent}"
            exp = dict(arm=parent, seed=2026122801, mirror=0, rotation=0)
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            plan = {"inputs":{}}
            if group != "300m-adamw":
                plan["scale"] = dict(microbatch=micro,group=group,base={"group":group})
            args = (path, path, path, {"base":{"group":"300m-adamw"}}, plan, key, path, "cpu", meta)
            with self.assertRaises(InterruptedError):
                sym.train(*args)
            result = sym.train(*args)
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored[0][0], restored[1][0])
        self.assertEqual({arm for arm, _ in starts}, {"adamw", "muon"})
        for baseline, other in [(starts[0], s) for s in starts[1:]] + [tuple(restored)]:
            for x, y in zip(baseline[1], other[1], strict=True):
                self.assertTrue(torch.equal(x, y))
        self.assertEqual(len(schedule), 341*3)
        for i in range(341):
            for policy in ("adamw", "muon"):
                self.assertEqual(schedule[parent, i], schedule[policy, i+341])
        for j, peak in enumerate((1e-4, 1e-3, 3e-5)):
            self.assertAlmostEqual(max(x[j] for x in schedule.values()), peak, places=12)
            self.assertLess(schedule[parent, 0][j], peak)
            self.assertLess(schedule[parent, 340][j], peak)
        endpoints = {"fork":341, "adamw_405":405, "adamw_682":682, "muon_405":405, "muon_682":682}
        self.assertCountEqual(calls, endpoints.keys())
        self.assertEqual({name:result[name]["step"] for name in endpoints}, endpoints)
