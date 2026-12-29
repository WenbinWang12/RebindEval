"""CPU checks for the second-half data switch: the reassigned text and the four-suffix training loop.

The text checks read generated VarTrace data. Set VT_DATA to an existing copy to skip generation.
"""
from collections import Counter
import contextlib
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


class ReassignedText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.order_followup import mixed_data, probes
        cls.tmp = None
        if os.environ.get("VT_DATA"):
            data = Path(os.environ["VT_DATA"])
        else:
            cls.tmp = tempfile.TemporaryDirectory()
            data = Path(cls.tmp.name) / "vt"
            subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(data)],
                           check=True, stdout=subprocess.DEVNULL)
        cls.v1 = probes.load(data, "k0-o22")
        cls.families = cls.v1["families"]
        cls.sides = []
        for mirror in (0, 1):
            designs = mixed_data.design(cls.families, mirror)
            rows, ids, _ = mixed_data.train_rows(cls.v1, designs, mirror)
            cls.sides.append((designs, rows, ids))

    @classmethod
    def tearDownClass(cls):
        if cls.tmp:
            cls.tmp.cleanup()

    def test_one_draw(self):
        from tools.order_followup import ch_dataswitch as ds, order
        designs, rows, ids = self.sides[0]
        for rid in sorted(set(ids))[::97]:
            row = rows[rid]
            fam, d = self.families[row["family_id"]], designs[row["family_id"]]
            new = ds.reassigned(fam, d, row, "event", row["family_id"], rid, 7)
            n = len(fam["template"]["slots"])
            self.assertEqual(len(set(new["names"])), n)
            self.assertLessEqual(set(new["names"]), set(d["fixed"] + d["rotating"]))
            self.assertEqual(new["answer"], row["answer"])
            self.assertEqual(new["order_index"], row["order_index"])
            self.assertEqual([x[2] for x in new["gold_lines"]], [x[2] for x in row["gold_lines"]])
            self.assertTrue(order.valid(new, new["target"]))
            self.assertEqual((new["source_id"], new["name_mapping_index"]), (rid, None))
            self.assertEqual(new, ds.reassigned(fam, d, row, "event", row["family_id"], rid, 7))
            self.assertNotEqual(new["names"], ds.reassigned(fam, d, row, "event", row["family_id"], rid, 8)["names"])

    def test_second_half(self):
        from tools.order_followup import ch_dataswitch as ds
        texts = []
        for designs, rows, ids in self.sides:
            keys, extra = ds.second_half(self.families, designs, rows, ids)
            start = ds.HALF * 64
            self.assertEqual(len(keys), start)
            for pos, (key, rid) in enumerate(zip(keys, ids[start:], strict=True), start):
                if rows[rid]["family_id"] in ds.TREATED:
                    self.assertEqual(key, f"{rid}@{pos}")
                    self.assertEqual(extra[key]["id"], key)
                else:
                    self.assertEqual(key, rid)
            self.assertEqual(len(extra), sum(rows[r]["family_id"] in ds.TREATED for r in ids[start:]))
            self.assertFalse(set(extra) & set(rows))
            audit = ds.stream_audit(self.families, designs, rows, ids, keys, extra)
            self.assertEqual(sum(a["events"] for a in audit.values()), start)
            for fid, a in audit.items():
                self.assertEqual(a["treated"], fid in ds.TREATED)
            # Two treated families per frequency tier in either rotation.
            tiers = Counter(a["events"] + a["first_half_events"] for f, a in audit.items() if a["treated"])
            self.assertEqual(sorted(tiers.values()), [2, 2, 2, 2])
            # The most frequent treated families see every name in every slot. In the original text of
            # one mirror a fixed name holds one slot and a rotating name two.
            for fid in ("vt00", "vt08"):
                self.assertEqual(audit[fid]["name_slot_pairs_seen"], audit[fid]["name_slot_pairs"])
                held = {x: set() for x in designs[fid]["fixed"] + designs[fid]["rotating"]}
                for rid in set(ids):
                    if rows[rid]["family_id"] == fid:
                        for s, x in enumerate(rows[rid]["names"]):
                            held[x].add(s)
                self.assertEqual({len(v) for v in held.values()}, {1, 2})
            texts.append(ds.stream_text(keys, extra))
            panel = dict(monitor=[rows[r] for f in sorted(self.families)
                                  for r in sorted(r for r in set(ids) if rows[r]["family_id"] == f)[:16]])
            probe = ds.monitor_rows(self.families, designs, panel)
            self.assertEqual(len(probe), 128)
            self.assertTrue(all(r["id"].endswith("@monitor") and r["family_id"] in ds.TREATED for r in probe))
        # The reassigned text does not depend on the mirror: it reads constants and premise order only.
        self.assertEqual(texts[0], texts[1])

    def test_registered_plan_shape(self):
        from tools.order_followup import ch_dataswitch as ds
        self.assertEqual(len(ds.LABELS), 9)
        self.assertEqual(ds.LABELS[0], "fork")
        self.assertEqual(set(ds.TRANSFER), {f"k{2 * (i % 2)}-s{s}-m{m}" for i, s in enumerate(ds.ORDERS) for m in (0, 1)})
        self.assertEqual(set(ds.STREAMS), {f"k{2 * (i % 2)}-s{s}" for i, s in enumerate(ds.ORDERS)})
        self.assertEqual(len(ds.TREATED), 8)


@unittest.skipIf(torch is None, "needs pytorch")
class FourSuffixes(unittest.TestCase):
    def test_forks_with_interrupt(self):
        for parent, mirror in (("adamw", 0), ("muon", 1)):
            with self.subTest(parent=parent, mirror=mirror):
                self._exercise(parent, mirror)

    def _exercise(self, parent, mirror):
        from tools.order_followup import ch_dataswitch as ds
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        ch = ds.ch
        with patch.object(sys, "path", [str(ch.probes.VT), *sys.path]):
            import train_surface as tr
        examples = {i: dict(family_id=f"vt{i % 16:02d}", input_ids=[1, i + 2], labels=[1, i + 2]) for i in range(682)}
        encoded = {i: {k: row[k] for k in ("input_ids", "labels")} for i, row in examples.items()}
        ids = [i for i in range(682) for _ in range(64)]
        # Every other second-half step is a reassigned batch.
        keys = [f"{i}@x" if i % 2 else i for i in ids[341 * 64:]]
        extra = {f"{i}@x": dict(input_ids=[1, i + 1002], labels=[1, i + 1002]) for i in range(341, 682, 2)}
        tok = SimpleNamespace(pad_token_id=0)
        panel = dict(rows=[{}] * 2048, transfer=[{}] * 512, sha256="toy",
                     monitor=[dict(family_id=f"vt{i % 16:02d}") for i in range(256)])
        probe = [dict(family_id="vt00")] * 128
        starts, seen, calls, restored, sizes = [], [], [], [], Counter()

        def make(model, config):
            def adam(ps, lr):
                return torch.optim.AdamW(ps, lr=lr, betas=(.9, .95), weight_decay=0., foreach=False)
            self.assertEqual((config.microbatch_size, config.global_batch_size), (16, 64))
            main = adam([model.weight], 1e-4) if config.optimizer == "adamw" else MuonLM([model.weight], lr=1e-3)
            return main, adam([model.bias], 3e-5), dict(hidden_matrix_count=224, unique_coverage_pass=True)

        def step(net, trainer, opts, sched, table, batch, *args, **kwargs):
            engine, aux = opts
            n = sched[0].last_epoch
            self.assertEqual([s.last_epoch for s in sched], [n] * 3)
            self.assertEqual(len(set(batch)), 1)
            new = isinstance(batch[0], str)
            self.assertEqual(batch[0], f"{n}@x" if new else n)
            self.assertIn(batch[0], table)
            if n < 341:
                self.assertEqual((engine.arm, new), (parent, False))
            if n in (341, 463):
                # Read the states only here. Indexing an optimizer's state creates the entry.
                a, m = engine.a.state[net.weight], engine.m.state[net.weight]
                state = tuple(x.detach().clone() for x in (net.weight, net.bias, a["exp_avg"], a["exp_avg_sq"],
                                                           m["momentum_buffer"]))
                if n == 341:
                    starts.append(state)
                elif len(starts) == 3:
                    restored.append(state)
                    if len(restored) == 1:
                        raise InterruptedError("simulated handoff")
            seen.append((len(starts), engine.arm, n, new))
            rates = [o.param_groups[0]["lr"] for o in (engine.a, engine.m, aux)]
            for p in net.parameters():
                p.grad = p.detach().clone().add_(.2 if new else .1)
            for o in opts:
                o.step()
            for s in sched:
                s.step()
            return dict(train_loss=.1, grad_norm=1., target_tokens=1, lr=rates[int(engine.arm == "muon")], aux_lr=rates[2])

        def readout(path, label, model, tokenizer, grid, *args, **kwargs):
            calls.append(label)
            return dict(rows=grid["rows"], pooled={"C": float(model.weight.sum())}, by_family={})

        def monitor(model, tokenizer, sub, **kw):
            sizes[len(sub["monitor"])] += 1
            return .01

        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            path = Path(temp)
            ch.run.save(path / f"mixed/mixed/runs/k0-o22-m{mirror}-{parent}/trained.json",
                        dict(target_tokens=682, encoding_sha256=ch.D(encoded)))

            def replace(obj, k, fn):
                stack.enter_context(patch.object(obj, k, fn))
            replace(ds, "materials", lambda *a: (examples, ids, keys, extra, probe))
            replace(ch, "get_panel", lambda *a, **kw: panel)
            replace(ch, "inference", torch.inference_mode)
            replace(ch.sources, "stage", lambda name, kind: (path, {"group": name}))
            replace(tr, "_load_tokenizer", lambda *a: tok)
            replace(tr, "encode_example", lambda r, *a, **kw: r)
            replace(tr, "_load_model", lambda *a, **kw: torch.nn.Linear(2, 2))
            replace(tr, "_optimizers", make)
            replace(ch.run, "load_model", lambda *a: (torch.nn.Linear(2, 2), tok))
            replace(ch.mixed, "step_model", step)
            replace(ch, "readout", readout)
            replace(ch.ch_transfer, "monitor", monitor)
            replace(ch.ch_transfer, "evaluate", lambda *a, **kw: dict(macro={}, predictions=[{}] * 512))
            replace(torch.cuda, "get_rng_state", lambda *a: torch.get_rng_state())
            replace(torch.cuda, "set_rng_state", lambda *a, **kw: None)
            replace(torch.cuda, "get_device_name", lambda *a: "dummy")
            for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
                stack.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
            stack.callback(random.setstate, random.getstate())
            stack.enter_context(torch.random.fork_rng(devices=[]))
            stack.enter_context(patch.object(sys, "path", list(sys.path)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            key = f"k0-s2026122805-m{mirror}-{parent}"
            exp = dict(arm=parent, seed=2026122805, mirror=mirror, rotation=0)
            meta = dict(plan="fixture", experiment=exp, key=key, gpu="dummy")
            args = (path, path, path, {"base": {"group": "300m-adamw"}}, {"panels": {}}, key, path, "cpu", meta)
            with self.assertRaises(InterruptedError):
                ds.train(*args)
            self.assertTrue((path / "fork.pt").exists())
            result = ds.train(*args)
            packets = {label: ch.run.load(path / (label + ".json.gz")) for label in ds.LABELS}
            self.assertFalse(list(path.glob("*_*.pt")))
        # All four suffixes leave the same saved state, and the interrupted one replays exactly.
        self.assertEqual((len(starts), len(restored)), (4, 2))
        for other in starts[1:]:
            for x, y in zip(starts[0], other, strict=True):
                self.assertTrue(torch.equal(x, y))
        for x, y in zip(*restored, strict=True):
            self.assertTrue(torch.equal(x, y))
        # Suffix order is counterbalanced across mirrors. Within a policy the original text comes first.
        suffixes = [next((arm, any(new for i, a, n, new in seen if i == j)) for i, arm, n, new in seen if i == j and n >= 341)
                    for j in (1, 2, 3, 4)]
        arms = ds.ARMS if mirror == 0 else ds.ARMS[::-1]
        self.assertEqual(suffixes, [(a, d) for a in arms for d in (False, True)])
        self.assertCountEqual(calls, ds.LABELS)
        self.assertEqual({k: v["step"] for k, v in result.items()},
                         {k: 341 if k == "fork" else int(k[-3:]) for k in ds.LABELS})
        for label, packet in packets.items():
            arm, data = (parent, "orig") if label == "fork" else label.split("_")[:2]
            log = packet["metrics"]
            self.assertEqual([r["data"] for r in log], ["orig"] * 341 + [data] * (len(log) - 341))
            self.assertEqual([r["arm"] for r in log], [parent] * 341 + [arm] * (len(log) - 341))
            self.assertEqual(set(packet["monitors"]), {"treated", "untreated", "reassigned"})
            self.assertEqual(result[label]["target_tokens"], len(log))
        # The text changes the endpoint, and so does the policy.
        self.assertEqual(len({result[k]["pooled"]["C"] for k in ds.LABELS if k.endswith("682")}), 4)
        # One monitor of 256 rows and three of 128 at each of the nine endpoints.
        self.assertEqual(dict(sizes), {256: 9, 128: 27})


if __name__ == "__main__":
    unittest.main()
