"""CPU checks for the incremental, read-only-parent VarTrace transfer study."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import transfer_extend as x
else:
    import transfer_extend as x

t = x.t


def stage_samples(root, plan):
    proto = t.ev.sha(root / "protocol.json")
    for name, job in plan["jobs"].items():
        folder = root / "runs" / name
        folder.mkdir(parents=True)
        config = folder / "config.json"
        samples = folder / "samples.jsonl"
        fingerprint = dict(job=job, protocol_sha256=proto, gpu="mock", torch="cpu",
                           transformers="test", dtype="bf16")
        if job["kind"] == "published":
            fingerprint.update(weights_sha256=job["source"]["sha256"]["model.safetensors"])
        t.ev.save(config, fingerprint)
        with samples.open("w", encoding="utf-8") as stream:
            for q in range(plan["questions"]):
                for j in range(plan["n"]):
                    correct = (job["arm"] == "muon" and j == 0) or (
                        job["arm"] == "base" and job["block"] == "pretrain_adamw")
                    text = "#### 1" if correct else "#### 0"
                    print(json.dumps(dict(id=q, draw=j, gold="1", text=text, truncated=False,
                                          **t.ev.answers(text))), file=stream)
        t.ev.save(folder / "COMPLETE.json",
                  dict(name=name, arm=job["arm"], block=job["block"],
                       n=plan["n"], questions=plan["questions"], count=plan["n"] * plan["questions"],
                       config_sha256=t.ev.sha(config), samples_sha256=t.ev.sha(samples)))


def stage_parent(root):
    old = t.design(batch=8)
    (root / "data").mkdir(parents=True)
    (root / "data" / "test.jsonl").write_bytes(b"mock")
    prot = root / "protocol.json"
    t.ev.save(prot, old)
    t.ev.save(root / "READY.json", dict(protocol_sha256=t.ev.sha(prot)))
    stage_samples(root, old)
    t.ev.save(root / "DONE.json",
              dict(protocol_sha256=t.ev.sha(prot), checkpoints=41,
                   samples=41 * old["questions"] * old["n"], groups=list(old["groups"])))
    return old


class Extension(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name) / "p1"
        self.root = Path(tmp.name) / "p248"

    def test_exact_set_difference(self):
        old, new = t.design(), x.design()
        self.assertEqual((len(new["groups"]), len(new["jobs"])), (12, 48))
        self.assertTrue(set(old["jobs"]).isdisjoint(new["jobs"]))
        self.assertEqual({**old["jobs"], **new["jobs"]}, t.design(t.PASSES)["jobs"])
        self.assertEqual(new["questions"] * new["n"] * len(new["jobs"]), 506496)
        for name, job in new["jobs"].items():
            self.assertTrue(name.startswith("vartrace_"))
            self.assertEqual(job["kind"], "published")
            self.assertIn(job["source"]["passes"], [2, 4, 8])
            self.assertEqual(job["source"]["step"], job["source"]["passes"] * 682)
        for key in ("prompt", "generation", "seed", "test_sha256", "n", "ks", "questions"):
            self.assertEqual(old[key], new[key])

    def test_no_overlapping_directories(self):
        for folder in [self.parent, self.parent / "other", self.parent.parent]:
            with self.assertRaisesRegex(ValueError, "disjoint"):
                x.prepare(folder, self.parent, 1)
        self.assertFalse(self.parent.exists())

    def test_rescore_against_official_gold(self):
        self.root.mkdir()
        path = self.root / "samples.jsonl"
        rows = [dict(gold="7")]
        row = dict(id=0, gold="7", text="#### 7", **t.ev.answers("#### 7"))
        for invalid in (dict(prediction="9"), dict(id=-1), dict(gold="2"), dict(text="#### 5")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                path.write_text(json.dumps(row | invalid), encoding="utf-8")
                x.verify_answers(self.root, rows)

    def test_prepare_report_and_parent_integrity(self):
        design = t.design

        def tiny(*args, **kwargs):
            return dict(design(*args, **kwargs), questions=2)

        with (patch.object(t, "design", side_effect=tiny),
              patch.object(t.report, "DRAWS", 8),
              patch.object(t.ev, "questions", return_value=[dict(gold="1")] * 2),
              patch.object(t, "check_source") as check,
              patch.object(t.replay, "prepare", side_effect=AssertionError("unexpected replay")),
              patch.object(t.ev, "evaluate", side_effect=AssertionError("unexpected evaluation")),
              redirect_stdout(io.StringIO())):
            prior = stage_parent(self.parent)

            def snapshot():
                return {p: t.ev.sha(p) for p in self.parent.rglob("*") if p.is_file()}

            before = snapshot()
            x.prepare(self.root, self.parent, 2)
            plan, old = x.frozen(self.root)
            self.assertEqual(old, prior)
            self.assertEqual(plan["batch_questions"], 8)
            self.assertEqual(len(check.call_args_list), 48)
            self.assertEqual({c.args[1]["name"] for c in check.call_args_list}, set(plan["jobs"]))
            self.assertFalse(any((self.root / "runs").iterdir()))
            with self.assertRaises(FileNotFoundError):
                x.aggregate(self.root)
            self.assertFalse((self.root / "DONE.json").exists())
            stage_samples(self.root, plan)
            x.aggregate(self.root)
            self.assertEqual(before, snapshot())
            done = t.read(self.root / "DONE.json")
            self.assertEqual((done["checkpoints"], done["samples"]), (48, 48 * 16))
            report = t.read(self.root / "report.json")
            self.assertEqual(len(report["groups"]), 16)
            self.assertEqual(len(list((self.root / "reports").glob("*.md"))), 16)
            for p in (1, 2, 4, 8):
                study = report["groups"][f"vartrace_130m_p{p}"]
                self.assertEqual(len(study["from_parent"]), 6 if p == 1 else 2)
                for source, value in (("adamw", 100.), ("muon", 0.)):
                    block = study["by_block"]["pretrain_" + source]
                    base = block["models"]["base"]
                    self.assertEqual(study["models"][base]["pass_pct"]["prediction"]["1"], value)
                    gap = block["paired"]["prediction"]
                    self.assertEqual(gap["1"]["muon_minus_adamw_pp"], 12.5)
                    self.assertEqual(gap["8"]["muon_minus_adamw_pp"], 100.)
            folder = self.root / "runs" / next(iter(plan["jobs"]))
            receipt = t.read(folder / "COMPLETE.json")
            del receipt["arm"]
            t.ev.save(folder / "COMPLETE.json", receipt)
            with self.assertRaises(ValueError):
                x.aggregate(self.root)
            (self.parent / "runs" / "base_130m_muon" / "samples.jsonl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                x.frozen(self.root, audit=True)
            (self.parent / "runs" / "base_130m_adamw" / "COMPLETE.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                x.frozen(self.root)
            (self.parent / "DONE.json").unlink()
            with self.assertRaises(FileNotFoundError):
                x.frozen(self.root)

    def test_prefetch_only_needs_ready_parent(self):
        design = t.design
        with (patch.object(t, "design", side_effect=lambda *a, **k: dict(design(*a, **k), questions=2)),
              patch.object(t.ev, "questions", return_value=[dict(gold="1")] * 2),
              patch.object(t, "check_source") as check, redirect_stdout(io.StringIO())):
            stage_parent(self.parent)
            done = self.parent / "DONE.json"
            saved = done.read_bytes()
            done.unlink()
            x.prefetch(self.root, self.parent, 2)
            self.assertEqual(check.call_count, 48)
            self.assertFalse((self.root / "READY.json").exists())
            with self.assertRaises(FileNotFoundError):
                x.prepare(self.root, self.parent, 2)
            done.write_bytes(saved)
            x.prepare(self.root, self.parent, 2)
            self.assertEqual(check.call_count, 96)
            self.assertEqual(len(x.frozen(self.root)[0]["jobs"]), 48)
            with self.assertRaises(ValueError):
                x.prefetch(self.root, self.parent, 2)

    def test_mask_and_stop(self):
        gpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))
        self.root.mkdir()
        with (patch.dict(sys.modules, torch=gpu),
              patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-A,GPU-B"),
              patch.object(x.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run,
              patch.object(x, "aggregate") as aggregate):
            x.launch(self.root, 2)
            self.assertEqual({c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in run.call_args_list},
                             {"GPU-A", "GPU-B"})
            self.assertTrue(all(c.args[0][-3:] == [str(x.SCRIPT), "worker", str(self.root)]
                                for c in run.call_args_list))
            aggregate.assert_called_once_with(self.root)
            with self.assertRaises(ValueError):
                x.launch(self.root, 8)
            (self.root / "STOP").touch()
            x.launch(self.root, 2)
            aggregate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
