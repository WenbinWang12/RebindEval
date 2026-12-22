"""Exercise the inventory, single-node GPU masks and the multi-study audit on CPU."""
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
    from . import transfer as t
else:
    import transfer as t


class Campaign(unittest.TestCase):
    def test_design(self):
        single = t.design()
        self.assertEqual(len(single["jobs"]), 41)
        self.assertEqual(len(single["groups"]), 8)
        self.assertEqual(len(t.design(t.PASSES)["jobs"]), 89)
        for task in ("igsm", "vartrace"):
            for size in t.SIZES:
                key = f"{task}_{size}_p1"
                if task == "igsm" and size == "130m":
                    self.assertNotIn(key, single["groups"])
                    continue
                models = t.cohort(single, single["groups"][key])["models"]
                self.assertEqual(len(models), 6)
                for m in models:
                    self.assertEqual(m["source"]["size"], size)
                    self.assertEqual(m["source"]["pretrain"], m["block"].split("_")[1])
                    self.assertEqual(m["source"].get("optimizer", "base"), m["arm"])
                    self.assertEqual(len(m["source"]["revision"]), 40)
                    self.assertTrue(all(len(h) == 64 for h in m["source"]["sha256"].values()))
        with self.assertRaises(ValueError):
            t.design([2, 1])

    def test_preserve_gpu_allocation(self):
        gpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))
        with (patch.dict(sys.modules, torch=gpu),
              patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,7"),
              patch.object(t.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as cmd,
              patch.object(t, "aggregate") as combine,
              tempfile.TemporaryDirectory() as d):
            t.launch(Path(d), {}, 2)
            self.assertEqual({x.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for x in cmd.call_args_list}, {"5", "7"})
            combine.assert_called_once()
            with self.assertRaises(ValueError):
                t.launch(Path(d), {}, 8)

    def test_dry_campaign_audit(self):
        # Two questions per job suffice to check all groups and the shared base routing.
        with (tempfile.TemporaryDirectory() as d, patch.object(t.report, "DRAWS", 8),
              redirect_stdout(io.StringIO())):
            root = Path(d)
            plan = dict(t.design(), questions=2)
            (root / "reports").mkdir()
            t.ev.save(root / "protocol.json", plan)
            proto = t.ev.sha(root / "protocol.json")
            for name, job in plan["jobs"].items():
                out = root / "runs" / name
                out.mkdir(parents=True)
                cfg, raw = out / "config.json", out / "samples.jsonl"
                t.ev.save(cfg, dict(job=job, protocol_sha256=proto))
                with raw.open("w", encoding="utf-8") as stream:
                    for i in range(2):
                        for draw in range(8):
                            pred = "1" if job["arm"] == "muon" and draw == 0 else "0"
                            print(json.dumps(dict(id=i, draw=draw, gold="1", prediction=pred,
                                                  strict=pred, loose=pred, truncated=False)), file=stream)
                t.ev.save(out / "COMPLETE.json", dict(name=name, count=16, config_sha256=t.ev.sha(cfg),
                                                      samples_sha256=t.ev.sha(raw)))
            t.aggregate(root, plan)
            self.assertEqual(t.read(root / "DONE.json")["checkpoints"], 41)
            self.assertEqual(len(list((root / "reports").glob("*.md"))), 8)
            result = t.read(root / "reports" / "igsm_1.2b_p1.json")
            gap = result["paired"]["prediction"]
            self.assertEqual(gap["1"]["muon_minus_adamw_pp"], 12.5)
            self.assertEqual(gap["8"]["muon_minus_adamw_pp"], 100.)
            raw.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                t.aggregate(root, plan)

    def test_job_resume_reuses_immutable_completed_batches(self):
        gpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True,
                                                   get_device_name=lambda: "test"), __version__="test")
        tok = lambda texts, **kwargs: {"input_ids": [[1]] * len(texts)}
        rows = [dict(id=i, prompt="only prompt", gold=str(i)) for i in range(3)]
        samples = [dict(text="#### 2", truncated=False, **t.ev.answers("#### 2")) for _ in range(2)]
        with (tempfile.TemporaryDirectory() as d, patch.object(t.ev, "questions", return_value=rows),
              patch.object(t.ev, "load", return_value=(SimpleNamespace(cuda=lambda: None), tok)),
              patch.dict(sys.modules, torch=gpu, transformers=SimpleNamespace(__version__="test")),
              patch.object(t.ev, "generate", return_value=samples) as generate,
              redirect_stdout(io.StringIO())):
            root = Path(d)
            plan = dict(n=2, questions=3, batch_questions=1)
            job = t.design()["jobs"]["base_130m_muon"]
            t.ev.save(root / "protocol.json", plan)
            t.ev.evaluate(root, job, plan, root)
            self.assertEqual(generate.call_count, 3)
            out = root / "runs" / job["name"]
            (out / "COMPLETE.json").unlink()
            (out / "chunks" / "0001.jsonl").unlink()
            t.ev.evaluate(root, job, plan, root)
            self.assertEqual(generate.call_count, 4)
            self.assertEqual(t.read(out / "COMPLETE.json")["count"], 6)


if __name__ == "__main__":
    unittest.main()
