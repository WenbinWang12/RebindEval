"""Exercise the shared dual-query queue on CPU with eight concurrent workers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import dual_plan as dp, dual_report, dual_worker as dw
else:
    import dual_plan as dp, dual_report, dual_worker as dw


class AuxiliaryQueueTests(unittest.TestCase):
    def test_eight_workers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        runs = root / "runs"
        runs.mkdir()
        rates = {fmt: dict(adamw=3e-5, muon=3e-4) for fmt in dp.FORMATS}
        stage, initial, _ = dp.next_stage(root)
        self.assertEqual((stage, len(initial)), ("calibration", 12))
        first_claims = threading.Barrier(8, timeout=15)
        deadline = time.monotonic() + 38

        def worker(gpu):
            claimed = []
            while not (root / "DONE.json").exists():
                self.assertLess(time.monotonic(), deadline, "Queue stalled")
                self.assertFalse((root / "PAUSE").exists())
                job = dw.advance(root, "H100", gpu)
                if job is None:
                    time.sleep(0.01)
                    continue
                if not claimed:
                    first_claims.wait()  # All eight workers must hold distinct live jobs.
                claimed.append(job["name"])
                folder = runs / job["name"]
                self.assertEqual(dp.read(folder / "claim.json")["gpu"], gpu)
                result = dict(job, steps=500)
                if job["mode"] == "tune":
                    loss = 0.25 if job["lr"] == rates[job["format"]][job["optimizer"]] else 0.75
                    log = folder / "metrics.jsonl"
                    with log.open("x", encoding="utf8") as out:
                        for step in range(1, 501):
                            print(json.dumps(dict(step=step, branch="main", microbatch=dp.MICRO,
                                                  train_loss=loss if step > 490 else 1 - loss)), file=out)
                    result.update(train_loss_last10_mean=loss, hashes={log.name: dp.digest(log)})
                else:
                    self.assertEqual(dp.read(root / "selected.json")["rates"], rates)
                dw.write(folder / "COMPLETE.json", result)
            return claimed

        def report(path):
            self.assertEqual(dp.next_stage(path), ("report", [], dp.read(path / "selected.json")))
            dw.write(path / "results.json", {"formal": 60})

        with patch.object(dw.shutil, "disk_usage") as usage, patch.object(
                dual_report, "report", side_effect=report) as reporter:
            usage.return_value.free = 16 * 2**30
            with ThreadPoolExecutor(max_workers=8) as pool:
                claims = [name for group in pool.map(worker, range(8), timeout=40) for name in group]
            reporter.assert_called_once_with(root)
        expected = [j["name"] for j in initial + dp.formal(rates)]
        self.assertEqual(len(set(claims)), 72)
        self.assertCountEqual(claims, expected)
        self.assertFalse(list(runs.glob("*/FAILED.json")))
        self.assertFalse((root / "PAUSE").exists())
        done = dp.read(root / "DONE.json")
        self.assertEqual(done["formal"], 60)
        self.assertEqual(done["summary"], dp.digest(root / "results.json"))


if __name__ == "__main__":
    unittest.main()
