"""CPU-only checks for the 8-to-4 handoff with the original queue."""
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

if __package__:
    from . import dual_gemini as launcher, dual_worker as queue
else:
    import dual_gemini as launcher
    import dual_worker as queue


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.tokens = [f"GPU-{i}" for i in (4, 6, 7, 2, 3, 1, 0, 5)]

    @unittest.skipUnless(os.name == "posix", "The GPU worker uses Linux file locks")
    def test_one_claim(self):
        def train(cmd, **kwargs):
            folder = Path(cmd[cmd.index("--out-dir") + 1])
            claim = queue.dp.read(folder / "claim.json")
            self.assertEqual(claim["gpu"], self.tokens[0])
            self.assertEqual(claim["job"]["mode"], "tune")
            self.assertEqual(Path(cmd[2]).name, "dual_train.py")
            self.assertEqual(cmd[cmd.index("--microbatch") + 1], "4")
            self.assertEqual(cmd[cmd.index("--eval-batch-size") + 1], "32")
            queue.write(folder / "COMPLETE.json", dict(claim["job"], steps=500))
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(launcher.subprocess, "run", side_effect=train) as child, \
             patch.object(queue.shutil, "disk_usage") as usage:
            usage.return_value.free = 20 * 2**30
            launcher.one_calibration(self.root, self.root / "model", queue, "H100", self.tokens[0])
            child.assert_called_once()
        self.assertEqual(len(list(self.runs.glob("cal_*/COMPLETE.json"))), 1)

    def test_fresh_and_resume(self):
        claimed = threading.Barrier(8, timeout=20)

        def single(cmd, env, check):
            self.assertEqual(cmd[-2:], [str(self.root), "--one-calibration"])
            gpu = env["CUDA_VISIBLE_DEVICES"]
            job = queue.advance(self.root, "H100", gpu)
            self.assertEqual(job["mode"], "tune")
            claimed.wait()  # Hold all eight claims before writing the mock receipts.
            queue.write(self.runs / job["name"] / "COMPLETE.json", dict(job, steps=500))

        def remaining(root, tokens):
            self.assertEqual(tokens, self.tokens[:4])
            self.assertEqual(len(list(self.runs.glob("cal_*/COMPLETE.json"))), 8)
            self.assertCountEqual([queue.dp.read(f)["gpu"] for f in self.runs.glob("*/claim.json")],
                                  self.tokens)

        with patch.object(launcher.subprocess, "run", side_effect=single) as child, \
             patch.object(queue.shutil, "disk_usage") as usage, \
             patch.object(launcher.aux, "launch", side_effect=remaining) as reduced, \
             patch.object(launcher.aux, "verify_done") as verify:
            usage.return_value.free = 20 * 2**30
            for _ in range(2):
                launcher.launch(self.root, queue, self.tokens, 4)
            self.assertEqual(child.call_count, 8)
            self.assertEqual(reduced.call_count, 2)
            self.assertEqual(verify.call_count, 2)

    def test_failure_blocks_handoff(self):
        with patch.object(launcher.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "child")), \
             patch.object(launcher.aux, "launch") as reduced:
            with self.assertRaises(subprocess.CalledProcessError):
                launcher.launch(self.root, queue, self.tokens, 4)
            self.assertTrue((self.root / "PAUSE").exists())
            reduced.assert_not_called()

    def test_interrupted_claim_and_stop(self):
        with patch.object(launcher, "first_wave", side_effect=lambda *_: (self.root / "STOP").touch()), \
             patch.object(launcher.aux, "launch") as reduced:
            launcher.launch(self.root, queue, self.tokens, 4)
            (self.root / "STOP").unlink()
            (self.runs / "cal_partial").mkdir()
            with self.assertRaisesRegex(ValueError, "interrupted claim"):
                launcher.launch(self.root, queue, self.tokens, 4)
            reduced.assert_not_called()


if __name__ == "__main__":
    unittest.main()
