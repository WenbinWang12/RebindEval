"""CPU checks for the SmolLM3 replay entry points. No model download is needed."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import transfer_replay as replay
else:
    import transfer_replay as replay


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class TransferReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "sources" / "smol3b"

    def test_prepare_once_then_verify_offline(self):
        calls = []

        def run(cmd, check):
            self.assertTrue(check)
            calls.append(Path(cmd[1]).name)
            if calls[-1] == "prepare.py":
                base = self.src / "SmolLM3-3B-Base"
                base.mkdir()
                (base / "REVISION").write_text(replay.REVISION)
            elif calls[-1] == "vt_generate.py":
                data = self.src / "vartrace"
                data.mkdir()
                write(data / "manifest.json", {})
            else:
                data = self.src / "vartrace"
                write(data / "DATA_AUDIT.json", dict(status="pass", checks=dict(schedules_pass_contract=12),
                                                      manifest_sha256=replay._digest(data / "manifest.json")))

        with (patch.object(replay.subprocess, "run", run),
              patch.object(replay, "BASE", {}), patch.object(replay, "DATA", {})):
            self.assertEqual(replay.prepare(self.root), self.src / "base")
            replay.prepare(self.root)
            self.assertEqual(calls, ["prepare.py", "vt_generate.py", "vt_audit.py"])
            write(self.src / "vartrace" / "manifest.json", {"replaced": True})
            with self.assertRaises(ValueError):
                replay.prepare(self.root)

    def test_original_selected_commands(self):
        for block, seed in (("k0", 20261022), ("k2", 20261021)):
            for arm, lr in (("adamw", 1e-5), ("muon", 3e-4)):
                cmd = replay._command(self.src / "base", self.src / "vartrace", self.root, block, arm)
                self.assertEqual(Path(cmd[2]), replay.SRC / "train.py")
                self.assertEqual(cmd[cmd.index("--optimizer") + 1], arm)
                for option, value in (("--seed", seed), ("--rotation", int(block[-1])), ("--lr", lr),
                                      ("--aux-lr", 3e-5), ("--microbatch", 16), ("--steps", 682),
                                      ("--quick-step", 0)):
                    self.assertEqual(float(cmd[cmd.index(option) + 1]), value)
                self.assertEqual("--with-val" in cmd, block == "k0")
                self.assertNotIn("--no-save-weights", cmd)

    def test_refuse_invalid_and_incomplete_jobs(self):
        with patch.object(replay.subprocess, "run") as run:
            for block, arm in (("../k2", "muon"), ("k0", "other")):
                with self.assertRaises(ValueError):
                    replay.replay(self.root, block, arm)
            (self.root / "replay" / "k0_muon").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                replay.replay(self.root, "k0", "muon")
            run.assert_not_called()
            run.side_effect = subprocess.CalledProcessError(1, "GPU check")
            with self.assertRaises(subprocess.CalledProcessError):
                replay.replay(self.root, "k2", "muon")
            self.assertFalse((self.root / "replay" / "k2_muon").exists())

    def test_reuse_only_verified_weights(self):
        out = self.root / "replay" / "k2_adamw"
        out.mkdir(parents=True)
        write(out / "COMPLETE.json", {})
        weights = out / "weights0682.pt"
        weights.write_bytes(b"original")
        with (patch.object(replay, "_check_run"), patch.object(replay, "_check_weights"),
              patch.object(replay.subprocess, "run") as run):
            self.assertEqual(replay.replay(self.root, "k2", "adamw"), weights)
            self.assertEqual(replay.replay(self.root, "k2", "adamw"), weights)
            weights.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                replay.replay(self.root, "k2", "adamw")
            run.assert_not_called()

    def test_reject_mislabeled_run(self):
        write(self.root / "COMPLETE.json", {"step": 682})
        write(self.root / "config.json", dict(repo=replay.REPO, REVISION=replay.REVISION,
                                              optimizer="muon", lr=3e-5))
        with self.assertRaisesRegex(ValueError, "Incorrect VarTrace run"):
            replay._check_run(self.root, "k2", "muon")


if __name__ == "__main__":
    unittest.main()
