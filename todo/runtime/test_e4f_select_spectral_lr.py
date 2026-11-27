"""CPU-only CLI regressions using the original task-specific G1 implementations."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
SELECTOR = Path(__file__).with_name("e4f_select_spectral_lr.py")
ORIGINAL = REPO / "tools/stage/e4f_select_spectral_lr.py"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def command(self, task, *args, script=SELECTOR):
        return subprocess.run(
            [sys.executable, "-I", "-B", str(script), "--task", task,
             "--code-dir", str(REPO / "tools/e4f_code" / task), *map(str, args)],
            text=True, capture_output=True, check=False,
        )

    def fixture(self, task):
        """Sixteen results, with the best S score ineligible only for iGSM.

        Different family sizes ensure eligibility cannot accidentally become
        item-weighted; a rare family with poor accuracy must retain equal weight.
        """
        root = self.root / task
        campaign_path = root / "spectral_lr/k0-o22/CAMPAIGN.json"
        report = campaign_path.parent
        panel_hash = hashlib.sha256(b"fixture selection panel").hexdigest()
        campaign = {
            "size": "130m", "eval_root": str(report / "evaluations"),
            "e4f": {"task": task, "stage": "spectral_lr", "block": "k0-o22"},
            "cells": [],
        }
        if task == "igsm":
            campaign["selection_panel"] = {"sha256": panel_hash}
        else:
            campaign["probes"] = {"S": {"sha256": panel_hash}}
        for source in ("A", "M"):
            for arm in ("spectral_p05", "spectral_p1"):
                for i, lr in enumerate((1e-4, 3e-4, 1e-3, 3e-3)):
                    cell_id = f"{source}-{arm}-{lr:g}"
                    cell = {"id": cell_id, "source": source, "arm": arm,
                            "main_lr": lr, "steps": 682}
                    campaign["cells"].append(cell)
                    score = (30, 100, 70, 20)[i]
                    result = {"status": "pass", "cell": cell_id, "main_lr": lr,
                              "select_namex": score + 2, "select_bothx": score - 2,
                              "selection_score": score}
                    if task == "igsm":
                        result["panel_sha256"] = panel_hash
                    write(report / "S" / cell_id / "COMPLETE.json", result)
                    rates = (1.0, 1.0, 0.6, 0.4) if i == 1 else (0.95,) * 4
                    families = {str(level): {"level": level, "official": rate,
                                             "n": 10000 if level < 2 else 1}
                                for level, rate in enumerate(rates)}
                    write(report / "evaluations" / cell_id / "step0682/G1_SUMMARY.json",
                          {"family": families})
        write(campaign_path, campaign)
        return campaign_path

    def select(self, task, campaign, *, script=SELECTOR, name="decision", extra=()):
        out = self.root / f"{task}-{name}.json"
        result = self.command(task, "--campaign", campaign, "--out", out, *extra, script=script)
        return result, out

    def test_both_task_self_tests(self):
        # Every original edge/tie/ineligibility assertion runs with each task's
        # unchanged neighbour function, including all seven required cases.
        for task in ("igsm", "vartrace"):
            with self.subTest(task=task):
                result = self.command(task, "--self-test")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("self-test passed", result.stdout)

    def test_all_family_gate_differs_from_vartrace_without_changing_score(self):
        for task, expected_lr, expected_g1 in (("igsm", 1e-3, 75), ("vartrace", 3e-4, 100)):
            with self.subTest(task=task):
                campaign = self.fixture(task)
                before = {p: p.read_bytes() for p in campaign.parent.rglob("*.json")}
                result, out = self.select(task, campaign)
                self.assertEqual(result.returncode, 0, result.stderr)
                decision = json.loads(out.read_text())
                self.assertEqual(decision["schema"], "e4f-spectral-lr-decision")
                self.assertEqual(set(decision["decision"]),
                                 {f"{s}/{a}" for s in ("A", "M") for a in ("spectral_p05", "spectral_p1")})
                for case in decision["decision"].values():
                    self.assertTrue(case["final"])
                    self.assertEqual(case["best_lr"], expected_lr)
                    self.assertEqual(case["points"][1]["score"], 100)
                    self.assertEqual(case["points"][1]["g1"], expected_g1)
                    self.assertEqual(case["points"][1]["g1_all"], 75)
                for path, content in before.items():
                    self.assertEqual(path.read_bytes(), content, str(path))

    def test_vartrace_decisions_unchanged_from_original(self):
        campaign = self.fixture("vartrace")
        r1, p1 = self.select("vartrace", campaign)
        r2, p2 = self.select("vartrace", campaign, script=ORIGINAL, name="original")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d1, d2 = json.loads(p1.read_text()), json.loads(p2.read_text())
        for key in ("decision", "extend", "unresolved", "complete", "extension_rounds_used"):
            self.assertEqual(d1[key], d2[key], key)

    def test_missing_results_do_not_write_decision(self):
        for task in ("igsm", "vartrace"):
            for relative in ("S/*/COMPLETE.json", "evaluations/*/step0682/G1_SUMMARY.json"):
                with self.subTest(task=task, missing=relative):
                    campaign = self.fixture(task)
                    next(campaign.parent.glob(relative)).unlink()
                    result, out = self.select(task, campaign)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertFalse(out.exists())

    def test_igsm_panel_mismatch_is_rejected(self):
        campaign = self.fixture("igsm")
        result_path = next(campaign.parent.glob("S/*/COMPLETE.json"))
        s = json.loads(result_path.read_text())
        s["panel_sha256"] = "not the registered panel"
        write(result_path, s)
        result, out = self.select("igsm", campaign)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match the registered cell/panel", result.stderr)
        self.assertFalse(out.exists())

    def test_wrong_task_or_block_cannot_produce_a_decision(self):
        for key, value in (("task", "vartrace"), ("block", "k2-o22")):
            with self.subTest(key=key):
                campaign = self.fixture("igsm")
                data = json.loads(campaign.read_text())
                data["e4f"][key] = value
                write(campaign, data)
                result, out = self.select("igsm", campaign)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(out.exists())

    def test_repeated_campaign_is_not_an_extension(self):
        campaign = self.fixture("igsm")
        result, out = self.select("igsm", campaign, extra=("--campaign", campaign))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate grid point", result.stderr)
        self.assertFalse(out.exists())

    def test_no_campaign_or_cells_cannot_pass_vacuously(self):
        result = self.command("igsm")
        self.assertEqual(result.returncode, 2)
        campaign = self.fixture("igsm")
        data = json.loads(campaign.read_text())
        data["cells"] = []
        write(campaign, data)
        result, out = self.select("igsm", campaign)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
