"""Synthetic CPU checks for direct GSM8K pass@k and paired intervals."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import transfer_report as report
else:
    import transfer_report as report


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.protocol = dict(questions=3, n=4, ks=[1, 2, 4], models=[])

    def add(self, block, arm, counts):
        name = f"{block}_{arm}"
        spec = dict(block=block, arm=arm, name=name)
        self.protocol["models"].append(spec)
        write(self.root / "protocol.json", self.protocol)
        folder = self.root / "runs" / name
        folder.mkdir(parents=True)
        write(folder / "COMPLETE.json", spec)
        rows = []
        for q, count in enumerate(counts):
            for draw in range(4):
                answer = str(1000 + q)
                pred = answer + ".00" if draw < count else None
                rows.append(dict(id=q, draw=draw, gold=f"{1000 + q:,}", prediction=pred,
                                 strict=None, loose=answer, truncated=draw == 2))
        if arm == "muon":
            rows.reverse()
        sample = folder / "samples.jsonl"
        sample.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        return sample

    def test_pass_estimator(self):
        table = report.pass_table(8, [1, 2, 4, 8])
        self.assertEqual(table[0].tolist(), [0.] * 4)
        self.assertEqual(table[8].tolist(), [1.] * 4)
        self.assertEqual(table[2].tolist(), [0.25, 13/28, 11/14, 1.])

    def test_separate_sources_cli(self):
        for b, a, m in (("pretrain_adamw", 1, 2), ("pretrain_muon", 2, 1)):
            self.add(b, "base", [0, 0, 0])
            self.add(b, "adamw", [a] * 3)
            self.add(b, "muon", [m] * 3)
        with patch.object(sys, "argv", ["transfer_report.py", str(self.root)]), redirect_stdout(io.StringIO()):
            report.main()
        r = report.read(self.root / "report.json")
        self.assertEqual(r["draws"], 10000)
        self.assertFalse(r["resample_blocks"])
        self.assertEqual(len(r["models"]), 6)
        self.assertEqual(r["arms"]["adamw"]["pass_pct"]["prediction"]["1"], 37.5)
        self.assertEqual(r["paired"]["prediction"]["1"], dict(muon_minus_adamw_pp=0., ci95_pp=None))
        for block, delta in (("pretrain_adamw", 25.), ("pretrain_muon", -25.)):
            p = r["by_block"][block]["paired"]["prediction"]
            self.assertEqual(p["1"]["ci95_pp"], [delta, delta])
            self.assertEqual(p["4"]["muon_minus_adamw_pp"], 0.)
        row = r["models"]["pretrain_adamw_muon"]
        self.assertAlmostEqual(row["pass_pct"]["prediction"]["2"], 100 * 5 / 6)
        self.assertEqual(row["pass_pct"]["strict"]["4"], 0.)
        self.assertEqual(row["pass_pct"]["loose"]["1"], 100.)
        self.assertEqual(row["parse_pct"], dict(prediction=50., strict=0., loose=100.))
        self.assertEqual(row["truncated_pct"], 25.)
        text = (self.root / "report.md").read_text(encoding="utf-8")
        self.assertIn("descriptive", text)
        self.assertIn("+25.00 [+25.00, +25.00]", text)

    def test_replicates_use_shared_question_indices(self):
        self.add("base", "base", [2, 0, 2])
        self.add("k0", "adamw", [0, 1, 2])
        self.add("k0", "muon", [1, 2, 3])
        self.add("k2", "adamw", [2, 3, 4])
        self.add("k2", "muon", [1, 2, 3])
        r = report.summarize(self.root)
        self.assertTrue(r["resample_blocks"])
        self.assertEqual(r["blocks"], ["k0", "k2"])
        self.assertEqual(r["by_block"]["k0"]["paired"]["prediction"]["1"]["ci95_pp"], [25., 25.])
        self.assertEqual(r["paired"]["prediction"]["1"]["ci95_pp"], [-25., 25.])
        cohort = self.protocol | {"models": self.protocol["models"][:3]}
        subset = report.summarize(self.root, cohort)
        self.assertEqual(subset["blocks"], ["k0"])
        self.assertNotIn("k2_muon", report.markdown(subset))

    def test_reject_bad_sample_sets(self):
        self.add("k0", "adamw", [1, 2, 3])
        path = self.add("k0", "muon", [0, 3, 1])
        lines = path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        for invalid in (dict(id=3), dict(draw=-1), dict(draw=True), dict(gold="0"),
                        dict(prediction="nan"), dict(strict=1234), dict(truncated="yes")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                path.write_text("\n".join([json.dumps(row | invalid), *lines[1:]]), encoding="utf-8")
                report.summarize(self.root)
        for bad in (lines[:-1], lines[1:] + [lines[-1]]):
            path.write_text("\n".join(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                report.summarize(self.root)

    def test_missing_pairs_and_completions(self):
        self.add("k0", "adamw", [0, 1, 2])
        with self.assertRaises(ValueError):
            report.summarize(self.root)
        path = self.add("k0", "muon", [1, 2, 3])
        r = report.summarize(self.root)
        self.assertEqual(r["paired"], r["by_block"]["k0"]["paired"])
        write(path.parent / "COMPLETE.json", dict(arm="adamw"))
        with self.assertRaises(ValueError):
            report.summarize(self.root)
        write(self.root / "protocol.json", self.protocol | {"ks": [0, 5]})
        with self.assertRaises(ValueError):
            report.summarize(self.root)


if __name__ == "__main__":
    unittest.main()
