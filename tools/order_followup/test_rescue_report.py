"""Synthetic outcome and pairing checks for rescue_report."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.order_followup import rescue_report as report


def synthetic():
    def rows(group, arm, mode):
        for c in report.CONDITIONS:
            for i in range(256):
                edits = c == "all" and arm == "all" and mode in ("ready", "sham")
                success = not (c == "all" and arm == "all")
                if edits:
                    limit = 8 if mode == "ready" else 4
                    success = i%16 < limit if group == "g" else False
                yield dict(id=f"{c}/{i}", family_id=f"f{i//16:02d}", parent_id=i, mode=mode,
                           condition=c, generated_text=f"{success}/{edits}", stop_reason="eos",
                           valid=success, answer=True, n_unknown=0, n_early=1, n_interventions=int(edits))
    return {f"{g}-{a}":{m:list(rows(g,a,m)) for m in report.MODES}
            for g in report.GROUPS for a in report.ARMS}


@patch.object(report,"GROUPS",["g","h"])
class RescueReportTest(unittest.TestCase):
    def test_paired_outcomes(self):
        outputs = synthetic()
        outputs["g-all"]["ready"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            result = report.report(outputs,tmp)
            self.assertEqual(result,json.loads((Path(tmp)/"summary.json").read_bytes()))
            for name in ("counts","effects","replay_audit"):
                self.assertTrue((Path(tmp)/(name+".csv")).stat().st_size > 0)
        self.assertEqual((result["status"],result["replay_mismatches"]),("complete",0))
        rows = {(r["mode"],r["reference"],r["metric"]):r for r in result["macro"]
                if r["condition"]=="all_minus_seen"}
        self.assertEqual(rows["greedy","level","valid"]["gap"],-100)
        self.assertEqual(rows["ready","greedy","valid"]["gap"],25)
        self.assertEqual(rows["ready","sham","answer"]["gap"],0)
        # The family bootstrap holds both bases fixed despite the difference between them.
        r = rows["ready","sham","valid"]
        self.assertEqual((r["adamw"],r["muon"],r["gap"],r["lo"],r["hi"]),(0,12.5,12.5,12.5,12.5))
        counts = next(r for r in result["macro_counts"] if (r["mode"],r["arm"],r["condition"])
                      == ("ready","muon","all"))
        self.assertEqual((counts["n"],counts["trigger"],counts["valid_help_vs_greedy"],
                          counts["valid_harm_vs_greedy"],counts["valid_help_vs_sham"]),(512,512,128,0,64))

    def test_replay_gate(self):
        outputs = synthetic()
        replay = outputs["g-all"]["replay"]
        replay[0]["generated_text"] = "different"
        replay[1]["stop_reason"] = "token_cap"
        replay[2]["id"] = "unexpected"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"mismatch"):
                report.report(outputs,tmp)
            result = json.loads((Path(tmp)/"summary.json").read_bytes())
            self.assertEqual(result["status"],"failed_audit")
            self.assertEqual(result["replay_mismatches"],3)
            self.assertFalse((Path(tmp)/"effects.csv").exists())

    def test_duplicate_key_and_trace_mismatch(self):
        items = synthetic()["g-none"]["greedy"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            report.index(items+[items[0]],"greedy")
        with self.assertRaisesRegex(ValueError,"Trace"):
            report.observations(dict(items[0],events=[]))


if __name__ == "__main__":
    unittest.main()
