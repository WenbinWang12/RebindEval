"""Run the matched report CLI on ten synthetic CPU trajectories."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import matched_plan as plan, report
else:
    import matched_plan as plan
    import report


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def write_test(folder, step, arm, i):
    # Both arms agree per question at step 200, with accuracy varying by seed.
    count = 2 if arm == "adamw" else {20: 1, 66: 1, 67: 4}.get(step, 3)
    if step == 200:
        count = 1 + i % 4
    if arm == "adamw" and i == 4 and step == 50:
        count = 0  # Muon misses this target, so AdamW must also be excluded.
    rows = [dict(id=f"test-{k}", gold_answer=str(k), nll=.5, correct=k < count,
                 loose_correct=k < count, parse_failed=False, truncated=False) for k in range(4)]
    if arm == "muon":
        rows.reverse()  # Pair by question ID even when storage order differs.
    tag = folder / f"main_{step:04d}_test"
    write(tag.with_suffix(".json"), dict(n=4, nll=.5, accuracy=count/4, loose_accuracy=count/4,
                                         parse_failure_rate=0., truncation_rate=0.))
    tag.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_run(root, group, arm, i):
    folder = root / "runs" / f"matched_{group}_{arm}"
    folder.mkdir(parents=True)
    meta = dict(optimizer=arm, first=group, lr=plan.RATES[arm], seed=plan.SEED+i, smoke=False)
    write(folder / "COMPLETE.json", dict(meta, steps=500))
    write(folder / "config.json", dict(meta, gpu="GPU", microbatch=plan.MICRO, revision=plan.REVISION,
                                      code_sha256={"trainer": "a"*64}, train_probe_ids=list(range(640)),
                                      main_order_sha256=f"{i:064x}"))
    costs = dict(adamw=[2*s*10**14 for s in range(501)], muon=[3*s*10**14 for s in range(501)])
    with (folder / "metrics.jsonl").open("w", encoding="utf-8") as fp:
        for s in range(1, 501):
            print(json.dumps(dict(step=s, branch="main", train_loss=.1, order_sha256=f"{s:064x}",
                                  microbatch=plan.MICRO, target_tokens=1000, flops=costs[arm][s])), file=fp)
    write(folder / "budget.json", dict(cumulative=costs))
    # Log-linear interpolation reaches .3 at step 15 for AdamW and 25 for Muon.
    curve = [1., .9, .1, .03, .02, .01, .006]
    if arm == "muon":
        curve.insert(1, .95)
        if i == 4:
            curve = curve[:-2]
    for s in range(0, 501, 10):
        write(folder / f"main_{s:04d}_train.json", dict(n=640, nll=curve[min(s//10, len(curve)-1)]))
    steps = set(plan.ANCHORS) | {10, 20, 30, 40, 50, 60}
    if arm == "muon":
        steps.update((66, 67, 133, 134, 266, 267, 333, 334))
    for step in steps:
        write_test(folder, step, arm, i)


def run_cli(root):
    script = Path(__file__).with_name("matched_report.py")
    with (patch.object(report, "N_TEST", 4),
          patch.dict(sys.modules, {"report": report, "matched_plan": plan}),
          patch.object(sys, "argv", [str(script), str(root)]), redirect_stdout(io.StringIO())):
        runpy.run_path(str(script), run_name="__main__")


class MatchedReportTests(unittest.TestCase):
    def test_matching_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "protocol.json", dict(code={"trainer": "a"*64}))
            for i, group in enumerate("ABCDE"):
                for arm in plan.ARMS:
                    write_run(root, group, arm, i)
            run_cli(root)
            result = report.read(root / "report.json")
            self.assertEqual(result["pairs"], 5)
            self.assertEqual(result["learning_rates"], plan.RATES)
            fit = {row["level"]: row for row in result["equal_nll"]}
            first = fit[.3]["by_first_group"]["A"]
            self.assertAlmostEqual(first["adamw"]["effective_step"], 15)
            self.assertAlmostEqual(first["muon"]["effective_step"], 25)
            self.assertAlmostEqual(fit[.3]["interpolated"]["muon_minus_adamw_pp"], 0.)
            self.assertEqual(fit[.01]["coverage"], dict(adamw=5, muon=4))
            self.assertEqual(fit[.01]["groups"], list("ABCD"))
            self.assertEqual(fit[.01]["interpolated"]["adamw"]["accuracy_pct"], 50.)
            self.assertEqual(fit[.003]["n_pairs"], 0)
            self.assertIsNone(fit[.003]["interpolated"])

            budget = result["equal_flops"][0]
            muon = budget["by_first_group"]["A"]["muon"]
            self.assertEqual(muon["left"]["step"], 66)
            self.assertEqual(muon["left"]["budget_error_pct"], -1.)
            self.assertEqual(muon["right"]["step"], 67)
            self.assertEqual(muon["right"]["budget_error_pct"], .5)
            self.assertTrue(muon["before_first_pass"])
            self.assertEqual(budget["measured"]["muon_minus_adamw_pp"], -25.)
            self.assertAlmostEqual(budget["interpolated"]["muon_minus_adamw_pp"], 25.)
            same = result["equal_steps"][1]["measured"]
            self.assertEqual(same["ci95_pp"], [0., 0.])
            self.assertGreater(same["adamw"]["ci95_pct"][1], same["adamw"]["ci95_pct"][0])
            markdown = (root / "report.md").read_text(encoding="utf-8")
            self.assertIn("Unreached", markdown)
            self.assertIn("| 100 | 20.00 |", markdown)

            path = root / "runs" / "matched_A_muon" / "config.json"
            write(path, dict(report.read(path), gpu="different GPU"))
            with self.assertRaises(ValueError):
                run_cli(root)


if __name__ == "__main__":
    unittest.main()
