"""Synthetic family pairs and pre-recorded interpolation weights. No model required."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import spectral_rescue_report as spec
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.order_followup import spectral_rescue_report as spec


def sites():
    return [dict(family_id=f, parent_id=f+"-parent", position=0, id=f+"/"+tag, variant=tag,
                 changed_slot=1, lure_class="early_path", classes=["due", "early_path"], frequency=2,
                 trained_here=[1] if tag == "lure_old" else [], names=["abc", word])
            for f in ("a", "b") for tag, word in zip(spec.LURES, ("xyz", "def"))]


def packet(p, block, step):
    effect = p == 1 and step == 682
    lift = (1.5 if block == "k0" else 2.5) * effect
    choice = [dict(id=s["id"], lengths=[2, 2], logp=[-2., -3. + lift * (s["variant"] == "lure_old")])
              for s in sites()]
    modes = {}
    for mode in spec.rescue_decode.MODES:
        modes[mode] = []
        for f in ("a", "b"):
            for c in spec.CONDITIONS:
                valid = c == "seen" or (effect and c == "all" and mode in ("ready", "combined"))
                modes[mode].append(dict(condition=c, family_id=f, parent_id=f+"-parent",
                                        valid=valid, answer=True, generated_text=str(valid)))
    return dict(modes=modes, choice=choice)


def fixture(path):
    outputs, rows = {}, []
    for lr, block in ((.0003, "k0"), (.0003, "k2"), (.0001, "k0")):
        for p in (0., .5, 1.):
            arm = f"{block}_lr{lr}_p{p}"
            a, b = (320, 460) if block == "k2" and p == .5 else (460, 682)
            reached = lr != .0001 or p != 0.
            rows.append(dict(arm=arm, lr=lr, p=p, status="crossed" if reached else "not reached",
                             left_step=a, right_step=b, fraction=.5, left_nll=.02, right_nll=.005))
            for step in ({682, a, b} if reached else {682}):
                outputs[arm, step] = packet(p, block, step)
    spec.stats.save_csv(path, rows)
    return outputs


class SpectralRescueTests(unittest.TestCase):
    def test_equal_fit_and_paired_direction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(spec, "SUPPORT", (2, 2, 2)):
            fit = Path(tmp) / "equal_fit.csv"
            outputs = fixture(fit)
            summary = spec.report(outputs, sites(), fit, tmp)
            with (Path(tmp) / "per_arm.csv").open(newline="") as file:
                per_arm = list(csv.DictReader(file))
            self.assertTrue((Path(tmp) / "contrasts.csv").exists())
            self.assertTrue((Path(tmp) / "summary.json").exists())
        self.assertEqual(summary["nodes"], 18)
        missing, = summary["unavailable_contrasts"]
        self.assertEqual(missing["missing_arms"], ["k0_lr0.0001_p0.0"])
        self.assertEqual(missing["readout"], "equal_fit")
        self.assertFalse(any(r["readout"] == "equal_fit" and r["lr"] == .0001 for r in summary["contrasts"]))
        self.assertTrue(any(r["left_step"] == "320" and r["right_step"] == "460" for r in per_arm))
        for readout, scale in (("endpoint", 1.), ("equal_fit", .5)):
            rows = {(r["mode"], r["condition"], r["quantity"], r["metric"]): r
                    for r in summary["contrasts"] if r["block"] == "fixed_rotations_mean"
                    and r["readout"] == readout}
            odds = rows["choice", "early", "old_minus_control", "lure_log_odds"]
            for key in ("mean", "lo95", "hi95"):
                self.assertAlmostEqual(odds[key], 2.*scale)
            self.assertEqual(rows["choice", "early", "old_minus_control", "lure_top"]["mean"], 100.*scale)
            self.assertEqual(rows["ready", "all", "rescue_vs_greedy", "valid"]["mean"], 100.*scale)
            self.assertEqual(rows["ready", "all", "rescue_vs_sham", "valid"]["mean"], 100.*scale)
            self.assertEqual(rows["ready", "all", "rescue_vs_greedy", "answer"]["mean"], 0.)
            self.assertEqual(rows["ready", "novel", "rescue_vs_greedy", "valid"]["mean"], 0.)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit = Path(tmp) / "equal_fit.csv"
            outputs = fixture(fit)
            del outputs[next(iter(outputs))]
            with self.assertRaisesRegex(ValueError, "nodes missing"):
                spec.report(outputs, sites(), fit, tmp)
        with patch.object(spec, "SUPPORT", (2, 2, 2)):
            parents = spec._panel(sites())
            with self.assertRaisesRegex(ValueError, "counterpart"):
                spec._panel(sites()[:-1])
            rec = packet(1., "k0", 682)
            rec["modes"]["replay"][0]["generated_text"] = "changed"
            with self.assertRaisesRegex(ValueError, "Replay"):
                spec._outcomes(rec, sites(), parents)


if __name__ == "__main__":
    unittest.main()
