"""Synthetic, paired fixtures only. No model or corpus required."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.order_followup import target_report as tr


def synthetic(legacy=False, pattern="family"):
    def rows(r, i, mirror, arm):
        for f in range(2):
            for p in range(1+f):
                for b in (0,1):
                    for w in ("x","y"):
                        old = w == ("y","x")[mirror]
                        # All prompts in a family share the same arm-specific
                        # effect. Family 1 has twice as many parents as family 0.
                        effect = {"family": f==0, "seed": i<5, "rotation": r==2}[pattern]
                        hit = old and effect
                        hit_u = not old and arm=="adamw"
                        def result(ok):
                            return dict(valid=ok,answer=True,generated_text=str(ok),stop_reason="eos")
                        yield dict(family_id=f"f{f}",parent_id=p,background=b,word=w,
                                   id=f"{f}-{p}-{b}-{w}",baseline=result(False),
                                   targeted=result(hit and arm=="muon"),placebo=result(False),
                                   hit_t=hit,hit_u=hit_u,replay_checked=hit or hit_u)
    return {(r, tr.LEGACY_SEED if legacy else 500+10*r+i, m, a):list(rows(r,i,m,a))
            for r in (0,2) for i in range(1 if legacy else 10)
            for m in (0,1) for a in tr.ARMS}


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


@patch.object(tr.stats,"DRAWS",1000)
class TargetReportTests(unittest.TestCase):
    def test_weighting_and_mirror_pairing(self):
        outputs = synthetic()
        outputs[0,500,0,"adamw"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            s = tr.report(outputs,path)
            self.assertEqual(json.loads((path/"summary.json").read_bytes()), s)
            self.assertEqual((s["orders"],s["endpoints"],s["parents"]),(20,80,3))
            p = s["primary"]
            self.assertEqual(p["mean"],50.)
            self.assertAlmostEqual(p["seed_lo95"],50.)
            self.assertAlmostEqual(p["seed_hi95"],50.)
            self.assertEqual((p["family_lo95"],p["family_hi95"]),(0.,100.))
            self.assertAlmostEqual(p["crossed_hi95"],100.)
            self.assertEqual(len(read(path/"primary_cells.csv")),40)
            old = {r["metric"]:r for r in read(path/"effects.csv")
                   if r["arm"]=="muon" and r["history"]=="old"}
            for k in ("targeted_help_valid","hit_t","targeted_gain_valid","targeted_valid"):
                self.assertEqual(float(old[k]["mean"]),50.)
            for k in ("targeted_harm_valid","targeted_gain_answer","hit_u"):
                self.assertEqual(float(old[k]["mean"]),0.)
            raw = next(r for r in read(path/"raw_counts.csv")
                       if (r["arm"],r["history"])==("muon","old"))
            self.assertEqual((int(raw["hit_t"]),int(raw["n"])),(80,240))

    def test_variation_over_orders_and_fixed_strata(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=tr.report(synthetic(pattern="seed"),tmp)["primary"]
            self.assertEqual((a["family_lo95"], a["family_hi95"]),(50.,50.))
            self.assertLess(a["seed_lo95"],50.)
            self.assertGreater(a["seed_hi95"],50.)
            self.assertAlmostEqual(a["crossed_lo95"],a["seed_lo95"])
            b=tr.report(synthetic(pattern="rotation"),tmp)["primary"]
            # Differences between the two fixed rotations are never sampled as
            # differences between training order seeds.
            for axis in ("seed","family","crossed"):
                self.assertAlmostEqual(b[axis+"_lo95"],50.)
                self.assertAlmostEqual(b[axis+"_hi95"],50.)

    def test_placebo_sign_and_harm(self):
        x=synthetic(legacy=True)
        for (_,_,m,a), rows in x.items():
            for d in rows:
                d["baseline"]=dict(valid=True,answer=True)
                d["targeted"]=dict(d["baseline"])
                d["placebo"]=dict(d["baseline"])
                if a=="adamw" and d["hit_u"]:
                    d["placebo"]["valid"]=False
        with tempfile.TemporaryDirectory() as tmp:
            # AdamW old minus control is -100 pp, so the interaction is +100.
            self.assertEqual(tr.report(x,tmp,legacy=True)["primary"]["mean"],100.)
            eff=read(Path(tmp)/"effects.csv")
            harm=next(r for r in eff if r["arm"]=="adamw" and r["history"]=="control"
                      and r["metric"]=="placebo_harm_valid")
            self.assertEqual(float(harm["mean"]),100.)

    def test_legacy_stays_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = tr.report(synthetic(legacy=True),tmp,legacy=True)
            self.assertEqual((s["orders"],s["endpoints"]),(1,8))
            self.assertEqual({r["rotation"] for r in read(Path(tmp)/"by_seed.csv")},{"both"})
            self.assertIsNone(s["primary"]["seed_lo95"])
            self.assertIsNone(s["primary"]["crossed_hi95"])
            with self.assertRaisesRegex(ValueError,"separate"):
                tr.report(synthetic(),tmp)

    def test_guards(self):
        x=synthetic()
        for m in (0,1):
            for a in tr.ARMS:
                x[2,500,m,a]=x.pop((2,520,m,a))
        with self.assertRaisesRegex(ValueError,"independent"):
            tr._orders(x,False)
        x=synthetic()
        del x[0,500,0,"adamw"]
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            tr._orders(x,False)
        x=synthetic(legacy=True)
        rows=next(iter(x.values()))
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            tr._collect(x,tr._orders(x,True))
        r=rows[0]
        r["hit_t"]=r["hit_u"]=True
        with self.assertRaisesRegex(ValueError,"overlapping"):
            tr._features(r)
        r["hit_t"]=r["hit_u"]=False
        r["placebo"]["valid"]=True
        with self.assertRaisesRegex(ValueError,"untriggered"):
            tr._features(r)


if __name__=="__main__":
    unittest.main()
