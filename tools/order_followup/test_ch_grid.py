"""Offline tests using synthetic slot templates and mocked next-token outputs."""
import unittest
from unittest.mock import Mock, patch

from tools.order_followup import ch_grid as grid
from tools.order_followup.test_target_panel import toy


def panel():
    return grid._assemble({"a":toy(2), "b":toy(4)},str.encode,4)


class Grid(unittest.TestCase):
    def test_structural_panel(self):
        data = panel()
        self.assertEqual(data["sha256"],grid.vt.digest(data["rows"]))
        self.assertEqual(data,panel())
        self.assertEqual(data["audit"]["parents"],8)
        self.assertEqual(len(data["rows"]),64)
        small = grid.small(data,1)
        self.assertEqual(len(small["rows"]),16)
        self.assertEqual(small["rows"][:8],data["rows"][:8])
        for a,b in zip(data["rows"][::2],data["rows"][1::2]):
            self.assertEqual(a["c"],1)
            self.assertEqual(b["c"],-1)
            self.assertEqual(a["forced"],b["forced"])
            self.assertEqual(a["answer"],b["answer"])
            self.assertEqual(a["names"][a["due"]],b["names"][b["t"]])
            self.assertEqual(a["names"][a["t"]],b["names"][b["due"]])
            self.assertEqual(a["names"][a["t"]],a["y"])
            self.assertEqual(a["names"][a["due"]],a["x"])
            self.assertTrue(a["match"]["length_matched"])
            for r in (a,b):
                prem = grid.order.premises(r["prompt"])
                written = {w for w,_ in grid.order.produced(r["forced"])}
                prev = {w for w,_ in grid.order.produced(r["earlier_prefix"][len(r["prompt"]):])}
                for slot in ("t","due"):
                    name = r["names"][r[slot]]
                    deps = set(grid.order.NAME.findall(prem[name]))
                    self.assertTrue(deps-prev)
                    self.assertEqual(bool(deps-written),slot=="t")
                for m,hist in enumerate(r["history"]):
                    self.assertEqual(hist["exposure_maps"],[4,4])
                    for i,held in enumerate(hist["held"]):
                        self.assertNotIn(r["t"],held)
                        self.assertEqual(r["due"] in held, r["kind"]=="target" and i!=m)
                        self.assertEqual(len(held),1+(i!=m))

    def test_four_cell_identity_and_greedy(self):
        p=grid.small(panel(),1)
        model = Mock(training=True)
        index={r["id"]:r for r in p["rows"]}
        def score(model,tok,rows,batch):
            out=[]
            for q in rows:
                r=index[q["id"]]
                c,h=r["c"],2*mirror-1
                z=0.5+3*c+2*h+c*h if r["kind"]=="target" else 2*c
                if q["prefix"] == r["earlier_prefix"]:
                    z=h
                lp=[-10.+z if name==r["x"] else -10. for name in q["names"]]
                out.append(dict(id=r["id"],logp=lp,lengths=[6]*len(lp)))
            return out
        forks = [dict(delta=2.,entropy=1.,ranks=[1,2]) for _ in p["rows"]]
        decoded=[dict(id=r["id"],generated_text=r["target"][len(r["forced"]):],
                      stop_reason="answer_line") for r in p["rows"]]
        got=[]
        with patch.object(grid.infer,"continuations",score), patch.object(grid,"_forks",return_value=forks), \
                patch.object(grid.infer,"generate",return_value=decoded):
            for mirror in (0,1):
                fast=grid.evaluate(model,None,p,mirror)
                out=grid.evaluate(model,None,p,mirror,decode=True)
                got.append(out["pooled"])
                for k,v in fast["pooled"].items():
                    self.assertAlmostEqual(v,out["pooled"][k])
                self.assertEqual(set(out["by_family"]),{"a","b"})
                self.assertEqual(grid.summarize(out["rows"])["pooled"],got[-1])
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    grid.summarize(out["rows"][1:])
                with self.assertRaisesRegex(ValueError,"repeated"):
                    grid.summarize(out["rows"]*2)
        for k,v in dict(C=3,H=2,I=1,intercept=.5,aligned=5,conflict=1,earlier_H=1,
                        H_minus_earlier=1,neutral_C=2,neutral_H=0,
                        choose_due=100,choose_other=0,choose_unready=0,answer=100,valid=100,
                        valid_aligned=100,valid_conflict=100).items():
            self.assertAlmostEqual((got[0][k]+got[1][k])/2,v,k)
        model.train.assert_called_with(True)

    def test_pair_tie_and_invalid_trajectory(self):
        row=panel()["rows"][0]
        scores=dict(id=row["id"],logp=[-8.]*len(row["names"]),lengths=[6]*len(row["names"]))
        prev=dict(id=row["id"],logp=[-8.]*2,lengths=[6,6])
        pred=dict(id=row["id"],generated_text=" Answer: 100",stop_reason="answer_line")
        fork=dict(delta=0.,entropy=1.,ranks=[1.5,1.5])
        out=grid._record(row,0,scores,pred,fork,prev)
        m=out["metrics"]
        for k,v in dict(pair_tie=100,unready_top=50,unready_top_all=100/len(row["names"]),
                        signed_rank=0,valid=0,answer=0,choose_other=100,
                        no_false_invalid=100,missing_head=100).items():
            self.assertAlmostEqual(m[k],v)
        with self.assertRaisesRegex(ValueError,"Bad candidate"):
            grid._record(row,0,dict(prev,id="bad"))


if __name__=="__main__":
    unittest.main()
