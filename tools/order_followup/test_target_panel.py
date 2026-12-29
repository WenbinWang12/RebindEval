"""Synthetic structural tests. No pretrained model or task files are required."""
from collections import Counter
import unittest
from unittest.mock import patch

from tools.order_followup import mixed_data, order, target_panel as tp


def toy(depth=4):
    slots=[dict(op="const",args=[]) for _ in range(2)]
    slots.extend([dict(op="add",args=[0,1])])
    for i in range(3,depth+2):
        slots.append(dict(op="addc",args=[i-1]))
    n=len(slots)
    template=dict(family=123,query=n-1,slots=slots)
    names=list(range(n))
    return dict(template=template,orders=[names[i%n:]+names[:i%n] for i in range(8)])


class TargetPanel(unittest.TestCase):
    def test_crossover(self):
        families={"sample":toy()}
        packet=tp._assemble(families,str.encode,16)
        data=packet["rows"]
        self.assertEqual(packet["sha256"],tp.vt.digest(data))
        self.assertEqual(len(data),64)
        self.assertEqual(packet["audit"]["parents"],16)
        self.assertEqual(Counter(r["order_index"] for r in data),{j:8 for j in range(8)})
        ds=[mixed_data.design(families,m)["sample"] for m in (0,1)]
        banned=tp._banned("sample",families["sample"]["template"])
        seen=set()
        for i in range(0,len(data),4):
            group=data[i:i+4]
            self.assertEqual([(r["background"],r["word"]) for r in group],[(0,"x"),(0,"y"),(1,"x"),(1,"y")])
            for field in ("parent_id","answer","t","u","pos","due","order_index"):
                self.assertEqual(len({r[field] for r in group}),1)
            c=[tp._key(tp.probes.consts_of(families["sample"],r,r["names"])) for r in group]
            self.assertEqual(len(set(c)),1)
            self.assertNotIn(c[0],banned|seen)
            seen.add(c[0])
            for left,right in (group[:2],group[2:]):
                self.assertEqual(left["forced"],right["forced"])
                self.assertEqual([j for j,(x,y) in enumerate(zip(left["names"],right["names"])) if x!=y],[left["t"]])
            for r in group:
                self.assertTrue(order.valid(r,r["target"]))
                self.assertTrue(r["match"]["u_displaced"])
                self.assertTrue(r["match"]["both_on_path"])
                self.assertEqual(r["prefix"],r["prompt"]+r["forced"])
                self.assertTrue(r["target"].startswith(r["forced"]))
                self.assertEqual(r["prefix"],r["prefix"].rstrip())
                self.assertNotEqual(r["t"],r["u"])
                w={n for n,_ in order.produced(r["forced"])}
                prem=order.premises(r["prompt"])
                for z in (r["t"],r["u"]):
                    name=r["names"][z]
                    self.assertNotIn(name,w)
                    self.assertTrue(set(order.NAME.findall(prem[name]))-w)
                    self.assertTrue(all(z not in d["held"][name] for d in ds))
                for m,d in enumerate(ds):
                    self.assertEqual(r["due"] in d["held"][r["names"][r["t"]]],r["word"]=="yx"[m])
                    self.assertNotIn(r["due"],d["held"][r["names"][r["u"]]])
        self.assertEqual(packet,tp._assemble(families,str.encode,16))

    def test_small_graph_fallback(self):
        data=tp._assemble({"tiny":toy(2)},str.encode,2)
        self.assertEqual(data["audit"]["by_family"]["tiny"]["u_displaced"],0)
        for r in data["rows"]:
            self.assertIsNone(r["placebo_origin"])

    def test_exclusions(self):
        with self.assertRaisesRegex(ValueError,"No eligible"):
            tp._assemble({"too_short":toy(1)},str.encode,2)
        with self.assertRaisesRegex(ValueError,"frozen"):
            tp.build(dict(families={"tiny":toy(2)}),None)
        data=tp._assemble({"tiny":toy(2),"too_short":toy(1)},str.encode,2)
        self.assertEqual(data["audit"]["excluded"],["too_short"])


if __name__=="__main__":
    unittest.main()
