"""Synthetic pairing, shuffle and packet checks. No real training or evaluation."""
from collections import Counter
from pathlib import Path
import sys
import unittest
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.order_followup import target_train as tr, target_verify as verify, infer


class OrderTest(unittest.TestCase):
    def test_seed_pairs(self):
        jobs=tr.jobs()
        self.assertEqual(len(jobs),80)
        self.assertNotIn(tr.OLD,tr.SEEDS)
        self.assertEqual(Counter(x["rotation"] for x in jobs.values()),{0:40,2:40})
        for s in tr.SEEDS:
            q=[x for x in jobs.values() if x["seed"]==s]
            self.assertEqual(len({x["rotation"] for x in q}),1)
            self.assertEqual({(x["arm"],x["mirror"]) for x in q},
                             {(a,m) for a in ("adamw","muon") for m in (0,1)})

    def test_same_parents_and_variant_sequence(self):
        anchor=[dict(parent_id=p,id=f"{p}{i}") for i in range(8) for p in "ABCD"]
        original=[x["id"] for x in anchor]
        for k in (0,2):
            self.assertEqual(tr.reorder(anchor,k,tr.OLD),original)
            for s in tr.SEEDS[:4]:
                ids=tr.reorder(anchor,k,s)
                self.assertEqual(Counter(ids),Counter(original))
                self.assertNotEqual(ids,original)
                for p in "ABCD":
                    self.assertEqual([x for x in ids if x.startswith(p)],
                                     [x for x in original if x.startswith(p)])

    def test_native_no_edit(self):
        p="Task\naaa = 1.\nbbb = aaa.\nccc = bbb.\nQuestion: ccc?\n"
        x=dict(family_id='f',parent_id='p',word='x',background=0,id='i',t=1,u=2,pos=0,due=0,s=2,
               names=['aaa','bbb','ccc'],prompt=p,prefix=p,gold_lines=[['aaa','aaa = 1.',1]],
               target=' aaa = 1. Answer: 1',answer=1,all_values={'aaa':1,'bbb':1,'ccc':1})
        g=infer.generation_record(x,x["target"],True)
        r=dict(x,baseline=g,targeted=g,placebo=g,native_name="aaa",hit_t=False,hit_u=False,
               trigger=None,replay_checked=False,logp=[-1.,-2.,-3.],lengths=[2,2,2])
        verify.check_record(x,r)
        with self.assertRaises(ValueError):
            verify.check_record(x,dict(r,hit_t=True))
        with self.assertRaises(ValueError):
            verify.check_record(x,dict(r,placebo=dict(g,valid=not g["valid"])))
