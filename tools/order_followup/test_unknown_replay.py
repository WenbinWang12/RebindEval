"""Synthetic CPU checks. No checkpoints, experiment outputs or tokenizer downloads."""
from collections import Counter
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.order_followup import unknown_replay as u


def row(k="novel", names=("abc", "def")):
    a, b = names
    return dict(id="parent/"+k, parent_id="parent", family_id="f", names=list(names), k=k,
                prompt=f"Variables:\n{a} = 2.\n{b} = 1.\nQuestion: value?\nSolution:",
                all_values={a:2, b:1}, answer=1, gold_lines=[[a, f"{a} = 2.", 2], [b, f"{b} = 1.", 1]])


class UnknownReplay(unittest.TestCase):
    def setUp(self):
        self.maps = {"f": {"train_maps": [["red","old"], ["cat","dog"]]},
                     "g": {"train_maps": [["fox","cat"]]}}
        self.local, self.total = u.exposure(self.maps)
        self.count = Counter()

    def classify(self, text):
        return u.classify(row(), text, self.local["f"], self.total, len, self.count)

    def test_schedule_duplicates(self):
        def event(f, i):
            return dict(family_id=f, name_mapping_sha256=u.probes.vt_task.digest(self.maps[f]["train_maps"][i]))
        events = [event("f",0), event("f",0), event("f",1), event("g",0)]
        local,total = u.exposure(self.maps, events)
        self.assertEqual(local["f"]["old"], {1:2})
        self.assertEqual(total["cat"], 2)
        with self.assertRaises(ValueError):
            u.exposure(self.maps, events[:-1])

    def test_pairing_and_keys(self):
        rows = [row("all", ("old", "red")), row()]
        self.assertEqual(u.check_panel(rows,self.local,self.total), {"f":1})
        with self.assertRaises(ValueError):
            u.check_panel(rows + [row()], self.local, self.total)
        with self.assertRaises(ValueError):
            u.check_panel([rows[0], dict(row(), parent_id="wrong")], self.local, self.total)
        with self.assertRaises(ValueError):
            u.check_panel([row("all", ("cat","red")), row()], self.local, self.total)

    def test_first_unknown(self):
        self.assertEqual(self.classify(" fox = 7.")["origin"], "other_family")
        self.assertEqual(self.classify(" zip = 7.")["origin"], "outside")
        d = self.classify(" abc = 2. old = 5. foo = 4.")
        self.assertEqual((d["origin"], d["name"], d["due_slot"], d["due_hit"]), ("same_family","old",1,True))
        self.assertEqual(d["matched_negative"], "cat red")
        self.assertEqual(self.count["matched_excess"], .5)
        miss = self.classify(" abc = 2. red = 1.")
        self.assertFalse(miss["due_hit"])
        self.assertEqual(self.count["matched_excess"], 0.)
        self.assertEqual(self.count["exact"], 2)
        self.assertEqual(self.count["clean"], 4)
        with self.assertRaises(ValueError):
            self.classify(" abc = 0. fox = 1.")

    def test_clean_prefix(self):
        for text in (" def = 1. old = 3.", " abc = 2. def = 1. old = 3.", " prefix old = 3."):
            d = self.classify(text)
            self.assertFalse(d["clean"])
            self.assertIsNone(d["due_slot"])
            self.assertIsNone(d["due_hit"])
        self.assertEqual(self.count, Counter(same_family=3))
        self.assertTrue(self.classify(" red = 2.")["due_hit"])

    def test_exclude_present_or_unmatched_names(self):
        local = {"abc":{0:10}, "red":{0:10}, "cat":{1:11}, "fox":{1:20}, "dog":{0:10}}
        def pool(exact):
            return u.controls(local,"red",0,["abc"],lambda n: 2 if n=="dog" else 1,exact)
        self.assertEqual(pool(False), (["red"], ["cat"]))
        self.assertEqual(pool(True), (["red"], []))

    def test_replay_validation(self):
        rec = u.infer.generation_record(row(), " abc = 2. fox = 3.", True)
        raw = dict(group="test", arm="none", rows=[rec])
        counts, errors = u.replay([row()],raw,self.local,self.total,len)
        self.assertEqual(counts[0]["other_family"], 1)
        self.assertEqual(errors[0]["name"], "fox")
        for k,x in (("first_index",0), ("parent_id","bad"), ("valid",True), ("unknown_false",False)):
            with self.assertRaises(ValueError):
                u.verify_record(row(),dict(rec,**{k:x}))

    def test_ratio_of_means_zero_support_and_paired_bootstrap(self):
        counts = []
        for g in ("a","b"):
            for f in ("f","g"):
                for c in u.CONDITIONS:
                    for arm in u.ARMS.values():
                        r = dict.fromkeys(u.COUNTS,0)
                        r.update(n=4, family=f, condition=c, arm=arm, group=g)
                        if c == "novel":
                            r["unknown_false"] = 1 if f=="f" else 3
                            r["same_family"] = int(f=="f")
                        counts.append(r)
        rows = u.metrics(counts)
        index = {(r["condition"], r["metric"], r["denominator"]):r for r in rows}
        x = index["novel","same_family","unknown_false"]
        self.assertEqual(x["adamw"],25.)
        self.assertEqual((x["lo"],x["hi"],x["draws"]), (0.,0.,20000))
        self.assertIsNone(index["all","same_family","unknown_false"]["gap"])
        self.assertEqual(index["all_minus_novel","same_family","unknown_false"]["draws"], 0)
        self.assertEqual(index["all_minus_novel","unknown_false","n"]["draws"], 20000)
        baseline = [dict(r,task="ladder",group="macro") for r in rows if r["denominator"]=="n"]
        self.assertEqual(u.verify_macro(rows,baseline),10)
        baseline[0]["lo"] = -1
        with self.assertRaises(ValueError):
            u.verify_macro(rows,baseline)
        self.assertIn("NOVEL",u.markdown(rows,"test"))


if __name__ == "__main__":
    unittest.main()
