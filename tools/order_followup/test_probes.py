import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import order, probes
else:
    import order, probes

vt_task = probes.vt_task


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        data = Path(cls.tmp.name) / "vt"
        subprocess.run([sys.executable, str(probes.VT / "vt_generate.py"), "--out", str(data)],
                       check=True, stdout=subprocess.DEVNULL)
        cls.v1 = probes.load(data, "k0-o22")
        cls.families = cls.v1["families"]
        cls.trained = {f: probes.trained_slots(cls.families[f]) for f in cls.families}
        cls.seen = {r["parent_id"]: r for r in cls.v1["G1"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reference_is_valid(self, row):
        w = order.walk(row, row["target"])
        self.assertTrue(w["dep"] and w["gold"] and w["first"] is None, row["id"])
        self.assertTrue(order.valid(row, row["target"]))
        self.assertTrue(vt_task.check(row, row["target"])["solution_correct"])

    def test_choice_sites(self):
        ch = probes.choice_sites(self.v1, lambda text: list(text.encode()))
        self.assertEqual(ch["flow"]["parents"], 256)
        self.assertEqual(len({ch["flow"]["sites_" + v] for v in probes.VARIANTS}), 1)
        pool = set(vt_task.name_pool())
        for r in ch["rows"]:
            self.reference_is_valid(r)
            f, names, own = r["family_id"], r["names"], set(self.trained[r["family_id"]])
            if r["variant"] == "seen":
                self.assertIn(names, self.families[f]["train_maps"])
            elif r["variant"] == "rebind":
                self.assertTrue(set(names) <= own)
                self.assertTrue(all(s not in self.trained[f][x] for s, x in enumerate(names)))
            elif r["variant"] == "foreign":
                self.assertTrue(set(names) <= pool and not set(names) & own)
            else:
                self.assertFalse(set(names) & pool)
        by = {}
        for s in ch["sites"]:
            self.assertEqual(s["classes"].count("due"), 1)
            self.assertEqual(s["classes"].count("written"), s["position"])
            self.assertTrue(s["prefix"].endswith("Solution:") or s["prefix"].endswith("."))
            if s["variant"] in ("foreign", "novel"):
                self.assertEqual(s["trained_here"], [])
            by.setdefault((s["parent_id"], s["position"]), []).append(s)
        for group in by.values():
            self.assertEqual(len(group), 4)
            self.assertEqual(len({(tuple(s["classes"]), s["slot"], s["due_kind"]) for s in group}), 1)
        again = probes.choice_sites(self.v1, lambda text: list(text.encode()))
        self.assertEqual(again["sha256"], ch["sha256"])
        dropped = probes.choice_sites(self.v1, lambda text: [len(text)], per_family=1)
        self.assertEqual(dropped["flow"], {"dropped_tokenization": 16})

    def test_ladder(self):
        lad = probes.ladder(self.v1)
        self.assertEqual(lad["flow"]["path_k0"], 256)
        for r in lad["rows"]:
            self.reference_is_valid(r)
            f, names = r["family_id"], r["names"]
            base = probes.source_names(self.families[f], self.seen[r["parent_id"]])
            path, off = probes.roles(self.families[f]["template"])
            moved = [s for s in range(len(names)) if names[s] != base[s]]
            self.assertEqual(moved, r["displaced"])
            self.assertTrue(all(s not in self.trained[f][names[s]] for s in moved))
            self.assertTrue(all(s in self.trained[f][names[s]] for s in range(len(names)) if s not in moved))
            self.assertEqual(r["incoming_slots"], [len(self.trained[f][names[s]]) for s in moved])
            if r["k"] == "all":
                self.assertEqual(len(moved), len(names))
            else:
                self.assertEqual(len(moved), r["k"])
                self.assertTrue(set(moved) <= set(path if r["where"] == "path" else off))
            if r["k"] == 0:
                self.assertEqual((r["prompt"], r["target"]), tuple(self.seen[r["parent_id"]][k] for k in ("prompt", "target")))

    def test_split_design_and_training(self):
        designs = probes.split_design(self.families)
        names = [x for d in designs.values() for x in d["fixed"] + d["rotating"]]
        self.assertEqual(len(names), len(set(names)))
        for f, d in designs.items():
            n = len(self.families[f]["template"]["slots"])
            for s in range(n):
                self.assertEqual(sum(m[s] == d["fixed"][s] for m in d["maps"]), 4)
            self.assertTrue(all(d["held"][x] == [s] for s, x in enumerate(d["fixed"])))
            self.assertTrue(all(len(d["held"][x]) == 2 for x in d["rotating"]))
        train = probes.split_training(self.v1, designs)
        self.assertEqual(train.keys(), self.v1["train"].keys())
        mask = lambda text: re.sub(r"[a-z]{3}", "#", text.split("\n", 1)[1])
        for rid in sorted(train)[::97]:
            a, b = self.v1["train"][rid], train[rid]
            self.assertEqual((a["answer"], mask(a["prompt"]), mask(a["target"])), (b["answer"], mask(b["prompt"]), mask(b["target"])))
            self.assertIn(list(b["all_values"]), designs[b["family_id"]]["maps"])
            self.reference_is_valid({**b, "gold_lines": b["gold_lines"]})

    def test_split_probes(self):
        designs = probes.split_design(self.families)
        sp = probes.split_probes(self.v1, designs)
        self.assertEqual(sp["flow"]["seen"], 256)
        self.assertEqual(sp["flow"]["swap_fixed"], sp["flow"]["fresh_fixed"])
        self.assertEqual(sp["flow"]["swap_rotating"], sp["flow"]["fresh_rotating"])
        self.assertGreater(sp["flow"]["swap_fixed"], 200)
        self.assertGreater(sp["flow"]["swap_rotating"], 200)
        base = {r["parent_id"]: r["names"] for r in sp["rows"] if r["arm"] == "seen"}
        slots = {}
        for r in sp["rows"]:
            self.reference_is_valid(r)
            d = designs[r["family_id"]]
            held = {k: set(v) for k, v in d["held"].items()}
            names, moved, old = r["names"], r["displaced"], base[r["parent_id"]]
            path, _ = probes.roles(self.families[r["family_id"]]["template"])
            self.assertEqual(len(set(names)), len(names))
            self.assertTrue(all(s not in held[names[s]] for s in moved))
            self.assertTrue(all(s in held[names[s]] for s in range(len(names)) if s not in moved))
            if r["arm"] == "seen":
                self.assertIn(names, d["maps"])
            elif r["arm"] == "all_moved":
                self.assertEqual(len(moved), len(names))
            else:
                kind = r["arm"].split("_")[1]
                self.assertEqual(len(moved), 2)
                self.assertTrue(set(moved) <= set(path))
                self.assertTrue(all((old[s] in d["fixed"]) == (kind == "fixed") for s in moved))
                if r["arm"].startswith("swap"):
                    self.assertEqual([names[s] for s in moved], [old[s] for s in reversed(moved)])
                else:
                    self.assertTrue(all(names[s] in d["rotating"] and names[s] not in old for s in moved))
                slots.setdefault((r["parent_id"], kind), set()).add(tuple(moved))
        self.assertTrue(all(len(v) == 1 for v in slots.values()))


if __name__ == "__main__":
    unittest.main()
