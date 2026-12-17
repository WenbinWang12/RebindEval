"""Synthetic and optional local panel tests for analyze.py. No GPU or network."""
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import analyze as eq
else:
    import analyze as eq


PROBES = Path(os.environ.get("VARTRACE_PROBES", "reports/open_adamw_vt/data"))


def curve(losses):
    return [dict(step=s, gold_nll=l) for s, l in zip(eq.STEPS, losses)]


def synthetic_run(fraction, offset):
    probes = {}
    for probe, n in eq.SIZES.items():
        per = n//16
        probes[probe] = {
            "left_by_family": [(i*7+offset) % per for i in range(16)],
            "right_by_family": [(i*3+offset*2) % per for i in range(16)],
        }
    return dict(probes=probes, uses_step_zero=False, fraction=fraction)


def scalar(runs, blocks, families, rounded=True):
    total, total_gap = 0., 0.
    for b in blocks:
        for p, n in eq.SIZES.items():
            for a in eq.ARMS:
                r = runs[b, a]
                probe = r["probes"][p]
                l = sum(probe["left_by_family"][i] for i in families)
                h = sum(probe["right_by_family"][i] for i in families)
                k = l + r["fraction"] * (h-l)
                sign = 1 if a == "muon" else -1
                if p == "G2":
                    total_gap += sign * 100 * k / n
                if rounded:
                    k = round(k)
                total += sign * (1 if p == "G2" else -1) * math.log((k + .5)/(n-k+.5))
    return total/len(blocks), total_gap/len(blocks)


class EqualFitTest(unittest.TestCase):
    def test_first_crossing(self):
        c = eq.locate(curve([1., .1, .001, .2, .0001]))
        self.assertEqual((c["left_step"], c["right_step"]), (20, 30))
        self.assertFalse(c["uses_step_zero"])
        self.assertAlmostEqual(c["fraction"], .5)
        self.assertAlmostEqual(c["interpolated_step"], 25.)
        self.assertTrue(eq.locate(curve([.1, .01]))["uses_step_zero"])
        self.assertEqual(eq.locate(curve([.01]))["status"], "below_at_start")
        self.assertEqual(eq.locate(curve([.11]*11))["status"], "no_crossing")
        with self.assertRaises(ValueError):
            eq.locate(curve([.1, .099]))
        with self.assertRaises(ValueError):
            eq.locate(curve([.1, .099, .001])[::2])

    def test_reference_and_two_way_draws(self):
        pairs = [(b,a) for b in eq.BLOCKS for a in eq.ARMS]
        runs = {k: synthetic_run(f, i) for i, (k,f) in enumerate(zip(pairs, [.251, .531, .831, .012]))}
        blocks = list(eq.BLOCKS)
        n = 100
        both = eq.compare(runs, blocks, n)
        singles = [eq.compare(runs, [b], n) for b in blocks]
        for probe in eq.SIZES:
            for a in eq.ARMS:
                self.assertAlmostEqual(both["probes"][probe][a+"_pct"],
                                       sum(s["probes"][probe][a+"_pct"] for s in singles)/2)
            self.assertAlmostEqual(both["probes"][probe]["gap_pp"]["mean"],
                                   sum(s["probes"][probe]["gap_pp"]["mean"] for s in singles)/2)
        interaction = both["interaction_logodds"]
        self.assertAlmostEqual(interaction["mean"], sum(s["interaction_logodds"]["mean"] for s in singles)/2)
        self.assertAlmostEqual(interaction["mean"], scalar(runs, blocks, range(16))[0])
        self.assertAlmostEqual(both["fractional_interaction_logodds"]["mean"],
                               scalar(runs, blocks, range(16), False)[0])
        self.assertNotAlmostEqual(interaction["mean"], both["fractional_interaction_logodds"]["mean"])
        rng = np.random.default_rng(eq.SEED)
        bs, fs = rng.integers(0, 2, (n, 2)), rng.integers(0, 16, (n, 16))
        ref = [scalar(runs, [blocks[j] for j in b], f) for b, f in zip(bs, fs)]
        ci = np.percentile(ref, [2.5, 97.5], axis=0)
        np.testing.assert_allclose(interaction["ci95"], ci[:, 0], atol=1e-12)
        np.testing.assert_allclose(both["probes"]["G2"]["gap_pp"]["ci95"], ci[:, 1], atol=1e-12)

    def test_partial_complete_corrupt(self):
        jobs = [dict(id=f"test_{b}_{a}", model="test", optimizer=a, block=b, rotation=rot,
                     seed=seed, lr=1e-4, repo="demo", pretrain_optimizer="Muon", revision="synthetic")
                for b,(rot,seed) in eq.BLOCKS.items() for a in eq.ARMS]
        ids = {}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(eq.PANEL_IDS, ids):
            root = Path(tmp)
            (root/"plan.json").write_text(json.dumps(dict(jobs=jobs)), encoding="utf-8")
            self.assertEqual(eq.analyze(root)["counts"], {"queued": 4})
            for i, job in enumerate(jobs):
                run = root/"runs"/job["id"]
                run.mkdir(parents=True)
                if i == 3:
                    partial = eq.analyze(root)
                    self.assertEqual(partial["counts"], {"crossed": 3, "running": 1})
                    self.assertNotIn("across_blocks", partial["models"]["test"])
                    self.assertEqual(list(partial["models"]["test"]["blocks"]), ["k0"])
                    eq.write_reports(partial, root/"out")
                loss = curve([1., .1, .003])
                (run/"gold_nll.jsonl").write_text("".join(json.dumps(x)+"\n" for x in loss))
                for p, n in eq.SIZES.items():
                    per = n//16
                    panel = [dict(id=f"{f}-{j}", family_id=f, tier=ix%4, parent_id=f"{f}-{j%16}",
                                  gold_answer=j%16) for ix,f in enumerate(eq.FAMILIES) for j in range(per)]
                    identities = sorted((r["id"],r["family_id"],r["parent_id"],r["tier"],r["gold_answer"])
                                        for r in panel)
                    eq.PANEL_IDS[p] = hashlib.sha256(json.dumps(identities,separators=(",",":")).encode()).hexdigest()
                    for step in (20,30):
                        path = run/f"step{step:04d}_{p}.jsonl"
                        path.write_text("".join(json.dumps(dict(r, valid=(j%per < i+step//10)))+"\n"
                                                for j,r in enumerate(panel)))
                (run/"COMPLETE.json").write_text(json.dumps(dict(id=job["id"], status="crossed",
                                                                left_step=20,right_step=30)))
            result = eq.analyze(root)
            self.assertEqual(result["state"], "complete")
            eq.write_reports(result, root/"out")
            with (root/"out"/"summary.csv").open(encoding="utf-8-sig") as f:
                a,b,c = list(csv.DictReader(f))
            self.assertAlmostEqual(float(c["G2_gap_pp"]), 100/48)
            self.assertAlmostEqual(float(c["G1_gap_pp"]), 100/16)
            self.assertAlmostEqual(float(c["interaction_logodds"]),
                                   (float(a["interaction_logodds"]) + float(b["interaction_logodds"]))/2)
            path.write_text(path.read_text().replace("vt00-0", "bad", 1))
            invalid = eq.analyze(root)
            self.assertEqual(invalid["counts"], {"crossed": 3, "invalid": 1})
            self.assertNotIn("across_blocks", invalid["models"]["test"])

    @unittest.skipUnless((PROBES/"probe_M.jsonl").is_file(), "Local v1 panels unavailable")
    def test_reference_panel_ids(self):
        for p, sig in eq.PANEL_IDS.items():
            items = [json.loads(l) for l in (PROBES/f"probe_{p}.jsonl").read_bytes().splitlines()]
            rows = sorted((r["id"], r["family_id"], r["parent_id"], r["tier"], r["answer"]) for r in items)
            self.assertEqual(sig, hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
            self.assertEqual(Counter(r["family_id"] for r in items), {f:eq.SIZES[p]//16 for f in eq.FAMILIES})
        train = [json.loads(l) for l in (PROBES/"probe_M.jsonl").read_bytes().splitlines()]
        for rot in eq.TRAIN_IDS:
            items = [dict(id=r["id"],gold_nll=.01,gold_tokens=5) for r in train if (r["tier"]+rot)%4==0]
            eq.check_train(dict(items=items,gold_nll=.01),rot)


if __name__ == "__main__":
    unittest.main()
