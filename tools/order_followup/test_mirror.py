"""Local crossover checks. Set MIRROR_TOKENIZER to the cached v1 tokenizer.json for the full panel."""
import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import mirror, mixed, mixed_data, order, probes
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.order_followup import mirror, mixed, mixed_data, order, probes


def fixture():
    v1 = dict(families={}, G1=[])
    for i in (0, 1):
        fid = f"vt{i:02d}"
        template = probes.vt_task.make_template(i)
        n = len(template["slots"])
        names = probes.cvc_names()[:n]
        fam = dict(template=template, orders=[list(range(n))], train_maps=[names],
                   select_maps=[], report_maps=[])
        v1["families"][fid] = fam
        consts = probes.vt_task.instantiate(template, probes.vt_task.rng_for("mirror-test", i))
        v1["G1"].append(dict(probes.render(fam, consts, names, 0), family_id=fid, parent_id=fid + "-parent",
                             order_index=0, name_mapping_index=0, name_mapping_sha256=mixed.digest(names)))
    return v1


class MirrorTests(unittest.TestCase):
    def setUp(self):
        self.v1 = fixture()
        self.sites = list(mirror._sites(self.v1, str.encode))
        self.panel = dict(sites=self.sites, sha256=mixed.digest(self.sites))

    def test_geometry(self):
        self.assertEqual(len(self.sites), 3)
        for site in self.sites:
            fid, s, t = site["family_id"], site["s"], site["t"]
            i, due = site["positions"]["target"]
            j, other = site["positions"]["earlier"]
            self.assertLess(j, i)
            self.assertNotIn(other, (s, due))
            self.assertTrue(site["length_matched"])
            for m, old in enumerate(("y", "x")):
                held = mixed_data.design(self.v1["families"], m)[fid]["held"]
                for key, row in site["texts"].items():
                    self.assertEqual(held[row["names"][t]], [s, due] if key == old else [s])
                    self.assertTrue(order.valid(row, row["target"]))
                    for pos in (i, j):
                        earlier = {line[0] for line in row["gold_lines"][:pos]}
                        rhs = order.premises(row["prompt"])[row["names"][t]]
                        self.assertTrue(set(order.NAME.findall(rhs)) - earlier)

    def _outputs(self):
        by_id = {site["id"]: site for site in self.sites}

        def info(q, job):
            sid, key, point = q["id"].rsplit("/", 2)
            _, m, arm = mixed.JOBS[job]
            return by_id[sid], point, arm, key == ("y", "x")[m], key

        def scores(job, tok, queries, batch):
            for q in queries:
                site, point, arm, old, key = info(q, job)
                logp = [-10.] * len(q["names"])
                logp[site["positions"][point][1]] = -6.
                # A lexical preference, a shared shift and a target-only effect.
                lift = (1. if arm == "adamw" else 2.) if point == "target" else 0.
                logp[site["t"]] = -7. + .4 * (key == "y") + old * (.5 + lift)
                yield dict(id=q["id"], logp=logp, lengths=[6] * len(logp))

        def generate(job, tok, queries, batch):
            for q in queries:
                site, point, arm, old, key = info(q, job)
                row = site["texts"][key]
                pos, _ = site["positions"][point]
                forced = "".join(" " + line[1] for line in row["gold_lines"][:pos])
                self.assertEqual(q["prompt"], row["prompt"] + forced)
                suffix = row["target"][len(forced):]
                if arm == "muon" and old and point == "target":
                    suffix = " zzz = 999." + suffix
                yield dict(id=q["id"], generated_text=suffix, valid=True, stop_reason="eos")

        with patch.object(mirror.infer, "continuations", scores), patch.object(mirror.infer, "generate", generate):
            return {job: mirror.evaluate(job, None, self.panel, batch=2) for job in mixed.JOBS}

    def test_direction_intervals_and_fixed_prefix(self):
        outputs = self._outputs()
        first = next(iter(outputs.values()))["rows"][0]
        for key in mirror.WORDS:
            for result in first["predictions"][key].values():
                self.assertEqual(result["generated_text"], first["site"]["texts"][key]["target"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(mirror, "PANEL", self.panel["sha256"]), \
                patch.object(mirror, "SUPPORT", {"all": (3, 2, 2)}):
            result = mirror.report(outputs, tmp)
            with (Path(tmp) / "contrasts.csv").open(newline="") as file:
                data = list(csv.DictReader(file))
            self.assertTrue((Path(tmp) / "summary.json").exists())
        pooled = result["panels"]["all"]["pooled"]
        est = pooled["muon_minus_adamw"]["target_minus_earlier"]
        for v in [est["lure_log_odds"]["mean"], *est["lure_log_odds"]["ci95"]]:
            self.assertAlmostEqual(v, 1.)
        self.assertAlmostEqual(pooled["muon"]["earlier_old_minus_control"]["lure_log_odds"]["mean"], .5)
        self.assertEqual(pooled["muon"]["target_old_minus_control"]["lure_top"]["mean"], 100.)
        self.assertEqual(est["valid"]["mean"], -100.)
        self.assertEqual(est["answer"]["mean"], 0.)
        raw = {(r["block"], r["mirror"]): float(r["mean"]) for r in data if r["metric"] == "lure_log_odds"
               and r["optimizer"] == "muon" and r["contrast"] == "target_y_minus_x"}
        for block in probes.SCHEDULES:
            self.assertAlmostEqual(raw[block, "0"], 2.9)
            self.assertAlmostEqual(raw[block, "1"], -2.1)
            self.assertAlmostEqual(raw[block, "all"], .4)

    def test_refuses_unpaired_or_corrupt_scores(self):
        outputs = self._outputs()
        with self.assertRaises(ValueError):
            mirror._checked({})
        rows = next(iter(outputs.values()))["rows"]
        with patch.object(mirror, "PANEL", self.panel["sha256"]):
            rows.reverse()
            with self.assertRaisesRegex(ValueError, "unpaired"):
                mirror._checked(outputs)
            rows.reverse()
            rows[0]["predictions"]["x"]["target"]["logp"][0] = float("nan")
            with self.assertRaisesRegex(ValueError, "candidate"):
                mirror._checked(outputs)

    @unittest.skipUnless(os.environ.get("MIRROR_TOKENIZER"), "optional frozen-tokenizer panel check")
    def test_full_design(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.environ["MIRROR_TOKENIZER"])
        data = Path(__file__).resolve().parents[2] / "runs/role_check/vt"
        panel = mirror.build(probes.load(data), tok)
        self.assertEqual(len(panel["sites"]), 672)
        subset = [s for s in panel["sites"] if s["length_matched"]]
        self.assertEqual(len(subset), 208)
        self.assertEqual(len({s["family_id"] for s in subset}), 10)


if __name__ == "__main__":
    unittest.main()
