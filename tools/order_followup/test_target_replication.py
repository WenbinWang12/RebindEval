"""Synthetic checks that the order-seed replication retains the original estimand."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.order_followup import mirror, mixed, run, stats, target_replication as rep, test_mirror


class ReplicationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        fixture = test_mirror.MirrorTests()
        fixture.setUp()
        self.original = fixture._outputs()
        panel = fixture.panel
        for obj,key,val in ((mirror,"PANEL",panel["sha256"]),
                            (mirror,"SUPPORT",{"all":(3,2,2),"length_matched":(3,2,2)}),
                            (stats,"DRAWS",400),
                            (rep.target_report,"ORDERS_PER_ROTATION",2)):
            p=patch.object(obj,key,val)
            p.start()
            self.addCleanup(p.stop)
        jobs = {}
        lookup = {}
        for job,(block,m,a) in mixed.JOBS.items():
            for i in range(2):
                r=int(block[1])
                name=f"{job}-{i}"
                jobs[name]=dict(rotation=r,seed=900+r+i,mirror=m,arm=a)
                lookup[name]=job
        training = dict(jobs=jobs)
        evaluation = dict(training=mixed.digest(training),replication=mirror.PANEL)
        run.save(root/"training.json",training)
        run.save(root/"evaluation.json",evaluation)
        self.paths=[]
        for name,job in lookup.items():
            path=root/f"replication/raw/{name}.json.gz"
            self.paths.append(path)
            run.save(path,dict(**self.original[job],meta=dict(job=name,kind="replication",
                                                               protocol=mixed.digest(evaluation))))

    def test_legacy_parity(self):
        out=self.root/"report"
        s=rep.report(self.root,out)
        self.assertEqual(s,run.load(out/"summary.json"))
        self.assertEqual((s["orders"],s["endpoints"]),(4,16))
        with (out/"by_seed.csv").open() as f:
            self.assertEqual({int(r["seed"]) for r in csv.DictReader(f)},set(range(900,904)))
        with (out/"effects.csv").open() as f:
            effects={(r["arm"],r["contrast"],r["metric"]):r for r in csv.DictReader(f)
                     if r["panel"]=="all"}
        sites,cells=mirror._checked(self.original)
        for metric in mirror.METRICS:
            for block,m,a,c,fs in mirror._estimates(sites,cells,metric):
                if block==m=="all":
                    row=effects[a,c,metric]
                    for key in ("mean","seed_lo95","seed_hi95"):
                        self.assertAlmostEqual(float(row[key]),sum(fs.values())/len(fs))
                    lo,hi=stats.ci(fs)
                    self.assertAlmostEqual(float(row["family_lo95"]),lo)
                    self.assertAlmostEqual(float(row["family_hi95"]),hi)
        self.assertEqual(float(effects["muon_minus_adamw","target_minus_earlier","valid"]["mean"]),-100.)

    def test_immediate_lure_and_variable_order(self):
        for path in self.paths:
            packet=run.load(path)
            desc=run.load(self.root/"training.json")["jobs"][packet["meta"]["job"]]
            if desc["arm"]!="muon" or desc["seed"]%2:
                continue
            word=("y","x")[desc["mirror"]]
            for row in packet["rows"]:
                site=row["site"]
                text=site["texts"][word]
                p=row["predictions"][word]["target"]
                head=mirror._forced(text,site["positions"]["target"][0])
                p["generated_text"]=head+" "+text["names"][site["t"]]+" = 999999."
                p["metrics"]=mirror._metrics(site,word,"target",p)
            run.save(path,packet)
        summary=rep.report(self.root,self.root/"report")
        ix={r["metric"]:r for r in summary["panels"]["all"]["interactions"]
            if r["contrast"]=="target_minus_earlier"}
        for key in ("next_lure","lure_first_error","lure_and_invalid"):
            r=ix[key]
            self.assertEqual((r["mean"],r["positive"],r["tied"]),(50.,2,2))
            self.assertLess(r["seed_lo95"],50.)
            self.assertGreater(r["crossed_hi95"],50.)
            self.assertAlmostEqual(r["family_lo95"],50.)

    def test_missing_mismatched_and_corrupt_inputs(self):
        first=self.paths[0]
        for field,value,why in (("protocol","other","Mixed protocol"),
                                ("kind","targeted","Wrong endpoint"),
                                ("job","wrong","Wrong endpoint")):
            packet=run.load(first)
            old=packet["meta"][field]
            packet["meta"][field]=value
            run.save(first,packet)
            with self.assertRaisesRegex(ValueError,why):
                rep.report(self.root,self.root/"bad")
            packet["meta"][field]=old
            run.save(first,packet)
        packet=run.load(first)
        packet["rows"][0]["predictions"]["x"]["target"]["metrics"]["valid"]=-1.
        run.save(first,packet)
        with self.assertRaisesRegex(ValueError,"Wrong mirror record"):
            rep.report(self.root,self.root/"bad")
        first.unlink()
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            rep.report(self.root,self.root/"bad")


if __name__=="__main__":
    unittest.main()
