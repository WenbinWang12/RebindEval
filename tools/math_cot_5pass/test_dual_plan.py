"""CPU-only tests of the queue and measurements. No GPU is queried or claimed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import dual_plan as dp, dual_worker as dw, dual_report as dr
else:
    import dual_plan as dp, dual_worker as dw, dual_report as dr


class QueueTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        (self.root/"runs").mkdir()

    def test_ranges(self):
        for arm in dp.ARMS:
            for shift in [-2,0,2]:
                idx=dp.MID[arm]+shift
                def lookup(root,j):
                    return abs(j["lr"]-dp.RATES[arm][idx])
                todo,rate,grid=dp.search(self.root,"natural",arm,lookup)
                self.assertFalse(todo)
                self.assertEqual(rate,dp.RATES[arm][idx])
                self.assertEqual(len(grid),3+abs(shift))
            with self.assertRaisesRegex(ValueError,"Exhausted"):
                dp.search(self.root,"natural",arm,lambda root,j: j["lr"])

    def test_metric_and_plan(self):
        stage,pending,sel=dp.next_stage(self.root)
        self.assertEqual((stage,len(pending),sel),("calibration",12,None))
        for j in pending:
            d=self.root/"runs"/j["name"]
            d.mkdir()
            best=j["lr"]==dp.RATES[j["optimizer"]][dp.MID[j["optimizer"]]]
            loss=0.1 if best else 0.5
            log=d/"metrics.jsonl"
            log.write_text("".join(json.dumps(dict(step=i,branch="main",microbatch=dp.MICRO,
                                  train_loss=loss if i>490 else 1-loss))+"\n" for i in range(1,501)))
            dw.write(d/"COMPLETE.json",dict(**j,steps=500,hashes={"metrics.jsonl":dp.digest(log)},
                     train_loss_last10_mean=loss,dev_accuracy=0 if best else 1))
        stage,jobs,sel=dp.next_stage(self.root)
        self.assertEqual(stage,"formal")
        self.assertEqual(len({j["name"] for j in jobs}),60)
        for fmt in dp.FORMATS:
            self.assertEqual(sel["rates"][fmt],{"adamw":3e-5,"muon":3e-4})
        log.write_text("{}\n")
        with self.assertRaises(ValueError):
            dp.next_stage(self.root)

    def test_claiming(self):
        with patch.object(dw.shutil,"disk_usage") as usage:
            usage.return_value.free=10*2**30
            first=dw.advance(self.root,"A","test0")
            second=dw.advance(self.root,"B","test1")
            self.assertNotEqual(first["format"],second["format"])
            self.assertIsNone(dw.advance(self.root,"C","test2"))
            for _ in range(5):
                for kind,fmt in zip("AB",[first["format"],second["format"]]):
                    self.assertEqual(dw.advance(self.root,kind,kind)["format"],fmt)
            self.assertIsNone(dw.advance(self.root,"A","test0"))
            self.assertIsNone(dw.advance(self.root,"B","test1"))
            self.assertEqual(len(list((self.root/"runs").iterdir())),12)

    def test_block_and_stop(self):
        for flag in ("STOP","PAUSE"):
            (self.root/flag).touch()
            self.assertIsNone(dw.advance(self.root,"A","gpu"))
            self.assertEqual(list((self.root/"runs").iterdir()),[])
            (self.root/flag).unlink()
        self.assertEqual(dw.CARDS["ece-drf95318s"],(4,5,6,7))
        self.assertEqual(dw.CARDS["ece-cnc197130s"],(0,1,2,3))

    def test_matched_interpolation(self):
        p={1:{"joint":0.},2:{"joint":1.}}
        self.assertEqual(dr.mix(p,[1,2,.3]),{"joint":.3})
        self.assertIsNone(dr.mix(p,None))


if __name__=="__main__":
    unittest.main()
