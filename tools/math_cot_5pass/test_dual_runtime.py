"""Linux runtime test. Exercise real dual orders, run bookkeeping and score aggregation on CPU."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import os

try:
    import torch
    import transformers
except ImportError:
    torch=None

if __package__:
    from . import dual_plan as dp, dual_report as dr
else:
    import dual_plan as dp, dual_report as dr


@unittest.skipUnless(torch is not None and os.environ.get("DUAL_TEST_MODEL"),"Requires offline model tokenizer")
class Offline(unittest.TestCase):
    def test_runtime(self):
        import dual_train as dt
        tr=dt.train
        model_path=Path(os.environ["DUAL_TEST_MODEL"])
        data=dp.HERE.parents[1]/"data"
        tokenizer=transformers.AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        panels=tr.mathdata.load_data(tokenizer,data)
        main,_=tr.schedule(panels,dp.TUNE,"A")
        trainer=tr.original_trainer()
        def fake_update(loss_for,model,opts,batch,step,lr,pad,microbatch):
            model["index"].fill_(step)
            return dict(step=step,microbatch=microbatch,train_loss=.1,aux_lr=3e-5*tr.factor(step))
        def fake_eval(model,tok,rows,folder,tag,generate,batch_size,max_new_tokens=512):
            probe=not generate
            require=dp.require
            require(len(rows)==(640 if probe else 1319),tag)
            result=dict(n=len(rows),nll=1/(1+float(model["index"])),accuracy=.5)
            if generate:
                require(int(tag[5:9])==int(model["index"]),tag)
                (folder/(tag+".jsonl")).write_text("{}\n")
                trainer.save(folder/(tag+".json"),result)
            return result
        def fake_decode(model, tok, batch, pad, device, max_new_tokens):
            return [dict(correct=True,predicted_answer=p["answer"],generated_text=p["trace"]) for p in batch]
        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.index=torch.nn.Parameter(torch.tensor([0.]),requires_grad=False)
            def __getitem__(self,k):
                return self.index
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"data").symlink_to(data,target_is_directory=True)
            proto=dp.recipe(data)
            trainer.save(root/"protocol.json",proto)
            rates={f:{a:dp.RATES[a][dp.MID[a]] for a in dp.ARMS} for f in dp.FORMATS}
            trainer.save(root/"selected.json",dict(rates=rates))
            with ZipFile(data/"candidate_dual.zip") as z:
                items={r["id"]:r for r in map(json.loads,z.read("eval.jsonl").splitlines())}
            for job in [dp.tune("equations","muon",dp.MID["muon"]),dp.formal(rates)[1]]:
                folder=root/"runs"/job["name"]
                folder.mkdir(parents=True)
                trainer.save(folder/"claim.json",dict(job=job,gpu_type="cpu"))
                args=SimpleNamespace(**job,data_dir=root/"data",out_dir=folder,model=model_path,
                                     aux_lr=3e-5,eval_batch_size=dp.EVAL_BATCH,microbatch=dp.MICRO)
                cfg=dict(revision=dp.REVISION,gpu="cpu",partition={},train_probe_ids=[],
                         first_probe_ids=[],code_sha256={})
                with patch.object(tr,"update",fake_update),patch.object(tr,"rng_state"), \
                     patch.object(tr,"restore_rng"),patch.object(tr.evaluation,"evaluate",fake_eval), \
                     patch.object(tr.evaluation,"_decode",fake_decode):
                    dt.replay(args,cfg,Stub(),tokenizer,panels,main,None,trainer)
                self.assertEqual(dp.score(root,job),.1)
                res=dp.completed(root,job)
                if job["mode"]=="tune":
                    self.assertFalse(res["official"])
                    self.assertFalse(list(folder.glob("step_*")))
                else:
                    self.assertEqual(res["fit"][:2],[90,100])
                    self.assertIn("500",res["official"])
                    for step in res["flops"][:2]:
                        self.assertIn(str(step),res["official"])
                    records=map(json.loads,(folder/"step_0500_pairs.jsonl").read_bytes().splitlines())
                    collapsed=list(dr.collapse(job,records,items))
                    self.assertEqual(len(collapsed),1024)
                    self.assertTrue(all(x["joint"]==x["trace"]==1 for x in collapsed))


if __name__=="__main__":
    unittest.main()
