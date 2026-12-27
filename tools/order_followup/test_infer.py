"""CPU checks. Run as python -m unittest discover -s tools/order_followup."""
import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.order_followup import infer, panels, stats, summarize, truncate, run


class ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def __call__(self, texts, add_special_tokens=False):
        return dict(input_ids=[self.encode(s) for s in texts])


class InferenceTests(unittest.TestCase):
    def test_scoring_full_subwords(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(1)
        cfg=LlamaConfig(hidden_size=16,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,
                        intermediate_size=32,vocab_size=256,max_position_embeddings=128)
        model=LlamaForCausalLM(cfg).eval()
        tok=ByteTokenizer()
        sites=[dict(id=str(i),prefix=x,names=["toy","lup","gap"]) for i,x in enumerate(["abc.","Solution:"])]
        rec=infer.continuations(model,tok,sites,batch=4)
        for item,s in zip(rec,sites):
            for i,name in enumerate(s["names"]):
                ids=torch.tensor([tok.encode(s["prefix"]+" "+name+" =")])
                n=len(s["prefix"])
                logits=model(input_ids=ids).logits[0,n-1:-1].log_softmax(-1)
                want=sum(logits[j,v].item() for j,v in enumerate(ids[0,n:]))
                self.assertAlmostEqual(item["logp"][i],want,places=4)
                self.assertEqual(item["lengths"][i],len(name)+3)

    def test_rank_and_scale(self):
        import torch
        x=torch.diag(torch.tensor([5.,3.,2.,1.]))
        cuts=list(truncate.factors(x,[.25,.5,1.]))
        for k,head,alpha in cuts:
            self.assertEqual(int(torch.linalg.matrix_rank(head)),k)
            self.assertAlmostEqual(float(head.norm()),float((alpha*x).norm()),places=5)
        torch.testing.assert_close(cuts[-1][1],x)
        self.assertEqual(next(truncate.factors(0*x,[.5]))[2],0.)

    def test_lure_contrast(self):
        site=dict(classes=["due","early_path","ready_path"],changed_slot=1,lure_class="early_path")
        x=summarize.name_metrics(site,dict(logp=[-4.,-2.,-3.],lengths=[3,3,3]))
        self.assertEqual(x["lure_log_odds"],2.)
        self.assertEqual(x["early_top"],100)
        self.assertEqual(x["due_margin"],-2.)
        y=summarize.name_metrics(site,dict(logp=[-1.,-3.,-2.],lengths=[3,3,3]))
        self.assertEqual(y["early_top"],0)
        self.assertEqual(y["due_top"],100)

    def test_pair_before_averaging(self):
        xx=[("a","f","1",0,dict(x=10)),("a","f","2",0,dict(x=40)),("b","f","1",0,dict(x=20))]
        z=summarize.contrasts(xx,[("b","a")])
        self.assertEqual(z["b__minus__a","x"],(1,1,{"f":10}))
        self.assertEqual(stats.ci({"a":2,"b":2}),[2,2])
        self.assertEqual(stats.ci({"a":2}),(None,None))
        self.assertEqual(len(run.jobs()),40)
        self.assertEqual(len(set(run.jobs())),40)
        self.assertEqual(panels.replace_word("pod + pod. apod","pod","xix"),"xix + xix. apod")


if __name__=="__main__":
    unittest.main()
