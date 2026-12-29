"""System test the fork, restart, and short-suffix control flow with a 2x2 dummy matrix."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None, "needs pytorch")
class Restart(unittest.TestCase):
    def test_branches(self):
        from tools.order_followup import ch_run as r
        from tools.e4f_code.vartrace.reuse.optim import MuonLM
        with patch.object(sys,"path",[str(r.probes.VT),*sys.path]):
            import train_surface as tr
        model=torch.nn.Linear(2,2)
        obs=torch.nn.Linear(2,2)
        enc={0:dict(input_ids=[1,2],labels=[1,2])}
        examples={0:dict(family_id="f0",name_mapping_index=0)}
        ids=[0]*43648
        token=SimpleNamespace(pad_token_id=0)
        reader=SimpleNamespace()
        monitor=[dict(family_id=f"f{i}") for i in range(16) for _ in range(2)]
        panel=dict(monitor=monitor,rows=[dict(id=str(j),parent_id=str(j//8)) for j in range(8)],sha256="x")
        def make(model,config):
            def adam(ps,lr):
                return torch.optim.AdamW(ps,lr=lr,betas=(.9,.95),weight_decay=0.,foreach=False)
            if config.optimizer=="adamw":
                main=adam([model.weight],1e-4)
            else:
                main=MuonLM([model.weight],lr=1e-3,beta=.95,nesterov=True,ns_steps=5,weight_decay=0.)
            return main,adam([model.bias],3e-5),dict(hidden_matrix_count=224,unique_coverage_pass=True)

        starts=[]
        def step(net,_,opts,sched,*args):
            if sched[0].last_epoch==341:
                starts.append((opts[0].arm,net.weight.detach().clone(),net.bias.detach().clone(),
                               opts[0].a.state[net.weight]["exp_avg"].clone(),
                               opts[0].m.state[net.weight]["momentum_buffer"].clone()))
            for p in net.parameters():
                p.grad=p.detach().clone().add_(.1)
            for opt in opts:
                opt.step()
            for s in sched:
                s.step()
            return dict(target_tokens=1)

        def fake_eval(m,t,p,*args,**kw):
            return dict(rows=p["rows"],pooled={"w":float(m.weight.sum())},by_family={})
        def fake_transfer(*args,**kw):
            if len(starts)==2 and not stopped[0]:
                stopped[0]=True
                raise InterruptedError("simulated handoff")
            return dict(macro={})

        stopped=[False]
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            path=Path(tmp)
            ref=path/"mixed/mixed/runs/k0-o22-m0-adamw/trained.json"
            r.run.save(ref,dict(target_tokens=682,encoding_sha256=r.D(enc)))
            def replace(obj,k,fn):
                stack.enter_context(patch.object(obj,k,fn))
            replace(r,"curriculum",lambda *a:(examples,ids))
            replace(r,"get_panel",lambda *a:panel)
            replace(r,"inference",torch.inference_mode)
            replace(r.sources,"stage",lambda *a:(path,{}))
            replace(tr,"_load_tokenizer",lambda *a:token)
            replace(tr,"encode_example",lambda *a,**kw:enc[0])
            replace(tr,"_load_model",lambda *a:model)
            replace(tr,"_optimizers",make)
            replace(r.run,"load_model",lambda *a:(obs,reader))
            replace(r.mixed,"step_model",step)
            replace(r.ch_grid,"evaluate",fake_eval)
            replace(r.ch_grid,"summarize",lambda rows:dict(pooled={},by_family={}))
            replace(r.ch_transfer,"monitor",lambda *a,**kw:0.)
            replace(r.ch_transfer,"evaluate",fake_transfer)
            replace(torch.cuda,"get_rng_state",lambda *a:torch.get_rng_state())
            replace(torch.cuda,"set_rng_state",lambda *a,**kw:None)
            replace(torch.cuda,"get_device_name",lambda *a:"dummy")
            flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
            stack.callback(setattr,torch.backends.cuda.matmul,"allow_tf32",flags[0])
            stack.callback(setattr,torch.backends.cudnn,"allow_tf32",flags[1])
            stack.enter_context(patch.object(sys,"path",list(sys.path)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            args=(path,path,path,{"base":{}},{},"key",path,"cpu",
                  dict(plan="fixture",experiment=dict(arm="adamw",mirror=0,rotation=0)))
            with self.assertRaises(InterruptedError):
                r.train_b(*args)
            result=r.train_b(*args)
            self.assertEqual([s[0] for s in starts],["muon","no_ns","no_ns","adamw"])
            for marker in starts[1:]:
                for a,b in zip(starts[0][1:],marker[1:]):
                    self.assertTrue(torch.equal(a,b))
            self.assertEqual([result[a]["step"] for a in r.ARMS],[405]*3)
            self.assertEqual(result["final"]["step"],682)
            self.assertEqual(len(list(path.glob("probe-*.json.gz"))),4)
