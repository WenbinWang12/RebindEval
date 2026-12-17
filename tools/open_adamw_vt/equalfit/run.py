"""Replay a selected training prefix and evaluate the first bracket of the fixed fit target."""
from argparse import Namespace
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(root, j, data_dir, plan):
    src = root / j["source"]
    cfg = read(src/"config.json")
    assert (src/"COMPLETE.json").is_file() and cfg["code_sha256"] == j["code_sha256"]
    for k in ["optimizer","lr","seed","microbatch","offload","repo"]:
        assert j[k] == cfg[k], k
    assert cfg["REVISION"] == j["revision"] == (root/"models"/j["repo"].split("/")[-1]/"REVISION").read_text().strip()
    assert cfg["pretrain_optimizer"] == j["pretrain_optimizer"]
    assert cfg["data"]["rotation"] == j["rotation"] and cfg["data"]["schedule_sha256"] == j["schedule_sha256"]
    assert cfg["steps"] == cfg["schedule_steps"] == 682 and cfg["global_batch"] == 64
    assert cfg["warmup"]==48 and cfg["clip"]==1 and cfg["aux_lr"]==3e-5 and cfg["weight_decay"]==0
    assert all(sha(root/j["code"]/n)==digest for n,digest in j["code_sha256"].items())
    for panel,h in plan["probes"].items():
        assert sha(data_dir / f"probe_{panel}.jsonl")==h, panel
    return cfg


def nll(model, encoded, pad, torch, batchsize):
    """Equal weight per sequence. The target includes EOS. No loss for the prompt."""
    model.eval()
    previous = torch.get_float32_matmul_precision()
    result = []
    try:
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.cuda.matmul.allow_tf32
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            for pos in range(0,len(encoded),batchsize):
                data = encoded[pos:pos+batchsize]
                rows = [v for _,v in data]
                width=max(len(ids) for ids,_ in rows)
                toks = torch.tensor([ids+[pad]*(width-len(ids)) for ids,_ in rows],device="cuda")
                targets = [(i,t) for i,(ids,start) in enumerate(rows) for t in range(start,len(ids))]
                b,t = torch.tensor(targets,device="cuda").unbind(1)
                states = model.model(input_ids=toks,use_cache=False).last_hidden_state
                logits = model.lm_head(states[b,t-1]).float()
                ce = torch.nn.functional.cross_entropy(logits,toks[b,t],reduction="none")
                losses = ce.tolist()
                offset=0
                for uid,(ids,start) in data:
                    count=len(ids)-start
                    assert count>0 and ids[-1]==pad
                    value=statistics.fmean(losses[offset:offset+count])
                    assert math.isfinite(value) and value>=0
                    result.append(dict(id=uid,gold_nll=value,gold_tokens=count))
                    offset+=count
                assert offset==len(losses)
                del states, logits, ce
    finally:
        torch.set_float32_matmul_precision(previous)
        model.train()
    assert len(result)==64
    return statistics.fmean(r["gold_nll"] for r in result),result


def main(root, folder, data_dir, job_id):
    start=time.monotonic()
    plan=read(folder/"plan.json")
    j=next(x for x in plan["jobs"] if x["id"]==job_id)
    cfg=check(root,j,data_dir,plan)
    out=folder/"runs"/job_id
    if (out/"COMPLETE.json").exists() or (out/"gold_nll.jsonl").exists():
        raise FileExistsError(out)
    sys.path.insert(0,str(root/j["code"]))
    import torch
    import transformers
    import train
    import probes
    from data import load_data, _encode
    assert torch.__version__==cfg["torch"] and transformers.__version__==cfg["transformers"]
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES")
    assert Path(train.__file__).resolve()==(root/j["code"]/"train.py").resolve()
    random.seed(j["seed"])
    torch.manual_seed(j["seed"])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model_dir=root/"models"/j["repo"].split("/")[-1]
    kind=read(model_dir/"config.json")["model_type"]
    if kind=="qwen":
        from qwen_tokenizer import build_tokenizer
        from qwen7 import load_model
        tok=build_tokenizer(model_dir)
    else:
        tok=transformers.AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
    events,meta=load_data(tok,data_dir,order_seed=j["seed"],rotation=j["rotation"])
    assert meta==cfg["data"] and len(events)==682*64
    top=[row for row in probes._panel(data_dir/"probe_M.jsonl","M",False)
         if meta["family_exposures"][row["family_id"]]==10240]
    assert len(top)==64 and len({r["family_id"] for r in top})==4
    assert all((r["tier"]+j["rotation"])%4==0 for r in top)
    fixed=list(_encode(tok,top))
    pad=tok.eos_token_id
    if kind=="qwen":
        if j["offload"]:
            from offload import test
            with torch.random.fork_rng():
                test("cuda")
        model=load_model(model_dir)
    else:
        model=transformers.AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
            use_safetensors=True,dtype=torch.float32,attn_implementation="sdpa")
    model=model.cuda().train()
    main_opt,aux,partition=train.optimizers(model,Namespace(optimizer=j["optimizer"],lr=j["lr"],aux_lr=cfg["aux_lr"]))
    assert partition==cfg["partition"]
    if j["offload"]:
        from offload import Offloaded
        main_opt,aux=Offloaded(main_opt),Offloaded(aux)
    for mod in ("train","data","probes","optim","vt_task","vt_generate","vt_rescore","qwen7","qwen_tokenizer","offload"):
        if mod in sys.modules and mod+".py" in j["code_sha256"]:
            assert sha(Path(sys.modules[mod].__file__))==j["code_sha256"][mod+".py"]
    train.save(out/"config.json",dict(**j,gpu=torch.cuda.get_device_name(),nll_precision="fp32",decode="bf16",
        torch=torch.__version__,transformers=transformers.__version__,steps=plan["steps"],target=plan["target"],
        data=meta,partition=partition,runner_sha256=sha(Path(__file__)),plan_sha256=sha(folder/"plan.json")))
    old=[json.loads(line) for line in (root/j["source"]/"metrics.jsonl").read_bytes().splitlines()]
    assert len(old)==682
    left=right=None
    cache=None
    latest=None
    status="no_crossing"
    micro=j["microbatch"]
    with (out/"gold_nll.jsonl").open("x",buffering=1) as losslog, (out/"metrics.jsonl").open("x",buffering=1) as trace:
        for step in range(683):
            if step:
                rows=sorted(events[(step-1)*64:step*64],key=lambda r:len(r[0]))
                scale=train.factor(step-1)
                main_opt.param_groups[0]["lr"]=j["lr"]*scale
                aux.param_groups[0]["lr"]=cfg["aux_lr"]*scale
                total=torch.zeros((),device="cuda")
                for i in range(0,64,micro):
                    loss=train.loss_for(model,rows[i:i+micro],pad)
                    loss.backward()
                    total+=loss.detach()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                main_opt.step()
                aux.step()
                model.zero_grad(set_to_none=True)
                orig=old[step-1]
                tokens=sum(len(ids)-n for ids,n in rows)
                assert orig["step"]==step and orig["lr"]==j["lr"]*scale and orig["target_tokens"]==tokens
                value=total.item()
                assert math.isfinite(value)
                print(json.dumps(dict(step=step,seconds=time.monotonic()-start,train_loss=value,
                     reference_loss=orig["train_loss"],lr=orig["lr"],grad_norm=norm.item(),target_tokens=tokens)),file=trace)
            if step not in plan["steps"]:
                continue
            val,details=nll(model,fixed,pad,torch,min(8,micro))
            entry=dict(step=step,gold_nll=val,items=details)
            print(json.dumps(entry,allow_nan=False),file=losslog)
            print("M",step,val,round(time.monotonic()-start,1),"s",flush=True)
            if val <= plan["target"]:
                if not step:
                    status="below_at_start"
                else:
                    left,right=latest,step
                    status="crossed"
                break
            if step<682:
                latest=step
                prev_nll=val
                # One CPU copy of the last above-target state. Never write weights to shared storage.
                with torch.no_grad():
                    if cache is None:
                        cache={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
                    else:
                        for k,t in model.state_dict().items():
                            cache[k].copy_(t,non_blocking=False)
    del main_opt,aux
    gc.collect()
    torch.cuda.empty_cache()
    outputs={}
    if status=="crossed":
        # Original G1/G2 prompts, greedy settings, batch sizes, EOS handling and scorer.
        probes._SIZES={"G1":256,"G2":768}
        for point in (right,left):
            if point==left:
                model.load_state_dict(cache,strict=True)
                cache=None
                restored,_=nll(model,fixed,pad,torch,min(8,micro))
                if not math.isclose(restored,prev_nll,rel_tol=1e-5,abs_tol=1e-7):
                    raise RuntimeError(f"Restored NLL mismatch: {restored} vs {prev_nll}")
            print("Scoring",point,flush=True)
            outputs[point]=probes.evaluate(model,tok,data_dir,out,point,False)
            assert set(outputs[point])=={"G1","G2"}
    digests={p.name:sha(p) for p in out.iterdir() if p.suffix in (".jsonl",".json")}
    train.save(out/"COMPLETE.json",dict(id=job_id,status=status,left_step=left,right_step=right,
        outputs=outputs,last_step=step,elapsed=time.monotonic()-start,sha256=digests,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print(status,job_id,left,right,flush=True)


if __name__=="__main__":
    main(*[Path(v).resolve() for v in sys.argv[1:4]],sys.argv[4])
