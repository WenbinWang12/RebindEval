"""Paired role-history grid and state-preserving optimizer counterfactuals on VarTrace."""
import argparse
from contextlib import contextmanager
import gc
import os
from pathlib import Path
import sys
import time
from . import ch_grid, ch_optim, ch_transfer, mixed, probes, run, target_train as tt
from ..role_followup import sources

D=tt.D
STEPS=(48,170,341,511)
ARMS=("adamw","muon","no_ns")
BATCH=32
HERE=Path(__file__).resolve().parent


def specification(training):
    return dict(schema=1,prior=D(training),training=training["config"],
                sources={n:probes.sha(HERE/(n+".py")) for n in
                         ("ch_run","ch_grid","ch_transfer","ch_optim","target_train","mixed",
                          "mixed_data","order","infer","run","target_panel","probes","target_decode")},
                A=training["legacy"],
                B={k:e for k,e in training["jobs"].items() if e["seed"] in tt.SEEDS[:4]},
                post_steps=STEPS,arms=ARMS,branch=[341,405],final=682,
                precision="training TF32 SDPA, evaluation FP32 eager",
                batch=BATCH,primary="C-H and Rebind-Seen; NS5 versus identity at matched per-matrix norm",
                grid_parents_per_family=16,local_parents_per_family=2,
                primary_contrast="Muon minus no_ns, conditional on each actual parent; AdamW as reference",
                equal_fit="fixed training M only, 0.01 if crossed in 341..405; never pick LR on test")


def curriculum(q,training,exp):
    k,m,s=exp["rotation"],exp["mirror"],exp["seed"]
    anchor,rows,checks=tt.audit_input(q,k,m)
    ids=tt.reorder(anchor,k,s)
    if D(checks)!=D(training["training"][f"{k}/{m}"]) or D(ids)!=training["orders"][str(s)]:
        raise ValueError("Mismatch with registered 20-order schedule")
    return rows,ids


def prepare(q,t,c):
    from tokenizers import Tokenizer
    training=tt.checked(t)
    spec=specification(training)
    path=c/"plan.json"
    if path.exists():
        if D(run.load(path)["spec"])!=D(spec):
            raise ValueError("Refusing to change an active experiment")
        return
    folder,base=sources.stage(mixed.GROUP,"base")
    if base!=training["base"] or sources.sha(folder/"tokenizer.json")!=run.TOKENIZER:
        raise ValueError("Base or tokenizer changed")
    tok=Tokenizer.from_file(str(folder/"tokenizer.json"))
    grid=ch_grid.build(probes.load(q/"order/vt","k0-o22"),tok,per_family=16)
    small=ch_grid.small(grid,per_family=2)
    for name,p in (("grid",grid),("small",small)):
        if not p["rows"] or p["sha256"]!=D(p["rows"]):
            raise ValueError("Incorrect grid digest "+name)
        run.save(c/(name+".json.gz"),p)
        print(name,len(p["rows"]),p["sha256"],flush=True)
    audit=dict(grid=grid["audit"],small=small["audit"],transfer={})
    weights={}
    for key in spec["A"]:
        _,r=tt.verify_receipt(q,t,training,key)
        weights[key]=r["weights_sha256"]
    transfer={}
    for key,e in spec["B"].items():
        if e["arm"]!="adamw":
            continue
        stem=key.rsplit("-",1)[0]
        rows,ids=curriculum(q,training,e)
        panel=ch_transfer.panel(q,e["rotation"],e["mirror"],rows,ids,seen_by=341)
        transfer[stem]=D(panel)
        audit["transfer"][stem]=panel["audit"]
        run.save(c/"panels"/(stem+".json.gz"),panel)
        print("audited",stem,len(panel["transfer"]),len(panel["monitor"]),flush=True)
    assert len(transfer)==8 and len(weights)==8 and len(spec["B"])==16
    assert len({a["transfer_sha256"] for a in audit["transfer"].values()})==1
    plan=dict(spec=spec,grid=D(grid),small=D(small),transfer=transfer,weights=weights)
    run.save(c/"audit.json",audit)
    run.save(path,plan)
    print("prepared",D(plan),flush=True)


@contextmanager
def inference():
    import torch
    flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    with torch.random.fork_rng(devices=[0]):
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        try:
            with torch.inference_mode():
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=flags


def get_panel(c,plan,name,stem=None):
    path=c/"panels"/(stem+".json.gz") if stem else c/(name+".json.gz")
    x=run.load(path)
    h=plan[name][stem] if stem else plan[name]
    if D(x)!=h:
        raise ValueError("Invalid panel "+str(path))
    return x


def readout(path,label,model,tok,grid,mirror,receipt):
    """Resume complete groups of parents. No within-parent selection."""
    import torch
    chunk=128
    ids=[r["id"] for r in grid["rows"]]
    records=[]
    for i in range(0,len(ids),chunk):
        target=path/"parts"/label/f"{i:04d}.json.gz"
        rows=grid["rows"][i:i+chunk]
        if i and rows[0]["parent_id"]==grid["rows"][i-1]["parent_id"]:
            raise ValueError("Chunk split a parent")
        if target.exists():
            part=run.load(target)
        else:
            sub=dict(grid,rows=rows,sha256=D(rows))
            with inference():
                out=ch_grid.evaluate(model,tok,sub,mirror,batch=BATCH,decode=True)
            part=dict(receipt=receipt,rows=out["rows"],gpu=torch.cuda.get_device_name(0))
            run.save(target,part)
        if part["receipt"]!=receipt or [r["id"] for r in part["rows"]]!=ids[i:i+chunk]:
            raise ValueError("Mismatch in grid checkpoint")
        records+=part["rows"]
        print("grid",path.name,label,len(records),"/",len(ids),flush=True)
    return dict(sha256=grid["sha256"],rows=records,**ch_grid.summarize(records))


def evaluate_a(q,t,c,training,plan,key,path,device,meta):
    import torch
    weight,r=tt.verify_receipt(q,t,training,key)
    if r["weights_sha256"]!=plan["weights"][key]:
        raise ValueError("Weights changed")
    folder,base=sources.stage(mixed.GROUP,"base")
    if base!=training["base"]:
        raise ValueError("Base revision changed")
    model,tok=run.load_model(folder,device)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    grid=get_panel(c,plan,"grid")
    out=readout(path,"final",model,tok,grid,meta["experiment"]["mirror"],D([meta["plan"],r]))
    run.save(path/"final.json.gz",dict(meta=meta,grid=out,weights=r["weights_sha256"]))
    return dict(pooled=out["pooled"],by_family=out["by_family"])


def save_state(dest,model,opts,sched,metrics,identity):
    import torch
    obj=dict(identity=identity,model=model.state_dict(),metrics=metrics,
             opts=[o.state_dict() for o in opts],sched=[s.state_dict() for s in sched],
             cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(0))
    tmp=dest.with_suffix(".part")
    torch.save(obj,tmp)
    os.replace(tmp,dest)
    print("RESUME POINT",len(metrics),flush=True)


def restore(dest,model,opts,sched,identity):
    import torch
    obj=torch.load(dest,map_location="cpu",weights_only=True)
    if obj["identity"]!=identity or len(obj["metrics"]) not in (48,170,341,405,511,682):
        raise ValueError("Incorrect training snapshot")
    model.load_state_dict(obj["model"],strict=True)
    for o,x in zip(opts,obj["opts"],strict=True):
        o.load_state_dict(x)
    for s,x in zip(sched,obj["sched"],strict=True):
        s.load_state_dict(x)
        if s.last_epoch!=len(obj["metrics"]):
            raise ValueError("Schedule mismatch")
    torch.set_rng_state(obj["cpu"])
    torch.cuda.set_rng_state(obj["cuda"],device=0)
    return obj["metrics"]


def train_b(q,t,c,training,plan,key,path,device,meta,smoke=False):
    from collections import Counter
    import torch
    sys.path.insert(0,str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve()!=(probes.VT/"train_surface.py").resolve():
        raise ValueError("Wrong trainer")
    e=meta["experiment"]
    parent,mirror=e["arm"],e["mirror"]
    rows,ids=curriculum(q,training,e)
    small=get_panel(c,plan,"small")
    grid=get_panel(c,plan,"grid")
    panel=get_panel(c,plan,"transfer",key.rsplit("-",1)[0])
    folder,base=sources.stage(mixed.GROUP,"base")
    if base!=training["base"]:
        raise ValueError("Unexpected base")
    def config(arm):
        return tr.TrainConfig(folder,Path("train.jsonl"),Path("dev_monitor.jsonl"),path,
                              optimizer=arm,main_lr=mixed.LR[arm],aux_lr=3e-5,steps=682,
                              schedule_total_steps=682,microbatch_size=16,seed=20261022,matmul_precision="tf32")
    tr._seed_everything(20261022)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    tok=tr._load_tokenizer(folder)
    encoded={}
    for rid in sorted(set(ids)):
        item=tr.encode_example(rows[rid],tok,max_context=2048,max_prompt_tokens=1024,max_target_tokens=768)
        encoded[rid]={k:item[k] for k in ("input_ids","labels")}
    ref=run.load(q/f"mixed/mixed/runs/k{e['rotation']}-o22-m{mirror}-{parent}/trained.json")
    if D(encoded)!=ref["encoding_sha256"]:
        raise ValueError("Training tokens changed")
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model=tr._load_model(folder,device,"sdpa").train()
    a,aux,partition=tr._optimizers(model,config("adamw"))
    m,_,other=tr._optimizers(model,config("muon"))
    for p in (partition,other):
        if p["hidden_matrix_count"]!=224 or not p["unique_coverage_pass"]:
            raise ValueError("Wrong 300M partition")
    engine=ch_optim.Shadow(a,m,parent)
    opts=(a,m,aux)
    sched=[tr._scheduler(o,48,682) for o in opts]
    with inference():
        reader,rtok=run.load_model(folder,device)
        reader.eval()
    identity=D([meta["plan"],key,smoke])
    ck=path/"resume.pt"
    history=restore(ck,model,opts,sched,identity) if ck.exists() else []
    print("start",key,len(history),"total",len(ids),flush=True)

    def snapshot():
        reader.load_state_dict(model.state_dict(),strict=True)

    def score():
        with inference():
            snapshot()
            z=ch_grid.evaluate(reader,rtok,small,mirror,batch=BATCH)
            z["train_M"]=ch_transfer.monitor(reader,rtok,mini,batch=8)
            return z

    mini=dict(panel,monitor=[])
    cnt=Counter()
    for row in panel["monitor"]:
        f=row["family_id"]
        if cnt[f]<2:
            mini["monitor"].append(row)
            cnt[f]+=1
    if len(mini["monitor"])!=32:
        raise ValueError("Unbalanced step monitor")

    def advance(metrics,arm,end,main):
        engine.arm=arm
        for i in range(len(metrics),end):
            capture=main and (i in STEPS or (smoke and i==1))
            engine.capture=capture
            if capture:
                before=score()
            val=mixed.step_model(model,tr,(engine,aux),sched,encoded,ids[64*i:64*(i+1)],pad,device)
            metrics.append(dict(step=i+1,arm=arm,**val,audit=engine.last))
            if capture:
                pts=engine.probe(lambda _:score())
                if len(pts)!=12:
                    raise ValueError("Incomplete step grid")
                exposure=Counter((rows[j]["family_id"],rows[j]["name_mapping_index"]) for j in ids[:64*i])
                counts={f:[exposure[f,j] for j in range(4)] for f in sorted(cnt)}
                run.save(path/f"probe-{i}.json.gz",dict(identity=identity,step=i,counts=counts,
                                                        before=before,points=pts))
                print("probe",key,i,engine.last,flush=True)
            if (i+1)%25==0 or i+1==end or i==0:
                print(key,arm,i+1,val,flush=True)
                run.save(path/("trajectory-"+arm+".json"),metrics)
            if main and i+1 in (*STEPS,405,682):
                save_state(ck,model,opts,sched,metrics,identity)
        return metrics

    def endpoint(label,metrics,subset,transfer=True):
        # Store the full endpoint atomically. A restarted suffix is computed anew
        # if it had not finished, so no generated chunks from diverging suffixes mix.
        with inference():
            snapshot()
            mon=ch_transfer.monitor(reader,rtok,panel)
            out=ch_grid.evaluate(reader,rtok,subset,mirror,batch=BATCH,decode=True)
            ev=ch_transfer.evaluate(reader,rtok,panel,batch=BATCH) if transfer else None
        save=dict(identity=identity,step=len(metrics),label=label,monitor=mon,
                  grid=out,transfer=ev,metrics=metrics,meta=meta)
        run.save(path/(label+".json.gz"),save)
        print("READOUT",key,label,len(metrics),"M",mon,"n",len(out["rows"]),flush=True)

    if smoke:
        # Exercise real GPU TF32, eager scoring, native endpoints and all arms.
        advance([],parent,2,True)
        for arm in ARMS:
            engine.arm=arm
            mixed.step_model(model,tr,(engine,aux),sched,encoded,ids[128:192],pad,device)
        with inference():
            snapshot()
            ch_grid.evaluate(reader,rtok,dict(small,rows=small["rows"][:8]),mirror,batch=BATCH,decode=True)
            ch_transfer.monitor(reader,rtok,mini)
            ch_transfer.evaluate(reader,rtok,panel,batch=BATCH)
        return {"smoke":True}

    if len(history)<341:
        advance(history,parent,341,True)
    if len(history)==341:
        if not (path/"fork.json.gz").exists():
            endpoint("fork",history,small)
        # Restore both sets of moments, auxiliary state, LR schedules and RNG
        # before every suffix. The native continuation runs last.
        for arm in [x for x in ARMS if x!=parent]+[parent]:
            if arm!=parent and (path/(arm+".json.gz")).exists():
                continue
            history=restore(ck,model,opts,sched,identity)
            if len(history)!=341:
                raise ValueError("Fork origin is not 341")
            advance(history,arm,405,arm==parent)
            endpoint(arm,history,small)
    elif len(history)==405 and not (path/(parent+".json.gz")).exists():
        endpoint(parent,history,small)
    if len(history)<682:
        advance(history,parent,682,True)
    if len(history)!=682 or sum(x["target_tokens"] for x in history)!=ref["target_tokens"]:
        raise ValueError("Training exposure mismatch")
    if not (path/"final.json.gz").exists():
        with inference():
            snapshot()
        out=readout(path,"final",reader,rtok,grid,mirror,D([identity,history]))
        with inference():
            mon=ch_transfer.monitor(reader,rtok,panel)
        run.save(path/"final.json.gz",dict(identity=identity,step=682,monitor=mon,grid=out,meta=meta))
    summary={}
    for name in ("fork",*ARMS,"final"):
        r=run.load(path/(name+".json.gz"))
        if r["identity"]!=identity:
            raise ValueError("Unexpected branch")
        summary[name]=dict(step=r["step"],monitor=r["monitor"],pooled=r["grid"]["pooled"],
                           by_family=r["grid"]["by_family"],
                           transfer=None if name=="final" else r["transfer"]["macro"])
    for i in STEPS:
        x=run.load(path/f"probe-{i}.json.gz")
        if x["identity"]!=identity or len(x["points"])!=12:
            raise ValueError("Missing counterfactual")
    return summary


def worker(q,t,c,action,prefer):
    import fcntl
    import torch
    import transformers
    plan=run.load(c/"plan.json")
    training=tt.checked(t)
    if D(plan["spec"])!=D(specification(training)):
        raise ValueError("Plan or code mismatch")
    device=run.setup()
    gpu=torch.cuda.get_device_name(0)
    jobs=[(s,k,x) for s in "AB" for k,x in plan["spec"][s].items()]
    if action=="smoke":
        jobs=[next(j for j in jobs if j[0]=="B" and j[2]["arm"]=="muon")]
    def priority(job):
        s,k,x=job
        group=x["rotation"]//2 if s=="A" else tt.SEEDS.index(x["seed"])
        return (int(s!=prefer),group,int(x["mirror"]),k)
    for kind,key,exp in sorted(jobs,key=priority):
        if action=="smoke":
            kind="smoke"
        path=c/kind/key
        path.mkdir(parents=True,exist_ok=True)
        with (path/"lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (path/"done.json").exists():
                if run.load(path/"done.json")["meta"]["plan"]!=D(plan):
                    raise ValueError("Wrong completion stamp")
                continue
            meta=dict(plan=D(plan),kind=kind,experiment=exp,key=key,gpu=gpu,
                      start=time.time(),worker=os.environ.get("GPUQ_JOB","test"),
                      torch=str(torch.__version__),transformers=transformers.__version__)
            run.save(path/"running.json",meta)
            print("START",kind,key,gpu,D(plan),flush=True)
            device=run.setup()
            args=(q,t,c,training,plan,key,path,device,meta)
            if kind=="A":
                result=evaluate_a(*args)
            else:
                result=train_b(*args,smoke=kind=="smoke")
            run.save(path/"done.json",dict(meta=meta,end=time.time(),result=result))
            if kind=="B":
                (path/"resume.pt").unlink(missing_ok=True)
            print("DONE",kind,key,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("worker exhausted available tasks",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","worker","status","smoke"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--prefer",choices=("A","B"),default="A")
    a=p.parse_args()
    q,t,c=a.archive.resolve(),a.prior.resolve(),a.root.resolve()
    if a.action=="prepare":
        prepare(q,t,c)
    elif a.action=="status":
        plan=run.load(c/"plan.json")
        for s in "AB":
            keys=plan["spec"][s]
            print(s,sum((c/s/k/"done.json").exists() for k in keys),"/",len(keys))
        print("probes",len(list(c.glob("B/*/probe-*.json.gz"))),"/64")
        print("branches",sum(len(list(c.glob(f"B/*/{s}.json.gz"))) for s in ARMS),"/48")
    else:
        worker(q,t,c,a.action,a.prefer)


if __name__=="__main__":
    main()
