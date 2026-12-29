"""Matched 341+341 optimizer crossover. Only the LR phase repeats, not the data or state."""
import argparse
import gc
import math
import os
from pathlib import Path
import sys
import time

from . import ch_run as ch

D = ch.D
ARMS = ("adamw", "muon")
HALF = 341
WARMUP = 24
AUX = 3e-5
INPUT_PLAN = "3afa3a430c6ccce29c0e5a6302382e66af3ab5efcc4ddc693706ca4f8daf0ac1"
LABELS = ("fork", "adamw_405", "adamw_682", "muon_405", "muon_682")


def factor(index):
    i = index % HALF
    if i < WARMUP:
        return (i + 1) / WARMUP
    progress = (i - WARMUP) / (HALF - WARMUP)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def schedule(opt):
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(opt, factor)


def build_plan(c, t):
    inputs = ch.run.load(c / "input_plan.json")
    training = ch.tt.checked(t)
    if D(inputs) != INPUT_PLAN or D(inputs["spec"]) != D(ch.specification(training)):
        raise ValueError("Frozen 300M recipe or instrumentation changed")
    jobs = inputs["spec"]["B"]
    assert len(jobs) == 16
    lrs = {k: [v * factor(i) for i in range(682)] for k,v in {**ch.mixed.LR,"aux":AUX}.items()}
    for x in lrs.values():
        assert x[:341] == x[341:] and all(y > 0 for y in x)
    return dict(schema=1, inputs=inputs, jobs=jobs, code=ch.probes.sha(Path(__file__)),
                schedule=lrs, half_steps=HALF, warmup_per_half=WARMUP, switch_after=341,
                points=[341,405,682], evaluation="full grid 2048 + transfer 512 + training M 256",
                endpoint="step 682, AM minus MA Rebind valid rate, 4 orders, 2 mirrors, rotation strata balanced",
                controls="AA and MM matched cycles; also report MA-AA, MM-AM, Seen, Rebind-Seen, C, H, greedy and M",
                assignment="A = AdamW 1e-4, M = Muon 1e-3, aux AdamW 3e-5; two continuous shadow histories",
                exposure="same 43648 events once; repeated normalized 341 step LR for both main and auxiliary groups")


def prepare(c, t):
    import torch
    p = build_plan(c,t)
    dst = c / "plan.json"
    if dst.exists() and D(ch.run.load(dst)) != D(p):
        raise ValueError("Incompatible existing plan")
    g = ch.get_panel(c,p["inputs"],"grid")
    panels = [ch.get_panel(c,p["inputs"],"transfer",k) for k in p["inputs"]["transfer"]]
    assert len(g["rows"]) == 2048 and len(panels) == 8
    assert len({x["audit"]["transfer_sha256"] for x in panels}) == 1
    assert all(len(x["transfer"])==512 and len(x["monitor"])==256 for x in panels)
    assert all(min(min(z) for z in x["audit"]["common_map_counts_at_fork"].values())>=1 for x in panels)
    # Verify PyTorch's actual pre-step LR, including its initial step.
    for name,lrs in p["schedule"].items():
        o = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))],lr=max(lrs))
        s = schedule(o)
        for i,rate in enumerate(lrs):
            if s.last_epoch != i or o.param_groups[0]["lr"] != rate:
                raise ValueError((name,i,rate))
            o.step()
            s.step()
    ch.run.save(dst,p)
    print("verified",D(p),"16 parents, 32 paths, repeated 341 rates per group, 80 evaluations")


def check_rates(metrics, parent, arm):
    for i,row in enumerate(metrics):
        active = parent if i < HALF else arm
        if (row["step"]!=i+1 or row["arm"]!=active or row["lr"]!=ch.mixed.LR[active]*factor(i)
                or row["aux_lr"]!=AUX*factor(i)):
            raise ValueError(f"Invalid policy or learning rate at update {i+1}")


def train(q,t,c,training,plan,key,path,device,meta):
    import torch
    sys.path.insert(0,str(ch.probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve() != (ch.probes.VT/"train_surface.py").resolve():
        raise ValueError("Unregistered trainer")
    exp = meta["experiment"]
    parent,mirror = exp["arm"],exp["mirror"]
    rows,ids = ch.curriculum(q,training,exp)
    grid = ch.get_panel(c,plan["inputs"],"grid")
    panel = ch.get_panel(c,plan["inputs"],"transfer",key.rsplit("-",1)[0])
    # The original training manifest is the data and schedule reference at all widths.
    scale = plan.get("scale", {})
    group = scale.get("group", ch.mixed.GROUP)
    micro = scale.get("microbatch", 16)
    base,receipt = ch.sources.stage(group,"base")
    if receipt != scale.get("base", training["base"]):
        raise ValueError("Base checkpoint mismatch")
    def config(arm):
        return tr.TrainConfig(base,Path("train.jsonl"),Path("dev_monitor.jsonl"),path,
                              optimizer=arm,main_lr=ch.mixed.LR[arm],aux_lr=AUX,steps=682,
                              schedule_total_steps=682,microbatch_size=micro,seed=20261022,matmul_precision="tf32")
    tr._seed_everything(20261022)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
    tok=tr._load_tokenizer(base)
    encoded={}
    for rid in sorted(set(ids)):
        row=tr.encode_example(rows[rid],tok,max_context=2048,max_prompt_tokens=1024,max_target_tokens=768)
        encoded[rid]={k:row[k] for k in ("input_ids","labels")}
    ref=ch.run.load(q/f"mixed/mixed/runs/k{exp['rotation']}-o22-m{mirror}-{parent}/trained.json")
    if len(ids)!=43648 or D(encoded)!=ref["encoding_sha256"]:
        raise ValueError("Training events or token encodings differ")
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model=tr._load_model(base,device,"sdpa").train()
    a,aux,pa=tr._optimizers(model,config("adamw"))
    m,_,pm=tr._optimizers(model,config("muon"))
    if any(p["hidden_matrix_count"]!=224 or not p["unique_coverage_pass"] for p in (pa,pm)):
        raise ValueError("Parameter partition mismatch")
    engine=ch.ch_optim.Shadow(a,m,parent)
    opts=(a,m,aux)
    sched=[schedule(o) for o in opts]
    with ch.inference():
        reader,rtok=ch.run.load_model(base,device)
        reader.eval()
    identity=D([meta["plan"],key])
    fork=path/"fork.pt"

    def advance(history,arm,end,ck,ckid):
        engine.arm=arm
        check_rates(history,parent,arm)
        for i in range(len(history),end):
            if any(s.last_epoch!=i for s in sched):
                raise ValueError("Incorrect LR position after resume")
            v=ch.mixed.step_model(model,tr,(engine,aux),sched,encoded,ids[64*i:64*(i+1)],pad,device,micro=micro)
            if v["lr"]!=ch.mixed.LR[arm]*factor(i) or v["aux_lr"]!=AUX*factor(i):
                raise ValueError(f"Bad LR at {i+1}")
            history.append(dict(step=i+1,arm=arm,**v))
            if i%25==0 or i+1==end or i in (341,365):
                print("STEP",key,arm,i+1,v,flush=True)
                ch.run.save(path/(ck.stem+".json"),history)
            if i+1 in (170,341,405,511,682):
                p=engine.ps[0]
                if int(a.state[p]["step"])!=i+1 or int(m.state[p]["step"])!=i+1:
                    raise ValueError("Discontinuous optimizer state")
                ch.save_state(ck,model,opts,sched,history,ckid)
        check_rates(history,parent,arm)
        if len(history)!=end or (end==682 and sum(r["target_tokens"] for r in history)!=ref["target_tokens"]):
            raise ValueError("Wrong token exposure or endpoint")
        return history

    def endpoint(label,history):
        stamp=D([identity,label,history])
        dest=path/(label+".json.gz")
        if dest.exists():
            if ch.run.load(dest)["receipt"]!=stamp:
                raise ValueError("Mismatched completed readout")
            return
        print("EVAL",key,label,flush=True)
        model.zero_grad(set_to_none=True)
        with ch.inference():
            reader.load_state_dict(model.state_dict(),strict=True)
            loss=ch.ch_transfer.monitor(reader,rtok,panel)
            transfer=ch.ch_transfer.evaluate(reader,rtok,panel,batch=ch.BATCH)
        gridout=ch.readout(path,label,reader,rtok,grid,mirror,stamp)
        if len(transfer["predictions"])!=512 or not math.isfinite(loss):
            raise ValueError("Incomplete transfer readout")
        packet=dict(identity=identity,label=label,receipt=stamp,meta=meta,step=len(history),
                    metrics=history,monitor=loss,grid=gridout,transfer=transfer)
        ch.run.save(dest,packet)
        print("EVALUATED",key,label,"train_M",loss,flush=True)

    history=ch.restore(fork,model,opts,sched,identity) if fork.exists() else []
    advance(history,parent,341,fork,identity)
    endpoint("fork",history)
    print("FORK",key,341,flush=True)
    # Counterbalance continuation order across mirrors. Both arms restore the same saved state.
    for arm in (ARMS if mirror==0 else ARMS[::-1]):
        ck=path/(arm+".pt")
        ckid=D([identity,arm])
        if (path/(arm+"_682.json.gz")).exists():
            continue
        metrics=ch.restore(ck,model,opts,sched,ckid) if ck.exists() else ch.restore(fork,model,opts,sched,identity)
        if metrics[:341]!=history:
            raise ValueError("Prefix changed")
        if len(metrics)<=405:
            advance(metrics,arm,405,ck,ckid)
            endpoint(arm+"_405",metrics)
        elif not (path/(arm+"_405.json.gz")).exists():
            raise ValueError("No checkpoint readout at 405")
        advance(metrics,arm,682,ck,ckid)
        endpoint(arm+"_682",metrics)
        ck.unlink(missing_ok=True)
    results={}
    for label in LABELS:
        report=ch.run.load(path/(label+".json.gz"))
        expected=341 if label=="fork" else int(label.split("_")[1])
        if (report["identity"]!=identity or report["metrics"][:341]!=history or
                report["step"]!=expected or report["receipt"]!=D([identity,label,report["metrics"]])):
            raise ValueError("Endpoint is not on this fork")
        check_rates(report["metrics"],parent,label.split("_")[0])
        results[label]=dict(step=expected,monitor=report["monitor"],pooled=report["grid"]["pooled"],
                            by_family=report["grid"]["by_family"],transfer=report["transfer"]["macro"])
    return results


def worker(q,t,c,plan,*,output=None):
    import fcntl
    import torch
    import transformers
    training=ch.tt.checked(t)
    # The scale launcher checks the additional scale-specific plan and output root.
    if output is None:
        if D(plan)!=D(build_plan(c,t)):
            raise ValueError("Queue protocol mismatch")
        output = c
    device=ch.run.setup()
    gpu=torch.cuda.get_device_name(0)
    def priority(key):
        e=plan["jobs"][key]
        p=ch.tt.SEEDS.index(e["seed"])
        # Prefer assigning a whole 4-member comparison to one GPU family.
        started = (output/"runs"/key/"running.json").exists()
        return (not started,int((p in (1,2))!=("H200" in gpu)),p,e["mirror"],e["arm"])
    for key in sorted(plan["jobs"],key=priority):
        path=output/"runs"/key
        path.mkdir(parents=True,exist_ok=True)
        with (path/"lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            done=path/"done.json"
            if done.exists():
                if ch.run.load(done)["meta"]["plan"]!=D(plan):
                    raise ValueError("Invalid run receipt")
                continue
            meta=dict(plan=D(plan),key=key,experiment=plan["jobs"][key],gpu=gpu,start=time.time(),
                      torch=str(torch.__version__),transformers=transformers.__version__,
                      worker=os.environ.get("GPUQ_JOB","unknown"))
            if "scale" in plan:
                meta["group"]=plan["scale"]["group"]
            print("START",key,gpu,meta["plan"],meta.get("group",ch.mixed.GROUP),flush=True)
            ch.run.save(path/"running.json",meta)
            result=train(q,t,c,training,plan,key,path,device,meta)
            ch.run.save(done,dict(meta=meta,end=time.time(),result=result))
            for name in ("fork.pt","adamw.pt","muon.pt"):
                (path/name).unlink(missing_ok=True)
            print("DONE",key,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("No remaining unlocked tasks")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","worker","status"))
    args=parser.parse_args()
    q,t,c=(Path(os.environ[n]).resolve() for n in ("Q","T","S"))
    if args.action=="prepare":
        prepare(c,t)
        return
    plan=ch.run.load(c/"plan.json")
    if args.action=="worker":
        worker(q,t,c,plan)
    else:
        for label in LABELS:
            print(label,len(list(c.glob("runs/*/"+label+".json.gz"))),"/16")
        print("complete paired branches",len(list(c.glob("runs/*/done.json"))),"/16")


if __name__=="__main__":
    main()
