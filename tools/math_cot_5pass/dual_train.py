"""Full SFT of matched dual-query families with separate train-only calibration."""
import json
import math
import random
from statistics import fmean
import time

if __package__:
    from . import train, dual_plan as dp, dual_data, compute_budget, matched_plan
else:
    import train, dual_plan as dp, dual_data, compute_budget, matched_plan

torch=train.torch
require=dp.require


def pairs(model,tok,rows,folder,tag):
    ev=train.evaluation
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device=next(model.parameters()).device
    outputs=[{k:v for k,v in r.items() if k not in ("ids","start")} for r in rows]
    require(len(rows)==2048 and len({(r["pair_id"],r["side"]) for r in rows})==len(rows),"Pair count")
    rng,modes=train.rng_state(),[(m,m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.no_grad(), torch.autocast(device.type,dtype=torch.bfloat16):
            ev._run_batches(rows,outputs,dp.EVAL_BATCH,lambda r:r["start"],
                            lambda b:ev._decode(model,tok,b,pad,device,512))
    finally:
        for m,v in modes:
            m.training=v
        train.restore_rng(rng)
    path=folder/(tag+"_pairs.jsonl")
    with path.open("x",encoding="utf8") as f:
        for r in outputs:
            require(r["correct"]==(r["predicted_answer"]==r["answer"]),r["pair_id"])
            print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)


def replay(args,cfg,model,tok,panels,main,opts,trainer):
    folder=args.out_dir
    root=folder.parent.parent
    proto=dp.read(root/"protocol.json")
    job=dp.read(folder/"claim.json")["job"]
    cal=job["mode"]=="tune"
    fmt=job["format"]
    arm=job["optimizer"]
    require(folder==args.data_dir.parent/"runs"/job["name"] and cfg["revision"]==dp.REVISION,"Wrong run")
    require(all(getattr(args,k)==job[k] for k in ("optimizer","seed","lr","first","mode","smoke")),
            "Unexpected arguments")
    require(not args.smoke and args.microbatch==dp.MICRO and args.eval_batch_size==dp.EVAL_BATCH
            and args.aux_lr==3e-5 and proto==dp.recipe(args.data_dir)
            and all(proto["code"].get(k)==v for k,v in cfg["code_sha256"].items()),"Frozen recipe")
    require(dp.read(folder/"claim.json")["gpu_type"]==cfg["gpu"],"GPU mismatch")
    if cal:
        require(job==dp.tune(fmt,arm,dp.RATES[arm].index(args.lr)),job)
    else:
        require(job in dp.formal(dp.read(root/"selected.json")["rates"]),job)
    def dataset(form):
        return dual_data.materialize(args.data_dir,main,tok,form,args.seed,job["condition"],calibration=cal)
    order,rows=dataset(fmt)
    require(len(order)==32000 and (not rows if cal else len(rows)==2048),"Wrong lengths")
    order_sha=train.digest(order)
    for k in ("first_probe_ids","train_probe_ids"):
        cfg.pop(k)
    cfg.update(job=job,main_order_sha256=order_sha,code_sha256=proto["code"],
               protocol_sha256=dp.digest(root/"protocol.json"))
    trainer.save(folder/"config.json",cfg)
    probes,hashes,points={}, {}, {}
    fit=flops=budget=costs=previous=None
    if not cal:
        other,_=dataset(next(f for f in dp.FORMATS if f!=fmt))
        require(train.digest(other)==order_sha,"Format orders changed")
        layout=dp.read(args.model/"config.json")
        layout["partition"]=cfg["partition"]
        budget=min(compute_budget.cumulative(layout,x,"adamw",dp.MICRO)[-1] for x in (order,other))
        costs=compute_budget.cumulative(layout,order,arm,dp.MICRO)
        flops=matched_plan.cost_bracket(costs,budget)
        del other,_
        required={500,*flops[:2]}
        probe=random.Random("dual-v2-probe-positions").sample(order,640)
        cfg["train_probe_ids"]=[r["id"] for r in probe]
        trainer.save(folder/"config.json",cfg)

    def measure(step):
        tag=f"probe_{step:04d}"
        val=train.evaluation.evaluate(model,tok,probe,folder,tag,generate=False,
                                      batch_size=dp.EVAL_BATCH)
        require(val["n"]==640 and 0<val["nll"]<math.inf,"Invalid training probe")
        probes[step]=val["nll"]

    def decode(step):
        if step in points:
            return
        tag=f"step_{step:04d}"
        pairs(model,tok,rows,folder,tag)
        summary=train.evaluation.evaluate(model,tok,panels["test"],folder,tag+"_test",
                                          generate=True,batch_size=dp.EVAL_BATCH,max_new_tokens=512)
        require(summary["n"]==1319,"Official test count")
        for suffix in ("_pairs.jsonl","_test.jsonl","_test.json"):
            hashes[tag+suffix]=dp.digest(folder/(tag+suffix))
        points[step]=summary["accuracy"]
        print(tag,"official accuracy",points[step],flush=True)

    start=time.monotonic()
    if not cal:
        measure(0)
        previous=train.cpu_copy(model.state_dict())
    losses=[]
    with (folder/"metrics.jsonl").open("x",encoding="utf8",buffering=1) as log:
        for step in range(1,501):
            batch=order[64*(step-1):64*step]
            metric=train.update(trainer.loss_for,model,opts,batch,step,args.lr,tok.eos_token_id,dp.MICRO)
            require(metric["microbatch"]==dp.MICRO and metric["aux_lr"]==train.factor(step)*3e-5,
                    "Microbatch or auxiliary rate changed")
            metric.update(branch="main",seconds=time.monotonic()-start)
            losses.append(metric["train_loss"])
            print(json.dumps(metric,allow_nan=False),file=log)
            if step<=3 or step%10==0:
                print(step,losses[-1],round(metric["seconds"],1),flush=True)
            if cal:
                continue
            if step%10==0 and fit is None:
                measure(step)
                fit=matched_plan.fit_bracket(probes,dp.FIT)
                if fit is not None:
                    lo,hi,_=fit
                    if lo!=step and lo not in points:
                        require(lo==step-10 and previous is not None,"Missing fit endpoint")
                        current=train.cpu_copy(model.state_dict())
                        try:
                            model.load_state_dict(previous,strict=True)
                            decode(lo)
                        finally:
                            model.load_state_dict(current,strict=True)
                        del current
                    required.add(hi)
                    previous=None
                else:
                    previous=train.cpu_copy(model.state_dict()) if step<500 else None
            if step in required:
                decode(step)
    for filename in ("config.json","metrics.jsonl"):
        hashes[filename]=dp.digest(folder/filename)
    trainer.save(folder/"COMPLETE.json",dict(**job,steps=500,seconds=time.monotonic()-start,
        train_loss_last10_mean=fmean(losses[-10:]),main_order_sha256=order_sha,
        hashes=hashes,fit=fit,flops=flops,budget=budget,costs=costs,probes=probes,
        official=points,gpu=cfg["gpu"],protocol_sha256=cfg["protocol_sha256"]))


if __name__=="__main__":
    train.run(train.parse_args(("matched","tune"),__doc__),followup=replay)
