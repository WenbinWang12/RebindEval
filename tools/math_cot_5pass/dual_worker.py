"""OSU-only queue for calibrated, paired dual-query training."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import socket
import time

if __package__:
    from . import dual_plan as dp, dual_data, mathdata
    from .frequency_worker import coordinate, write
else:
    import dual_plan as dp, dual_data, mathdata
    from frequency_worker import coordinate, write

CARDS={"ece-cnc197130s":(0,1,2,3),"ece-drf95318s":(4,5,6,7)}


def init(root,model):
    root.mkdir(exist_ok=True)
    for x in ("logs","runs"):
        (root/x).mkdir(exist_ok=True)
    spec=dp.recipe(root/"data")
    dp.require(dp.read(root/"protocol.json")==spec,"Changed code or data")
    dp.require((model/"REVISION").read_text().strip()==dp.REVISION,"Wrong model")
    mathdata.verified(model/"tokenizer.json")
    shards=list(model.glob("*.safetensors"))
    dp.require(sorted(s.stat().st_size for s in shards)==[1183919744,4966315264],"Incomplete model")


def status(root):
    runs=root/"runs"
    counts=Counter()
    for folder in sorted(runs.iterdir()):
        if not folder.is_dir():
            continue
        state=next((k for k in ("COMPLETE","FAILED") if (folder/(k+".json")).exists()),"claimed")
        counts["tune" if folder.name.startswith("cal_") else "formal",state]+=1
        if state!="COMPLETE":
            log=folder/"metrics.jsonl"
            print(folder.name,state,len(log.read_bytes().splitlines()) if log.exists() else 0)
    for k in ("tune","formal"):
        print(k,{s:counts[k,s] for s in ("COMPLETE","FAILED","claimed")})
    print("flags", {k:(root/k).exists() for k in ("PAUSE","STOP","DONE.json","selected.json")})
    for p in sorted((root/"logs").glob("*.json")):
        d=dp.read(p)
        if time.time()-d['time']<85:
            print(p.stem, d['gpu'],d['state'])


def advance(root,kind=None,gpu=None):
    with coordinate(root):
        if any((root/k).exists() for k in ("STOP","PAUSE","DONE.json","reporting.json")):
            return
        try:
            stage,pending,selection=dp.next_stage(root)
            if selection is not None:
                path=root/"selected.json"
                if path.exists():
                    dp.require(dp.read(path)==selection,"Inconsistent training loss selection")
                else:
                    write(path,selection)
            if stage=="report":
                write(root/"reporting.json",dict(pid=os.getpid(),host=socket.gethostname(),time=time.time()))
            else:
                if not kind or shutil.disk_usage(root).free < 8*2**30:
                    return
                for j in pending:
                    d=root/"runs"/j["name"]
                    if d.exists():
                        continue
                    bind=root/f"device_{dp.group(j)}.json"
                    if bind.exists() and dp.read(bind)["gpu"]!=kind:
                        continue
                    if not bind.exists():
                        write(bind,dict(gpu=kind))
                    d.mkdir()
                    write(d/"claim.json",dict(job=j,gpu_type=kind,gpu=gpu,time=time.time(),
                                              host=socket.gethostname(),pid=os.getpid()))
                    return j
                return
        except Exception as e:
            write(root/"queue_error.json",dict(error=repr(e),time=time.time()))
            (root/"PAUSE").touch()
            raise
    try:
        if __package__:
            from .dual_report import report
        else:
            from dual_report import report
        report(root)
        write(root/"DONE.json",dict(formal=60,time=time.time(),summary=dp.digest(root/"results.json")))
    except Exception as e:
        write(root/"report_error.json",dict(error=repr(e),time=time.time()))
        (root/"PAUSE").touch()
        (root/"reporting.json").unlink(missing_ok=True)
        raise


def preflight(root,model):
    import train, dual_train
    train.original_trainer()
    tok=train.transformers.AutoTokenizer.from_pretrained(model,local_files_only=True,use_fast=True)
    data=train.mathdata.load_data(tok,root/"data")
    main,_=train.schedule(data,dp.TUNE,"A")
    print("Checked base tokenizer, all 7473 training rows and 1319 test rows.")
    calibrating=dual_data.order_ids(root/"data",dp.TUNE,"r0",True)
    for seed in dp.SEEDS:
        for cond in dp.CONDS:
            ids=dual_data.order_ids(root/"data",seed,cond)
            dp.require(ids!=calibrating,"Calibration order reused")
    print("Checked all 15 formal schedules and independent calibration order.")
    for cal in (True,False):
        seed,cond=(dp.TUNE,"r0") if cal else (dp.SEEDS[0],"r0")
        signatures=[]
        for fmt in dp.FORMATS:
            order,rows=dual_data.materialize(root/"data",main,tok,fmt,seed,cond,calibration=cal)
            dp.require(len(order)==32000 and len(rows)==(0 if cal else 2048),"Wrong panel size")
            signatures.append(train.digest(order))
            layout=dp.read(model/"config.json")
            costs=[dual_train.compute_budget.cumulative(layout,order,arm,dp.MICRO)[500] for arm in dp.ARMS]
            print("cal" if cal else "formal",fmt,len(order),len(rows),signatures[-1],costs,flush=True)
        dp.require(len(set(signatures))==1,"Unpaired example IDs")
    print("PREFLIGHT_OK",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--model",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ("status","init","preflight"):
        g.add_argument("--"+flag,action="store_true")
    g.add_argument("--idle-gpu",type=int)
    args=p.parse_args()
    root=args.root=args.root.resolve()
    if args.status:
        return status(root)
    args.model=args.model.resolve()
    init(root,args.model)
    if args.init:
        print("Verified",dp.digest(root/"protocol.json"))
        return
    if args.preflight:
        return preflight(root,args.model)
    host=socket.gethostname().split(".")[0]
    dp.require(args.idle_gpu in CARDS.get(host,()),"GPU is outside the OSU project allocation")
    import worker
    device=worker.query(args.idle_gpu,"gpu=name")
    dp.require(("H100" if host=="ece-cnc197130s" else "H200") in device,"GPU model mismatch")
    args.microbatch=dp.MICRO
    args.eval_batch_size=dp.EVAL_BATCH
    advance(root)
    worker.watch(args,claim=advance,script="dual_train.py",all_claimed=lambda _:False)


if __name__=="__main__":
    main()
