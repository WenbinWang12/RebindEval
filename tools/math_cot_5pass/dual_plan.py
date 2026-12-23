"""Frozen protocol and data-independent scheduling for GSM8K paired queries."""
import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache
from statistics import fmean

if __package__:
    from .matched_plan import REVISION
else:
    from matched_plan import REVISION

HERE = Path(__file__).resolve().parent
FORMATS = ("natural", "equations")
ARMS = ("adamw", "muon")
SEEDS = (20261223, 20261224, 20261225)
TUNE = 20261226
CONDS = ("r0", "r1", "r2", "r3", "uniform")
MICRO = 4
EVAL_BATCH = 32
FIT = .01
RATES = dict(adamw=(1e-8,3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3),
             muon=(3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1))
MID = dict(adamw=7, muon=6)
RULE = "minimum mean training loss over steps 491-500, ties to lower main LR; extend one endpoint only if it wins"
DEP = ("open_adamw_vt/train.py","open_adamw_vt/sources.py","open_adamw_vt/data.py",
       "open_adamw_vt/probes.py","e4f_code/vartrace/reuse/optim.py","analysis/vt_rescore.py",
       "e4f_code/vartrace/vt_generate.py","e4f_code/vartrace/vt_task.py")
FILES = ("dual_plan dual_data dual_worker dual_stats dual_train dual_report frequency_design "
         "frequency_parents frequency_worker train evaluation mathdata matched_plan compute_budget worker").split()
DATA = ("candidate_dual.zip","candidate_manifest.json","train.jsonl","test.jsonl")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def recipe(data):
    sources = [HERE/(k+".py") for k in FILES]+[HERE/"gsm8k_split.csv"]+[HERE.parent/k for k in DEP]
    return dict(version="gsm8k-dual-v2",revision=REVISION,
                code={p.relative_to(HERE.parent).as_posix():digest(p) for p in sources},
                data={k:digest(data/k) for k in DATA},
                arms=list(ARMS),formats=list(FORMATS),seeds=list(SEEDS),conditions=list(CONDS),
                calibration_seed=TUNE,calibration_order="reshuffle of r0_20261223", selection=RULE,
                initial_grid={a:list(RATES[a][MID[a]-1:MID[a]+2]) for a in ARMS},
                search_bounds={a:list(RATES[a]) for a in ARMS},aux_lr=3e-5,
                steps=500,batch=64,microbatch=MICRO,eval_batch_size=EVAL_BATCH,
                formal_runs=60,target_queries=10912,background=21088,
                primary="Step 500 trained-name joint accuracy log-odds interaction, all four rotations, per format and natural minus equations",
                secondary="Uniform, frequency, new names, exact traces, foil and single accuracy; official GSM8K accuracy; common training FLOPs and first fit crossing",
                fit=dict(target=FIT,probe="640 fixed event positions sampled from this training order",stride=10),
                flops="minimum of the two formats' step-500 AdamW estimated training FLOPs within each seed and condition",
                bootstrap="paired training orders and stratified families, 10000 draws")


def tune(fmt,arm,i):
    return dict(name=f"cal_{fmt}_{arm}_{i:02d}",mode="tune",optimizer=arm,lr=RATES[arm][i],
                seed=TUNE,first="A",smoke=False,format=fmt,condition="r0")


def formal(rates):
    return [dict(name=f"{cond}_{seed}_{fmt}_{arm}",mode="matched",optimizer=arm,lr=rates[fmt][arm],
                 seed=seed,first="ABCDE"[i],smoke=False,format=fmt,condition=cond)
            for i,cond in enumerate(CONDS) for seed in SEEDS for fmt in FORMATS for arm in ARMS]


def group(job):
    if job["mode"]=="tune":
        return "cal_"+job["format"]
    return str(job["seed"])


@lru_cache(maxsize=128)
def metric_score(path,mtime,size,sha):
    require(digest(path)==sha, path)
    metrics=[json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(metrics)==500,path)
    for step,r in enumerate(metrics,1):
        require(r["step"]==step and r["microbatch"]==MICRO and r["branch"]=="main"
                and 0<=r["train_loss"]<math.inf,(path,step))
    return fmean(r["train_loss"] for r in metrics[-10:])


def completed(root,job):
    d=root/"runs"/job["name"]
    require(not (d/"FAILED.json").exists(),f"Failed run {d}")
    path=d/"COMPLETE.json"
    if not path.is_file():
        return None
    obj=read(path)
    require(all(obj[k]==v for k,v in job.items()) and obj["steps"]==500, path)
    return obj


def score(root,job):
    res=completed(root,job)
    if res is None:
        return None
    p=root/"runs"/job["name"]/"metrics.jsonl"
    st=p.stat()
    value=metric_score(p,st.st_mtime_ns,st.st_size,res["hashes"]["metrics.jsonl"])
    require(value==res["train_loss_last10_mean"], p)
    return value


def search(root,fmt,arm,lookup=score):
    lo,hi=MID[arm]-1,MID[arm]+1
    scores={}
    while True:
        pending=[]
        for i in range(lo,hi+1):
            if i not in scores:
                job=tune(fmt,arm,i)
                val=lookup(root,job)
                if val is None:
                    pending.append(job)
                else:
                    scores[i]=val
        if pending:
            return pending,None,scores
        best=min(scores,key=lambda k:(scores[k],k))
        if lo<best<hi:
            return [],RATES[arm][best],scores
        if best==lo:
            lo-=1
        else:
            hi+=1
        require(0<=lo and hi<len(RATES[arm]),f"Exhausted LR range for {fmt} {arm}")


def next_stage(root):
    rates={fmt:{} for fmt in FORMATS}
    grid={fmt:{} for fmt in FORMATS}
    pending=[]
    for arm in ARMS:
        for fmt in FORMATS:
            todo,val,scores=search(root,fmt,arm)
            pending.extend(todo)
            rates[fmt][arm]=val
            grid[fmt][arm]=[dict(lr=RATES[arm][i],train_loss_last10_mean=scores[i]) for i in sorted(scores)]
    if pending:
        pending.sort(key=lambda j: abs(int(j["name"].split("_")[-1])-MID[j["optimizer"]]))
        return "calibration", pending, None
    selection=dict(rule=RULE,grid=grid,rates=rates)
    pending=[j for j in formal(rates) if not completed(root,j)]
    return ("formal" if pending else "report"),pending,selection
