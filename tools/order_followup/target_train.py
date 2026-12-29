"""Matched, independently reshuffled training blocks for the VarTrace single-site test."""
import argparse
from collections import Counter, defaultdict, deque
import random
from pathlib import Path
import sys

from . import mixed, mixed_data, probes, run
from ..role_followup import sources

D = mixed.digest
SEEDS = tuple(range(2026122801, 2026122821))
OLD = 20261022
LEGACY = {job:dict(rotation=int(b[1]),seed=OLD,mirror=m,arm=a)
          for job,(b,m,a) in mixed.JOBS.items()}
FILE = Path(__file__).resolve()


def jobs():
    return {f"k{k}-s{s}-m{m}-{a}": dict(rotation=k,seed=s,mirror=m,arm=a)
            for i,s in enumerate(SEEDS) for k in [2*(i%2)]
            for m in (0,1) for a in mixed.LR}


def shuffle_indices(n,k,seed):
    indices=list(range(n))
    random.Random(int(D(["vt-e1-order",k,seed])[:16],16)).shuffle(indices)
    return indices


def reorder(anchor, k, seed):
    """Undo the original parent shuffle. Keep each parent's chronological variant sequence."""
    parents=[None]*len(anchor)
    series=defaultdict(deque)
    for j,e in zip(shuffle_indices(len(anchor),k,OLD),anchor,strict=True):
        parents[j]=e["parent_id"]
        series[parents[j]].append(e["id"])
    return [series[parents[j]].popleft() for j in shuffle_indices(len(anchor),k,seed)]


def audit_input(q,k,m):
    v1=probes.load(q/"order/vt",f"k{k}-o22")
    ds=mixed_data.design(v1["families"],m)
    rows,anchor,exposure=mixed_data.train_rows(v1,ds,m)
    legacy=run.load(q/"mixed/mixed/plan.json")["panels"][f"k{k}-o22-m{m}"]
    check=dict(exposure=exposure, design_sha256=D(ds),events_sha256=D(anchor),
               training_sha256=D([[key,rows[key]["prompt"],rows[key]["target"]] for key in sorted(rows)]))
    if any(D(legacy[n])!=D(v) for n,v in check.items()):
        raise ValueError(f"Different training materials in k{k} m{m}")
    return v1["schedule"],rows,check


def plan_for(q):
    config=mixed.protocol()
    origin=run.load(q/"mixed/mixed/plan.json")
    if D(config)!=D({k:v for k,v in origin.items() if k!="panels"}):
        raise ValueError("Original mixed protocol changed")
    base,receipt=sources.stage(mixed.GROUP,"base")
    out=dict(code=probes.sha(FILE),origin=D(origin),base=receipt,config=config,
             designed_factor="vt-e1-order parent shuffle, fixed trainer and base", legacy=LEGACY,
             seeds=list(SEEDS), jobs=jobs(), training={}, orders={}, controls={})
    for k in (0,2):
        for m in (0,1):
            anchor,rows,checks=audit_input(q,k,m)
            out["training"][f"{k}/{m}"]=checks
        original=Counter(e["id"] for e in anchor)
        for s in (20261021,OLD,20261023):
            path=q/f"order/vt/schedules/schedule_k{k}_s{s}.jsonl"
            ids=reorder(anchor,k,s)
            if ids!=[e["id"] for e in probes.rows(path)]:
                raise ValueError("Failed published order replay")
            out["controls"][f"{k}/{s}"]=D(ids)
        for s in sorted({v["seed"] for v in out["jobs"].values() if v["rotation"]==k}):
            ids=reorder(anchor,k,s)
            if Counter(ids)!=original or len(ids)!=43648:
                raise ValueError("Exposure mismatch")
            out["orders"][str(s)]=D(ids)
    if len(set(out["orders"].values()) | set(out["controls"].values()))!=26:
        raise ValueError("Expected 20 unique new orders and 6 replay controls")
    return out


def prepare(q,t):
    dst=t/"training.json"
    obj=plan_for(q)
    if dst.exists() and D(run.load(dst))!=D(obj):
        raise ValueError("Refusing to overwrite an incompatible run")
    if not dst.exists():
        run.save(dst,obj)
    print(D(obj),len(obj["orders"]),"orders",len(obj["jobs"]),"training jobs",
          len(obj["controls"]),"published schedules replayed",flush=True)


def checked(t):
    x=run.load(t/"training.json")
    if (x["code"]!=probes.sha(FILE) or D(mixed.protocol())!=D(x["config"])
            or x["jobs"]!=jobs() or x["legacy"]!=LEGACY):
        raise ValueError("Frozen training recipe changed")
    return x


def train(q,t,plan,key,device):
    """Only the schedule varies. Reuse original mixed trainer including its fixed torch seed."""
    import torch
    import transformers
    sys.path.insert(0,str(probes.VT))
    import train_surface as tr
    if Path(tr.__file__).resolve()!=(probes.VT/"train_surface.py").resolve():
        raise ValueError("Wrong trainer")
    exp=plan["jobs"][key]
    k,m,s=exp["rotation"],exp["mirror"],exp["seed"]
    anchor,rows,checks=audit_input(q,k,m)
    ids=reorder(anchor,k,s)
    if D(checks)!=D(plan["training"][f"{k}/{m}"]) or D(ids)!=plan["orders"][str(s)]:
        raise ValueError("Not the registered schedule")
    folder,base=sources.stage(mixed.GROUP,"base")
    if base!=plan["base"]:
        raise ValueError("Unexpected base")
    dest=t/"trained"/key
    dest.mkdir(parents=True,exist_ok=True)
    meta=dict(job=key,steps=682,plan=D(plan),audit=D(checks),base=base,condition=exp,
              events_sha256=D(ids),torch=str(torch.__version__),transformers=transformers.__version__,
              gpu=torch.cuda.get_device_name(0))
    if (dest/"trained.json").exists():
        return
    mixed.train(folder,tr,rows,ids,exp["arm"],dest,682,device,meta)


def verify_receipt(q,t,plan,key,hash_weight=True):
    prior=key in LEGACY
    dest=q/"mixed/mixed/runs"/key if prior else t/"trained"/key
    experiment=LEGACY[key] if prior else plan["jobs"][key]
    receipt=run.load(dest/"trained.json")
    metrics=run.load(dest/"metrics.json")
    if (receipt["job"]!=key or receipt["steps"]!=682 or receipt["base"]!=plan["base"]
        or receipt["plan"]!=(plan["origin"] if prior else D(plan))
        or len(metrics)!=682 or D(metrics)!=receipt["metrics_sha256"]
        or (hash_weight and sources.sha(dest/"weights.pt")!=receipt["weights_sha256"])):
        raise ValueError("Invalid weight receipt "+key)
    if not prior:
        k,m,s=experiment["rotation"],experiment["mirror"],experiment["seed"]
        ref=run.load(q/f"mixed/mixed/runs/k{k}-o22-m{m}-{experiment['arm']}/trained.json")
        if (receipt["condition"]!=experiment or receipt["events_sha256"]!=plan["orders"][str(s)]
            or receipt["audit"]!=D(plan["training"][f"{k}/{m}"])
            or any(receipt[f]!=ref[f] for f in ("encoding_sha256","target_tokens"))):
            raise ValueError("Training materials changed "+key)
    return dest/"weights.pt",receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare",))
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    prepare(a.archive.resolve(),a.root.resolve())
