"""One interruptible GPU worker. Legacy replication, 20 paired orders, two readouts per new model."""
import argparse
import gc
from pathlib import Path
import time

from . import mechanism, mirror, mixed, probes, run, target_decode, target_panel, target_train as tr
from ..role_followup import sources

D = tr.D
FRESH = "aa4907133d92f4dcf8280c4dd2e27f58220cfee7c76a8a34795fa2d46102afed"
HERE = Path(__file__).resolve().parent
READOUTS = ("legacy", "targeted", "replication")


def protocol(training):
    code = {name:probes.sha(HERE/(name+".py")) for name in (
        "target_train","target_worker","target_panel","target_decode","mirror","mechanism","run",
        "mixed_data","panels","order","infer","probes")}
    return dict(training=D(training),fresh=FRESH,replication=mirror.PANEL,
                code=code,batch=32,chunks={"fresh":128,"replication":48},precision="fp32_eager",
                primary="valid: targeted minus placebo, old minus control, Muon minus AdamW",
                exposure="20 distinct parent shuffles; rotations 0 and 2 balanced, fixed base and recipe",
                bootstrap="20000 draws by family, stratified order, and both crossed")


def prepare(q,t,training):
    from tokenizers import Tokenizer
    plan=protocol(training)
    path=t/"evaluation.json"
    if path.exists() and run.load(path)!=plan:
        raise ValueError("Changed protocol. Do not mix protocols.")
    base,_=sources.stage(mixed.GROUP,"base")
    if sources.sha(base/"tokenizer.json")!=run.TOKENIZER:
        raise ValueError("Tokenizer mismatch")
    tok=Tokenizer.from_file(str(base/"tokenizer.json"))
    v=probes.load(q/"order/vt","k0-o22")
    v.update({k:probes.rows(q/"order/vt"/(k+".jsonl")) for k in ("dev_monitor","probe_CF","probe_S")})
    v["CF"]=v.pop("probe_CF")
    v["S"]=v.pop("probe_S")
    panel=target_panel.build(v,tok)
    if panel["sha256"]!=FRESH or len(panel["rows"])!=1024:
        raise ValueError("CPU reference mismatch "+panel["sha256"])
    for r in panel["rows"]:
        target_decode._check(r)
    control=mirror.build(v,tok)
    run.save(t/"fresh.json.gz",panel)
    run.save(t/"replication.json.gz",control)
    run.save(t/"panel_audit.json",dict(panel["audit"],sha256=FRESH))
    run.save(path,plan)
    print("Verified",len(panel["rows"]),len(control["sites"]),D(plan),flush=True)


def readouts(root):
    return ("legacy",) if root in tr.LEGACY else ("targeted","replication")


def done(t,kind,key):
    return (t/kind/"raw"/(key+".json.gz")).is_file()


def ready(t,plan):
    return all(done(t,r,j) for j in [*tr.LEGACY,*plan["jobs"]] for r in readouts(j))


def probe(t,key,plan,stamp,model,tok,kind,panel):
    import torch
    import transformers
    rep=kind=="replication"
    seq=panel["sites" if rep else "rows"]
    out=t/kind/"raw"
    meta=dict(job=key,protocol=D(plan),kind=kind,weights_sha256=stamp["weights_sha256"],
              receipt=D(stamp),batch=plan["batch"],torch=str(torch.__version__),
              transformers=transformers.__version__)
    chunk=plan["chunks"]["replication" if rep else "fresh"]
    records=[]
    for offset in range(0,len(seq),chunk):
        batch=seq[offset:offset+chunk]
        ids=[x["id"] for x in batch]
        def generate():
            if rep:
                return mirror.evaluate(model,tok,dict(panel,sites=batch),plan["batch"])["rows"]
            return target_decode.evaluate(model,tok,batch,plan["batch"])
        rows=mechanism.part(out/"parts"/key/f"{offset:04}.json.gz",meta,ids,generate)
        if rep:
            if D([r["site"] for r in rows])!=D(batch):
                raise ValueError("Wrong legacy sites")
        else:
            for r,x in zip(rows,batch,strict=True):
                if any(r[f]!=x[f] for f in ("id","family_id","parent_id","background","word","t","u","pos","due","s")):
                    raise ValueError("Wrong pair")
                if r["hit_t"] and r["hit_u"] or (r["hit_t"] or r["hit_u"])!=r["replay_checked"]:
                    raise ValueError("Trigger mismatch")
                for branch,hit in (("targeted",r["hit_t"]),("placebo",r["hit_u"])):
                    if not hit and r["baseline"]!=r[branch]:
                        raise ValueError("Untriggered intervention")
                    if not r[branch]["generated_text"].startswith(x["forced"]):
                        raise ValueError("Edited forced prefix")
            print("CHECKED",key,offset,"target",sum(r["hit_t"] for r in rows),
                  "placebo",sum(r["hit_u"] for r in rows),flush=True)
        records.extend(rows)
    run.save(out/(key+".json.gz"),dict(meta=meta,sha256=panel["sha256"],rows=records,
                                      gpu=torch.cuda.get_device_name(0)))
    print("DONE",kind,key,len(records),flush=True)


def evaluate(q,t,plan,training,panels,key,device):
    import torch
    weight,receipt=tr.verify_receipt(q,t,training,key)
    folder,base=sources.stage(mixed.GROUP,"base")
    if base!=training["base"]:
        raise ValueError("Unregistered base")
    model,tok=run.load_model(folder,device)
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    for kind in readouts(key):
        if not done(t,kind,key):
            print("START",kind,key,flush=True)
            probe(t,key,plan,receipt,model,tok,kind,panels[kind=="replication"])


def worker(q,t,training):
    import fcntl
    import torch
    device=run.setup()
    plan=run.load(t/"evaluation.json")
    if plan!=protocol(training):
        raise ValueError("Protocol changed")
    panels=[run.load(t/(k+".json.gz")) for k in ("fresh","replication")]
    for x,field,h in zip(panels,("rows","sites"),(FRESH,mirror.PANEL)):
        if D(x[field])!=h or x["sha256"]!=h:
            raise ValueError("Invalid input panel")
    locks=t/"locks"
    locks.mkdir(exist_ok=True)
    # Keep the four members of a seed on the same GPU type when possible.
    # Alternate both rotations on each host. Idle workers can take remaining work.
    host=int("H200" in torch.cuda.get_device_name(0))
    def priority(key):
        v=training["jobs"][key]
        i=tr.SEEDS.index(v["seed"])
        return (int((i//2+i%2)%2!=host),i,key)
    tasks=[*sorted(tr.LEGACY,key=lambda k:(int(k[1])//2!=host,k)),
           *sorted(training["jobs"],key=priority)]
    print("start",D(plan),torch.cuda.get_device_name(0),time.time(),flush=True)
    for key in tasks:
        with (locks/(key+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if all(done(t,kind,key) for kind in readouts(key)):
                continue
            if key not in tr.LEGACY and not (t/"trained"/key/"trained.json").exists():
                print("TRAIN",key,time.time(),flush=True)
                tr.train(q,t,training,key,device)
                gc.collect()
                torch.cuda.empty_cache()
                print("TRAINED",key,time.time(),flush=True)
            device=run.setup()
            evaluate(q,t,plan,training,panels,key,device)
            gc.collect()
            torch.cuda.empty_cache()
    print("worker finished",time.time(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","worker","status"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    a=p.parse_args()
    q,t=a.archive.resolve(),a.root.resolve()
    training=tr.checked(t)
    if a.action=="prepare":
        prepare(q,t,training)
    elif a.action=="status":
        print("trained",sum((t/"trained"/key/"trained.json").exists() for key in training["jobs"]),"/80")
        for kind in READOUTS:
            jobs=tr.LEGACY if kind=="legacy" else training["jobs"]
            print(kind,sum(done(t,kind,key) for key in jobs),"/",len(jobs))
    else:
        worker(q,t,training)


if __name__=="__main__":
    main()
