"""Read-only audit of archived single-site outputs before CPU aggregation."""
import argparse
from collections import Counter
import math
from pathlib import Path

from . import infer, mixed, run, stats, target_decode as dec, target_report as report

D=mixed.digest


def check_record(x,r):
    if any(r[k]!=x[k] for k in ("family_id","parent_id","word","background","id","t","u","pos","s","due")):
        raise ValueError("Wrong paired row")
    prefix,available=dec._check(x)
    if len(r["lengths"])!=len(x["names"]) or min(r["lengths"])<=0:
        raise ValueError("Incomplete candidates")
    lp=dict(zip(x["names"],r["logp"],strict=True))
    if any(not math.isfinite(v) or v>1.e-5 for v in lp.values()):
        raise ValueError("Nonfinite continuation scores")
    m=dec.HEAD.match(r["baseline"]["generated_text"][len(prefix):])
    name=m[1] if m else None
    t,u=[x["names"][x[k]] for k in ("t","u")]
    arm="targeted" if name==t else "placebo" if name==u else None
    if ((r["native_name"],r["trigger"],r["hit_t"],r["hit_u"],r["replay_checked"])
            != (name,arm,name==t,name==u,bool(arm))):
        raise ValueError("Mismatch in native trigger or replay")
    if arm:
        allowed=[a for a in available if a!=name]
        if allowed!=r["candidates"] or r["replacement"]!=max(allowed,key=lp.__getitem__):
            raise ValueError("Replacement not selected from native scores")
    for mode in report.MODES:
        obj=r[mode]
        txt=obj["generated_text"]
        if not txt.startswith(prefix) or obj["stop_reason"] not in ("answer_line","token_cap","eos"):
            raise ValueError("Invalid prefix or stop reason")
        if mode==arm:
            if not txt[len(prefix):].startswith(" "+r["replacement"]+" ="):
                raise ValueError("Incorrect intervention")
        elif obj!=r["baseline"]:
            raise ValueError("Changed untriggered trajectory")
        if mode in ("baseline",arm):
            fresh=infer.generation_record(x,txt,obj["stop_reason"]=="eos")
            if any(obj[k]!=v for k,v in fresh.items() if k!="stop_reason"):
                raise ValueError("Failed independent rescore")


def checked_outputs(root,legacy):
    plan=run.load(root/"training.json")
    protocol=run.load(root/"evaluation.json")
    panel=run.load(root/"fresh.json.gz")
    if D(plan)!=protocol["training"] or D(panel["rows"])!=protocol["fresh"] or len(panel["rows"])!=1024:
        raise ValueError("Protocol mismatch")
    kind="legacy" if legacy else "targeted"
    jobs=plan["legacy" if legacy else "jobs"]
    outputs={}
    order_hash={}
    for job,e in jobs.items():
        packet=run.load(root/kind/"raw"/(job+".json.gz"))
        meta=packet["meta"]
        receipt=run.load(root/"receipts"/job/"trained.json")
        if (meta["job"]!=job or meta["kind"]!=kind or meta["protocol"]!=D(protocol)
                or packet["sha256"]!=protocol["fresh"] or receipt["steps"]!=682
                or receipt["plan"]!=(plan["origin"] if legacy else D(plan))
                or receipt["base"]!=plan["base"] or receipt["job"]!=job
                or meta["receipt"]!=D(receipt) or meta["weights_sha256"]!=receipt["weights_sha256"]):
            raise ValueError("Incorrect job "+job)
        if not legacy:
            digest=plan["orders"][str(e["seed"])]
            if receipt["events_sha256"]!=digest or receipt["condition"]!=e:
                raise ValueError("Incorrect order "+job)
            order_hash[e["seed"]]=digest
        keys=tuple(e[k] for k in ("rotation","seed","mirror","arm"))
        if keys in outputs:
            raise ValueError("Duplicate cell")
        rows=packet["rows"]
        for x,r in zip(panel["rows"],rows,strict=True):
            check_record(x,r)
        outputs[keys]=rows
    if not legacy and len(set(order_hash.values()))!=20:
        raise ValueError("Training order reuse")
    return outputs,panel


def summarize(root,out,legacy=False):
    outputs,panel=checked_outputs(root,legacy)
    all_rows=panel["rows"]
    summary=report.report(outputs,out,legacy=legacy)
    print("FULL",summary["primary"],flush=True)
    # Sensitivities retain both words AND both backgrounds for every included parent.
    hits=Counter()
    for data in outputs.values():
        for r in data:
            hits["rows"]+=1
            for key in ("hit_t","hit_u","replay_checked","replay_fallback"):
                hits[key]+=int(r[key])
            if r["native_name"] is None:
                hits["noncanonical_start"]+=1
    run.save(out/"audit.json",dict(hits))
    for key in ("u_displaced","xy_equal_length"):
        count=Counter(r["parent_id"] for r in all_rows if r["match"][key])
        keep={p for p,n in count.items() if n==4}
        if len({x["family_id"] for x in all_rows if x["parent_id"] in keep})<2:
            continue
        subset={k:[r for r in rows if r["parent_id"] in keep] for k,rows in outputs.items()}
        s=report.report(subset,out/key,legacy=legacy)
        print(key,s["families"],s["parents"],s["primary"],flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--legacy",action="store_true")
    summarize(**vars(p.parse_args()))
