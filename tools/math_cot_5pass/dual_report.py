"""Score all 60 paired dual runs. Never use these predictions in LR selection."""
from collections import defaultdict
import json
from statistics import fmean
from zipfile import ZipFile

if __package__:
    from . import dual_plan as dp, dual_stats as stats, matched_plan
else:
    import dual_plan as dp, dual_stats as stats, matched_plan

require=dp.require


def collapse(job,lines,items):
    by=defaultdict(dict)
    for p in lines:
        idx,side=p["pair_id"],p["side"]
        parent=items[idx]
        label=parent[side]
        key=(parent["source"],parent["parent"],side)
        t=parent["target"]
        require(t not in by[key] and p["target"]==t and (p["source"],p["parent"])==key[:2],idx)
        require(p["answer"]==label["gold"] and p["foil"]==label["foil"]
                and p["trace"].strip()==label["answer"].strip(),idx)
        require(p["correct"] == (p["predicted_answer"]==p["answer"]),idx)
        by[key][t]=p
    require(len(by)==1024,"Expected 1024 paired instances")
    for (src,parent,side),v in by.items():
        a,b=v[0],v[1]
        require(a["answer"]==b["foil"] and b["answer"]==a["foil"] and a["tier"]==b["tier"],
                "Changed targets")
        yield dict(format=job["format"],seed=job["seed"],condition=job["condition"],arm=job["optimizer"],
                   source=src,parent=parent,tier=a["tier"],side=side,joint=int(a["correct"] and b["correct"]),
                   single=fmean(p["correct"] for p in (a,b)),
                   foil=fmean(p["predicted_answer"]==p["foil"] for p in (a,b)),
                   trace=fmean(p["generated_text"].strip()==p["trace"].strip() for p in (a,b)))


def mix(points,bracket):
    if bracket is None:
        return None
    a,b,w=bracket
    return {k:(1-w)*x+w*points[b][k] for k,x in points[a].items()}


def matched(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["condition"],row["seed"]].append(row)
    require(len(groups)==15 and all(len(v)==4 for v in groups.values()),"Missing matched blocks")
    result=[]
    for split in ("rotated","uniform"):
        for endpoint in ("step500","flops","fit"):
            valid=[v for (c,_),v in groups.items() if (c=="uniform")== (split=="uniform")
                   and all(x[endpoint] is not None for x in v)]
            for fmt in dp.FORMATS:
                r=dict(split=split,endpoint=endpoint,blocks=len(valid),format=fmt)
                if valid:
                    for arm in dp.ARMS:
                        points=[x[endpoint] for v in valid for x in v if x["format"]==fmt and x["arm"]==arm]
                        require(len(points)==len(valid),"Incomplete comparison")
                        r[arm]={k:100*fmean(p[k] for p in points) for k in points[0]}
                    r["interaction_pp"]=sum(sign*(r[arm]["swapped"]-r[arm]["original"])
                                            for sign,arm in ((1,"muon"),(-1,"adamw")))
                result.append(r)
    return result


def report(root):
    import os
    proto=dp.digest(root/"protocol.json")
    stage,pending,selection=dp.next_stage(root)
    require(stage=="report" and not pending and selection==dp.read(root/"selected.json"),"Unfinished runs")
    with ZipFile(root/"data/candidate_dual.zip") as z:
        items={r["id"]:r for r in map(json.loads,z.read("eval.jsonl").splitlines())}
    records,results=[],[]
    groups=defaultdict(set)
    probes=defaultdict(set)
    for job in dp.formal(selection["rates"]):
        d=root/"runs"/job["name"]
        rec=dp.completed(root,job)
        require(rec["protocol_sha256"]==proto,"Mixed protocols")
        for k,h in rec["hashes"].items():
            require(dp.digest(d/k)==h,d/k)
        require(rec["gpu"]==dp.read(root/f"device_{job['seed']}.json")["gpu"],"GPU mismatch")
        require(dp.score(root,job) is not None,"Missing training logs")
        key=(job["seed"],job["condition"])
        groups[key].add((rec["main_order_sha256"],rec["budget"],rec["gpu"]))
        probes[key].add(tuple(dp.read(d/"config.json")["train_probe_ids"]))
        require(list(matched_plan.cost_bracket(rec["costs"],rec["budget"]))==rec["flops"],"FLOPs")
        fit=matched_plan.fit_bracket({int(k):v for k,v in rec["probes"].items()},dp.FIT)
        require((list(fit) if fit else None)==rec["fit"],"Fit")
        points={}
        for step_s,acc in rec["official"].items():
            step=int(step_s)
            tag=f"step_{step:04d}"
            require(dp.read(d/(tag+"_test.json"))["n"]==1319,"Official test size")
            pairs=list(collapse(job,map(json.loads,(d/(tag+"_pairs.jsonl")).read_bytes().splitlines()),items))
            points[step]={s:fmean(x["joint"] for x in pairs if x["side"]==s) for s in stats.SIDES}
            points[step]["official"]=acc
            if step==500:
                records.extend(pairs)
        results.append(dict(seed=job["seed"],condition=job["condition"],format=job["format"],
                            arm=job["optimizer"],step500=points[500],flops=mix(points,rec["flops"]),
                            fit=mix(points,rec["fit"])))
    require(all(len(v)==1 for v in [*groups.values(),*probes.values()]),"Order, budget or probe mismatch")
    summary=stats.summarize(records)
    extras=matched(results)
    lines=["# GSM8K dual queries at step 500","",stats.markdown(summary),"",
           "## Secondary comparisons","",
           "Official test accuracy and trained-name joint accuracy in percent. Interaction uses percentage points.",
           "Matched estimates interpolate scores between measured endpoints. Fit uses the first crossing of training probe NLL 0.01.",
           "Only blocks with all four trajectories at the specified endpoint contribute.","",
           "|Split|Target|Format|Blocks|Test A / M|Original A / M|Swap A / M|Interaction|",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in extras:
        row=[r['split'],r['endpoint'],r['format'],str(r['blocks'])]
        if r['blocks']:
            row.extend(f"{r['adamw'][k]:.2f} / {r['muon'][k]:.2f}" for k in ('official','original','swapped'))
            row.append(f"{r['interaction_pp']:+.2f}")
        else:
            row.extend(["NA"]*4)
        lines.append("|"+"|".join(row)+"|")
    result=dict(selection=selection,step500=summary,matched=extras,points=results)
    for name,text in [("results.json",json.dumps(result,indent=2,allow_nan=False)),("results.md","\n".join(lines))]:
        path=root/name
        tmp=path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text+"\n",encoding="utf8")
        tmp.replace(path)
