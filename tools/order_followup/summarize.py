"""Read completed inference records and derive within-parent and paired optimizer contrasts."""
from collections import defaultdict
import math
from pathlib import Path

from . import run, stats, probes, order

GEN = ("valid", "dep", "gold", "answer", "exact", "early_false", "ready_false",
       "unknown_false", "no_false_invalid")


def name_metrics(site, rec):
    scores = rec["logp"]
    classes = site["classes"]
    due = classes.index("due")
    if (len(scores)!=len(classes) or len(rec["lengths"])!=len(scores) or min(rec["lengths"])<1
            or not all(math.isfinite(x) and x<=1e-5 for x in scores)):
        raise ValueError("Corrupt continuation scores")
    top = max(range(len(scores)),key=scores.__getitem__)
    other = [v for i,v in enumerate(scores) if i!=due]
    probs = [math.exp(v-max(scores)) for v in scores]
    total = sum(probs)
    early = [i for i,c in enumerate(classes) if c.startswith("early")]
    out = dict(due_margin=scores[due]-max(other), due_top=100.*(top==due),
               due_share=100.*probs[due]/total, due_pieces=rec["lengths"][due],
               early_top=100.*(top in early), early_share=100.*sum(probs[i] for i in early)/total,
               written_top=100.*(classes[top]=="written"),
               other_ready_top=100.*classes[top].startswith("ready"))
    if "lure_class" in site:
        i = site["changed_slot"]
        out.update(lure_log_odds=scores[i]-scores[due], lure_top=100.*(i==top),
                   lure_pieces=rec["lengths"][i])
    return out


def gen_metrics(row, rec):
    if (rec["id"]!=row["id"] or rec["family_id"]!=row["family_id"] or rec["parent_id"]!=row["parent_id"]
            or rec["valid"]!=order.valid(row,rec["generated_text"])):
        raise ValueError("Generation order or score mismatch")
    w=order.walk(row,rec["generated_text"])
    if w["dep"]!=rec["dep"] or w["first"]!=rec["first"]:
        raise ValueError("Order flag disagreement")
    return {k:100.*rec[k] for k in GEN}


def contrasts(rows, comparisons):
    """Pair before collapsing positions. Each key has a fixed panel and pre-defined support."""
    series=defaultdict(dict)
    for tag,f,parent,pos,metrics in rows:
        idx=(f,parent,pos)
        if idx in series[tag]:
            raise ValueError(f"Duplicate pairing ID {tag}, {idx}")
        series[tag][idx]=metrics
    for b,a in comparisons:
        if a not in series or b not in series:
            raise ValueError(f"No support {b} vs {a}")
        paired={}
        for i in sorted(series[a].keys() & series[b].keys()):
            left,right=series[b][i],series[a][i]
            paired[i]={k:left[k]-right[k] for k in sorted(left.keys() & right.keys())}
        if not paired:
            raise ValueError(f"No paired observations {b} vs {a}")
        series[b+"__minus__"+a]=paired
    out={}
    for tag, observed in series.items():
        for metric in next(iter(observed.values())):
            table=stats.reduce_families((f,p,val[metric]) for (f,p,_),val in observed.items())
            out[tag,metric]=(len(observed),len({(f,p) for f,p,_ in observed}),table)
    return out


def summarize_arm(kind, data, panel, v1):
    rows=[]; pairs=[]
    if kind=="choice":
        for site,rec in zip(panel["sites"],data["rows"],strict=True):
            if site["id"]!=rec["id"]:
                raise ValueError("Unpaired choice sites")
            tag=site["variant"]
            metrics=name_metrics(site,rec)
            record=(site["family_id"],site["parent_id"],site["position"],metrics)
            rows.append((tag,*record))
            if tag.startswith("lure") and site["lure_class"].startswith("early"):
                rows.append((tag+"_early",*record))
            if site["due_kind"]=="computed":
                rows.append((tag+"_compute",*record))
        for suffix in ("","_compute"):
            for prefix in ("","due_"):
                for a,b in (("rebind","seen"),("foreign","seen"),("novel","seen"),
                            ("rebind","foreign"),("rebind","novel")):
                    pairs.append((prefix+a+suffix,prefix+b+suffix))
        pairs.extend([("lure_old","lure_control"),("lure_old_early","lure_control_early")])
    if kind=="ladder":
        for item,rec in zip(panel["ladder"],data["rows"],strict=True):
            tag = str(item["k"]) if isinstance(item["k"],str) else item["where"]+str(item["k"])
            rows.append((tag,item["family_id"],item["parent_id"],0,gen_metrics(item,rec)))
        pairs=[(tag,"path0") for tag in ("path1","path2","path4","off1","off3","all","novel")]
        pairs.append(("path1","off1"))
    if kind=="rank":
        if set(data["variants"])!={"full","head25","head50","scale25","scale50"}:
            raise ValueError("Rank arms missing")
        for k in ("M","G1","G2"):
            for variant,r in data["variants"].items():
                for item,rec in zip(v1[k],r[k],strict=True):
                    rows.append((k+"_"+variant,item["family_id"],item["parent_id"],item["id"],
                                 gen_metrics(item,rec)))
            for frac in ("25","50"):
                pairs.extend([(k+"_head"+frac,k+"_full"),(k+"_scale"+frac,k+"_full"),
                              (k+"_head"+frac,k+"_scale"+frac)])
    return contrasts(rows,pairs)


def report(root):
    root=Path(root)
    panel=run.read_panel(root)
    v1=probes.load(root/"vt")
    plan=run.DIGEST(run.protocol())
    missing=[run.key(job) for job in run.jobs() if not (root/"raw"/(run.key(job)+".json.gz")).is_file()]
    if missing:
        raise ValueError(f"Incomplete run, {len(missing)} missing. First {missing[:4]}")
    cells={}
    for job in run.jobs():
        kind,g,arm=job
        rec=run.load(root/"raw"/(run.key(job)+".json.gz"))
        if (rec["smoke"] or rec["protocol"]!=plan or (rec["kind"],rec["group"],rec["arm"])!=job
                or rec["endpoint"]["cell"]["arm"]!=arm):
            raise ValueError(run.key(job))
        cells[job]=summarize_arm(kind,rec,panel,v1)
    paired=[]; families=[]
    for kind in ("choice","ladder","rank"):
        groups=[g for k,g,a in run.jobs() if k==kind and a=="none"]
        for g in groups+["macro"]:
            selected=groups if g=="macro" else [g]
            for tag,metric in sorted(cells[kind,selected[0],"none"]):
                def get(arm):
                    seq=[cells[kind,s,arm][tag,metric] for s in selected]
                    counts={(n,m) for n,m,_ in seq}
                    if len(counts)!=1:
                        raise ValueError("Panel size changed across checkpoints")
                    return next(iter(counts)),stats.average([z for _,_,z in seq])
                na,a=get("none")
                nb,b=get("all")
                if na!=nb:
                    raise ValueError("Inconsistent paired supports")
                dif=stats.diff(b,a)
                lo,hi=stats.ci(dif)
                common=dict(task=kind,group=g,bases=len(selected),condition=tag,metric=metric)
                paired.append(dict(**common,observations=na[0],parents=na[1],families=len(a),
                                   adamw=sum(a.values())/len(a),muon=sum(b.values())/len(b),
                                   gap=sum(dif.values())/len(dif),lo=lo,hi=hi))
                for f in sorted(a):
                    families.append(dict(**common,family=f,adamw=a[f],muon=b[f],gap=dif[f]))
    stats.save_csv(root/"paired.csv",paired)
    stats.save_csv(root/"families.csv",families)
    stats.save_csv(root/"macro.csv",[r for r in paired if r["group"]=="macro"])
    run.save(root/"complete.json",dict(protocol=plan,tasks=len(cells),draws=stats.DRAWS,seed=stats.SEED))
    print("Complete",len(cells),"paired optimizer rows",len(paired))
