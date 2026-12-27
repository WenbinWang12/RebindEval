"""CPU reanalysis of the saved single-block endpoint packet from tools/role_followup."""
import argparse
from pathlib import Path
import numpy as np

from . import order, probes, stats
from ..role_followup import report, sources

METRICS = ("valid","dep","gold","first_early","first_ready","first_unknown","other_invalid","no_lines",
           "invalid_with_early","invalid_other")
PAIRS = (("none","all"), ("spectral_p1","spectral_p0"), ("spectral_p05","spectral_p0"),
         ("spectral_p1","spectral_p05"))


def fit_strength(out, name, rec, arms):
    """Uncentred fit in the stacked design. The target repeats D once per anchor."""
    if rec["group"]!=name or len(rec["records"])!=256:
        raise ValueError("Missing anchors or wrong base")
    for arm in arms:
        records=rec["records"]
        gram=np.sum([r["gram"] for r in records],axis=0,dtype=np.float64)
        rhs=np.sum([r["projection"][arm] for r in records],axis=0,dtype=np.float64)
        denom=len(records)*rec["update_norms"][arm]**2
        for n in (2,3):
            beta=np.linalg.solve(gram[:n,:n],rhs[:n])
            ratio=beta@rhs[:n]/denom
            if not 0<=ratio<=1:
                raise ValueError("Invalid projected fraction")
            out.append(dict(group=name,arm=arm,components=n,kappa=abs(beta[1]/beta[0]),
                            stacked_fitted_pct=100*ratio))


def score(row,text,valid):
    w=order.walk(row,text)
    if valid != order.valid(row,text):
        raise ValueError(f"Archive validity discrepancy {row['id']}")
    y=[valid,w["dep"],w["gold"],w["first"]=="early",w["first"]=="ready",w["first"]=="unknown",
       not valid and w["first"] is None, not w["lines"],
       not valid and any(s=="early" for _,s,_ in w["lines"]),
       not valid and not any(s=="early" for _,s,_ in w["lines"])]
    if sum(y[3:7])!=1-valid:
        raise ValueError("Overlapping error classes")
    return [100.*z for z in y]


def analyze(root,out,spectral):
    raw=root/"packet"
    protocol=probes.vt_task.digest(report.load(raw/"protocol.json"))
    panels={}
    for k in ("M","G1","G2"):
        f=root/"vt"/f"probe_{k}.jsonl"
        if probes.sha(f)!=probes.FILES[f.name]:
            raise ValueError(f)
        panels[k]=probes.rows(f)
    cells={}; n=0; fits=[]
    for group in sorted(sources.GROUPS):
        fit_strength(fits,group,report.load(raw/group/"delta.json.gz"),["none","all"])
        if sources.GROUPS[group]["size"]!="1.2b":
            path=spectral/"raw"/(group+".json.gz")
            fit_strength(fits,group,report.load(path),sources.POWERS)
        for arm in sources.arms(group):
            x=report.load(raw/group/(arm+".json.gz"))
            if (x["group"],x["arm"],x["protocol"]) != (group,arm,protocol):
                raise ValueError("Wrong evaluation")
            for k, items in panels.items():
                rows=[]
                for r,g in zip(items,x["generation"][k],strict=True):
                    if any(r[a]!=g[a] for a in ("id","family_id","parent_id")):
                        raise ValueError("Unpaired records")
                    rows.append((r["family_id"], r["parent_id"],score(r,g["generated_text"],g["valid"])))
                    n+=1
                for i,m in enumerate(METRICS):
                    cells[group,arm,k,m]=stats.reduce_families((f,p,z[i]) for f,p,z in rows)
    results=[]
    for a,b in PAIRS:
        groups=[g for g in sources.GROUPS if b in sources.arms(g) and a in sources.arms(g)]
        for g in groups+["macro"]:
            gs=groups if g=="macro" else [g]
            for m in METRICS:
                def mean(arm,k):
                    return stats.average([cells[t,arm,k,m] for t in gs])
                for k in ("M","G1","G2","G2-G1"):
                    def avg(arm):
                        return mean(arm,k) if k!="G2-G1" else stats.diff(mean(arm,"G2"),mean(arm,"G1"))
                    l,r=avg(a),avg(b)
                    delta=stats.diff(r,l)
                    lo,hi=stats.ci(delta)
                    results.append(dict(group=g,base_count=len(gs),left=a,right=b,panel=k,metric=m,
                                        left_pct=sum(l.values())/len(l),right_pct=sum(r.values())/len(r),
                                        right_minus_left_pp=sum(delta.values())/len(delta),lo=lo,hi=hi))
    stats.save_csv(out/"endpoints.csv",results)
    stats.save_csv(out/"projection.csv",fits)
    print("Rechecked",n,"generations")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spectral",type=Path,default=Path("results/spectral_delta_kappa_20261227"))
    args=ap.parse_args()
    analyze(args.root,args.out,args.spectral)
