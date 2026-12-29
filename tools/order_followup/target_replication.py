"""Replicate the original mirror contrasts on the prespecified fresh order seeds.

The panel is identical to the legacy one, including the two correct prefixes
and the length-matched subset. All intervals keep optimizers, mirrors and
conditions paired. The legacy order never enters the new estimates.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import mirror, mirror_native, mixed, run, stats, target_report

METRICS = (*mirror_native.KEYS, "answer")
CONTRASTS = (*(point+"_"+suffix for point in mirror.POSITIONS
               for suffix in ("old","control","y_minus_x","old_minus_control")),
             "target_minus_earlier")
ARMS = (*target_report.ARMS, "muon_minus_adamw")


def _index(plan):
    jobs = {}
    for job, desc in plan["jobs"].items():
        key = tuple(desc[k] for k in ("rotation","seed","mirror","arm"))
        if key in jobs or Path(job).name != job:
            raise ValueError("Invalid or duplicated job")
        jobs[key] = job
    orders = target_report._orders(jobs, legacy=False)
    if "orders" in plan:
        hashes = [plan["orders"][str(s)] for _,s in orders]
        if len(set(hashes)) != len(orders):
            raise ValueError("Training orders are not distinct")
    return jobs, orders


def _weights(sites, label):
    """Build one row of site weights per family, summing to one per row."""
    sub = mirror._subset(sites,label)
    parent_n = Counter((s["family_id"],s["parent_id"]) for s in sub)
    family_n = Counter(f for f,p in parent_n)
    ids = {s["id"]:i for i,s in enumerate(sites)}
    fi = {f:i for i,f in enumerate(sorted(family_n))}
    w = np.zeros((len(fi),len(sites)))
    for site in sub:
        f,p = site["family_id"],site["parent_id"]
        w[fi[f],ids[site["id"]]] = 1./(family_n[f]*parent_n[f,p])
    return w, sorted(family_n)


def _score(packet, job, m):
    """Validate all forced prefixes, original scores and raw continuations."""
    rows = packet["rows"]
    sites = [r["site"] for r in rows]
    if packet["sha256"] != mirror.PANEL or mixed.digest(sites) != mirror.PANEL:
        raise ValueError("Wrong mirror panel "+job)
    raw = np.empty((len(rows),2,2,len(METRICS)))
    for i,row in enumerate(rows):
        site = row["site"]
        for j,word in enumerate(mirror.WORDS):
            for k,point in enumerate(mirror.POSITIONS):
                p = row["predictions"][word][point]
                checked = mirror._metrics(site,word,point,p)
                if (p["id"]!=f"{site['id']}/{word}/{point}" or checked!=p["metrics"]
                        or p["stop_reason"] not in ("answer_line","eos","token_cap")):
                    raise ValueError("Wrong mirror record "+job)
                v = mirror_native.measure(site,word,point,p)
                v["answer"] = checked["answer"]
                raw[i,j,k] = [v[key] for key in METRICS]
    # x is old on mirror 1. y is old on mirror 0.
    columns = []
    for k in range(2):
        x,y = raw[:,0,k],raw[:,1,k]
        old,control = (y,x) if m==0 else (x,y)
        columns.extend((old,control,y-x,old-control))
    columns.append(columns[3]-columns[7])
    return sites,np.stack(columns,axis=1)


def _collect(root, plan, jobs, orders):
    raw_dir = root/"replication"/"raw"
    expected = {name+".json.gz" for name in jobs.values()}
    found = {p.name for p in raw_dir.glob("*.json.gz")}
    if found != expected:
        raise ValueError("Incomplete or unrecognized mirror outputs "+str(sorted(expected ^ found)))
    panels = {}
    protocol = None
    if (root/"evaluation.json").is_file():
        evaluation = run.load(root/"evaluation.json")
        if (evaluation.get("training",mixed.digest(plan))!=mixed.digest(plan)
                or evaluation.get("replication",mirror.PANEL)!=mirror.PANEL):
            raise ValueError("Evaluation protocol belongs to a different study")
        protocol = mixed.digest(evaluation)
    for i,(rotation,seed) in enumerate(orders):
        for a,arm in enumerate(target_report.ARMS):
            for m in (0,1):
                job = jobs[rotation,seed,m,arm]
                packet = run.load(raw_dir/(job+".json.gz"))
                meta = packet["meta"]
                if meta["job"]!=job or meta["kind"]!="replication" or meta.get("smoke",False):
                    raise ValueError("Wrong endpoint "+job)
                if protocol is None:
                    protocol = meta["protocol"]
                if (not protocol or meta["protocol"]!=protocol
                        or meta.get("condition",plan["jobs"][job])!=plan["jobs"][job]):
                    raise ValueError("Mixed protocol or training condition "+job)
                sites,values = _score(packet,job,m)
                if not panels:
                    for label in mirror.SUPPORT:
                        w,families = _weights(sites,label)
                        shape = (len(orders),len(families),2,len(CONTRASTS),len(METRICS))
                        panels[label] = (w,families,np.zeros(shape))
                for w,_,cube in panels.values():
                    per_family = w @ values.reshape(len(sites),-1)
                    cube[i,:,a] += .5*per_family.reshape(cube[i,:,a].shape)
                del sites,values,packet
    return panels,protocol


def _summarize(label, orders, families, cube):
    labels = [(contrast,metric) for contrast in CONTRASTS for metric in METRICS]
    effects,by_seed,by_family = [],[],[]
    for arm, index in zip(ARMS, (0,1,None)):
        item = cube[:,:,index] if index is not None else cube[:,:,1]-cube[:,:,0]
        x = item.reshape(len(orders),len(families),-1)
        ci = target_report._intervals(x,legacy=False)
        seeds = x.mean(axis=1)
        family_means = x.mean(axis=0)
        for j,(contrast,metric) in enumerate(labels):
            header = dict(panel=label,arm=arm,contrast=contrast,metric=metric)
            v = seeds[:,j]
            pos,neg = int((v>1.e-12).sum()),int((v < -1.e-12).sum())
            row = dict(**header,mean=float(v.mean()),positive=pos,negative=neg,
                       tied=len(orders)-pos-neg)
            for axis in ("seed","family","crossed"):
                row[axis+"_lo95"],row[axis+"_hi95"] = ci[axis][j].tolist()
            effects.append(row)
            by_seed.extend(dict(**header,rotation=r,seed=s,mean=float(v[i]))
                           for i,(r,s) in enumerate(orders))
            by_family.extend(dict(**header,family=f,mean=float(family_means[i,j]))
                             for i,f in enumerate(families))
    return effects,by_seed,by_family


def report(root, out):
    root,out = Path(root),Path(out)
    plan = run.load(root/"training.json")
    jobs,orders = _index(plan)
    panels,protocol = _collect(root,plan,jobs,orders)
    summary = dict(endpoints=len(jobs),orders=len(orders),panel_sha256=mirror.PANEL,
                   training_sha256=mixed.digest(plan),protocol=protocol,draws=stats.DRAWS,
                   bootstrap_seed=stats.SEED,legacy_included=False,panels={},
                   orders_by_rotation={str(k):[s for r,s in orders if r==k] for k in target_report.ROTATIONS},
                   contrast="target_minus_earlier is old minus control at target minus old minus control earlier",
                   units="Log probabilities in natural logs. Other rates in percent, differences in percentage points.",
                   weighting="Sites within parent, parents within family, equal families, mirrors and fixed rotations",
                   intervals="Paired pointwise percentile 95%. Seed resamples orders within each rotation. "
                             "Family resamples families holding checkpoints fixed. Crossed uses both independently.",
                   scope="All fresh orders use the same base and original test items. "
                         "The earlier rollout may encounter the target position later.")
    effects,by_seed,by_family = [],[],[]
    for label,(_,families,cube) in panels.items():
        e,s,f = _summarize(label,orders,families,cube)
        n,p,k = mirror.SUPPORT[label]
        summary["panels"][label] = dict(sites=n,parents=p,families=k,interactions=[
            row for row in e if row["arm"]=="muon_minus_adamw" and
            row["contrast"] in ("target_minus_earlier","target_old_minus_control")])
        effects.extend(e)
        by_seed.extend(s)
        by_family.extend(f)
    stats.save_csv(out/"effects.csv",effects)
    stats.save_csv(out/"by_seed.csv",by_seed)
    stats.save_csv(out/"by_family.csv",by_family)
    run.save(out/"summary.json",summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    report(**vars(parser.parse_args()))
