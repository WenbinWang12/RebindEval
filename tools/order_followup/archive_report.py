"""Recompute paired order results from anonymized per-family count shards. Run from repository root."""
import argparse
import csv
import gzip
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

if __package__:
    from . import archive_extract as ex
else:
    import archive_extract as ex

OUT = Path("results/order_followup_20261227/archive")
DRAWS, SEED = 20_000, 20261227
FIELD = {k:i for i,k in enumerate(ex.FIELDS)}


def load(paths):
    data = {}
    for path in paths:
        with gzip.open(path) as inp:
            for row in map(json.loads, inp):
                key = tuple(row["key"])
                assert tuple(row["families"]) == ex.FAMILIES and tuple(row["fields"]) == ex.FIELDS
                v = np.asarray(row["counts"], dtype=float)
                assert v.shape == (16,len(ex.FIELDS))
                assert np.all(v[:,0] == (48 if key[-1]=="G2" else 16))
                assert not v[:,FIELD["valid_flag_disagrees"]].any()
                assert np.all(v[:,0] == v[:,1]+v[:,11:14].sum(axis=1)+v[:,15])
                if key in data:
                    np.testing.assert_array_equal(data[key],v)
                else:
                    data[key] = v
    return data


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(num,den):
    return np.divide(100*num,den,out=np.full_like(num,np.nan,dtype=float),where=den!=0)


def metrics(c):
    x={name:c[...,i] for name,i in FIELD.items()}
    n=x["n"]
    risk=x["risk_ready"]+x["risk_early"]+x["risk_unknown"]
    r={k:pct(x[k],n) for k in ("valid","dep","gold","first_early","first_ready","first_unknown",
            "no_false_line_invalid","first_early_on_path","no_lines","any_early","any_unknown")}
    r.update(
        dep_nonempty=pct(x["dep"]-x["no_lines"],n),
        first_order=pct(x["first_early"]+x["first_unknown"],n),
        valid_if_dep=pct(x["valid_dep"],x["dep"]),
        valid_if_early=pct(x["valid_any_early"],x["any_early"]),
        early_line=pct(x["risk_early"],risk),
        false_given_ready=pct(x["risk_ready_false"],x["risk_ready"]),
        false_given_early=pct(x["risk_early_false"],x["risk_early"]),
    )
    return r


@lru_cache(None)
def weights(blocks):
    # One set of counts per draw across arms, families paired across blocks.
    rng=np.random.default_rng(SEED)
    n=len(ex.FAMILIES)
    fam=rng.multinomial(n,np.ones(n)/n,size=DRAWS)
    blk=rng.multinomial(blocks,np.ones(blocks)/blocks,size=DRAWS)
    return np.vstack([np.ones(n*blocks),(blk[:,:,None]*fam[:,None,:]).reshape(DRAWS,-1)])


def interval(x):
    good=np.isfinite(x[1:])
    if not np.any(good) or not np.isfinite(x[0]):
        return [None,None,None,int((~good).sum())]
    return [float(x[0]),*np.percentile(x[1:][good],[2.5,97.5]).tolist(),int((~good).sum())]


def compare(cells, meta, estimates, levels):
    # cells is block x family x optimizer x counts
    b=len(cells)
    pooled=(weights(b)@cells.reshape(b*16,-1)).reshape(-1,2,len(FIELD))
    vals=metrics(pooled)
    for k,z in vals.items():
        gap,lo,hi,bad=interval(z[:,1]-z[:,0])
        estimates.append(dict(**meta,metric=k,adamw=z[0,0],muon=z[0,1],delta=gap,lo=lo,hi=hi,undefined_draws=bad))
    for block,cell in zip(meta["blocks"].split("|"),cells,strict=True):
        values=metrics(cell.sum(axis=0))
        for j,arm in enumerate(["adamw","muon"]):
            levels.append(dict(**meta,block=block,arm=arm,**{k:v[j] for k,v in values.items()}))


def interaction(arrays):
    """Paired percentage-point differences of unconditional output rates.

    Every family has 16 Seen items and 48 Rebind items. The same two-way
    draws are therefore used for matched family/arm contrasts of rates.
    """
    rows=[]
    for (label,model),panels in sorted(arrays.items()):
        left,bs=panels["G1"]
        right,bt=panels["G2"]
        assert bs==bt
        use=["valid","dep","first_early","first_ready","first_unknown","no_false_line_invalid",
             "any_early","no_lines"]
        a=metrics(left)
        b=metrics(right)
        observed=[]
        for key in use:
            gap=b[key]-a[key]
            observed.append((gap[...,1]-gap[...,0]).ravel())
        est=weights(len(bs))@np.array(observed).T/(len(bs)*len(ex.FAMILIES))
        for key,draws in zip(use,est.T,strict=True):
            delta,lo,hi,_=interval(draws)
            rows.append(dict(cohort=label,model=model,blocks="|".join(bs),metric=key,
                             g2_minus_g1_delta=delta,lo=lo,hi=hi))
    return rows


def assemble(data):
    sets=defaultdict(dict)
    curves={(*ex.setting(r),int(r["step"])):r for r in ex.tab(ex.FITS/"curves.csv")}
    checked=0
    def put(label,model,block,arm,panel,vals):
        key=(label,model,panel)
        assert (block,arm) not in sets[key]
        sets[key][block,arm]=vals

    for row in ex.tab(ex.FITS/"crossings.csv"):
        size, src, block, arm=ex.setting(row)
        name=ex.e1(size,src,block,arm,row["selected_lr"])
        pair=f"{size}-{src}"
        l,h=int(row["step_before"]),int(row["step_after"])
        w=float(row["interpolation_weight"])
        assert 0<=w<=1
        for panel in ex.PANELS:
            for step in (682,l,h):
                v=data.get((name,step,panel))
                if v is not None and panel!="M":
                    ref=curves[size,src,block,arm,step]
                    np.testing.assert_array_equal(v[:,1],[int(ref[f"{panel}_{f}"]) for f in ex.FAMILIES])
                    checked+=1
            if (name,682,panel) in data:
                put("wen_epoch",pair,block,arm,panel,data[name,682,panel])
            if panel != "M" and (name,l,panel) in data and (name,h,panel) in data:
                put("wen_fit",pair,block,arm,panel,(1-w)*data[name,l,panel]+w*data[name,h,panel])

    selected=[r for r in ex.tab(ex.OPEN/"learning_rates.csv") if r["selected"]=="True"]
    targets={r["key"]:r for r in ex.tab(ex.OPEN/"table1_open.csv")}
    for row in selected:
        model,arm=row["key"],row["optimizer"]
        for panel in ex.PANELS:
            vec=[]
            for block in ("k0","k2"):
                x=data[row["cell"]+"-"+block,682,panel]
                put("public_epoch",model,block,arm,panel,x)
                vec.append(x)
            np.testing.assert_allclose(metrics(np.stack(vec).sum(axis=(0,1)))["valid"],
                                       float(targets[model][f"{panel}_{arm}_pct"]))
            checked+=1
    for r in ex.tab(ex.OPEN/"trajectories.csv"):
        assert r["status"]=="crossed"
        w=float(r["fraction"])
        assert 0<=w<=1
        for panel in ("G1","G2"):
            v=sum(frac*data[r["id"],int(r[side]),panel] for frac,side in
                  ((1-w,"left_step"),(w,"right_step")))
            np.testing.assert_allclose(v[:,1].sum(),float(r[panel+"_interpolated_correct"]))
            checked+=1
            put("public_fit",r["model"],r["block"],r["optimizer"],panel,v)

    for (run,step,panel),val in data.items():
        if run.startswith(("k0_f","k2_f")):
            block,frac,tag=run.split("_")
            if tag in ("a","m"):
                put("dose",str(int(frac[1:])/8),block,"adamw" if tag=="a" else "muon",panel,val)
            elif tag in ("m3","m5","m7"):
                key="muon_"+tag[1:]+"e-4"
                put("lr_check",key,block,"adamw",panel,data["k0_f0_a",step,panel])
                put("lr_check",key,block,"muon",panel,val)
    return sets,checked


def component_rows(data):
    rows,slopes,coverage=[],[],[]
    for size in ex.SIZES:
        target=[b for b in ex.BLOCKS if not(size=="1p2b" and b=="k0-o22")]
        for src in "AM":
            model=size+"-"+src
            avail={b:[arm for arm in ex.SHARE if (ex.e4f(size,src,b,arm),682,"G2") in data] for b in target}
            blocks=[b for b in target if len(avail[b])==len(ex.SHARE)]
            coverage.append(dict(cohort="figure2a",model=model,paired_blocks="|".join(blocks),
                           n_used=len(blocks),n_planned=len(target),
                           incomplete="|".join(f"{b}:{len(v)}/18" for b,v in avail.items() if b not in blocks)))
            if not blocks:
                continue
            # Calculate rates per arm on the same complete blocks.
            q=np.stack([[data[ex.e4f(size,src,b,arm),682,"G2"] for arm in ex.SHARE] for b in blocks])
            levels=metrics(q.sum(axis=(0,2)))
            for j,(arm,share) in enumerate(ex.SHARE.items()):
                rows.append(dict(model=model,blocks="|".join(blocks),arm=arm,share=share,
                                 **{k:x[j] for k,x in levels.items()}))
            share=np.asarray(list(ex.SHARE.values()))
            cov=(share-share.mean())/((share-share.mean())**2).sum()
            # For rates with a constant denominator the linear slope commutes with resampling.
            for k in ["valid","dep","gold","any_early","first_early","first_ready","first_unknown",
                      "no_false_line_invalid"]:
                rate=100*q[:,:,:,FIELD[k]]/q[:,:,:,0]
                per_family=(rate.transpose(0,2,1)@cov).ravel()
                est,lo,hi,_=interval(weights(len(blocks))@per_family/len(per_family))
                slopes.append(dict(model=model,metric=k,n_blocks=len(blocks),slope=est,lo=lo,hi=hi))
    return rows,slopes,coverage


def main(args):
    data=load(args.files)
    sets,checked=assemble(data)
    pairs,levels=[],[]
    arrays=defaultdict(dict)
    components,slopes,coverage=component_rows(data)
    collected=defaultdict(list)
    for key,values in sorted(sets.items()):
        label,model,panel=key
        blocks=sorted({b for b,a in values if (b,"adamw") in values and (b,"muon") in values})
        if not blocks:
            continue
        arr=np.stack([[values[b,a] for a in ("adamw","muon")] for b in blocks]).transpose(0,2,1,3)
        arrays[label,model][panel]=arr,blocks
        collected[label,panel].append((model,blocks,arr))
        compare(arr,dict(cohort=label,model=model,panel=panel,blocks="|".join(blocks)),pairs,levels)
    for label,panel in sorted(collected):
        if label not in ("wen_epoch","wen_fit","public_epoch","public_fit"):
            continue
        rows=collected[label,panel]
        blocks=rows[0][1]
        assert all(b==blocks for _,b,_ in rows)
        arr=np.mean([v for _,_,v in rows],axis=0)
        arrays[label,"pooled"][panel]=arr,blocks
        compare(arr,dict(cohort=label,model="pooled",panel=panel,blocks="|".join(blocks)),pairs,levels)
    for cohort in ("wen_epoch","wen_fit","public_epoch","public_fit"):
        targets=([s+"-"+pre for s in ex.SIZES for pre in "AM"] if cohort.startswith("wen")
                 else [r["key"] for r in ex.tab(ex.OPEN/"table1_open.csv")])
        expected=ex.BLOCKS if cohort.startswith("wen") else ("k0","k2")
        have={m:set(bs) for m,bs,_ in collected[cohort,"G2"]}
        for m in targets:
            b=have.get(m,set())
            coverage.append(dict(cohort=cohort,model=m,paired_blocks="|".join(sorted(b)),
                                 n_used=len(b),n_planned=len(expected),incomplete="|".join(sorted(set(expected)-b))))
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    for file,rows in [("paired",pairs),("per_block",levels),("component_arms",components),
                      ("component_slopes",slopes),("coverage",coverage),("interactions_pp",interaction(arrays))]:
        write(out/(file+".csv"),rows)
    print("Validated comparisons against source references",checked)
    print("Unique panels",len(data),"outputs",sum(int(v[:,0].sum()) for v in data.values()))
    for r in pairs:
        if r["model"]=="pooled" and r["panel"]=="G2" and r["metric"] in (
                "valid","dep","first_early","first_ready","false_given_ready","first_unknown"):
            print(r["cohort"],r["metric"],*[round(r[k],3) for k in ("adamw","muon","delta","lo","hi")])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files",nargs="+",type=Path,default=[OUT/"counts.jsonl.gz"])
    parser.add_argument("--out",type=Path,default=OUT)
    main(parser.parse_args())
