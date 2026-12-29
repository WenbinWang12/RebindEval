"""Exploratory decomposition of paired valid derivations at the symmetric endpoint."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np

from . import order, target_report
from .ch_symmetric_report import ARCHIVE

ERRORS = ("early_false", "ready_false", "unknown_false", "no_false_invalid")
SUBTYPES = ("seen_name", "other_name", "different_prefix")
FIELDS = ("valid", *ERRORS, *SUBTYPES, "old_control", "alt_control", "excess_control")


def names(text):
    return [n for n,_ in order.produced(text)]


def record(r, seen):
    flags = [int(r[k]) for k in ("valid", *ERRORS)]
    assert sum(flags) == 1 and r["early_false"] == (r["first"] == "early")
    hit = other = off = old_ctrl = 0
    alt_ctrl = 0.
    if r["early_false"]:
        j = r["first_index"]
        old, gold, pred = map(names, (seen["target"], r["target"], r["generated_text"]))
        assert len(gold) == len(old) and all(x != y for x,y in zip(gold,old))
        prem = order.premises(r["prompt"])
        written = set(pred[:j])
        unready = {n for n,rhs in prem.items() if set(order.NAME.findall(rhs))-written}
        assert pred[j] in unready
        if j < len(gold) and pred[:j] == gold[:j]:
            hit = int(pred[j] == old[j])
            other = 1-hit
            # Keep only cases where both kinds of choice could be premature.
            if old[j] in unready and len(unready) > 1:
                old_ctrl = hit
                alt_ctrl = other/(len(unready)-1)
        else:
            off = 1
    assert hit+other+off == flags[1]
    return [*flags, hit, other, off, old_ctrl, alt_ctrl, old_ctrl-alt_ctrl]


def collect(archive):
    x = {}
    reference = None
    with tarfile.open(archive) as f:
        plan = json.load(f.extractfile("plan.json"))
        for key,e in plan["jobs"].items():
            for arm in ("adamw","muon"):
                file = f.extractfile(f"runs/{key}/{arm}_682.json.gz")
                o = json.loads(gzip.decompress(file.read()))
                assert o["meta"]["experiment"] == e and o["step"] == 682
                assert o["label"] == arm+"_682"
                rows = o["transfer"]["predictions"]
                sig = [(r["id"],r["family_id"],r["parent_id"],r["arm"],r["prompt"],r["target"]) for r in rows]
                reference = reference or sig
                assert sig == reference and len({v[0] for v in sig}) == len(sig) == 512
                seen, reb = [{r["parent_id"]:r for r in rows if r["arm"]==mode}
                             for mode in ("seen","rebind")]
                assert len(reb) == 256 and reb.keys() == seen.keys()
                fs = sorted({v["family_id"] for v in reb.values()})
                path = (e["arm"][0]+arm[0]).upper()
                z = np.array([[record(r,seen[k]) for k,r in reb.items() if r["family_id"]==fid]
                              for fid in fs])
                assert z.shape == (16,16,len(FIELDS))
                x[e["rotation"],e["seed"],e["mirror"],path] = z
    orders = sorted({k[:2] for k in x})
    assert [r for r,s in orders] == [0,0,2,2] and len(x) == 32
    return orders,{p:np.array([[x[r,s,m,p] for m in (0,1)] for r,s in orders])
                   for p in ("AA","AM","MA","MM")}


def report(archive):
    orders, cells = collect(archive)
    dst = archive.parent/"report"
    dst.mkdir(exist_ok=True)
    with (dst/"paired_errors.csv").open("w",encoding="utf-8",newline="") as file:
        w = csv.writer(file)
        w.writerow(["contrast","measure","lhs_sum","rhs_sum","n","diff_pp","lo95","hi95",
                    *[s for r,s in orders]])
        for left,right in (("AM","MA"),("AA","MM"),("AA","MA"),("AM","MM"),
                           ("AA","AM"),("MA","MM")):
            u,v = cells[left],cells[right]
            # Count discordant pairs by the failing side's first error.
            win = u[...,:1]*v[...,1:8]
            loss = v[...,:1]*u[...,1:8]
            assert np.all((win-loss)[...,:4].sum(-1) == u[...,0]-v[...,0])
            lhs = np.concatenate([u,win],axis=-1)
            rhs = np.concatenate([v,loss],axis=-1)
            label = [*FIELDS,*["win_by_"+k for k in (*ERRORS,*SUBTYPES)]]
            delta = 100*(lhs-rhs).mean((1,3))
            interval = target_report._intervals(delta,legacy=False)["crossed"]
            for i,k in enumerate(label):
                w.writerow([left+"-"+right,k,lhs[...,i].sum(),rhs[...,i].sum(),u[...,0].size,
                            delta[:,:,i].mean(),*interval[i],*delta[:,:,i].mean(1)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path,nargs="?",default=ARCHIVE)
    report(p.parse_args().archive)
