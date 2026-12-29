"""Post-hoc checks of existing mirror rollouts, with no new decoding.

All rates use all sites, including malformed suffixes. Follows the original
mirror family weights. Parsing only the very next LHS avoids counting later
uses of the same name. Metrics are descriptive, not mediation estimates.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import re

from . import mirror, mixed, order, run, stats

HEAD = re.compile(r"\s*([a-z]{3}) =")
KEYS = ("logp_lure", "logp_ref", "lure_log_odds", "lure_top", "next_lure",
        "lure_first_error", "lure_and_invalid", "next_ref", "unparsed", "valid")


def measure(site, word, point, proposal):
    row = site["texts"][word]
    pos, ref = site["positions"][point]
    prefix = mirror._forced(row, pos)
    text = proposal["generated_text"]
    if not text.startswith(prefix):
        raise ValueError("Mismatched prefix")
    suffix = text[len(prefix):]
    t = site["t"]
    m = HEAD.match(suffix)
    dest = m[1] if m else None
    hit = dest == row["names"][t]
    walk = order.walk(row, text)
    i = walk["first_index"]
    # Require an actual parsed equation immediately after the forced prefix.
    full = order.LINE.match(suffix.lstrip())
    wrong = bool(hit and full and i==pos and walk["lines"][i][0]==dest)
    metrics = proposal["metrics"]
    valid = bool(metrics["valid"])
    return dict(logp_lure=proposal["logp"][t],logp_ref=proposal["logp"][ref],
                lure_log_odds=metrics["lure_log_odds"],lure_top=metrics["lure_top"],
                next_lure=100.*hit,lure_first_error=100.*wrong,
                lure_and_invalid=100.*(hit and not valid),next_ref=100.*(dest==row["names"][ref]),
                unparsed=100.*(m is None),valid=metrics["valid"])


def report(root, out):
    plan = run.load(root/"manifest.json")
    packets = {job:run.load(root/"raw"/(job+".json.gz")) for job in mixed.JOBS}
    sites, cells = mirror._checked(packets)
    counts = Counter()
    for job,packet in packets.items():
        meta=packet["meta"]
        if meta["job"]!=job or meta["smoke"] or meta["protocol"]!=run.DIGEST(plan):
            raise ValueError(job)
        for item in packet["rows"]:
            site = item["site"]
            for w in mirror.WORDS:
                for p in mirror.POSITIONS:
                    rec = measure(site,w,p,item["predictions"][w][p])
                    cells[mixed.JOBS[job]][site["id"]][w,p]=rec
                    counts["n"]+=1
                    for field in ("unparsed","next_lure","lure_first_error","lure_and_invalid"):
                        counts[field]+=int(rec[field]!=0)
    rows = []
    for label in mirror.SUPPORT:
        subset = mirror._subset(sites,label)
        for key in KEYS:
            for b,m,a,c,vec in mirror._estimates(subset,cells,key):
                if b!="all" or m!="all":
                    continue
                lo,hi=stats.ci(vec)
                rows.append(dict(panel=label,arm=a,contrast=c,metric=key,
                                 mean=math.fsum(vec.values())/len(vec),lo95=lo,hi95=hi))
    stats.save_csv(out/"contrasts.csv",rows)
    run.save(out/"audit.json",dict(raw_counts=dict(counts),panel=mirror.PANEL,
                estimate="Mirror pairing, all sites, fixed blocks, family bootstrap, percentages or natural logs",
                exploratory=True,draws=stats.DRAWS,seed=stats.SEED))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    report(**vars(parser.parse_args()))
