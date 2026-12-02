"""VarTrace-v2 exploratory follow-ups to VT2_RESULTS (post hoc, not pre-registered; read-only).

Final evaluation step of the main-LR cells (3 worlds x 3 regimes x 2 optimizers), probes G2 and SW.

1. Foreign names. Every produced line (vt_rescore LINE pattern, before the answer) whose defined name is not a problem
   variable is classified by that name: trained here (the family's training rows of the cell's regime use it), other
   family (only other families' training rows use it), unseen. For trained-here names, with T = the slots the name
   holds in training and m the item's map: slot value = the line's value equals the value of some m[t], t in T (chance:
   number of distinct such values / 23); slot rhs = the symbolic right-hand side equals the current premise of some m[t]
   (the line computes the variable now in the name's trained slot, under the trained name); train rhs = the right-hand
   side equals, constants masked, a training premise of the name written with training names (a recalled training
   line). Foreign names on right-hand sides are counted the same way. Items whose first error is unknown_name are
   classified by the name of that line.
2. Log-odds scale. Per regime and world: pooled valid rate over the 16 families for each optimizer, log odds ratio and
   log ratio Muon vs AdamW (+0.5 / +1 correction); mean over worlds; 95% CI resampling families within worlds (2000
   draws), the same family draw for both optimizers and for the regimes of an interaction contrast (regime - random).
"""
import argparse
import collections
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REGIMES = ("fixed", "maps8", "random")
PROBES = ("G2", "SW")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--rescore", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    camp = json.loads(a.campaign.read_text())
    code = Path(camp["code_files"][0]["path"]).parent
    sys.path.insert(0, str(code))
    import vt_task
    from vt2_analyze import regime_families, rows
    rs = load(a.rescore, "vt_rescore")
    cells = [c for c in camp["cells"] if c.get("lr_role") == "main"]
    fams, items, names_of = {}, {}, {}
    for c in cells:
        d = Path(c["data_root"])
        if d in fams:
            continue
        fams[d] = regime_families(d, vt_task)
        items[d] = {r["id"]: r for p in PROBES for r in rows(d / f"probe_{p}.jsonl")}
        names_of[d] = {f: set(v["trained"]) for f, v in fams[d].items()}

    def kind(x, d, fid):
        if x in names_of[d][fid]:
            return "trained_here"
        return "other_family" if any(x in s for s in names_of[d].values()) else "unseen"

    # ---- part 1: foreign names
    cnt = collections.defaultdict(collections.Counter)       # (regime, opt, probe) -> counters
    chance = collections.defaultdict(float)
    counts = {}                                               # (cell, probe, family) -> [valid, n]
    for c in cells:
        d = Path(c["data_root"])
        e = Path(camp["eval_root"]) / c["id"] / f"step{max(c['eval_steps']):04d}"
        for probe in PROBES:
            k = (c["regime"], c["optimizer"], probe)
            for g in rows(e / f"{probe}.jsonl"):
                item = items[d][g["id"]]
                fid, m, vals = item["family_id"], item["name_map"], item["all_values"]
                fam = fams[d][fid]
                cat, first = rs.score({**item, "name_mapping_index": 0}, g["generated_text"], {**fam, "maps": [m]})
                cv = counts.setdefault((c["id"], probe, fid), [0, 0])
                cv[0] += cat == "valid"
                cv[1] += 1
                prem = {}
                for ln in item["prompt"].split("\n")[1:]:
                    if ln.startswith("Question:"):
                        break
                    name, rhs = ln.split(" = ", 1)
                    prem[name] = rs.norm(rhs.rstrip("."))
                ans = rs.ANSWER.search(g["generated_text"])
                sol = g["generated_text"][:ans.start()] if ans else g["generated_text"]
                cnt[k]["items"] += 1
                any_foreign, first_foreign = False, None
                for x, rhs in rs.LINE.findall(sol):
                    parts = [rs.norm(p) for p in rhs.split("=")]
                    for y in rs.NAME.findall(parts[0]) if len(parts) >= 2 else []:
                        if y not in vals:
                            cnt[k]["rhs_foreign"] += 1
                            cnt[k]["rhs_" + kind(y, d, fid)] += 1
                    if x in vals:
                        continue
                    any_foreign = True
                    kd = kind(x, d, fid)
                    first_foreign = first_foreign or kd
                    cnt[k]["lines"] += 1
                    cnt[k][kd] += 1
                    if kd != "trained_here":
                        continue
                    slots = fam["trained"][x]
                    targets = {vals[m[t]] for t in slots}
                    chance[k] += len(targets) / 23
                    try:
                        v = int(parts[-1])
                    except ValueError:
                        v = None
                    cnt[k]["slot_value"] += v in targets
                    cnt[k]["any_value"] += v in set(vals.values())
                    if len(parts) >= 2:
                        cnt[k]["symbolic"] += 1
                        cnt[k]["slot_rhs"] += any(parts[0] == prem[m[t]] for t in slots)
                        cnt[k]["train_rhs"] += re.sub(r"\d+", "#", parts[0]) in fam["masked"].get(x, ())
                cnt[k]["items_foreign"] += any_foreign
                if first and first["cls"] == "unknown_name":
                    cnt[k]["first_unknown"] += 1
                    cnt[k]["first_unknown_" + (first_foreign or "none")] += 1
    L = ["# VarTrace v2 exploratory follow-ups (post hoc; final step, main LRs, worlds pooled)", "",
         "## 1. Foreign names in produced lines", "",
         "Line shares are % of foreign-name lines; slot value / slot rhs / train rhs are % of trained-here lines "
         "(slot rhs and train rhs: of those with a symbolic right-hand side).", "",
         "| probe | regime | optimizer | items | items with foreign line % | foreign lines / 100 items | trained here % | "
         "other family % | unseen % | slot value obs | chance | any item value % | slot rhs % | train rhs % | "
         "first error unknown_name (n) | of which trained here % | foreign rhs names / 100 items (trained here %) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {"foreign": {}, "logodds": {}}
    pct = lambda x, n: f"{100 * x / n:.1f}" if n else "-"
    for probe in PROBES:
        for r in REGIMES:
            for o in ("adamw", "muon"):
                k = (r, o, probe)
                q = cnt[k]
                th = q["trained_here"]
                res["foreign"][f"{probe}/{r}/{o}"] = {**q, "slot_value_chance": chance[k]}
                L.append(f"| {probe} | {r} | {o} | {q['items']} | {pct(q['items_foreign'], q['items'])} | "
                         f"{100 * q['lines'] / q['items']:.1f} | {pct(th, q['lines'])} | {pct(q['other_family'], q['lines'])} | "
                         f"{pct(q['unseen'], q['lines'])} | {pct(q['slot_value'], th)} | {pct(chance[k], th)} | "
                         f"{pct(q['any_value'], th)} | {pct(q['slot_rhs'], q['symbolic'])} | {pct(q['train_rhs'], q['symbolic'])} | "
                         f"{q['first_unknown']} | {pct(q['first_unknown_trained_here'], q['first_unknown'])} | "
                         f"{100 * q['rhs_foreign'] / q['items']:.1f} ({pct(q['rhs_trained_here'], q['rhs_foreign'])}) |")
    # ---- part 2: log-odds scale
    rng = np.random.default_rng(20261026)
    pair = {}
    for c in cells:
        if c["optimizer"] == "adamw":
            mu = next(x for x in cells if x["optimizer"] == "muon" and x["world"] == c["world"] and x["regime"] == c["regime"])
            pair[c["regime"], c["world"]] = (c["id"], mu["id"])
    worlds = sorted({w for _, w in pair})
    fam_ids = {w: sorted({f for (cid, p, f) in counts if cid == pair["random", w][0]}) for w in worlds}

    def scales(regime, probe, draw):
        lor, lrr = [], []
        for w in worlds:
            ad, mu = pair[regime, w]
            kA = sum(counts[ad, probe, fam_ids[w][i]][0] for i in draw[w])
            kM = sum(counts[mu, probe, fam_ids[w][i]][0] for i in draw[w])
            n = sum(counts[ad, probe, fam_ids[w][i]][1] for i in draw[w])
            lo = lambda x: math.log((x + 0.5) / (n - x + 0.5))
            lor.append(lo(kM) - lo(kA))
            lrr.append(math.log((kM + 1) / (kA + 1)))
        return np.array(lor), np.array(lrr)

    full = {w: list(range(len(fam_ids[w]))) for w in worlds}
    draws = [{w: rng.choice(len(fam_ids[w]), len(fam_ids[w])) for w in worlds} for _ in range(2000)]
    L += ["", "## 2. Muon vs AdamW on a log-odds and log-ratio scale (pooled valid rate per world; mean over worlds)", "",
          "| probe | quantity | scale | estimate [95% CI] | per world |", "|---|---|---|---|---|"]
    for probe in PROBES:
        boots = {r: [scales(r, probe, dr) for dr in draws] for r in REGIMES}
        est = {r: scales(r, probe, full) for r in REGIMES}
        for si, scale in enumerate(("log odds ratio", "log ratio")):
            rows_ = [(r, est[r][si], [b[si].mean() for b in boots[r]]) for r in REGIMES]
            rows_ += [(f"{r} - random", est[r][si] - est["random"][si],
                       [boots[r][i][si].mean() - boots["random"][i][si].mean() for i in range(len(draws))])
                      for r in ("fixed", "maps8")]
            for q, e, bs in rows_:
                lo, hi = np.percentile(bs, [2.5, 97.5])
                res["logodds"][f"{probe}/{scale}/{q}"] = {"estimate": float(e.mean()), "ci95": [float(lo), float(hi)],
                                                          "per_world": [float(x) for x in e]}
                L.append(f"| {probe} | {q} | {scale} | {e.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                         + ", ".join(f"w{w} {x:+.2f}" for w, x in zip(worlds, e)) + " |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "VT2_EXPLORE.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (a.out / "VT2_EXPLORE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
