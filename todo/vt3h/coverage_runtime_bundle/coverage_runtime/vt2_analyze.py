"""VarTrace-v2 name-role-stability analysis (read-only), as pre-registered in DESIGN.md.

Every generation of every scored step is re-scored with vt_rescore.score (item classes exact / valid / answer_only /
wrong; first false line with chance references), using the item's stored name map and, for the stale-role classes,
the slots each name occupies in the training rows of the cell's own regime.

Per cell (world x regime x optimizer x LR) and probe: family-macro accuracy (exact, valid, answer) at the final step
and AUC over log-step (trapezoid, steps 20..682). Paired Muon - AdamW differences per regime pool worlds x families;
95% CI by resampling families within each world (2000 draws). Interaction contrasts (regime - random) are paired by
world x family. Also: per-world gaps; the G2 first-error composition and chance-referenced stale-role / collision /
stale-value shares per regime and optimizer; G2 at matched M gold NLL (first evaluation step whose M family-macro gold
NLL is <= the threshold, linear interpolation between steps); the LR check (world 0) with the S selection score; and
the world-0 maps8 replication of the v1 k0-o22 cells.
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

PROBES = ("M", "G1", "G2", "SW", "CF")
REGIMES = ("fixed", "maps8", "random")


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def auc(pts):
    pts = sorted(pts)
    x = [math.log(s) for s, _ in pts]
    y = [a for _, a in pts]
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1)) / (x[-1] - x[0])


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def regime_families(data, vt_task):
    """Template, slots each name holds in the regime's training rows, and constant-masked training premises."""
    plan = read(data / "eval_plan.json")["families"]
    seen_maps = collections.defaultdict(set)
    for r in rows(data / "train.jsonl"):
        seen_maps[r["family_id"]].add(tuple(r["name_map"]))
    out = {}
    for fid, fp in plan.items():
        tpl = fp["template"]
        n = len(tpl["slots"])
        tr, mk = collections.defaultdict(set), {}
        for m in seen_maps[fid]:
            for s, x in enumerate(m):
                tr[x].add(s)
                rhs = vt_task.premise(tpl, {i: 0 for i in range(n)}, list(m), s).split(" = ", 1)[1].rstrip(".")
                mk.setdefault(x, set()).add(re.sub(r"\d+", "#", " ".join(rhs.split())))
        out[fid] = {"tpl": tpl, "trained": tr, "masked": mk}
    return out


def boot(cell, rng, draws=2000):
    """cell: (world, family) -> list of paired differences. Resample families within each world."""
    worlds = sorted({w for w, _ in cell})
    fams = {w: sorted(f for ww, f in cell if ww == w) for w in worlds}
    est = float(np.mean([np.mean(v) for v in cell.values()]))
    out = []
    for _ in range(draws):
        vals = []
        for w in worlds:
            for i in rng.choice(len(fams[w]), len(fams[w])):
                vals.append(np.mean(cell[w, fams[w][i]]))
        out.append(np.mean(vals))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--rescore", type=Path, required=True, help="vt_rescore.py (rr_vartrace_rescore_20261025)")
    ap.add_argument("--v1-campaign", type=Path, help="v1 130m LR campaign holding the k0-o22 cells (replication)")
    ap.add_argument("--v1-eval-root", type=Path)
    ap.add_argument("--nll-thresholds", default="0.01,0.001")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    camp = read(a.campaign)
    code = Path(camp["code_files"][0]["path"]).parent
    sys.path.insert(0, str(code))
    import vt_task
    rs = load(a.rescore, "vt_rescore")
    fams_by_data, items_by_data = {}, {}
    for c in camp["cells"]:
        d = Path(c["data_root"])
        if d not in fams_by_data:
            fams_by_data[d] = regime_families(d, vt_task)
            items_by_data[d] = {r["id"]: r for p in PROBES for r in rows(d / f"probe_{p}.jsonl")}
    # ---- score every row of every step
    acc = {}                                       # (cell, probe, family) -> step -> (exact, valid, answer, nll)
    meta = {}
    cats = collections.defaultdict(collections.Counter)
    errs = collections.defaultdict(collections.Counter)
    stale = collections.defaultdict(lambda: [0, 0, 0.0])
    coll = collections.defaultdict(lambda: [0, 0, 0.0])
    sval = collections.defaultdict(lambda: [0, 0, 0.0])
    missing = []
    for c in camp["cells"]:
        d = Path(c["data_root"])
        meta[c["id"]] = c
        final = max(c["eval_steps"])
        for step in c["eval_steps"]:
            e = Path(camp["eval_root"]) / c["id"] / f"step{step:04d}"
            if not (e / "COMPLETE.json").exists():
                missing.append(str(e))
                continue
            for probe in PROBES:
                per = collections.defaultdict(list)
                for g in rows(e / f"{probe}.jsonl"):
                    item = items_by_data[d][g["id"]]
                    fam = {**fams_by_data[d][item["family_id"]], "maps": [item["name_map"]]}
                    cat, first = rs.score({**item, "name_mapping_index": 0}, g["generated_text"], fam)
                    if g["solution_correct"] and cat != "valid":
                        raise SystemExit(f"exact solution scored {cat}: {c['id']} {g['id']}")
                    if g["answer_correct"] != (cat in ("valid", "answer_only")):
                        raise SystemExit(f"answer disagreement: {c['id']} {g['id']}")
                    per[g["family_id"]].append((g["solution_correct"], cat == "valid", g["answer_correct"], g["gold_nll"]))
                    if step == final:
                        k = (c["regime"], c["optimizer"], c["main_lr"], probe)
                        cats[k][cat] += 1
                        cats[k]["n"] += 1
                        if first and probe in ("G2", "SW"):
                            cls = first["cls"] + ("/" + first["sub"] if "sub" in first else "")
                            errs[k][cls] += 1
                            if first.get("sub") in ("stale_role", "other_line"):
                                s = stale[k]
                                s[0] += 1
                                s[1] += first["sub"] == "stale_role"
                                s[2] += first["p_stale"]
                            if "collision" in first:
                                s = coll[k]
                                s[0] += 1
                                s[1] += first["collision"]
                                s[2] += first["p_coll"]
                                if first["collision"]:
                                    s = sval[k]
                                    s[0] += 1
                                    s[1] += first["stale_value"]
                                    s[2] += first["p_stale_value"]
                for f, v in per.items():
                    acc.setdefault((c["id"], probe, f), {})[step] = tuple(float(np.mean(x)) for x in zip(*v))
    fams_of = collections.defaultdict(set)
    for cid, p, f in acc:
        fams_of[cid].add(f)
    complete = {cid for cid, c in meta.items() if len(fams_of[cid]) == 16
                and all((cid, p, f) in acc and set(c["eval_steps"]) <= set(acc[cid, p, f]) for p in PROBES
                        for f in fams_of[cid])}
    rec = {}
    for (cid, probe, f), by in acc.items():
        if cid not in complete:
            continue
        st = sorted(by)
        last = by[st[-1]]
        rec[cid, probe, f] = {"final_exact": 100 * last[0], "final_valid": 100 * last[1], "final_answer": 100 * last[2],
                              "auc_valid": 100 * auc([(s, by[s][1]) for s in st]) if len(st) > 1 else float("nan"),
                              "auc_exact": 100 * auc([(s, by[s][0]) for s in st]) if len(st) > 1 else float("nan")}
    # matched fit: G2 valid at the step where family-macro M gold NLL first reaches the threshold
    thresholds = [float(x) for x in a.nll_thresholds.split(",")]
    matched = {}
    for cid in complete:
        c = meta[cid]
        famsM = sorted(f for (x, p, f) in acc if x == cid and p == "M")
        steps = sorted(c["eval_steps"])
        m_nll = [np.mean([acc[cid, "M", f][s][3] for f in famsM]) for s in steps]
        g2 = {s: {f: acc[cid, "G2", f][s][1] for f in famsM if (cid, "G2", f) in acc} for s in steps}
        for t in thresholds:
            hit = next((i for i, v in enumerate(m_nll) if v <= t), None)
            if hit is None:
                continue
            if hit == 0:
                w, s0, s1 = 1.0, steps[0], steps[0]
            else:
                s0, s1 = steps[hit - 1], steps[hit]
                y0, y1 = math.log(m_nll[hit - 1]), math.log(m_nll[hit])
                w = (y0 - math.log(t)) / (y0 - y1) if y0 != y1 else 1.0
            matched[cid, t] = {f: 100 * ((1 - w) * g2[s0][f] + w * g2[s1][f]) for f in g2[s1]}
    rng = np.random.default_rng(20261025)
    res = {"missing_evaluations": missing, "complete_cells": sorted(complete)}
    L = [f"# VarTrace v2 name-role stability ({len(complete)}/{len(meta)} cells complete)", ""]

    def pairs(regime, lr_role="main", worlds=(0, 1, 2), lrs=None):
        out = {}
        for cid in complete:
            c = meta[cid]
            if c["regime"] != regime or c["world"] not in worlds or c["optimizer"] != "adamw":
                continue
            if lrs is None and c.get("lr_role") != lr_role:
                continue
            if lrs is not None and c["main_lr"] != lrs["adamw"]:
                continue
            want = lrs["muon"] if lrs else camp["lrs"]["muon"]
            mu = next((x for x in complete if meta[x]["regime"] == regime and meta[x]["world"] == c["world"]
                       and meta[x]["optimizer"] == "muon" and meta[x]["main_lr"] == want), None)
            if mu:
                out[c["world"]] = (cid, mu)
        return out

    def diff_cells(regime, probe, metric, **kw):
        cell = {}
        for w, (ad, mu) in pairs(regime, **kw).items():
            for (cid, p, f), r in rec.items():
                if cid == ad and p == probe and (mu, p, f) in rec:
                    cell[w, f] = [rec[mu, p, f][metric] - r[metric]]
        return cell

    def level_of(cid, f):
        d = Path(meta[cid]["data_root"])
        man = read(d / "manifest.json")
        return man["schedules"][f"schedule_k{meta[cid]['world']}_s{meta[cid]['order_seed']}"]["quotas"][f]["level"]

    L += ["## Primary: Muon - AdamW per regime (pp; worlds pooled; 95% CI resampling families within worlds)", "",
          "| probe | metric | regime | AdamW | Muon | Muon - AdamW [95% CI] | per world |", "|---|---|---|---|---|---|---|"]
    res["paired"] = {}
    for probe in ("G2", "SW", "G1", "M", "CF"):
        for metric in ("final_valid", "final_exact", "auc_valid"):
            for regime in REGIMES:
                cell = diff_cells(regime, probe, metric)
                if not cell:
                    continue
                est, lo, hi = boot(cell, rng)
                pr = pairs(regime)
                lvl = {o: np.mean([r[metric] for (cid, p, f), r in rec.items() if p == probe
                                   and cid in [x[i] for x in pr.values()]]) for i, o in enumerate(("adamw", "muon"))}
                per_world = {w: float(np.mean([v[0] for (ww, f), v in cell.items() if ww == w])) for w in sorted({w for w, _ in cell})}
                res["paired"][f"{probe}/{metric}/{regime}"] = {"adamw": float(lvl["adamw"]), "muon": float(lvl["muon"]),
                                                              "diff": est, "ci95": [lo, hi], "per_world": per_world}
                L.append(f"| {probe} | {metric} | {regime} | {lvl['adamw']:.1f} | {lvl['muon']:.1f} | {est:+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                         + ", ".join(f"w{w} {v:+.1f}" for w, v in per_world.items()) + " |")
    L += ["", "## Interaction: (Muon - AdamW) in a regime minus in random (pp; paired by world x family)", "",
          "| probe | metric | contrast | estimate [95% CI] |", "|---|---|---|---|"]
    res["interaction"] = {}
    for probe in ("G2", "SW", "G1"):
        for metric in ("final_valid", "final_exact", "auc_valid"):
            base = diff_cells("random", probe, metric)
            for regime in ("fixed", "maps8"):
                other = diff_cells(regime, probe, metric)
                cell = {k: [other[k][0] - base[k][0]] for k in other if k in base}
                if not cell:
                    continue
                est, lo, hi = boot(cell, rng)
                res["interaction"][f"{probe}/{metric}/{regime}-random"] = {"diff": est, "ci95": [lo, hi]}
                L.append(f"| {probe} | {metric} | {regime} - random | {est:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    L += ["", "## G2 valid at final step by frequency level (pp; worlds pooled)", "",
          "| regime | level | Muon - AdamW [95% CI] |", "|---|---|---|"]
    for regime in REGIMES:
        cell = diff_cells(regime, "G2", "final_valid")
        pr = pairs(regime)
        for lv in range(4):
            sub = {k: v for k, v in cell.items() if level_of(pr[k[0]][0], k[1]) == lv}
            if sub:
                est, lo, hi = boot(sub, rng)
                L.append(f"| {regime} | L{lv} | {est:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    L += ["", "## G2 valid at matched M gold NLL (pp)", "", "| regime | M NLL | AdamW | Muon | Muon - AdamW [95% CI] | worlds |",
          "|---|---|---|---|---|---|"]
    res["matched"] = {}
    for regime in REGIMES:
        for t in thresholds:
            cell, va, vm = {}, [], []
            for w, (ad, mu) in pairs(regime).items():
                if (ad, t) in matched and (mu, t) in matched:
                    for f in matched[ad, t]:
                        cell[w, f] = [matched[mu, t][f] - matched[ad, t][f]]
                        va.append(matched[ad, t][f])
                        vm.append(matched[mu, t][f])
            if cell:
                est, lo, hi = boot(cell, rng)
                res["matched"][f"{regime}/{t:g}"] = {"diff": est, "ci95": [lo, hi]}
                L.append(f"| {regime} | {t:g} | {np.mean(va):.1f} | {np.mean(vm):.1f} | {est:+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                         f"{len({w for w, _ in cell})} |")
    main_lr = {o: camp["lrs"][o] for o in ("adamw", "muon")}
    for probe in ("G2", "SW"):
        ks = sorted(k for k in errs if k[3] == probe and k[2] == main_lr[k[1]])
        classes = sorted({x for k in ks for x in errs[k]})
        L += ["", f"## {probe} first errors at the final step (% of items; main LRs, worlds pooled)", "",
              "| regime | optimizer | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
        for k in ks:
            n = cats[k]["n"]
            L.append(f"| {k[0]} | {k[1]} | " + " | ".join(f"{100 * errs[k][x] / n:.1f}" for x in classes) + " |")
        L += ["", f"## {probe}: stale-role share of line copies, collision rate, stale-value share (observed vs chance, %)", "",
              "| regime | optimizer | copies | stale-role obs | chance | value errors | collision obs | chance | "
              "collisions | stale-value obs | chance |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in ks:
            s, c_, v = stale[k], coll[k], sval[k]
            f = lambda x, i: f"{100 * x[i] / x[0]:.1f}" if x[0] else "-"
            L.append(f"| {k[0]} | {k[1]} | {s[0]} | {f(s, 1)} | {f(s, 2)} | {c_[0]} | {f(c_, 1)} | {f(c_, 2)} | "
                     f"{v[0]} | {f(v, 1)} | {f(v, 2)} |")
            res.setdefault("errors", {})[f"{probe}/{k[0]}/{k[1]}"] = {"n": cats[k]["n"], "first": dict(errs[k]),
                                                                    "stale": s, "collision": c_, "stale_value": v}
    # LR check (world 0)
    L += ["", "## LR check (world 0, final step; family-macro %)", "",
          "| regime | optimizer | LR | G1 valid | G2 valid | SW valid | M exact | S selection score |", "|---|---|---|---|---|---|---|---|"]
    res["lr_check"] = []
    for cid in sorted(complete, key=lambda x: (meta[x]["regime"], meta[x]["optimizer"], meta[x]["main_lr"])):
        c = meta[cid]
        if c["world"] != 0 or c["regime"] == "maps8":
            continue
        m = {p: np.mean([r["final_valid" if p != "M" else "final_exact"] for (x, pp, f), r in rec.items() if x == cid and pp == p])
             for p in ("G1", "G2", "SW", "M")}
        s_path = Path(camp["report_root"]) / "S" / cid / "COMPLETE.json"
        sel = read(s_path)["selection_score"] if s_path.exists() else float("nan")
        res["lr_check"].append({"cell": cid, "regime": c["regime"], "optimizer": c["optimizer"], "lr": c["main_lr"],
                                **{k: float(v) for k, v in m.items()}, "S": sel})
        L.append(f"| {c['regime']} | {c['optimizer']} | {c['main_lr']:g} | {m['G1']:.1f} | {m['G2']:.1f} | {m['SW']:.1f} | "
                 f"{m['M']:.1f} | {sel:.1f} |")
    # replication of v1 k0-o22 (exact-text metrics stored by the evaluator)
    if a.v1_campaign and a.v1_eval_root:
        v1 = read(a.v1_campaign)
        L += ["", "## Replication: world 0 / maps8 vs v1 k0-o22 (final step, exact family-macro %)", "",
              "| optimizer | probe | v1 | v2 w0 maps8 |", "|---|---|---|---|"]
        for o in ("adamw", "muon"):
            v1c = next((c for c in v1["cells"] if c["source"] == "M" and c["optimizer"] == o and c["rotation"] == 0
                        and c["order_seed"] == 20261022 and c["main_lr"] == camp["lrs"][o]), None)
            v2c = next((x for x in complete if meta[x]["world"] == 0 and meta[x]["regime"] == "maps8"
                        and meta[x]["optimizer"] == o and meta[x]["main_lr"] == camp["lrs"][o]), None)
            if not (v1c and v2c):
                continue
            for p in ("M", "G1", "G2", "CF"):
                e = a.v1_eval_root / v1c["id"] / f"step{max(v1c['eval_steps']):04d}" / f"{p}_SUMMARY.json"
                if not e.exists():
                    continue
                fam = read(e)["family"]
                v1v = 100 * np.mean([x["official"] for x in fam.values()])
                if p == "G1":   # v1 G1 uses maps i % 8; compare only as context
                    pass
                v2v = np.mean([r["final_exact"] for (x, pp, f), r in rec.items() if x == v2c and pp == p])
                L.append(f"| {o} | {p}{' (v1 maps i%8 vs map 0)' if p == 'G1' else ''} | {v1v:.1f} | {v2v:.1f} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "VT2_RESULTS.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (a.out / "VT2_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
