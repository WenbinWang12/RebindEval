"""DERIVED ANALYZER (2026-12-03) -- the v3 coverage 2x2 read at a chosen step.

Derived from vt3_analyze.py by make_vt3_step_analyzer.py for Route A of
AMENDMENT_VT3H_20261203.md. One behaviour changes: --step selects the checkpoint the reading is
taken at, instead of each cell's final step. Everything that makes the number comparable to the
published one is untouched -- the log-odds estimator with the +0.5 correction, both bootstraps and
their seeds, the I_P / I_C / PxC decomposition, and EQUIV = 0.29.

With no --step this file behaves exactly as the original, which is verified by diffing both
outputs on the same campaign.

Say "the estimator is unchanged; the step is a registered choice". Do NOT describe a --step run as
the unmodified analyzer.

Original docstring follows.
"""
"""VarTrace-v3 coverage-controlled analysis (read-only), as pre-registered in DESIGN.md (2026-10-26).

Every generation of every scored step is re-scored with vt_rescore.score (as vt2_analyze.py). Primary: G2 valid at
the final step; per world the items of the 16 families are pooled and Delta_r,w = logit(Muon) - logit(AdamW) (+0.5
correction); Delta_r = mean over worlds. Contrasts: I_P = 1/2[(D_anchor_cov - D_perm_cov) + (D_anchor_unc - D_perm_unc)]
(primary), per coverage arm, I_C = 1/2[(D_anchor_unc - D_anchor_cov) + (D_perm_unc - D_perm_cov)], and the P x C
interaction. 95% CI from 2000 draws (seed 20261026) resampling families within each world, one draw shared by every
regime and both optimizers (conditional on the three worlds), plus a hierarchical bootstrap (worlds, then families).
Reading rule of DESIGN.md applied to I_P. Also: pp-scale family-macro differences, AUC over log-step and G2 at matched
M gold NLL (speed), secondary probes, G2 first-error composition, and foreign names in G2 lines (map-0 names, whose
training token exposures are identical between anchor and perm, vs other names).
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

PROBES = ("M", "G1", "G2", "SW", "CF")
REGIMES = ("anchor_cov", "perm_cov", "anchor_unc", "perm_unc")
EQUIV = 0.29          # no-effect bound for I_P on the log-odds scale (half of v2 maps8 - random)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--rescore", type=Path, required=True)
    ap.add_argument("--nll", type=float, default=0.01)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=None,
                    help="read the 2x2 at this step instead of each cell's final step. "
                         "The estimator is unchanged; only the checkpoint moves. Must be "
                         "an evaluated step of EVERY cell, or the run is refused.")
    a = ap.parse_args()
    camp = json.loads(a.campaign.read_text())
    code = Path(camp["code_files"][0]["path"]).parent
    sys.path.insert(0, str(code))
    import vt_task
    from vt2_analyze import regime_families, rows, auc, load
    rs = load(a.rescore, "vt_rescore")
    fams_by_data, items_by_data, plan_by_data = {}, {}, {}
    for c in camp["cells"]:
        d = Path(c["data_root"])
        if d not in fams_by_data:
            fams_by_data[d] = regime_families(d, vt_task)
            items_by_data[d] = {r["id"]: r for p in PROBES for r in rows(d / f"probe_{p}.jsonl")}
            plan_by_data[d] = json.loads((d / "eval_plan.json").read_text())["families"]
    if a.step is not None:
        bad = [c["id"] for c in camp["cells"] if a.step not in c["eval_steps"]]
        if bad:
            raise SystemExit(
                "--step %d is not an evaluated step of %d cell(s), e.g. %s. Reading it would drop "
                "those cells and silently change which worlds and regimes enter the reading."
                % (a.step, len(bad), ", ".join(bad[:3])))
        print("reading at step %d (registered choice); estimator unchanged" % a.step)
    acc, counts, meta, missing = {}, {}, {}, []
    errs, ncat = collections.defaultdict(collections.Counter), collections.Counter()
    foreign = collections.defaultdict(collections.Counter)
    for c in camp["cells"]:
        d = Path(c["data_root"])
        meta[c["id"]] = c
        final = max(c["eval_steps"]) if a.step is None else a.step
        for step in c["eval_steps"]:
            e = Path(camp["eval_root"]) / c["id"] / f"step{step:04d}"
            if not (e / "COMPLETE.json").exists():
                missing.append(str(e))
                continue
            for probe in PROBES:
                per = collections.defaultdict(list)
                for g in rows(e / f"{probe}.jsonl"):
                    item = items_by_data[d][g["id"]]
                    fid = item["family_id"]
                    fam = {**fams_by_data[d][fid], "maps": [item["name_map"]]}
                    cat, first = rs.score({**item, "name_mapping_index": 0}, g["generated_text"], fam)
                    if g["solution_correct"] and cat != "valid":
                        raise SystemExit(f"exact solution scored {cat}: {c['id']} {g['id']}")
                    if g["answer_correct"] != (cat in ("valid", "answer_only")):
                        raise SystemExit(f"answer disagreement: {c['id']} {g['id']}")
                    per[fid].append((g["solution_correct"], cat == "valid", g["answer_correct"], g["gold_nll"]))
                    if step != final:
                        continue
                    k = (c["regime"], c["optimizer"], probe)
                    cnt = counts.setdefault((c["id"], probe, fid), [0, 0])
                    cnt[0] += cat == "valid"
                    cnt[1] += 1
                    if probe != "G2":
                        continue
                    ncat[k] += 1
                    if first:
                        errs[k][first["cls"] + ("/" + first["sub"] if "sub" in first else "")] += 1
                    base0 = set(plan_by_data[d][fid]["base_maps"][0])
                    ans = rs.ANSWER.search(g["generated_text"])
                    sol = g["generated_text"][:ans.start()] if ans else g["generated_text"]
                    lines = [x for x, _ in rs.LINE.findall(sol) if x not in item["all_values"]]
                    foreign[k]["items"] += 1
                    foreign[k]["items_foreign"] += bool(lines)
                    foreign[k]["lines"] += len(lines)
                    foreign[k]["map0"] += sum(x in base0 for x in lines)
                    foreign[k]["family"] += sum(x not in base0 and x in fam["trained"] for x in lines)
                for f, v in per.items():
                    acc.setdefault((c["id"], probe, f), {})[step] = tuple(float(np.mean(x)) for x in zip(*v))
    pair = {}
    for c in meta.values():
        if c["optimizer"] == "adamw":
            mu = [x for x in meta.values() if x["optimizer"] == "muon" and x["world"] == c["world"]
                  and x["regime"] == c["regime"]]
            if len(mu) == 1:
                pair[c["regime"], c["world"]] = (c["id"], mu[0]["id"])
    done = {cid for cid, c in meta.items()
            if all((cid, p, f) in acc and set(c["eval_steps"]) <= set(acc[cid, p, f])
                   for p in PROBES for f in {ff for (x, pp, ff) in acc if x == cid})
            and len({f for (x, pp, f) in acc if x == cid}) == 16}
    pair = {k: v for k, v in pair.items() if v[0] in done and v[1] in done}
    worlds = sorted({w for _, w in pair})
    regimes = [r for r in REGIMES if all((r, w) in pair for w in worlds)]
    fam_ids = {w: sorted({f for (cid, p, f) in counts if cid == pair[regimes[0], w][0]}) for w in worlds}
    rng = np.random.default_rng(20261026)
    cond = [{w: rng.choice(len(fam_ids[w]), len(fam_ids[w])) for w in worlds} for _ in range(2000)]
    hier = []
    for _ in range(2000):
        ws = rng.choice(len(worlds), len(worlds))
        hier.append([(worlds[i], rng.choice(len(fam_ids[worlds[i]]), len(fam_ids[worlds[i]]))) for i in ws])
    full = [(w, np.arange(len(fam_ids[w]))) for w in worlds]

    def logodds(regime, probe, draw):
        out = []
        for w, idx in draw:
            ad, mu = pair[regime, w]
            fs = [fam_ids[w][i] for i in idx]
            kA = sum(counts[ad, probe, f][0] for f in fs)
            kM = sum(counts[mu, probe, f][0] for f in fs)
            n = sum(counts[ad, probe, f][1] for f in fs)
            lo = lambda x: math.log((x + 0.5) / (n - x + 0.5))
            out.append(lo(kM) - lo(kA))
        return out

    def ppdiff(regime, probe, metric, draw):
        out = []
        for w, idx in draw:
            ad, mu = pair[regime, w]
            fs = [fam_ids[w][i] for i in idx]
            out.append(float(np.mean([value(mu, probe, f, metric) - value(ad, probe, f, metric) for f in fs])))
        return out

    def value(cid, probe, f, metric):
        by = acc[cid, probe, f]
        st = sorted(by)
        if metric == "final_valid":
            return 100 * by[st[-1]][1]
        if metric == "auc_valid":
            st = [s for s in st if a.step is None or s <= a.step]
            return 100 * auc([(s, by[s][1]) for s in st])
        if metric == "matched_valid":
            return matched(cid)[f]
        raise ValueError(metric)

    mcache = {}

    def matched(cid):
        """G2 valid per family at the first step where M family-macro gold NLL <= --nll (log-linear interpolation)."""
        if cid in mcache:
            return mcache[cid]
        c = meta[cid]
        steps = sorted(c["eval_steps"])
        fs = sorted(f for (x, p, f) in acc if x == cid and p == "M")
        m_nll = [np.mean([acc[cid, "M", f][s][3] for f in fs]) for s in steps]
        hit = next((i for i, v in enumerate(m_nll) if v <= a.nll), None)
        if hit is None:
            mcache[cid] = None
            return None
        if hit == 0:
            w, s0, s1 = 1.0, steps[0], steps[0]
        else:
            s0, s1 = steps[hit - 1], steps[hit]
            y0, y1 = math.log(m_nll[hit - 1]), math.log(m_nll[hit])
            w = (y0 - math.log(a.nll)) / (y0 - y1) if y0 != y1 else 1.0
        mcache[cid] = {f: 100 * ((1 - w) * acc[cid, "G2", f][s0][1] + w * acc[cid, "G2", f][s1][1]) for f in fs}
        return mcache[cid]

    def contrasts(fn):
        """fn(regime, draw) -> per-world list. Returns {name: (estimate, per-world, conditional CI, hierarchical CI)}."""
        def combos(d):
            D = {r: np.array(fn(r, d)) for r in regimes}
            out = {f"D {r}": D[r] for r in regimes}
            if len(regimes) == 4:
                out["I_P (primary)"] = ((D["anchor_cov"] - D["perm_cov"]) + (D["anchor_unc"] - D["perm_unc"])) / 2
                out["I_C"] = ((D["anchor_unc"] - D["anchor_cov"]) + (D["perm_unc"] - D["perm_cov"])) / 2
                out["P x C"] = (D["anchor_unc"] - D["perm_unc"]) - (D["anchor_cov"] - D["perm_cov"])
            for cv in ("cov", "unc"):
                if f"anchor_{cv}" in D and f"perm_{cv}" in D:
                    out[f"I_P {cv}"] = D[f"anchor_{cv}"] - D[f"perm_{cv}"]
            return out
        est = combos(full)
        bc = [combos([(w, d[w]) for w in worlds]) for d in cond]
        bh = [combos(d) for d in hier]
        res = {}
        for k, v in est.items():
            c_lo, c_hi = np.percentile([b[k].mean() for b in bc], [2.5, 97.5])
            h_lo, h_hi = np.percentile([b[k].mean() for b in bh], [2.5, 97.5])
            res[k] = {"estimate": float(v.mean()), "per_world": [float(x) for x in v],
                      "ci95": [float(c_lo), float(c_hi)], "ci95_hier": [float(h_lo), float(h_hi)]}
        return res

    res = {"complete_pairs": len(pair), "regimes": regimes, "worlds": worlds, "missing": missing}
    L = [f"# VarTrace v3 coverage-controlled name-role predictability ({len(pair)} complete Muon/AdamW pairs; "
         f"regimes {', '.join(regimes)}; worlds {worlds})", ""]
    fmt = lambda r, nd=2: (f"{r['estimate']:+.{nd}f} [{r['ci95'][0]:+.{nd}f}, {r['ci95'][1]:+.{nd}f}] | "
                           f"[{r['ci95_hier'][0]:+.{nd}f}, {r['ci95_hier'][1]:+.{nd}f}] | "
                           + ", ".join(f"w{w} {x:+.{nd}f}" for w, x in zip(worlds, r["per_world"])))
    step_label = "the final step" if a.step is None else "step %d" % a.step
    rates = lambda r, o, probe: np.mean([value(pair[r, w][o], probe, f, "final_valid") for w in worlds for f in fam_ids[w]])
    L += ["## Primary: G2 valid at %s, Muon vs AdamW on the log-odds scale" % step_label, "",
          "| regime | AdamW % | Muon % |", "|---|---|---|"]
    for r in regimes:
        L.append(f"| {r} | {rates(r, 0, 'G2'):.1f} | {rates(r, 1, 'G2'):.1f} |")
    L += ["", "| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |",
          "|---|---|---|---|"]
    prim = contrasts(lambda r, d: logodds(r, "G2", d))
    res["G2_logodds"] = prim
    for k, v in prim.items():
        L.append(f"| {k} | {fmt(v)} |")
    if "I_P (primary)" in prim:
        ip = prim["I_P (primary)"]
        if ip["ci95"][1] < 0 and all(x < 0 for x in ip["per_world"]):
            verdict = "predictability effect"
        elif -EQUIV < ip["ci95"][0] and ip["ci95"][1] < EQUIV:
            verdict = "no predictability effect"
        else:
            verdict = "inconclusive"
        res["verdict"] = verdict
        L += ["", f"**Pre-registered reading of I_P: {verdict}** (rule: predictability effect if I_P < 0, CI excludes 0 "
              f"and every world < 0; no effect if the CI lies inside (-{EQUIV}, +{EQUIV}); otherwise inconclusive).", ""]
    for metric, title in (("final_valid", "G2 valid at %s, pp (family macro)" % step_label,),
                          ("auc_valid", "G2 valid AUC over log-step, pp (speed)")):
        L += ["", f"## {title}", "", "| quantity | estimate [95% CI] | [hierarchical] | per world |", "|---|---|---|---|"]
        out = contrasts(lambda r, d, m=metric: ppdiff(r, "G2", m, d))
        res[f"G2_pp_{metric}"] = out
        for k, v in out.items():
            L.append(f"| {k} | {fmt(v, 1)} |")
    if all(matched(c) is not None for v in pair.values() for c in v):
        L += ["", f"## G2 valid at matched M gold NLL {a.nll:g}, pp (speed)", "",
              "| quantity | estimate [95% CI] | [hierarchical] | per world |", "|---|---|---|---|"]
        out = contrasts(lambda r, d: ppdiff(r, "G2", "matched_valid", d))
        res["G2_pp_matched"] = out
        for k, v in out.items():
            L.append(f"| {k} | {fmt(v, 1)} |")
    else:
        L += ["", f"(matched M NLL {a.nll:g} not reached by every cell; matched comparison omitted)"]
    L += ["", "## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)", "",
          "| probe | quantity | estimate [95% CI] | [hierarchical] | per world |", "|---|---|---|---|---|"]
    for probe in ("SW", "G1", "M", "CF"):
        out = contrasts(lambda r, d, p=probe: logodds(r, p, d))
        res[f"{probe}_logodds"] = out
        for k, v in out.items():
            L.append(f"| {probe} | {k} | {fmt(v)} |")
    L += ["", "| probe | regime | AdamW % | Muon % |", "|---|---|---|---|"]
    for probe in ("SW", "G1", "M", "CF"):
        for r in regimes:
            L.append(f"| {probe} | {r} | {rates(r, 0, probe):.1f} | {rates(r, 1, probe):.1f} |")
    classes = sorted({x for k in errs for x in errs[k]})
    L += ["", "## G2 first errors at %s (%% of items, worlds pooled)" % step_label, "",
          "| regime | optimizer | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
    for r in regimes:
        for o in ("adamw", "muon"):
            k = (r, o, "G2")
            L.append(f"| {r} | {o} | " + " | ".join(f"{100 * errs[k][x] / ncat[k]:.1f}" for x in classes) + " |")
    L += ["", "## G2 lines defining a name that is not a problem variable (worlds pooled)", "",
          "map-0 names have identical training token exposures under anchor and perm.", "",
          "| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |",
          "|---|---|---|---|---|---|"]
    for r in regimes:
        for o in ("adamw", "muon"):
            q = foreign[r, o, "G2"]
            pc = lambda x: f"{100 * x / q['lines']:.1f}" if q["lines"] else "-"
            L.append(f"| {r} | {o} | {100 * q['items_foreign'] / q['items']:.1f} | {100 * q['lines'] / q['items']:.1f} | "
                     f"{pc(q['map0'])} | {pc(q['family'])} |")
    res["errors"] = {f"{k[0]}/{k[1]}": dict(v) for k, v in errs.items()}
    res["foreign"] = {f"{k[0]}/{k[1]}": dict(v) for k, v in foreign.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "VT3_RESULTS.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (a.out / "VT3_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
