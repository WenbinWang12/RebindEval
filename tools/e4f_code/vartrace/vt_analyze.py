"""VarTrace E1 analysis (read-only). Cells: the selected LR-grid points (k0-o22 block) and every E1-phase cell.

Per (source, optimizer, block = rotation x order seed, probe, unit): final accuracy (step 682) and AUC (mean accuracy over
log-step, trapezoid) of the full solution and of the answer; units are families (M, G1, CF) or (family, report map) (G2).
Reported: raw means +- SD across blocks for each optimizer, and the paired Muon - AdamW difference with a 95% two-way
cluster bootstrap (families x blocks, 2000 draws, empty draws skipped). Also the first-error composition on G2 and the
memorized-answer rate on CF at the final step.
"""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def auc(pts):
    pts = sorted(pts)
    x = [math.log(s) for s, _ in pts]
    y = [a for _, a in pts]
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1)) / (x[-1] - x[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-campaign", type=Path, action="append", required=True)
    ap.add_argument("--e1-campaign", type=Path, required=True)
    ap.add_argument("--decision", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    best = {v["best_cell"] for v in read(a.decision)["decision"].values()}
    cells = []
    for path in a.lr_campaign + [a.e1_campaign]:
        camp = read(path)
        cells += [(c, camp["eval_root"]) for c in camp["cells"] if camp["phase"] == "E1" or c["id"] in best]
    acc = collections.defaultdict(dict)          # key -> step -> (solution, answer)
    errors = collections.defaultdict(collections.Counter)
    memo = collections.defaultdict(list)
    for c, root in cells:
        block = f"k{c['rotation']}-o{c['order_seed'] % 100}"
        for step in c["eval_steps"]:
            d = Path(root) / c["id"] / f"step{step:04d}"
            if not (d / "COMPLETE.json").exists():
                raise SystemExit(f"incomplete evaluation: {d}")
            for probe in ("M", "G1", "G2", "CF"):
                per = collections.defaultdict(list)
                for r in rows(d / f"{probe}.jsonl"):
                    per[r["probe_unit"], r["family_id"], r["level"]].append((r["solution_correct"], r["answer_correct"]))
                    if step == c["steps"] and probe == "G2":
                        errors[c["source"], c["optimizer"], r["level"]][r["first_error"]] += 1
                    if step == c["steps"] and probe == "CF":
                        memo[c["source"], c["optimizer"], r["level"]].append(bool(r.get("memorized_answer")))
                for (unit, fam, level), v in per.items():
                    key = (c["source"], c["optimizer"], probe, level, block, unit, fam)
                    acc[key][step] = (np.mean([x for x, _ in v]), np.mean([y for _, y in v]))
    rec = {}
    for key, by_step in acc.items():
        st = sorted(by_step)
        rec[key] = {"final_sol": 100 * by_step[st[-1]][0], "final_ans": 100 * by_step[st[-1]][1],
                    "auc_sol": 100 * auc([(s, by_step[s][0]) for s in st]),
                    "auc_ans": 100 * auc([(s, by_step[s][1]) for s in st])}
    rng = np.random.default_rng(20261024)
    out, lines = {}, ["| source | probe | level | metric | AdamW mean+-SD | Muon mean+-SD | Muon-AdamW [95% CI] | blocks |",
                      "|---|---|---|---|---|---|---|---|"]
    groups = collections.defaultdict(list)
    for (s, o, p, lv, b, u, f) in rec:
        if o == "adamw" and (s, "muon", p, lv, b, u, f) in rec:
            groups[s, p, lv].append((b, u, f))
    for (s, p, lv), members in sorted(groups.items()):
        blocks = sorted({b for b, _, _ in members})
        fams = sorted({f for _, _, f in members})
        for metric in ("final_sol", "final_ans", "auc_sol", "auc_ans"):
            per_block = {o: [np.mean([rec[s, o, p, lv, b, u, f][metric] for bb, u, f in members if bb == b]) for b in blocks]
                         for o in ("adamw", "muon")}
            cell = collections.defaultdict(list)
            for b, u, f in members:
                cell[f, b].append(rec[s, "muon", p, lv, b, u, f][metric] - rec[s, "adamw", p, lv, b, u, f][metric])
            diff = float(np.mean([d for v in cell.values() for d in v]))
            draws = []
            for _ in range(2000):
                fi, bi = rng.choice(len(fams), len(fams)), rng.choice(len(blocks), len(blocks))
                vals = [d for x in fi for y in bi for d in cell.get((fams[x], blocks[y]), [])]
                if vals:
                    draws.append(np.mean(vals))
            lo, hi = np.percentile(draws, [2.5, 97.5])
            item = {o: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] for o, v in per_block.items()}
            item.update(diff=diff, ci95=[float(lo), float(hi)], blocks=len(blocks), units=len(members))
            out[f"{s}/{p}/L{lv}/{metric}"] = item
            lines.append(f"| {s} | {p} | L{lv} | {metric} | {item['adamw'][0]:.1f}+-{item['adamw'][1]:.1f} | "
                         f"{item['muon'][0]:.1f}+-{item['muon'][1]:.1f} | {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] | {len(blocks)} |")
    err = {f"{s}/{o}/L{lv}": dict(c) for (s, o, lv), c in sorted(errors.items())}
    mem = {f"{s}/{o}/L{lv}": 100 * float(np.mean(v)) for (s, o, lv), v in sorted(memo.items())}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "VT_E1_RESULTS.json").write_text(json.dumps({"paired": out, "g2_first_errors": err,
                                                          "cf_memorized_answer_pct": mem}, indent=1) + "\n")
    (a.out / "VT_E1_RESULTS.md").write_text("\n".join(lines) + "\n\nG2 first errors (final step):\n```\n"
                                            + json.dumps(err, indent=1) + "\n```\nCF memorized-answer rate (%):\n```\n"
                                            + json.dumps(mem, indent=1) + "\n```\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
