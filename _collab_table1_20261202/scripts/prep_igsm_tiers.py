"""iGSM accuracy per exposure tier for Table 1 (M, G1, G2; official solution check; final step 682).

Usage: python -I prep_igsm_tiers.py <per_checkpoint_dir> <paper_figs_data_dir>
Inputs
  130M: per-checkpoint unit and family tables of MuonPaperData_20261118/derived/per_checkpoint:
        RR_SURFACE_V4_E1S_20261021__e1 (Muon source, AdamW 3e-5 / Muon 3e-4, 12 blocks) and
        RR_SURFACE_V4_E1RERUN_20261022__rerun{,2} (AdamW source with the updated rates 3e-4 / 3e-3, 6 blocks),
        the cells behind igsm_points.json. The level of a unit is the level of its family in that cell
        (family table); per block, accuracy is the mean over the units of a level, then the mean over blocks,
        as in make_igsm_points.py (unit-weighted, so a family with three held-out assignments counts three
        times on G2).
  300M, 520M, 1.2B: igsm_scale_<scale>_SCALE_E1_RESULTS.json, keys '<source>/<probe>/L<level>/final' (the archived
        scale analysis, same estimator; at 1.2B equal to igsm_points.json in the top tier).
Output: igsm_tiers.json, '<scale>/<source>/<probe>/<optimizer>' -> {"tiers": [L0, L1, L2, L3], "all": mean of tiers},
        in percent. Check: the 130M top tier equals igsm_points.json for G1 and G2 to 1e-9.
"""
import csv
import json
import sys
from collections import defaultdict

PC, DATA = sys.argv[1], sys.argv[2]
out = {}
CELLS = {("M", "adamw"): ("RR_SURFACE_V4_E1S_20261021__e1", "0.00003"),
         ("M", "muon"): ("RR_SURFACE_V4_E1S_20261021__e1", "0.0003"),
         ("A", "adamw"): ("RR_SURFACE_V4_E1RERUN_20261022__rerun", "0.0003"),
         ("A", "muon"): ("RR_SURFACE_V4_E1RERUN_20261022__rerun", "0.003")}
for (src, opt), (exp, lr) in CELLS.items():
    exps = [exp] if src == "M" else [exp, exp + "2"]
    level, units = {}, defaultdict(list)
    for e in exps:
        for r in csv.DictReader(open(f"{PC}/{e}.family.csv")):
            if r["step"] == "682" and r["source"] == src and r["optimizer"] == opt and r["main_lr"] == lr:
                level[(r["cell"], r["probe"], r["family"])] = int(r["level"])
        for r in csv.DictReader(open(f"{PC}/{e}.unit.csv")):
            if r["step"] == "682" and r["source"] == src and r["optimizer"] == opt and r["main_lr"] == lr:
                fam = r["unit"].split("/")[0]
                units[(r["cell"], r["probe"], level[(r["cell"], r["probe"], fam)])].append(float(r["official"]))
    cells = sorted({k[0] for k in units})
    for probe in ("M", "G1", "G2"):
        tiers = []
        for lv in range(4):
            per_block = [sum(v) / len(v) for c in cells if (v := units.get((c, probe, lv)))]
            tiers.append(100 * sum(per_block) / len(per_block))
        out[f"130m/{src}/{probe}/{opt}"] = {"tiers": tiers, "all": sum(tiers) / 4, "blocks": len(cells)}
pts = json.load(open(f"{DATA}/igsm_points.json"))
for src in "AM":
    for probe in ("G1", "G2"):
        for opt in ("adamw", "muon"):
            assert abs(out[f"130m/{src}/{probe}/{opt}"]["tiers"][0] - pts[f"130m/{src}/{probe}"][opt]) < 1e-9, (src, probe, opt)
for sc in ("300m", "520m", "1.2b"):
    d = json.load(open(f"{DATA}/igsm_scale_{sc}_SCALE_E1_RESULTS.json"))
    for src in "AM":
        for probe in ("M", "G1", "G2"):
            for i, opt in enumerate(("adamw", "muon")):
                tiers = [d[f"{src}/{probe}/L{lv}/final"][opt][0] for lv in range(4)]
                out[f"{sc}/{src}/{probe}/{opt}"] = {"tiers": tiers, "all": sum(tiers) / 4, "blocks": 4}
json.dump(out, open(f"{DATA}/igsm_tiers.json", "w"), indent=1)
for k in sorted(out):
    print(k, [round(x, 1) for x in out[k]["tiers"]], round(out[k]["all"], 1), out[k]["blocks"])
