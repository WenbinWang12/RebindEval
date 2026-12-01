"""Export the VarTrace 520M training curves needed for the spectral arms at matched training loss.

The 520M spectral campaign finished on the A100 on 2026-11-30: three blocks carry all six spectral
arms and block k0-o22 carries p=0 only (its p=0.5 and p=1 cells are the learning-rate grid, which
lives in spectral_lr). Table tab:vtspec can therefore gain its 520M column, which is currently all
dashes.

The reference arms `none` (AdamW everywhere) and `all` (Muon on every hidden matrix) are not in the
spectral campaign -- they are the component campaign's two endpoints -- so they are read from
components/ and the spectral arms from spectral/.

Output has exactly the columns of figs/data/vt_spectral_curves.csv, which prep_vt_spectral.py
produces for 130M, so make_vt_followups.py can consume both with the same code:

    source, arm, block, step, M_nll, M_valid, G1_valid, G2_valid

Accuracies are the valid-derivation scoring pooled over tiers (level ALL), read from each step's
COMPLETE.json. No paths or host names are copied.

Usage: python3 export_vt300_spectral_curves.py <project root> > vt300_spectral_curves.csv
"""
import csv
import glob
import json
import os
import sys

ROOT = sys.argv[1]
E4F = os.path.join(ROOT, "reports", "RR_E4F_20261121", "vartrace", "520m")
BLOCKS = ["k0-o21", "k0-o22", "k2-o21", "k2-o22"]
# the spectral campaign's arms, plus the two component endpoints the comparison needs
WANT = {"spectral_p0": "spectral_p0", "spectral_p05": "spectral_p05",
        "spectral_p1": "spectral_p1", "none": "none", "all": "all"}


def read_cell(cell_dir):
    """step -> (M gold NLL, M valid, G1 valid, G2 valid), all pooled over tiers."""
    out = {}
    for p in sorted(glob.glob(os.path.join(cell_dir, "step*", "COMPLETE.json"))):
        step = int(os.path.basename(os.path.dirname(p))[4:])
        try:
            d = json.load(open(p))
        except Exception:
            continue
        s = d.get("summaries") or {}
        row = {}
        ok = True
        for probe in ("M", "G1", "G2"):
            fam = (s.get(probe) or {}).get("family") or {}
            if not fam:
                ok = False
                break
            vals = list(fam.values())
            # valid-derivation scoring, pooled over tiers with equal item counts per tier
            key = "valid" if "valid" in vals[0] else "official"
            row[probe] = 100.0 * sum(v[key] for v in vals) / len(vals)
            if probe == "M":
                row["nll"] = sum(v["gold_nll"] for v in vals) / len(vals)
        if ok:
            out[step] = row
    return out


w = csv.writer(sys.stdout)
w.writerow(["source", "arm", "block", "step", "M_nll", "M_valid", "G1_valid", "G2_valid"])
n = 0
for block in BLOCKS:
    for stage in ("spectral", "components"):
        base = os.path.join(E4F, stage, block, "evaluations")
        if not os.path.isdir(base):
            continue
        for cell in sorted(os.listdir(base)):
            # e4f-vt-520m-<src>-<arm>-<block>
            mid = cell.replace("e4f-vt-520m-", "")
            src = mid.split("-")[0]
            arm = mid[len(src) + 1:].rsplit("-" + block, 1)[0]
            if arm not in WANT:
                continue
            for step, r in sorted(read_cell(os.path.join(base, cell)).items()):
                w.writerow([src, WANT[arm], block, step,
                            "%.10g" % r["nll"], "%.6f" % r["M"],
                            "%.6f" % r["G1"], "%.6f" % r["G2"]])
                n += 1
print("# rows: {}".format(n), file=sys.stderr)
