"""E4F component arms on iGSM at 300M and 520M: the readings of Table tab:igsmcomp.

The 130M column of that table comes from the E4S analysis (figs/data/e4s_E4S_RESULTS.json). This script supplies
the larger scales from the E4F campaigns of RR_E4F_20261121, with the same estimator that prep_igsm_tiers.py and
e4s_analyze.py use:

    official solution check, final step (682), probe G2, most frequent tier (level 0, 10240 exposures);
    per block the mean over the families of that level, then the mean over blocks.

A block is one (rotation, order seed) pair; the design runs all arms of a block on one host class, so every
contrast within a block is between runs on the same hardware.

Usage: python -I prep_e4f_components.py <readings.json> <paper_figs_data_dir>

  readings.json   "<size>/<block>/<source>/<arm>" -> {"G2_top", "G2_all", "M_top", "G1_top", "train_nll", ...},
                  one entry per complete cell, collected from the campaign report trees of every host
                  (extract script of 2026-11-26; see AMENDMENT_E4F_A800_K2O21_20261126.md for the a800 part).

Output: e4f_igsm_components.json
  "<size>/<source>/<arm>" -> {"g2": mean over blocks of the top-tier G2, "blocks": [...], "n_blocks": k,
                             "per_block": {...}, "spread": max - min over blocks}
  "<size>/<source>/summary" -> {"slope": least squares of g2 on the share, "qk_minus_vo": ...,
                               "spread_0.0625" / "spread_0.25" / "spread_0.5": spread among arms of equal share}
Also printed: the between-block spread of every arm, which at these scales is the figure that decides whether a
column can carry a claim at all (one block holds only four level-0 families, 128 items).
"""
import json
import sys

READ, DATA = sys.argv[1], sys.argv[2]
r = json.load(open(READ))

ARMS = ["none", "q", "k", "v", "o", "qk", "vo", "attn", "gate", "up", "down", "ffn_every3",
        "even_layers", "attn_down", "gate_up", "ffn", "vo_ffn", "all"]
SHARE = {"none": 0.0, "q": 0.0625, "k": 0.0625, "v": 0.0625, "o": 0.0625, "qk": 0.125, "vo": 0.125,
         "attn": 0.25, "gate": 0.25, "up": 0.25, "down": 0.25, "ffn_every3": 0.258,
         "even_layers": 0.5, "attn_down": 0.5, "gate_up": 0.5, "ffn": 0.75, "vo_ffn": 0.875, "all": 1.0}
SIZES = ["300m", "520m", "1.2b"]

out = {}
for size in SIZES:
    # a block counts only when all 36 of its cells (18 arms from each source) are complete: a campaign still
    # running would otherwise contribute a different set of arms to each source and bias the comparison
    blocks = []
    for b in sorted({k.split("/")[1] for k in r if k.startswith(size + "/")}):
        if all(f"{size}/{b}/{s}/{a}" in r for s in "AM" for a in ARMS):
            blocks.append(b)
        else:
            missing = [f"{s}/{a}" for s in "AM" for a in ARMS if f"{size}/{b}/{s}/{a}" not in r]
            print(f"note: {size} block {b} left out, {len(missing)} of 36 cells not complete "
                  f"({', '.join(missing[:4])}{'...' if len(missing) > 4 else ''})")
    for src in "AM":
        got = {}
        for arm in ARMS:
            per = {b: r[f"{size}/{b}/{src}/{arm}"]["G2_top"] for b in blocks
                   if f"{size}/{b}/{src}/{arm}" in r}
            if not per:
                continue
            vals = list(per.values())
            got[arm] = {"g2": sum(vals) / len(vals), "n_blocks": len(vals),
                        "blocks": sorted(per), "per_block": {b: round(v, 4) for b, v in per.items()},
                        "spread": max(vals) - min(vals)}
            out[f"{size}/{src}/{arm}"] = got[arm]
        if not got:
            continue
        # a column is reported only when every arm of the table ran in the same set of blocks
        full = all(a in got for a in ARMS) and len({tuple(got[a]["blocks"]) for a in ARMS}) == 1
        s = {"complete": full, "n_blocks": max(got[a]["n_blocks"] for a in got),
             "arms_present": len(got),
             "max_block_spread": max(got[a]["spread"] for a in got) if full else None}
        if full:
            xs = [SHARE[a] for a in ARMS]
            ys = [got[a]["g2"] for a in ARMS]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            den = sum((x - mx) ** 2 for x in xs)
            s["slope"] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            s["qk_minus_vo"] = got["qk"]["g2"] - got["vo"]["g2"]
            for tag, group in (("0.0625", ["q", "k", "v", "o"]),
                               ("0.25", ["attn", "gate", "up", "down"]),
                               ("0.5", ["even_layers", "attn_down", "gate_up"])):
                v = [got[a]["g2"] for a in group]
                s[f"spread_{tag}"] = max(v) - min(v)
        out[f"{size}/{src}/summary"] = s

json.dump(out, open(f"{DATA}/e4f_igsm_components.json", "w"), indent=1)

for size in SIZES:
    for src in "AM":
        k = f"{size}/{src}/summary"
        if k not in out:
            continue
        s = out[k]
        print(f"{size} source {src}: {s['arms_present']}/18 arms, {s['n_blocks']} block(s), "
              f"complete={s['complete']}"
              + (f", slope {s['slope']:+.1f}, largest between-block spread of an arm "
                 f"{s['max_block_spread']:.1f} points" if s["complete"] else ""))
        if s["complete"]:
            worst = sorted(((out[f'{size}/{src}/{a}']["spread"], a) for a in ARMS), reverse=True)[:3]
            print("   noisiest arms: " + ", ".join(f"{a} {v:.1f}" for v, a in worst))
