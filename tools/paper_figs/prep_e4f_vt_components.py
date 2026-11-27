"""E4F component arms on VarTrace above 130M: the larger-scale columns of Table tab:vtcomp.

Same estimator as the 130M column (prep_vt_components.py): valid-derivation accuracy of the Rebind probe (G2),
pooled over tiers, at the final step (682), the mean over blocks.

Input is the output of _e4f_readings/vt_final_rescore.py, which re-scores the final step of every complete cell
with vt_rescore.score on the server that holds the runs. That step is needed because the package tables
(E4F_UNITS_final.csv, E4F_CELL_PROBE_LEVEL.csv) accumulate every evaluation step into one row -- the step is not
part of their key -- so they cannot be read as final-step numbers.

Usage: python -I prep_e4f_vt_components.py <vt_final_rescore output.json> <paper_figs_data_dir>

Output: e4f_vt_components.json
  "<size>/<source>/<arm>" -> {"g2": mean over blocks, "n_blocks", "blocks", "per_block", "spread"}
  "<size>/<source>/summary" -> {"complete", "n_blocks", "slope", "qk_minus_vo", "spread_<share>", ...}
"""
import json
import sys

SRC, DATA = sys.argv[1], sys.argv[2]
raw = json.load(open(SRC))
cells = raw["cells"]
assert raw["scoring_conflicts"] == 0, f"{raw['scoring_conflicts']} scoring conflicts: do not publish these numbers"

ARMS = ["none", "q", "k", "v", "o", "qk", "vo", "attn", "gate", "up", "down", "ffn_every3",
        "even_layers", "attn_down", "gate_up", "ffn", "vo_ffn", "all"]
SHARE = {"none": 0.0, "q": 0.0625, "k": 0.0625, "v": 0.0625, "o": 0.0625, "qk": 0.125, "vo": 0.125,
         "attn": 0.25, "gate": 0.25, "up": 0.25, "down": 0.25, "ffn_every3": 0.258,
         "even_layers": 0.5, "attn_down": 0.5, "gate_up": 0.5, "ffn": 0.75, "vo_ffn": 0.875, "all": 1.0}

out = {}
sizes = sorted({k.split("/")[0] for k in cells})
for size in sizes:
    blocks = []
    for b in sorted({k.split("/")[1] for k in cells if k.startswith(size + "/")}):
        if all(f"{size}/{b}/{s}/{a}" in cells for s in "AM" for a in ARMS):
            blocks.append(b)
        else:
            n = sum(1 for s in "AM" for a in ARMS if f"{size}/{b}/{s}/{a}" not in cells)
            print(f"note: {size} block {b} left out, {n} of 36 cells not complete")
    for src in "AM":
        got = {}
        for arm in ARMS:
            per = {b: cells[f"{size}/{b}/{src}/{arm}"]["G2/LALL"]["valid"] for b in blocks}
            if not per:
                continue
            v = list(per.values())
            got[arm] = {"g2": sum(v) / len(v), "n_blocks": len(v), "blocks": sorted(per),
                        "per_block": {b: round(x, 4) for b, x in per.items()},
                        "spread": max(v) - min(v)}
            out[f"{size}/{src}/{arm}"] = got[arm]
        if not got:
            continue
        full = all(a in got for a in ARMS)
        s = {"complete": full, "n_blocks": max(got[a]["n_blocks"] for a in got), "arms_present": len(got),
             "max_block_spread": max(got[a]["spread"] for a in got) if full else None}
        if full:
            xs, ys = [SHARE[a] for a in ARMS], [got[a]["g2"] for a in ARMS]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            s["slope"] = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                          / sum((x - mx) ** 2 for x in xs))
            s["qk_minus_vo"] = got["qk"]["g2"] - got["vo"]["g2"]
            for tag, grp in (("0.0625", ["q", "k", "v", "o"]),
                             ("0.25", ["attn", "gate", "up", "down"]),
                             ("0.5", ["even_layers", "attn_down", "gate_up"])):
                g = [got[a]["g2"] for a in grp]
                s[f"spread_{tag}"] = max(g) - min(g)
        out[f"{size}/{src}/summary"] = s

json.dump(out, open(f"{DATA}/e4f_vt_components.json", "w"), indent=1)
for size in sizes:
    for src in "AM":
        s = out.get(f"{size}/{src}/summary")
        if not s:
            continue
        print(f"{size} source {src}: {s['arms_present']}/18 arms, {s['n_blocks']} block(s), complete={s['complete']}"
              + (f", slope {s['slope']:+.1f}, largest between-block spread {s['max_block_spread']:.1f} points"
                 if s["complete"] else ""))
