"""The 130M column of Table tab:igsmcomp: the twelve component arms delivered on 2026-11-29 plus the six E4S arms.

The six arms of the pre-registered E4S analysis (none, Q/K, V/O, MLP, V/O+MLP, all) have been read at 130M since
2026-10-28 and come from figs/data/e4s_E4S_RESULTS.json as means over the same six blocks; only their means
survive in that file, not their per-block values. The twelve remaining arms of the E4F design were run later and
their cells are figs/data/e4f_readings_130m_20261129.json (prep_e4f_pkg_readings.py over the delivered package).

Estimator, the one of prep_e4f_components.py, e4s_analyze.py and prep_igsm_tiers.py:

    official solution check, final step (682), probe G2, most frequent tier (level 0);
    per block the mean over the families of that level, then the mean over blocks.

Provenance, which the caption of the table states: the twelve new arms ran on a different host class than the six
E4S arms, so a contrast between an E4S arm and a new arm inside the 130M column is not a same-hardware contrast,
unlike every other column of the table. Therefore

  * "slope" keeps the registered E4S value (its six arms, single host, per-block OLS), which is what the table
    prints at 130M, and the eighteen-arm least-squares slope is written beside it as "slope_all18";
  * the three spreads are taken among arms of equal share, all of which are new arms, and so are single-host;
  * "qk_minus_vo" is E4S, both arms single-host.

Usage: python -I prep_e4f_components_130m.py <paper_figs_data_dir>
Output: the "130m/..." entries of e4f_igsm_components.json, merged into the file prep_e4f_components.py writes.
"""
import json
import sys

DATA = sys.argv[1]
r = json.load(open(f"{DATA}/e4f_readings_130m_20261129.json", encoding="utf-8"))
e4s = json.load(open(f"{DATA}/e4s_E4S_RESULTS.json", encoding="utf-8"))["components"]
out = json.load(open(f"{DATA}/e4f_igsm_components.json", encoding="utf-8"))

ARMS = ["none", "q", "k", "v", "o", "qk", "vo", "attn", "gate", "up", "down", "ffn_every3",
        "even_layers", "attn_down", "gate_up", "ffn", "vo_ffn", "all"]
SHARE = {"none": 0.0, "q": 0.0625, "k": 0.0625, "v": 0.0625, "o": 0.0625, "qk": 0.125, "vo": 0.125,
         "attn": 0.25, "gate": 0.25, "up": 0.25, "down": 0.25, "ffn_every3": 0.258,
         "even_layers": 0.5, "attn_down": 0.5, "gate_up": 0.5, "ffn": 0.75, "vo_ffn": 0.875, "all": 1.0}
E4S_ARM = {"none": "adamw", "qk": "muon_qk", "vo": "muon_vo", "ffn": "muon_ffn",
           "vo_ffn": "muon_vo_ffn", "all": "muon_all"}
NEW = [a for a in ARMS if a not in E4S_ARM]

blocks = sorted({k.split("/")[1] for k in r if k.startswith("130m/")})
for b in blocks:
    missing = [f"{s}/{a}" for s in "AM" for a in NEW if f"130m/{b}/{s}/{a}" not in r]
    if missing:
        raise SystemExit(f"block {b} is short of {len(missing)} of 24 cells: {missing[:4]}")
# the E4S means run over the same six blocks, under the key order of e4s_analyze.py
e4s_blocks = sorted(f"k{k.split('-')[1][1:]}-{k.split('-')[0]}" for k in e4s["M"]["slope"]["per_block"])
if e4s_blocks != blocks:
    raise SystemExit(f"blocks differ: new arms {blocks}, E4S {e4s_blocks}")

for src in "AM":
    g2 = {}
    for arm in NEW:
        per = {b: r[f"130m/{b}/{src}/{arm}"]["G2_top"] for b in blocks}
        vals = list(per.values())
        g2[arm] = sum(vals) / len(vals)
        out[f"130m/{src}/{arm}"] = {"g2": g2[arm], "n_blocks": len(vals), "blocks": blocks,
                                    "per_block": {b: round(v, 4) for b, v in per.items()},
                                    "spread": max(vals) - min(vals), "host_class": "h100x",
                                    "from": "e4f_readings_130m_20261129.json"}
    for arm, key in E4S_ARM.items():
        g2[arm] = e4s[src]["means"][key]
        out[f"130m/{src}/{arm}"] = {"g2": g2[arm], "n_blocks": len(blocks), "blocks": blocks,
                                    "host_class": "osu", "from": "e4s_E4S_RESULTS.json (block means only)"}
    xs = [SHARE[a] for a in ARMS]
    ys = [g2[a] for a in ARMS]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    s = {"complete": True, "n_blocks": len(blocks), "arms_present": 18, "mixed_host": True,
         "slope": e4s[src]["slope"]["estimate"], "slope_arms": 6, "slope_host_class": "osu",
         "slope_all18": sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs),
         "qk_minus_vo": e4s[src]["qk_minus_vo"]["estimate"],
         "max_block_spread": max(out[f"130m/{src}/{a}"]["spread"] for a in NEW)}
    for tag, group in (("0.0625", ["q", "k", "v", "o"]), ("0.25", ["attn", "gate", "up", "down"]),
                       ("0.5", ["even_layers", "attn_down", "gate_up"])):
        v = [g2[a] for a in group]
        s[f"spread_{tag}"] = max(v) - min(v)
    out[f"130m/{src}/summary"] = s
    print(f"130m source {src}: 18/18 arms, {len(blocks)} blocks, slope {s['slope']:+.1f} (E4S six arms) / "
          f"{s['slope_all18']:+.1f} (all eighteen, two host classes), largest between-block spread of a new arm "
          f"{s['max_block_spread']:.1f} points")
    print("   " + ", ".join(f"{a} {g2[a]:.1f}" for a in ARMS))

json.dump(out, open(f"{DATA}/e4f_igsm_components.json", "w", encoding="utf-8", newline="\n"), indent=1)
print("wrote", len([k for k in out if k.startswith("130m/")]), "130m entries of", len(out))
