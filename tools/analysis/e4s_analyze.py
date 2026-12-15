"""E4S analysis (DESIGN_E4S.md, pre-registered 2026-10-27; read-only). Six blocks = order seeds 20261021/22/23 x rotations
k0/k2; most frequent level; every arm paired with the full-AdamW / full-Muon cells of its own block.

Spectral (both sources): G2 at matched fit -- per block, x = unit-mean M gold NLL, y = unit-mean G2 official accuracy,
y interpolated in log NLL at the first step where x crosses the target (1e-3 primary, 1e-2 secondary), the rule of
e4c_tuned_matched.py applied per block. Seed 22 arms: the E4CLR / E4CK2 tuned cells (E4c cells when the selected LR is
the E4c LR) and E4c spectral_p0; references: A = E1-setting-LR rerun (seed 22) / rerun2 (seeds 21, 23), M = E1.
Replicated if p1_tuned - muon_all > 0 with CI excluding 0 in both sources and the point estimates are ordered
p1_tuned >= p05_tuned >= p0 in both; not replicated if the p1 CI contains 0 in both; otherwise partial.
Components (Muon-pretrained source primary, AdamW-pretrained secondary): final G2; per block the OLS slope of G2 on the
Muon-updated hidden-parameter share over (adamw 0, muon_qk .125, muon_vo .125, muon_ffn .75, muon_vo_ffn .875,
muon_all 1); replicated if the mean slope < 0 with CI excluding 0; Q/K - V/O reported. Seed 22 arms from E4a/E4b,
references E1 (original LRs).
CI: two-way bootstrap (16 families and 6 blocks resampled independently, 2000 draws, seed 20261027); per-block values
that are undefined in a draw (target not reached / no family of the level drawn) are skipped and counted.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np

BLOCKS = [(s, r) for s in (20261021, 20261022, 20261023) for r in ("0", "2")]
SHARE = {"adamw": 0.0, "muon_qk": 0.125, "muon_vo": 0.125, "muon_ffn": 0.75, "muon_vo_ffn": 0.875, "muon_all": 1.0}
SPECTRAL = ("spectral_p1_tuned", "spectral_p05_tuned", "spectral_p0")


def read(p):
    return json.loads(Path(p).read_text())


class Store:
    """(family, arm, source, seed, rotation, probe, step) -> list of (acc, nll, family) at the most frequent level."""

    def __init__(self):
        self.d = collections.defaultdict(list)

    def load(self, curves, arm_of, group):
        for r in csv.DictReader(open(curves)):
            if r["level"] != "0" or r["rotation"] not in ("0", "2") or r["cell"] not in arm_of:
                continue
            self.d[group, arm_of[r["cell"]], r["source"], int(r["seed"]), r["rotation"], r["probe"], int(r["step"])].append(
                (float(r["acc"]), float(r["nll"]), r["family"]))


def mean_w(vals, w, idx):
    ws = np.array([w.get(f, 0.0) for *_, f in vals]) if w is not None else np.ones(len(vals))
    if ws.sum() == 0:
        return None
    return float(np.average([v[idx] for v in vals], weights=ws))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, required=True, help="dir holding curves_<name>/curves_long.csv")
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C = lambda n: a.analysis / f"curves_{n}" / "curves_long.csv"
    rp = a.reports
    e4s = read(rp / "RR_SURFACE_V4_E4S_20261027/e4s/CAMPAIGN.json")
    lrs = e4s["lr_selection"]["lrs"]                       # E1-setting LRs (A 3e-4 / 3e-3, M 3e-5 / 3e-4)
    dec = read(rp / "RR_SURFACE_V4_E4D_20261024/e4ck2_inputs/E4CLR_DECISION.json")["decision"]
    best = {v["best_cell"] for v in dec.values()}
    st = Store()
    # spectral arms
    st.load(C("e4s"), {c["id"]: c["arm"] for c in e4s["cells"] if c["mechanism_family"] == "spectral"}, "spec")
    e4c = read(rp / "RR_SURFACE_V4_E4C_20261022/e4c/CAMPAIGN.json")
    ids = best | {b.replace("-k0-", "-k2-") for b in best}
    st.load(C("e4c"), {c["id"]: c["arm"] + "_tuned" for c in e4c["cells"] if c["id"] in ids}, "spec")
    st.load(C("e4c"), {c["id"]: "spectral_p0" for c in e4c["cells"] if c["arm"] == "spectral_p0"}, "spec")
    st.load(C("e4clr"), {c["id"]: c["arm"] + "_tuned" for c in read(rp / "RR_SURFACE_V4_E4D_20261024/e4clr/CAMPAIGN.json")["cells"]
                         if c["id"] in best}, "spec")
    st.load(C("e4ck2"), {c["id"]: c["arm"] + "_tuned" for c in read(rp / "RR_SURFACE_V4_E4D_20261024/e4ck2/CAMPAIGN.json")["cells"]},
            "spec")
    full = lambda c: c.get("muon_components", "all") == "all" and c["optimizer"] in ("adamw", "muon")
    ref_arm = lambda c: "adamw" if c["optimizer"] == "adamw" else "muon_all"
    for name, camp in (("rerun", "RR_SURFACE_V4_E1RERUN_20261022/rerun"), ("rerun2", "RR_SURFACE_V4_E1RERUN_20261022/rerun2")):
        st.load(C(name), {c["id"]: ref_arm(c) for c in read(rp / camp / "CAMPAIGN.json")["cells"]
                          if full(c) and c["source"] == "A" and c["main_lr"] == lrs[f"A/{c['optimizer']}"]}, "spec")
    e1 = read(rp / "RR_SURFACE_V4_E1S_20261021/e1/CAMPAIGN.json")
    st.load(C("e1"), {c["id"]: ref_arm(c) for c in e1["cells"] if full(c) and c["source"] == "M"}, "spec")
    # component arms
    st.load(C("e4s"), {c["id"]: c["arm"] for c in e4s["cells"] if c["mechanism_family"] == "component"}, "comp")
    for name, camp in (("e4a", "RR_SURFACE_V4_E4A_20261022/e4"), ("e4b", "RR_SURFACE_V4_E4B_20261022/e4b")):
        st.load(C(name), {c["id"]: c["arm"] for c in read(rp / camp / "CAMPAIGN.json")["cells"] if c["arm"] in SHARE}, "comp")
    st.load(C("e1"), {c["id"]: ref_arm(c) for c in e1["cells"] if full(c)}, "comp")
    steps = sorted({k[-1] for k in st.d})

    def matched(arm, s, blk, target, w):
        seed, rot = blk
        xs, ys = [], []
        for t in steps:
            m, g = st.d.get(("spec", arm, s, seed, rot, "M", t)), st.d.get(("spec", arm, s, seed, rot, "G2", t))
            if not m or not g:
                continue
            x, y = mean_w(m, w, 1), mean_w(g, w, 0)
            if x is None or y is None:
                return None
            xs.append(max(x, 1e-7))
            ys.append(100 * y)
        lx = np.log(xs)
        for k in range(len(lx) - 1):
            if lx[k] >= math.log(target) >= lx[k + 1]:
                f = (lx[k] - math.log(target)) / (lx[k] - lx[k + 1]) if lx[k] != lx[k + 1] else 0
                return ys[k] + f * (ys[k + 1] - ys[k])
        return None

    def final(arm, s, blk, w):
        seed, rot = blk
        t = max(t for t in steps if ("comp", arm, s, seed, rot, "G2", t) in st.d)
        y = mean_w(st.d[("comp", arm, s, seed, rot, "G2", t)], w, 0)
        return None if y is None else 100 * y

    fams = sorted({f for v in st.d.values() for *_, f in v})
    rng = np.random.default_rng(20261027)
    draws = [({fams[i]: c for i, c in enumerate(np.bincount(rng.integers(0, len(fams), len(fams)), minlength=len(fams)))},
              [BLOCKS[i] for i in rng.integers(0, len(BLOCKS), len(BLOCKS))]) for _ in range(2000)]
    full_draw = (None, BLOCKS)

    def boot(fn):
        def est(draw):
            w, blocks = draw
            vals = [fn(b, w) for b in blocks]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None
        e = est(full_draw)
        ds = [est(d) for d in draws]
        ok = [x for x in ds if x is not None]
        lo, hi = np.percentile(ok, [2.5, 97.5])
        per_block = {f"o{b[0] % 100}-k{b[1]}": fn(b, None) for b in BLOCKS}
        return {"estimate": e, "ci95": [float(lo), float(hi)], "draws_skipped": len(ds) - len(ok), "per_block": per_block}

    fmt = lambda r: f"{r['estimate']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]"
    res, L = {"spectral": {}, "components": {}}, ["# E4S results (6 blocks: order seeds 21/22/23 x rotations k0/k2; "
                                                 "most frequent level; official accuracy, pp)", ""]
    L += ["## Spectral arms: G2 at matched M gold NLL, arm - full Muon (two-way bootstrap 95% CI)", "",
          "| source | target | " + " | ".join(SPECTRAL) + " | AdamW - Muon |", "|---|---|---|---|---|---|"]
    for s in ("A", "M"):
        for target in (1e-3, 1e-2):
            row = []
            for arm in SPECTRAL + ("adamw",):
                r = boot(lambda b, w, arm=arm: (lambda x, y: None if x is None or y is None else x - y)(
                    matched(arm, s, b, target, w), matched("muon_all", s, b, target, w)))
                res["spectral"][f"{s}/{target:g}/{arm}-muon_all"] = r
                row.append(fmt(r))
            L.append(f"| {s} | {target:g} | " + " | ".join(row) + " |")
    p1 = {s: res["spectral"][f"{s}/0.001/spectral_p1_tuned-muon_all"] for s in "AM"}
    order = {s: p1[s]["estimate"] >= res["spectral"][f"{s}/0.001/spectral_p05_tuned-muon_all"]["estimate"]
             >= res["spectral"][f"{s}/0.001/spectral_p0-muon_all"]["estimate"] for s in "AM"}
    spec_read = ("replicated" if all(p1[s]["ci95"][0] > 0 for s in "AM") and all(order.values()) else
                 "not replicated" if all(p1[s]["ci95"][0] <= 0 <= p1[s]["ci95"][1] for s in "AM") else "partial")
    res["spectral"]["reading"] = {"reading": spec_read, "ordered_p1_p05_p0": order}
    L += ["", f"Spectral reading (pre-registered): **{spec_read}**; ordering p1 >= p05 >= p0 per source: {order}", "",
          "Per-block p1_tuned - Muon at 1e-3 (pp): " + "; ".join(
              f"{s}: " + ", ".join(f"{k} {'n/r' if v is None else f'{v:+.1f}'}" for k, v in p1[s]["per_block"].items())
              for s in "AM"), ""]
    L += ["## Components: final G2 (arm means) and the slope on the Muon-updated parameter share", "",
          "| source | " + " | ".join(SHARE) + " | slope (pp per unit share) [95% CI] | Q/K - V/O |",
          "|---|" + "---|" * (len(SHARE) + 2)]
    for s in ("M", "A"):
        def slope(b, w):
            ys = [final(arm, s, b, w) for arm in SHARE]
            if any(y is None for y in ys):
                return None
            return float(np.polyfit(list(SHARE.values()), ys, 1)[0])
        rs = boot(slope)
        qv = boot(lambda b, w: (lambda x, y: None if x is None or y is None else x - y)(final("muon_qk", s, b, w),
                                                                                         final("muon_vo", s, b, w)))
        means = [boot(lambda b, w, arm=arm: final(arm, s, b, w))["estimate"] for arm in SHARE]
        read_c = "replicated" if rs["ci95"][1] < 0 else "not replicated"
        res["components"][s] = {"slope": rs, "qk_minus_vo": qv, "means": dict(zip(SHARE, means)), "reading": read_c}
        L.append(f"| {s}{' (primary)' if s == 'M' else ''} | " + " | ".join(f"{m:.1f}" for m in means) +
                 f" | {fmt(rs)} ({read_c}) | {fmt(qv)} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "E4S_RESULTS.json").write_text(json.dumps(res, indent=1) + "\n")
    (a.out / "E4S_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
