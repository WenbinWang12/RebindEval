"""E1X4 at scale, the spectral arms at 4x: p=1 - Muon and p=0.5 - Muon, one scale per call.

Read-only. Written 2026-12-07, before any spectral 4x cell of this extension had been scored.

The estimator and the bootstrap are those of the AdamW/Muon reader of this extension, e1x4_4scale_analyze.py
(sha256 4597a6b5...), which is imported, not copied: its `load`, `boot`, `auc`, `fmt`, `B` and `SEED`. The order
of the bootstrap calls is the order of the 130M analysis the design names (e1x4_analyze.py, sha256 b80a7387...):
one generator per scale at the registered seed; first Muon - AdamW at 1x, 2x and 4x for source A, then for
source M; then, per source, p=1 - Muon and p=0.5 - Muon at 2,728. The Muon - AdamW values this produces must
equal the registered AdamW/Muon reading (--registered) to the last digit, and the script stops if they do
not. After the 4x contrasts come the same two contrasts at 1x (682 steps), which the design asks for
"(and x1)" and the 130M script did not compute; they are read only if --x1-spectral is given.

What is specific to the spectral cells:
  * the curves file of a spectral campaign has `optimizer` = spectral for both arms, so the arm of a cell is
    taken from the campaign file that registered it (`arm` of the cell), never from its name. For the 1x
    cells, which are E4F cells of another campaign, it is taken from a list given with --x1-spectral-cells:
    {cell id: {"arm": ..., "source": ..., "rotation": ...}}, one cell per (arm, source, rotation);
  * a (source, arm) the E4F selection left unresolved has no cell. Its contrast is reported as unresolved,
    not as pending and not as a null, and the design's reading of p=1 - Muon ("advantage persists if the
    interval excludes 0 above in both sources") is then reported as not evaluable at that scale;
  * an arm is read for a source only if both rotations are present and every unit reached step 2,728.
Readings, as in the 130M script: "advantage persists" if the interval of p=1 - Muon lies above 0 in both
sources, "does not persist" if it contains 0 in both, otherwise "partial". A contrast with an arm whose G2
moved by more than 5 points between 2,000 and 2,728 is labelled "still moving".

    python -I e1x4_4scale_spectral_analyze.py --scale 300m --base e1x4_4scale_analyze.py \
        --x4 <AdamW/Muon 4x curves> --x2 <2x curves> --x1 <selected one-pass curves> \
        --registered <E1X4_4SCALE_RESULTS.json of the AdamW/Muon reading> \
        --x4-spectral <curves_long.csv of the spectral campaign> --spectral-campaign <its CAMPAIGN.json> \
        [--x1-spectral <curves_long.csv> --x1-spectral-cells <cells.json>] --out <dir>
"""
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

BASE_SHA256 = "4597a6b5e66bb1fe0ed2a0380231838bcd326ebd903b0b0ed6328dc90389d405"
ARMS = (("spectral_p1", "p1"), ("spectral_p05", "p05"))          # the 130M order: p=1 first


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_base(path):
    if sha(path) != BASE_SHA256:
        raise SystemExit(f"{path} is not the registered AdamW/Muon reader ({BASE_SHA256[:8]}...)")
    spec = importlib.util.spec_from_file_location("e1x4_4scale_analyze", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_spectral(path, arm_of, seed):
    """{(arm, source, rotation, probe, unit): {step: acc}}, the cells read, the cells in the file not listed."""
    out, used, other = collections.defaultdict(dict), {}, set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            info = arm_of.get(r["cell"])
            if info is None:
                other.add(r["cell"])
                continue
            if (r["optimizer"] != "spectral" or r["source"] != info["source"] or int(r["rotation"]) != info["rotation"]
                    or int(r["seed"]) != seed or r["rotation"] not in ("0", "2")):
                raise SystemExit(f"{path}: cell {r['cell']} does not match its registration")
            slot = (info["arm"], r["source"], r["rotation"])
            if used.setdefault(slot, r["cell"]) != r["cell"]:
                raise SystemExit(f"{path}: two cells for {slot}: {used[slot]} and {r['cell']}")
            k = slot + (r["probe"], r["unit"])
            step = int(r["step"])
            if step in out[k]:
                raise SystemExit(f"{path}: {r['cell']} {r['probe']} {r['unit']} step {step} twice")
            out[k][step] = float(r["acc"])
    return out, used, sorted(other)


def complete(data, used, arm, src, last, units):
    """Both rotations registered and read, and every G2 unit of the most frequent level at the last step."""
    if not all((arm, src, r) in used for r in ("0", "2")):
        return False
    return all((arm, src, r, "G2", u) in data and last in data[(arm, src, r, "G2", u)] for r, u in units[src, "G2", 0])


def describe(b):
    lo, hi = b["ci95"]
    return "interval above zero" if lo > 0 else "interval below zero" if hi < 0 else "interval covers zero"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--base", type=Path, required=True, help="e1x4_4scale_analyze.py, the AdamW/Muon reader")
    ap.add_argument("--x4", type=Path, required=True)
    ap.add_argument("--x2", type=Path, required=True)
    ap.add_argument("--x1", type=Path, required=True)
    ap.add_argument("--registered", type=Path, required=True)
    ap.add_argument("--x4-spectral", type=Path, required=True)
    ap.add_argument("--spectral-campaign", type=Path, required=True)
    ap.add_argument("--x1-spectral", type=Path)
    ap.add_argument("--x1-spectral-cells", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (args.x1_spectral is None) != (args.x1_spectral_cells is None):
        raise SystemExit("give --x1-spectral and --x1-spectral-cells together")
    base = load_base(args.base)
    scale, seed = args.scale, base.SEED
    rng = np.random.default_rng(seed)

    x4, meta = base.load(args.x4)
    x2, _ = base.load(args.x2)
    x1, _ = base.load(args.x1)
    units = collections.defaultdict(list)          # (source, probe, level) -> [(rotation, unit)], as in the base
    for (arm, src, rot, probe, unit), (level, fam) in meta.items():
        if arm == "adamw":
            units[src, probe, level].append((rot, unit))

    def mean_at(data, arm, src, probe, level, step):
        vals = [data[(arm, src, r, probe, u)][step] for r, u in units[src, probe, level]
                if (arm, src, r, probe, u) in data and step in data[(arm, src, r, probe, u)]]
        return 100 * float(np.mean(vals)) if vals else None

    def diff(data_a, a, data_b, b, src, probe, level, step):
        pairs = []
        for r, u in units[src, probe, level]:
            ka, kb = (a, src, r, probe, u), (b, src, r, probe, u)
            if ka in data_a and kb in data_b and step in data_a[ka] and step in data_b[kb]:
                pairs.append((meta[("adamw", src, r, probe, u)][1], data_a[ka][step] - data_b[kb][step]))
        return base.boot(pairs, rng) if pairs else None

    # 1. the six Muon - AdamW calls of the registered reading, in its order; they must reproduce it exactly
    registered = json.loads(args.registered.read_text(encoding="utf-8"))
    for src in ("A", "M"):
        got = {"x1": diff(x1, "muon", x1, "adamw", src, "G2", 0, 682), "x2": diff(x2, "muon", x2, "adamw", src, "G2", 0, 1364),
               "x4": diff(x4, "muon", x4, "adamw", src, "G2", 0, 2728)}
        want = registered["primary"][f"{scale}/{src}/muon-adamw"]
        for b in ("x1", "x2", "x4"):
            if got[b] != want[b]:
                raise SystemExit(f"Muon - AdamW at {b}, source {src}, is not the registered value: {got[b]} != {want[b]}")

    # 2. the spectral cells
    campaign = json.loads(args.spectral_campaign.read_text(encoding="utf-8"))
    if (campaign["size"] != scale or campaign.get("phase") != "E1" or campaign.get("budget") != "e1x4"
            or any(c["optimizer"] != "spectral" or c["steps"] != 2728 or c["order_seed"] != seed for c in campaign["cells"])):
        raise SystemExit("the spectral campaign is not a main 4x spectral campaign of this scale")
    arm_of = {c["id"]: {"arm": c["arm"], "source": c["source"], "rotation": int(c["rotation"])} for c in campaign["cells"]}
    if {v["arm"] for v in arm_of.values()} - {a for a, _ in ARMS}:
        raise SystemExit("the spectral campaign has an arm this reader does not know")
    unresolved = sorted(u["unit"] for u in campaign.get("unresolved", []))     # [{"unit": "A/spectral_p1", ...}]
    s4, used4, other4 = load_spectral(args.x4_spectral, arm_of, seed)
    if other4:
        raise SystemExit(f"{args.x4_spectral} holds cells the campaign does not register: {other4[:3]}")
    s1, used1, other1 = ({}, {}, [])
    if args.x1_spectral:
        cells1 = json.loads(args.x1_spectral_cells.read_text(encoding="utf-8"))
        arm_of1 = {cid: {"arm": v["arm"], "source": v["source"], "rotation": int(v["rotation"])} for cid, v in cells1.items()}
        s1, used1, other1 = load_spectral(args.x1_spectral, arm_of1, seed)

    res = {"scale": scale, "reproduced_registered_muon_minus_adamw": True, "unresolved": unresolved,
           "cells_read": {"x4_spectral": sorted(used4.values()), "x1_spectral": sorted(used1.values()),
                          "x1_spectral_cells_in_file_not_listed": other1},
           "arms_analysed": {}, "arms_pending": {}, "levels": {}, "stability": {}, "primary": {}, "auc": {},
           "inputs": {"base_reader_sha256": BASE_SHA256, "spectral_campaign_sha256": sha(args.spectral_campaign),
                      "x4_spectral_curves_sha256": sha(args.x4_spectral), "registered_reading_sha256": sha(args.registered),
                      "x1_spectral_curves_sha256": sha(args.x1_spectral) if args.x1_spectral else None,
                      "x1_spectral_cells_sha256": sha(args.x1_spectral_cells) if args.x1_spectral_cells else None}}
    state4, state1 = {}, {}
    for src in ("A", "M"):
        for arm, _ in ARMS:
            key = f"{src}/{arm}"
            state4[src, arm] = ("unresolved" if key in unresolved else
                                "read" if complete(s4, used4, arm, src, 2728, units) else "pending")
            state1[src, arm] = ("unresolved" if key in unresolved else
                                "read" if complete(s1, used1, arm, src, 682, units) else "pending")
            if key in unresolved and any((arm, src, r) in used4 for r in ("0", "2")):
                raise SystemExit(f"{key} is listed as unresolved and has a 4x cell")
    res["arms_analysed"] = {"x4": sorted(f"{s}/{a}" for (s, a), v in state4.items() if v == "read"),
                            "x1": sorted(f"{s}/{a}" for (s, a), v in state1.items() if v == "read")}
    res["arms_pending"] = {"x4": sorted(f"{s}/{a}" for (s, a), v in state4.items() if v == "pending"),
                           "x1": sorted(f"{s}/{a}" for (s, a), v in state1.items() if v == "pending")}

    lines = [f"# E1X4 at scale, spectral arms: {scale} (official full-solution accuracy, %)", "",
             f"4x spectral cells read: {len(used4)}; read at 2,728: {res['arms_analysed']['x4']}; pending: "
             f"{res['arms_pending']['x4']}; unresolved in the E4F selection (no cell): {unresolved}", "",
             f"1x spectral cells read: {len(used1)}; read at 682: {res['arms_analysed']['x1']}; pending: "
             f"{res['arms_pending']['x1']}", "",
             "The Muon - AdamW contrasts of the registered reading were reproduced exactly before anything below "
             "was computed.", ""]
    f0 = lambda v: "-" if v is None else f"{v:.1f}"
    lines += ["## Most frequent level: mean accuracy (1x = 682-step cells; 4x at 682 / 1364 / 2000 / 2728)", "",
              "| source | probe | arm | 1x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |", "|---|---|---|---|---|---|---|---|"]
    for src in ("A", "M"):
        for probe in ("M", "G1", "G2"):
            for arm in ("adamw", "muon"):
                row = [mean_at(x1, arm, src, probe, 0, 682)] + [mean_at(x4, arm, src, probe, 0, s) for s in (682, 1364, 2000, 2728)]
                res["levels"][f"{scale}/{src}/{probe}/L0/{arm}"] = row
                lines.append(f"| {src} | {probe} | {arm} | " + " | ".join(f0(v) for v in row) + " |")
            for arm, _ in ARMS:
                row = [mean_at(s1, arm, src, probe, 0, 682) if state1[src, arm] == "read" else None] + \
                      [mean_at(s4, arm, src, probe, 0, s) if state4[src, arm] == "read" else None for s in (682, 1364, 2000, 2728)]
                res["levels"][f"{scale}/{src}/{probe}/L0/{arm}"] = row
                note = "" if state4[src, arm] == "read" else f" ({state4[src, arm]})"
                lines.append(f"| {src} | {probe} | {arm}{note} | " + " | ".join(f0(v) for v in row) + " |")
    lines += ["", "## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5", "",
              "| source | arm | change | stable |", "|---|---|---|---|"]
    stable = {}
    for src in ("A", "M"):
        d = mean_at(x4, "muon", src, "G2", 0, 2728) - mean_at(x4, "muon", src, "G2", 0, 2000)
        stable[src, "muon"] = abs(d) <= 5
        res["stability"][f"{scale}/{src}/muon"] = {"change": d, "stable": abs(d) <= 5}
        lines.append(f"| {src} | muon | {d:+.1f} | {'yes' if abs(d) <= 5 else 'no'} |")
        for arm, _ in ARMS:
            if state4[src, arm] != "read":
                res["stability"][f"{scale}/{src}/{arm}"] = None
                lines.append(f"| {src} | {arm} | - | {state4[src, arm]} |")
                continue
            d = mean_at(s4, arm, src, "G2", 0, 2728) - mean_at(s4, arm, src, "G2", 0, 2000)
            stable[src, arm] = abs(d) <= 5
            res["stability"][f"{scale}/{src}/{arm}"] = {"change": d, "stable": abs(d) <= 5}
            lines.append(f"| {src} | {arm} | {d:+.1f} | {'yes' if abs(d) <= 5 else 'no'} |")

    # 3. the registered contrasts at 4x, in the 130M order: per source p=1 - Muon, then p=0.5 - Muon
    lines += ["", "## Primary: spectral - Muon on G2 at 2728, most frequent level (pp, family-cluster 95% CI)", "",
              "| source | p=1 - Muon | p=0.5 - Muon |", "|---|---|---|"]
    cell4 = {}
    for src in ("A", "M"):
        shown = []
        for arm, tag in ARMS:
            if state4[src, arm] != "read":
                cell4[src, tag] = None
                res["primary"][f"{scale}/{src}/{tag}-muon"] = {"x4": None, "state": state4[src, arm]}
                shown.append(state4[src, arm])
                continue
            d = diff(s4, arm, x4, "muon", src, "G2", 0, 2728)
            label = describe(d) + ("" if stable[src, arm] and stable[src, "muon"] else "; still moving")
            cell4[src, tag] = d
            res["primary"][f"{scale}/{src}/{tag}-muon"] = {"x4": d, "state": "read", "label": label}
            shown.append(f"{base.fmt(d)} ({label})")
        lines.append(f"| {src} | {shown[0]} | {shown[1]} |")
    p1 = [cell4[src, "p1"] for src in ("A", "M")]
    if all(p1):
        cis = [d["ci95"] for d in p1]
        reading = ("advantage persists" if all(c[0] > 0 for c in cis) else
                   "does not persist" if all(c[0] <= 0 <= c[1] for c in cis) else "partial")
    else:
        why = [f"source {src}: {state4[src, 'spectral_p1']}" for src in ("A", "M") if state4[src, "spectral_p1"] != "read"]
        reading = "not evaluable at this scale (the reading needs p=1 - Muon in both sources; " + ", ".join(why) + ")"
    res["primary"][f"{scale}/spectral_reading"] = reading
    lines += ["", f"Spectral reading: {reading}"]

    # 4. the same contrasts at 1x, where the cells are given
    lines += ["", "## Spectral - Muon on G2 at 1x (682 steps), most frequent level (pp, family-cluster 95% CI)", "",
              "| source | p=1 - Muon | p=0.5 - Muon |", "|---|---|---|"]
    for src in ("A", "M"):
        shown = []
        for arm, tag in ARMS:
            d = diff(s1, arm, x1, "muon", src, "G2", 0, 682) if state1[src, arm] == "read" else None
            res["primary"][f"{scale}/{src}/{tag}-muon"]["x1"] = d
            res["primary"][f"{scale}/{src}/{tag}-muon"]["x1_state"] = state1[src, arm]
            shown.append(f"{base.fmt(d)} ({describe(d)})" if d else state1[src, arm])
        lines.append(f"| {src} | {shown[0]} | {shown[1]} |")

    lines += ["", "## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)", "",
              "| source | arm | AUC |", "|---|---|---|"]
    for src in ("A", "M"):
        for arm, data in (("adamw", x4), ("muon", x4)) + tuple((a, s4) for a, _ in ARMS):
            if data is s4 and state4[src, arm] != "read":
                continue
            vals = [base.auc(list(data[(arm, src, r, "G2", u)].items())) for r, u in units[src, "G2", 0]
                    if (arm, src, r, "G2", u) in data]
            res["auc"][f"{scale}/{src}/{arm}"] = 100 * float(np.mean(vals))
            lines.append(f"| {src} | {arm} | {100 * np.mean(vals):.1f} |")
    lines.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("E1X4_4SCALE_SPECTRAL_RESULTS.json", "E1X4_4SCALE_SPECTRAL_RESULTS.md"):
        if (args.out / name).exists():
            raise SystemExit(f"refusing to overwrite {args.out / name}")
    (args.out / "E1X4_4SCALE_SPECTRAL_RESULTS.json").write_bytes((json.dumps(res, indent=1) + "\n").encode("utf-8"))
    (args.out / "E1X4_4SCALE_SPECTRAL_RESULTS.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
