"""H100X derivation: E4F spectral learning-rate selection for VarTrace and iGSM.
No imported or registered runtime file is replaced by this script.

E4F: learning-rate selection for the spectral arms p = 0.5 and p = 1 (DESIGN_E4F.json, spectral_arms.learning_rate).
Read-only except for the decision file. Written 2026-11-22, before any spectral grid cell of E4F had finished.

Rule for task vartrace, as registered in the design: per source and arm, compare the grid points of block k0-o22 on
panel S. Score = mean of the namex and bothx unit-macro accuracy at the final step (the scale-study S score, read from
<campaign>/S/<cell>/COMPLETE.json); a point is eligible only if the final G1 family-macro accuracy over the families
of the two most frequent levels is at least 90%; ties go to the smaller learning rate; if the best eligible point is
at an end of the tested grid, one more half-decade is added on that side and the rule is applied again (at most three
extensions). If no point is eligible the case is unresolved and its arm is not run on the other blocks; the same holds
if the best point is still at an end after the last allowed extension.

This is the rule of select_lr_vt.py in the E4F VarTrace code directory; its read(), neighbour() and g1_macro() are
imported unchanged, and cases are keyed source/arm instead of source/optimizer.

iGSM uses the same panel S score, but ALL G1 families determine eligibility.
Its read(), neighbour() and g1_macro() are imported from select_lr_scale.py.
This is the rule in the imported scale-study template and DESIGN_E4F.json;
the VarTrace restriction to levels 0 and 1 must not be applied to iGSM.

  --campaign  the grid campaign, then every extension campaign in the order they were run
  --out       decision file (E4F_SPECTRAL_LR_DECISION.json); "decision"[<source>/<arm>] has "final" and "best_lr", the
              two fields prepare_e4f_campaign.py reads; "extend" lists the points the next extension round must run
Exit code 2 if a registered grid cell has no result yet (nothing is written then).
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decide(rows, rounds_used, max_extensions, neighbour):
    """rows: dicts with lr, score, g1 (already sorted or not). Returns the decision of one case."""
    rows = sorted(rows, key=lambda r: r["lr"])
    eligible = [r for r in rows if r["g1"] >= 90.0]
    best = max(eligible, key=lambda r: (r["score"], -r["lr"])) if eligible else None
    edge = None
    if best is not None and len(rows) > 1:
        edge = "low" if best["lr"] == rows[0]["lr"] else "high" if best["lr"] == rows[-1]["lr"] else None
    if best is None:
        status = "unresolved_no_eligible_point"
    elif edge is None:
        status = "final"
    elif rounds_used < max_extensions:
        status = "extend"
    else:
        status = "unresolved_edge_after_last_extension"
    return {"tested": [r["lr"] for r in rows], "best_lr": best["lr"] if best else None,
            "best_cell": best.get("cell") if best else None, "edge": edge,
            "extend_lr": neighbour(best["lr"], edge) if status == "extend" else None,
            "status": status, "final": status == "final", "points": rows}


def self_test(neighbour):
    def rows(*triples):
        return [{"lr": lr, "score": s, "g1": g} for lr, s, g in triples]
    d = decide(rows((1e-4, 50, 95), (3e-4, 60, 95), (1e-3, 55, 95), (3e-3, 10, 95)), 0, 3, neighbour)
    assert d["status"] == "final" and d["best_lr"] == 3e-4 and d["extend_lr"] is None, d
    d = decide(rows((1e-4, 70, 95), (3e-4, 60, 95), (1e-3, 55, 95)), 0, 3, neighbour)
    assert d["status"] == "extend" and d["edge"] == "low" and d["extend_lr"] == 3e-5 and not d["final"], d
    d = decide(rows((1e-4, 50, 95), (3e-4, 60, 95), (1e-3, 75, 95)), 1, 3, neighbour)
    assert d["status"] == "extend" and d["edge"] == "high" and d["extend_lr"] == 3e-3, d
    d = decide(rows((1e-4, 50, 95), (3e-4, 60, 95), (1e-3, 75, 95)), 3, 3, neighbour)
    assert d["status"] == "unresolved_edge_after_last_extension" and not d["final"] and d["extend_lr"] is None, d
    d = decide(rows((1e-4, 50, 80), (3e-4, 60, 89.9), (1e-3, 75, 70)), 0, 3, neighbour)
    assert d["status"] == "unresolved_no_eligible_point" and d["best_lr"] is None, d
    d = decide(rows((1e-4, 60, 95), (3e-4, 60, 95), (1e-3, 59, 95), (3e-5, 10, 95)), 0, 3, neighbour)
    assert d["status"] == "final" and d["best_lr"] == 1e-4, d            # tie: smaller learning rate
    d = decide(rows((1e-4, 50, 95), (3e-4, 90, 60), (1e-3, 40, 95)), 0, 3, neighbour)
    assert d["status"] == "extend" and d["best_lr"] == 1e-4 and d["edge"] == "low", d   # ineligible best is skipped
    d = decide(rows((3e-4, 60, 95)), 0, 3, neighbour)
    assert d["status"] == "final", d                                     # a single point has no edge
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("vartrace", "igsm"), required=True)
    ap.add_argument("--code-dir", type=Path, required=True,
                    help="task code directory (igsm: select_lr_scale.py; vartrace: select_lr_vt.py)")
    ap.add_argument("--campaign", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-extensions", type=int, default=3)
    ap.add_argument("--arms", default="spectral_p05,spectral_p1")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    sel_path = a.code_dir / ("select_lr_scale.py" if a.task == "igsm" else "select_lr_vt.py")
    spec = importlib.util.spec_from_file_location(sel_path.stem, sel_path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    if a.self_test:
        self_test(base.neighbour)
        return
    if not a.campaign:
        ap.error("at least one registered --campaign is required")
    if not 0 <= a.max_extensions <= 3:
        ap.error("--max-extensions must be between 0 and the registered maximum of 3")
    arms = a.arms.split(",")
    if not arms or not set(arms) <= {"spectral_p05", "spectral_p1"}:
        ap.error("--arms must select spectral_p05 and/or spectral_p1")
    table, missing, camps = {}, [], []
    size = None
    points_seen = set()
    panel_sha = None
    for path in a.campaign:
        camp = base.read(path)
        meta = camp.get("e4f", {})
        if (meta.get("task"), meta.get("stage"), meta.get("block")) != (a.task, "spectral_lr", "k0-o22"):
            raise ValueError(f"not a registered {a.task} spectral_lr k0-o22 campaign: {path}")
        if size is not None and size != camp.get("size", meta.get("size")):
            raise ValueError("grid and extension campaigns must have the same scale")
        current_panel = (camp["selection_panel"] if a.task == "igsm" else camp["probes"]["S"])["sha256"]
        if panel_sha is not None and panel_sha != current_panel:
            raise ValueError("grid and extension campaigns must use the same selection panel")
        panel_sha = current_panel
        size = camp.get("size", meta.get("size"))
        camps.append({"campaign": "/".join(path.resolve().parts[-4:]), "sha256": sha(path)})
        matched = 0
        for cell in camp["cells"]:
            if cell.get("arm") not in arms:
                continue
            matched += 1
            point = (cell["source"], cell["arm"], cell["main_lr"])
            if point in points_seen:
                raise ValueError(f"duplicate grid point: {point}")
            points_seen.add(point)
            s_path = path.parent / "S" / cell["id"] / "COMPLETE.json"
            g1_path = Path(camp["eval_root"]) / cell["id"] / f"step{cell['steps']:04d}" / "G1_SUMMARY.json"
            if not s_path.exists() or not g1_path.exists():
                missing.append(cell["id"])
                continue
            s = base.read(s_path)
            if (s.get("status") != "pass" or s.get("cell") != cell["id"] or
                    (a.task == "igsm" and s.get("panel_sha256") != current_panel)):
                raise ValueError(f"selection result does not match the registered cell/panel: {s_path}")
            g1_all = base.g1_macro(camp["eval_root"], cell["id"], cell["steps"])
            g1 = (g1_all if a.task == "igsm" else
                  base.g1_macro(camp["eval_root"], cell["id"], cell["steps"], (0, 1)))
            table.setdefault(f"{cell['source']}/{cell['arm']}", []).append(
                {"lr": cell["main_lr"], "cell": cell["id"], "score": s["selection_score"], "namex": s["select_namex"],
                 "bothx": s["select_bothx"], "g1": g1, "g1_all": g1_all, "eligible": g1 >= 90.0})
        if not matched:
            raise ValueError(f"campaign contains no requested spectral grid cells: {path}")
    if missing:
        print("grid cells without a result:", missing)
        sys.exit(2)
    rounds_used = len(a.campaign) - 1
    decision = {case: decide(rows, rounds_used, a.max_extensions, base.neighbour) for case, rows in sorted(table.items())}
    gate_label = "all families" if a.task == "igsm" else "levels 0-1"
    lines = [f"| case | LR | S namex | S bothx | score | G1 % ({gate_label}) | G1 % (all) | eligible | |", "|---|---|---|---|---|---|---|---|---|"]
    for case, d in decision.items():
        for r in d["points"]:
            lines.append(f"| {case} | {r['lr']:g} | {r['namex']:.1f} | {r['bothx']:.1f} | {r['score']:.1f} | {r['g1']:.1f} | "
                         f"{r['g1_all']:.1f} | {'yes' if r['eligible'] else 'no'} | {'best' if r['lr'] == d['best_lr'] else ''} |")
        lines.append(f"| {case} | -> {d['status']}" + (f", next point {d['extend_lr']:g}" if d["extend_lr"] else "") + " | | | | | | | |")
    out = {"schema": "e4f-spectral-lr-decision", "task": a.task, "size": size, "block": "k0-o22",
           "rule": f"DESIGN_E4F.json spectral_arms.learning_rate; scoring and gate of {sel_path.name} (imported); {gate_label}",
           "campaigns": camps, "extension_rounds_used": rounds_used, "max_extensions": a.max_extensions,
           "decision": decision, "extend": {c: d["extend_lr"] for c, d in decision.items() if d["status"] == "extend"},
           "unresolved": [c for c, d in decision.items() if d["status"].startswith("unresolved")],
           "complete": all(d["status"] != "extend" for d in decision.values()),
           "selector_sha256": sha(__file__), "imported_selector_sha256": sha(sel_path),
           "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    print("\n".join(lines))
    print(json.dumps({k: out[k] for k in ("extend", "unresolved", "complete", "extension_rounds_used")}))
    if a.out:
        a.out.write_text(json.dumps(out, indent=2) + "\n")
        a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
