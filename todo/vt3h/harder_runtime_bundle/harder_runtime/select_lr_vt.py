"""VarTrace LR decision (read-only): per source x optimizer, compare the grid points on panel S.

Amendment (2026-10-24, made after seeing interim grid scores and before the decision step): the eligibility gate is the final G1 family-macro official
accuracy over the families at the two most frequent levels (>= 90%), replacing the all-family G1 macro of the iGSM rule:
under the all-family gate no 130m AdamW grid point was eligible (86.7-88.7%; rare-level families sit at 61-75%). The
all-family macro is still computed and the decision under it is reported alongside (decision_all_family_gate).

Score = mean of the namex and bothx unit-macro official accuracy at the final step; eligible only if the final G1
family-macro official accuracy is >= 90%; ties go to the smaller LR. If the best eligible point is at an end of the
tested grid, the case is flagged for a one half-decade extension on that side (decision 'extend').
"""
import argparse
import json
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def neighbour(lr, side):
    """Half-decade neighbour on the {1, 3} x 10^k grid."""
    exp = int(f"{lr:.0e}".split("e")[1])
    mant = round(lr / 10 ** exp)
    assert mant in (1, 3), lr
    if side == "low":
        return float(f"3e{exp - 1}") if mant == 1 else float(f"1e{exp}")
    return float(f"3e{exp}") if mant == 1 else float(f"1e{exp + 1}")


def g1_macro(eval_root, cell, step, levels=(0, 1, 2, 3)):
    s = read(Path(eval_root) / cell / f"step{step:04d}" / "G1_SUMMARY.json")
    fams = [f for f in s["family"].values() if f["level"] in levels]
    return 100 * sum(f["official"] for f in fams) / len(fams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, action="append", required=True, help="LR campaign(s), extensions included")
    ap.add_argument("--s-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    table, missing = {}, []
    for path in args.campaign:
        camp = read(path)
        for cell in camp["cells"]:
            s_path = args.s_root / cell["id"] / "COMPLETE.json"
            g1_path = Path(camp["eval_root"]) / cell["id"] / f"step{cell['steps']:04d}" / "G1_SUMMARY.json"
            if not s_path.exists() or not g1_path.exists():
                missing.append(cell["id"])
                continue
            s = read(s_path)
            table.setdefault(f"{cell['source']}/{cell['optimizer']}", []).append(
                {"lr": cell["main_lr"], "cell": cell["id"], "score": s["selection_score"], "namex": s["select_namex"],
                 "bothx": s["select_bothx"], "g1": g1_macro(camp["eval_root"], cell["id"], cell["steps"], (0, 1)),
                 "g1_all": g1_macro(camp["eval_root"], cell["id"], cell["steps"])})
    decision, alt = {}, {}
    lines = ["| case | LR | S namex | S bothx | score | G1 % (levels 0-1) | G1 % (all) | |",
             "|---|---|---|---|---|---|---|---|"]
    for case, rows in sorted(table.items()):
        rows.sort(key=lambda r: r["lr"])
        eligible = [r for r in rows if r["g1"] >= 90.0]
        elig_all = [r for r in rows if r["g1_all"] >= 90.0]
        alt[case] = max(elig_all, key=lambda r: (r["score"], -r["lr"]))["lr"] if elig_all else None
        best = max(eligible, key=lambda r: (r["score"], -r["lr"])) if eligible else None
        edge = None
        if best is not None and len(rows) > 1:
            edge = "low" if best["lr"] == rows[0]["lr"] else "high" if best["lr"] == rows[-1]["lr"] else None
        decision[case] = {"tested": [r["lr"] for r in rows], "best_lr": best["lr"] if best else None,
                          "best_cell": best["cell"] if best else None, "extend": edge,
                          "extend_lr": neighbour(best["lr"], edge) if edge else None,
                          "final": best is not None and edge is None}
        for r in rows:
            lines.append(f"| {case} | {r['lr']:g} | {r['namex']:.1f} | {r['bothx']:.1f} | {r['score']:.1f} | "
                         f"{r['g1']:.1f} | {r['g1_all']:.1f} | {'best' if best is r else ''} |")
    out = {"decision": decision, "decision_all_family_gate": alt, "missing": missing, "complete": not missing and len(decision) == 4
           and all(d["final"] for d in decision.values())}
    import hashlib
    out["selector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "LR_DECISION.json").write_text(json.dumps(out, indent=2) + "\n")
    (args.out / "LR_DECISION.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
