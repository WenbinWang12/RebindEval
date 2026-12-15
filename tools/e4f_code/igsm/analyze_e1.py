"""Read-only analysis of E1/P0 evaluations (frequency levels read from the data manifest): learning curves by frequency level, t50, P0 GO check.

Accuracy = official full-solution correctness. Curves are family-macro within a level
(G2: unit-macro over (family, report map) within a level). t50 = first evaluation step
reaching 50%, log-interpolated from the previous step; right-censored if never reached.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

LEVEL_EXPOSURES = None   # read from the data manifest of the analysed campaigns


def read(p):
    return json.loads(Path(p).read_text())


def t50(curve):
    prev = None
    for step, acc in curve:
        if acc >= 0.5:
            if prev is None or prev[1] >= 0.5:
                return float(step), False
            (s0, a0), (s1, a1) = prev, (step, acc)
            frac = (0.5 - a0) / (a1 - a0)
            return math.exp(math.log(s0) + frac * (math.log(s1) - math.log(s0))), False
        prev = (step, acc)
    return float(curve[-1][0]), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    table = []        # one row per (cell, step, probe, family/unit)
    cells = []
    global LEVEL_EXPOSURES
    for path in args.campaign:
        campaign = read(path)
        levels = tuple(read(Path(campaign["data_root"]) / "manifest.json")["levels"])
        if LEVEL_EXPOSURES not in (None, levels):
            raise ValueError("campaigns with different frequency levels cannot be pooled")
        LEVEL_EXPOSURES = levels
        for cell in campaign["cells"]:
            base = Path(campaign["eval_root"]) / cell["id"]
            steps = [s for s in cell["eval_steps"] if (base / f"step{s:04d}" / "COMPLETE.json").exists()]
            if not steps:
                continue
            cells.append({**{k: cell[k] for k in ("id", "source", "optimizer", "main_lr", "rotation", "order_seed")},
                          "steps_done": steps, "complete": steps == cell["eval_steps"]})
            for s in steps:
                for probe in ("M", "G1", "G2"):
                    summary = read(base / f"step{s:04d}" / f"{probe}_SUMMARY.json")
                    level = {f: v["level"] for f, v in summary["family"].items()}
                    if probe == "G2":
                        for unit, v in summary["unit"].items():
                            table.append({"cell": cell["id"], "source": cell["source"], "optimizer": cell["optimizer"],
                                          "rotation": cell["rotation"], "seed": cell["order_seed"], "step": s,
                                          "probe": probe, "unit": unit, "family": unit.split("/")[0],
                                          "level": level[unit.split("/")[0]], "acc": v["official"], "nll": v["gold_nll"]})
                    else:
                        for fam, v in summary["family"].items():
                            table.append({"cell": cell["id"], "source": cell["source"], "optimizer": cell["optimizer"],
                                          "rotation": cell["rotation"], "seed": cell["order_seed"], "step": s,
                                          "probe": probe, "unit": fam, "family": fam, "level": v["level"],
                                          "acc": v["official"], "nll": v["gold_nll"]})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "curves_long.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    # level curves per cell
    level_curves = collections.defaultdict(list)
    grouped = collections.defaultdict(list)
    for r in table:
        grouped[r["cell"], r["probe"], r["level"], r["step"]].append(r)
    for (cell, probe, level, step), part in sorted(grouped.items()):
        level_curves[cell, probe, level].append((step, sum(x["acc"] for x in part) / len(part),
                                                 sum(x["nll"] for x in part) / len(part)))
    unit_t50 = []
    units = collections.defaultdict(list)
    for r in table:
        units[r["cell"], r["probe"], r["unit"]].append(r)
    for (cell, probe, unit), part in sorted(units.items()):
        part.sort(key=lambda x: x["step"])
        value, censored = t50([(x["step"], x["acc"]) for x in part])
        unit_t50.append({"cell": cell, "source": part[0]["source"], "optimizer": part[0]["optimizer"],
                         "rotation": part[0]["rotation"], "seed": part[0]["seed"], "probe": probe, "unit": unit,
                         "level": part[0]["level"], "exposures": LEVEL_EXPOSURES[part[0]["level"]],
                         "t50": value, "censored": censored, "final_acc": part[-1]["acc"], "final_nll": part[-1]["nll"]})
    with (args.out / "t50_units.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(unit_t50[0]))
        w.writeheader()
        w.writerows(unit_t50)
    print("cell                                   probe level | " + " ".join(f"{s:>5}" for s in sorted({r['step'] for r in table})))
    for (cell, probe, level), curve in sorted(level_curves.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        print(f"{cell:38s} {probe:3s}  L{level}({LEVEL_EXPOSURES[level]:>4}) | " +
              " ".join(f"{100 * a:5.1f}" for _, a, _ in curve) + "   nll " + " ".join(f"{n:.3f}" for _, _, n in curve[-1:]))
    # P0 GO check (pooled over all complete cells passed in)
    complete = {c["id"] for c in cells if c["complete"]}
    def final(probe, level):
        vals = [curve[-1][1] for (cell, p, l), curve in level_curves.items() if cell in complete and p == probe and l == level]
        return sum(vals) / len(vals) if vals else None
    def transition_points(probe, level):
        pooled = collections.defaultdict(list)
        for (cell, p, l), curve in level_curves.items():
            if cell in complete and p == probe and l == level:
                for step, acc, _ in curve:
                    pooled[step].append(acc)
        return sum(1 for v in pooled.values() if 0.1 < sum(v) / len(v) < 0.9)
    go = {"rarest_final_M": final("M", 3), "rarest_final_G1": final("G1", 3),
          "most_frequent_final_M": final("M", 0),
          "transition_points_M_rarest": transition_points("M", 3),
          "transition_points_M_second_rarest": transition_points("M", 2), "complete_cells": sorted(complete)}
    if complete:
        rare_in_band = any(v is not None and 0.1 <= v <= 0.9 for v in (go["rarest_final_M"], go["rarest_final_G1"]))
        go["checks"] = {"rarest_in_10_90": rare_in_band, "frequent_M_ge_95": go["most_frequent_final_M"] >= 0.95,
                        "transition_ge_3": min(go["transition_points_M_rarest"], go["transition_points_M_second_rarest"]) >= 3}
        go["decision"] = "GO" if all(go["checks"].values()) else (
            "SHIFT_DOWN_x4" if max(go["rarest_final_M"], go["rarest_final_G1"]) > 0.9 else
            "SHIFT_UP_x4" if max(go["rarest_final_M"], go["rarest_final_G1"]) < 0.1 else "REVIEW")
    (args.out / "P0_GO_CHECK.json").write_text(json.dumps(go, indent=2) + "\n")
    print(json.dumps(go, indent=1))


if __name__ == "__main__":
    main()
