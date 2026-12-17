"""Recompute the four-scale VarTrace equal-loss comparison from family counts."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools" / "open_adamw_vt" / "equalfit"))
from analyze import ARMS, FAMILIES, SIZES, STEPS, TARGET, compare, require

BLOCKS = ("k0-o21", "k0-o22", "k2-o21", "k2-o22")


def load_curves():
    meta = json.loads((HERE / "INPUTS.json").read_bytes())
    path = HERE / meta["file"]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "Curve SHA256 mismatch")
    curves = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["pretraining"], row["scale"]
            curves[key][row["block"], row["optimizer"]].append(row)
    require(len(curves) == 8, "Expected two sources at each of four scales")
    for pairs in curves.values():
        require(set(pairs) == {(b, a) for b in BLOCKS for a in ARMS}, "Incomplete comparison")
        for trace in pairs.values():
            require(tuple(int(r["step"]) for r in trace) == STEPS[1:], "Unexpected evaluation schedule")
            for probe, n in SIZES.items():
                require(all(0 <= int(r[f"{probe}_{family}"]) <= n // len(FAMILIES)
                            for r in trace for family in FAMILIES), "Invalid family count")
    return curves


def bracket(trace, loss):
    for left, right in zip(trace, trace[1:]):
        x, y = float(left[loss]), float(right[loss])
        if x > TARGET >= y:
            fraction = (math.log(x) - math.log(TARGET)) / (math.log(x) - math.log(y))
            probes = {p: {side: [int(r[f"{p}_{f}"]) for f in FAMILIES]
                          for side, r in (("left_by_family", left), ("right_by_family", right))}
                      for p in SIZES}
            return dict(left_step=int(left["step"]), right_step=int(right["step"]), fraction=fraction,
                        probes=probes, uses_step_zero=False)
    raise ValueError("Missing downward crossing")


def interaction(runs, block, prior_counts=False):
    """Reconstruct the two counting conventions for the correction audit."""
    def log_odds(probe, arm):
        hit = runs[block, arm]
        panel = hit["probes"][probe]
        left, right = sum(panel["left_by_family"]), sum(panel["right_by_family"])
        k = left + hit["fraction"] * (right - left)
        n = SIZES[probe]
        if prior_counts:
            # The former calculation divided proportions by 100 and doubled Rebind's denominator.
            k /= 100
            if probe == "G2":
                k *= 2
                n *= 2
        k = round(k)
        return math.log((k + .5) / (n - k + .5))
    def delta(probe):
        return log_odds(probe, "muon") - log_odds(probe, "adamw")
    return delta("G2") - delta("G1")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # libm and NumPy can differ by a few units in the last place between platforms.
    with (HERE / path.name).open(encoding="utf-8", newline="") as f:
        reference = list(csv.DictReader(f))
    require(len(reference) == len(rows), f"Row count mismatch in {path.name}")
    for i, (row, ref) in enumerate(zip(rows, reference), 1):
        require(row.keys() == ref.keys(), f"Schema mismatch in {path.name}")
        for field, value in row.items():
            match = (math.isclose(value, float(ref[field]), rel_tol=0, abs_tol=1e-12)
                     if isinstance(value, float) else str(value) == ref[field])
            require(match, f"Mismatch in {path.name}, row {i}, {field}")


def main(out):
    require(out.resolve() != HERE, "Please select a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    summary, crossings, details = [], [], []
    for (source, scale), pairs in load_curves().items():
        prior = {k: bracket(t, "prior_nll") for k, t in pairs.items()}
        selected = {k: bracket(t, "train_nll") for k, t in pairs.items()}
        cell = dict(pretraining=source, scale=scale)
        for (block, arm), trace in pairs.items():
            hit = selected[block, arm]
            changed = sum(abs(float(r["prior_nll"]) - float(r["train_nll"])) > 1e-10 for r in trace)
            crossings.append(dict(**cell, block=block, optimizer=arm, selected_lr=trace[0]["selected_lr"],
                                  nll_steps_different=changed, step_before=hit["left_step"],
                                  step_after=hit["right_step"], interpolation_weight=hit["fraction"]))
        blocks = [dict(**cell, block=b, reproduced=interaction(prior, b, prior_counts=True),
                       counts_fixed_only=interaction(prior, b), corrected=interaction(selected, b))
                  for b in BLOCKS]
        details.extend(blocks)
        means = {k: fmean(row[k] for row in blocks) for k in ("reproduced", "counts_fixed_only", "corrected")}
        result = compare(selected, BLOCKS)
        score = result["interaction_logodds"]
        sensitivity = result["fractional_interaction_logodds"]
        require(abs(means["corrected"] - score["mean"]) < 1e-12, "Interaction mismatch")
        summary.append(dict(**cell, **means, ci95_family_block_low=score["ci95"][0],
                            ci95_family_block_high=score["ci95"][1], corrected_no_round=sensitivity["mean"],
                            no_round_ci95_family_block_low=sensitivity["ci95"][0],
                            no_round_ci95_family_block_high=sensitivity["ci95"][1]))
    write_csv(out / "equal_fit.csv", summary)
    write_csv(out / "blocks.csv", details)
    write_csv(out / "crossings.csv", crossings)
    print(f"Recomputed {len(summary)} comparisons from {len(crossings)} trajectories.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "rerun")
