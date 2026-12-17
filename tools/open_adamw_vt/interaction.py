"""Compute Table 1's final-step log-odds interaction for one preselected pair.

Same definition as the interaction of the paper's Table 1. Pool the
items within each probe before adding 0.5 to success and failure counts.
The paper's primary measure is valid derivation. The same calculation for
exact and answer accuracy is reported here as a sensitivity check.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .compare import ARMS, FAMILIES, FULL, METRICS, check_config, panel, read
else:
    from compare import ARMS, FAMILIES, FULL, METRICS, check_config, panel, read


SEED, DRAWS = 20261129, 10000


def across_blocks(folders, chosen, results):
    """Two-way paired bootstrap, with the same families in all sampled blocks."""
    nb = len(folders)
    if nb != len(results) or nb < 2:
        raise ValueError("Expected at least two fully audited training blocks")
    rng = np.random.default_rng(SEED)
    blocks = rng.integers(0, nb, (DRAWS, nb))
    families = rng.integers(0, len(FAMILIES), (DRAWS, len(FAMILIES)))
    # Include the original sample in position zero.
    blocks = np.vstack([np.arange(nb), blocks])
    families = np.vstack([np.arange(len(FAMILIES)), families])
    def describe(draws):
        return dict(mean=float(draws[0]), ci95=np.percentile(draws[1:], [2.5, 97.5]).tolist())
    logits, gaps, probes = {}, {}, {}
    for probe, size in FULL.items():
        counts = np.zeros((nb, len(FAMILIES), len(ARMS)), dtype=np.int64)
        for b, folder in enumerate(folders):
            for a, arm in enumerate(ARMS):
                rows = panel(folder / chosen[arm] / f"step0682_{probe}.jsonl", size)
                for row in rows.values():
                    counts[b, FAMILIES.index(row["family_id"]), a] += row["valid"]
        totals = counts[blocks[:, :, None], families[:, None, :]].sum(axis=2)
        log = np.log((totals + 0.5) / (size - totals + 0.5))
        logits[probe] = (log[:, :, 1] - log[:, :, 0]).mean(axis=1)
        percentages = totals.mean(axis=1) * (100 / size)
        gaps[probe] = percentages[:, 1] - percentages[:, 0]
        probes[probe] = dict(adamw_pct=float(percentages[0, 0]), muon_pct=float(percentages[0, 1]),
                             gap_pp=describe(gaps[probe]))
        reference = np.mean([r["probes"][probe]["gap_pp"] for r in results])
        if not np.isclose(gaps[probe][0], reference):
            raise ValueError("Inconsistent block mean")
    interaction_value = logits["G2"] - logits["G1"]
    if not np.isclose(interaction_value[0], np.mean([r["interaction_logodds"] for r in results])):
        raise ValueError("Inconsistent block interaction")
    return dict(probes=probes, interaction_logodds=describe(interaction_value),
                interaction_pp=describe(gaps["G2"] - gaps["G1"]),
                bootstrap=dict(draws=DRAWS, seed=SEED, blocks=nb, families=len(FAMILIES),
                               method="paired two-way percentile over blocks and families"))


def _summarize(left, right, metric, samples):
    """Row zero is the observed sample. Other rows are paired bootstrap draws."""
    counts = np.zeros((len(FAMILIES), 2), dtype=np.int64)
    both = 0
    for key, row in left.items():
        a, m = row[metric], right[key][metric]
        counts[FAMILIES.index(row["family_id"])] += (a, m)
        both += a and m
    n = len(left)
    # panel() enforces equal family sizes, so every draw has n items.
    k = counts[samples].sum(axis=1)
    logits = np.log((k + 0.5) / (n - k + 0.5))
    delta = logits[:, 1] - logits[:, 0]
    net = k[:, 1] - k[:, 0]
    gaps = 100 * net / n
    a, m = k[0].tolist()
    stats = dict(n=n, adamw_pct=100 * a / n, muon_pct=100 * m / n,
                 adamw_correct=a, muon_correct=m, gap_pp=float(gaps[0]),
                 gap_ci95_pp=np.percentile(gaps[1:], [2.5, 97.5]).tolist(),
                 gap_logodds=float(delta[0]), net_correct=m - a,
                 adamw_only=a - both, muon_only=m - both,
                 discordant=a + m - 2 * both, both_correct=both,
                 both_wrong=n - a - m + both)
    return stats, delta


def interaction(grid: Path, chosen: dict):
    """Read only the two named, fully trained cells. Never select rates here."""
    if set(chosen) != set(ARMS):
        raise ValueError("Provide exactly one AdamW and one Muon cell")
    dirs = {arm: Path(grid) / chosen[arm] for arm in ARMS}
    cfg = {arm: read(d / "config.json") for arm, d in dirs.items()}
    if check_config(cfg, 682):
        raise ValueError("Expected the full final evaluation")
    rng = np.random.default_rng(SEED)
    samples = np.vstack((np.arange(len(FAMILIES)),
                         rng.integers(0, len(FAMILIES), size=(DRAWS, len(FAMILIES)))))
    result = {metric: {"probes": {}} for metric in METRICS}
    deltas = {metric: {} for metric in METRICS}
    parents = {}
    for probe, n in FULL.items():
        left, right = (panel(dirs[arm] / f"step0682_{probe}.jsonl", n) for arm in ARMS)
        identity = ("family_id", "parent_id", "tier", "gold_answer")
        if left.keys() != right.keys() or any(
                left[key][field] != right[key][field] for key in left for field in identity):
            raise ValueError(f"Unmatched {probe} examples")
        parents[probe] = Counter((r["family_id"], r["parent_id"]) for r in left.values())
        for metric in METRICS:
            stats, delta = _summarize(left, right, metric, samples)
            result[metric]["probes"][probe] = stats
            deltas[metric][probe] = delta
    if (len(parents["G1"]) != FULL["G1"] or
            parents["G2"] != Counter({p: 3 for p in parents["G1"]})):
        raise ValueError("Expected three Rebind assignments for every Seen parent")

    for metric, scores in result.items():
        diff = deltas[metric]["G2"] - deltas[metric]["G1"]
        scores["interaction_logodds"] = float(diff[0])
        scores["ci95"] = np.percentile(diff[1:], [2.5, 97.5]).tolist()
        scores["interaction_pp"] = scores["probes"]["G2"]["gap_pp"] - scores["probes"]["G1"]["gap_pp"]
    return dict(cells={arm: dirs[arm].name for arm in ARMS}, repo=cfg["adamw"]["repo"],
                revision=cfg["adamw"]["REVISION"], schedule=cfg["adamw"]["data"]["schedule"],
                step=682, metrics=result, primary="valid",
                definition="D(Rebind) - D(Seen), D = Muon minus AdamW, log((correct+0.5)/(wrong+0.5))",
                bootstrap=dict(unit="family", families=len(FAMILIES), blocks=1, draws=DRAWS,
                               seed=SEED, method="paired percentile across arms and probes"),
                limitation="Intervals condition on one training block and fixed rates. "
                           "They omit training and learning-rate selection variability.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("adamw", help="Name of the selected AdamW directory")
    parser.add_argument("muon", help="Name of the selected Muon directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = interaction(args.grid, {"adamw": args.adamw, "muon": args.muon})
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
