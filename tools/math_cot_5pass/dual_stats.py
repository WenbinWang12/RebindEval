"""Paired dual-query estimates for the frozen GSM8K candidate panel."""

import numpy as np


FORMATS = ("natural", "equations")
SEEDS = (20261223, 20261224, 20261225)
CONDITIONS = ("r0", "r1", "r2", "r3", "uniform")
SOURCES = (499, 632, 1007, 1178, 1640, 1707, 1941, 2383,
           2929, 3067, 3340, 3984, 4026, 4700, 4981, 6161)
PARENTS = range(32, 48)
TIERS = (1280, 64, 16, 4)
ARMS = ("adamw", "muon")
SIDES = ("original", "swapped", "new_original", "new_swapped")
METRICS = ("joint", "single", "foil", "trace")
BOOTSTRAP_SEED = 20261223


def _counts(records):
    """Check each cell before collapsing the 16 held-out parents per family."""
    axes = dict(seed=SEEDS, condition=CONDITIONS, source=SOURCES, parent=PARENTS,
                format=FORMATS, arm=ARMS, side=SIDES)
    scores = np.full((*map(len, axes.values()), len(METRICS)), np.nan)
    for i, row in enumerate(records):
        try:
            if any(isinstance(row[k], bool) or not isinstance(row[k], (int, np.integer))
                   for k in ("seed", "source", "parent", "tier")):
                raise ValueError("Expected integer IDs and tier")
            index = tuple(axis.index(row[k]) for k, axis in axes.items())
            rotation, family = index[1:3]
            tier = 341 if rotation == 4 else TIERS[(rotation + family) % 4]
            if row["tier"] != tier:
                raise ValueError(f"Expected tier {tier}")
            if not np.isnan(scores[index][0]):
                raise ValueError("Duplicate parent record")
            values = tuple(row[k] for k in METRICS)
            joint, single, foil, trace = values
            if (any(v not in (0, 0.5, 1) for v in values)
                    or joint != int(single == 1) or single + foil > 1 or trace > single):
                raise ValueError("Invalid dual-query scores")
            scores[index] = values
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid record {i}: {exc}") from exc
    missing = np.isnan(scores[..., 0]).sum()
    if missing:
        raise ValueError(f"Incomplete candidate panel, missing {missing} records")
    # Split side into name group x assignment, keeping the two arms paired.
    totals = scores.sum(axis=3)
    return totals.reshape(3, 5, 16, 2, 2, 2, 2, 4).swapaxes(4, 5)


def _panels(counts):
    yield "pooled", counts[:, :4], 256
    yield "uniform", counts[:, 4:], 256
    slots = np.add.outer(np.arange(4), np.arange(16)) % 4
    for j, tier in enumerate(TIERS):
        # Exactly four families contribute to each rotation and tier.
        selected = counts[:, :4].copy()
        selected[:, slots != j] = 0
        yield str(tier), selected, 64


def _weights(draws):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seeds = rng.multinomial(3, [1 / 3] * 3, size=draws)
    slots = rng.multinomial(4, [0.25] * 4, size=(draws, 4))
    # Families 0,4,8,12 start in the same slot. Their multiplicities sum
    # to four, so every resampled tier has 64 parents even in sparse cells.
    families = slots.transpose(0, 2, 1).reshape(draws, 16)
    # Row zero is the observed panel. All other rows are paired replicates.
    return np.vstack((np.ones(3), seeds)), np.vstack((np.ones(16), families))


def _interactions(counts, n, seeds, families):
    """Calculate the nonlinear estimator afresh within every resampled block."""
    result = np.empty((len(seeds), 2, 2, 2))  # draw, format, names, scale
    blocks = len(SEEDS) * counts.shape[1]
    for start in range(0, len(seeds), 512):
        batch = slice(start, start + 512)
        hits = np.einsum("bf,srf...->bsr...", families[batch], counts[..., 0])
        log_odds = np.log((hits + 0.5) / (n - hits + 0.5))
        for j, scores in enumerate((log_odds, hits * (100 / n))):
            changes = scores[..., 1] - scores[..., 0]
            interaction = changes[..., 1] - changes[..., 0]
            result[batch, ..., j] = np.einsum(
                "bs,bsr...->b...", seeds[batch], interaction
            ) / blocks
    return result


def _summary(values):
    """Form differences on paired replicates before taking percentiles."""
    values = np.concatenate((values, values[:, :1] - values[:, 1:]), axis=1)
    values = np.concatenate((values, values[:, :, :1] - values[:, :, 1:]), axis=2)
    limits = np.percentile(values[1:], [2.5, 97.5], axis=0)
    out = {}
    for g, group in enumerate(("trained", "new", "trained_minus_new")):
        out[group] = {}
        for f, fmt in enumerate((*FORMATS, "natural_minus_equations")):
            row = out[group][fmt] = {}
            for i, scale in enumerate(("log_odds", "pp")):
                row["interaction_" + scale] = float(values[0, f, g, i])
                row["interaction_ci95_" + scale] = limits[:, f, g, i].tolist()
    return out


def summarize(records, draws=10000):
    """Summarize a complete panel of parent records from the candidate archive.

    Each row identifies seed, condition, source, parent, format, arm, side
    and tier (in pairs). Joint indicates two correct answers. Single, foil
    and trace are averages of two binary indicators on the same queries.
    """
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    draws = int(draws)
    counts = _counts(records)
    weights = _weights(draws)
    result = dict(draws=draws, bootstrap_seed=BOOTSTRAP_SEED, seeds=list(SEEDS),
                  n_families=len(SOURCES), n_parents=len(SOURCES) * len(PARENTS),
                  tiers={})
    estimates = {}
    for label, panel, n in _panels(counts):
        estimates[label] = _interactions(panel, n, *weights)
        row = _summary(estimates[label])
        row.update(n_blocks=len(SEEDS) * panel.shape[1], parents_per_block=n)
        rates = panel.sum(axis=2).mean(axis=(0, 1)) * (100 / n)
        for f, fmt in enumerate(FORMATS):
            for g, group in enumerate(("trained", "new")):
                row[group][fmt]["rates_pct"] = {
                    metric: {arm: rates[f, g, a, :, m].tolist() for a, arm in enumerate(ARMS)}
                    for m, metric in enumerate(METRICS)
                }
        target = result if label in ("pooled", "uniform") else result["tiers"]
        target[label] = row
    result["pooled_minus_uniform"] = _summary(estimates["pooled"] - estimates["uniform"])
    result["high_minus_low"] = _summary(estimates["1280"] - estimates["4"])
    return result


def _interval(row, unit, digits):
    low, high = row["interaction_ci95_" + unit]
    return (f"{row['interaction_' + unit]:+.{digits}f} "
            f"[{low:+.{digits}f}, {high:+.{digits}f}]")


def markdown(summary):
    """Render the primary paired comparison, controls and descriptive rates."""
    panels = [("Pooled", summary["pooled"])]
    panels += [(f"{t:,}", summary["tiers"][str(t)]) for t in TIERS]
    panels.append(("Uniform (341)", summary["uniform"]))
    contrasts = [("Pooled minus uniform", summary["pooled_minus_uniform"]),
                 ("1,280 minus 4", summary["high_minus_low"])]
    formats = list(zip((*FORMATS, "natural_minus_equations"),
                       ("Natural", "Equations", "Natural minus equations")))
    lines = [
        "## Dual-query results", "",
        "The primary outcome requires both answers to be correct for a parent with "
        "training names. The first three rows give the pooled log-odds interactions "
        "and their paired difference. Each interaction is the change from original to "
        "swapped for Muon minus the same change for AdamW. Negative values indicate "
        "a less favorable change for Muon. The percentage-point (pp) scale is secondary.",
        "",
        "Each seed and rotation forms one block. We compute ln((correct + 0.5) / "
        "(incorrect + 0.5)) per arm and assignment within each block before averaging "
        "interactions. The pooled result uses all 256 parents in each of 12 blocks. "
        "Each exposure tier uses 64 parents per block. Each family visits every tier "
        "once per seed. The uniform control uses 256 parents in each of three blocks. "
        "Exposures count pairs of training queries.",
        "",
        f"Pointwise 95% percentile intervals use {summary['draws']:,} crossed bootstrap "
        "draws of three training seeds and 16 families. Families are sampled within "
        "initial rotation slots. Each draw keeps all parents, rotations, formats, "
        "optimizers and assignments paired. The 12 blocks share seeds and families. "
        "With only three seeds, precision is limited. An interval spanning zero "
        "does not establish equivalence.",
        "",
    ]
    for group, title in (("trained", "Training names"), ("new", "New names"),
                         ("trained_minus_new", "Training minus new names")):
        lines.extend([f"### {title}", "",
                      "| Pairs per family | Format | Log-odds interaction [95%] | Interaction in pp [95%] |",
                      "|:--|:--|--:|--:|"])
        for label, panel in panels + contrasts:
            for key, name in formats:
                row = panel[group][key]
                lines.append(f"| {label} | {name} | {_interval(row, 'log_odds', 3)} | "
                             f"{_interval(row, 'pp', 2)} |")
        lines.append("")
    lines.extend([
        "### Descriptive rates", "",
        "Each cell gives original / swapped percentages. Joint counts parents. Single "
        "counts correct answers per query, foil counts answers matching the other "
        "target, and trace counts exact canonical traces. Arithmetic errors can also "
        "produce foil answers. Similar effects with new names would weaken the case "
        "for interference from learned roles.",
        "",
    ])
    for arm, title in zip(ARMS, ("AdamW", "Muon")):
        lines.extend([f"#### {title}", "",
                      "| Pairs per family | Names | Format | Joint | Single | Foil | Trace |",
                      "|:--|:--|:--|--:|--:|--:|--:|"])
        for label, panel in panels:
            for group, names in (("trained", "Training"), ("new", "New")):
                for key, name in formats[:2]:
                    rates = panel[group][key]["rates_pct"]
                    cells = [f"{rates[m][arm][0]:.2f} / {rates[m][arm][1]:.2f}" for m in METRICS]
                    lines.append(f"| {label} | {names} | {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
