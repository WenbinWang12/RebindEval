"""CPU-only paired family bootstrap for one completed Table 1 step-zero task.

Export JSON with checkpoint, condition, swap_map_sha256, decomposition_ids,
update_ids and directions. The first five fields must describe the actual
source statistics, including their original order. Never guess the order.
directions maps each CSV or legacy wide direction name to a list of rows
[ss, hh, nn, sh, sn, hn, ds, dh, dn] (unscaled noise g_swap1 - g_swap2).
Alternatively pass the bare wide per_question_gram.json with --ids pointing
to a JSON object containing the five metadata fields.

Use --summary summary_mixed.csv or summary_same_frequency.csv as appropriate.
Intervals are conditional on the fixed update batch and permutations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DIRECTIONS = ("raw_gradient", "spectral_p05", "exact_polar_p0",
              "muon_newton_schulz_5", "adamw_first_step_proxy")
WIDE = ("gradient", "p05", "exact_orthogonal", "muon_ns5", "adam_first_step")
CONTRASTS = ((3, 4), (2, 0), (1, 0), (2, 1))
DRAWS, SEED = 20_000, 20261225


def validate(m, metadata, directions):
    if m["status"] != "completed" or m["protocol_warnings"] or m["noise_scale"] != 1:
        raise ValueError("Expected a completed, warning-free task with unscaled noise")
    for field in ("checkpoint", "condition", "swap_map_sha256", "decomposition_ids", "update_ids"):
        if not m[field] or metadata[field] != m[field]:
            raise ValueError(f"Statistics and manifest disagree on {field}")
    for group in ("decomposition", "update"):
        rows, ids = m[group + "_rows"], m[group + "_ids"]
        if (ids != [r["id"] for r in rows] or len(set(ids)) != len(ids)
                or len(ids) != m["n_" + group]
                or any(not r["parent_id"] or not r["family_id"] for r in rows)):
            raise ValueError(f"Invalid or misordered {group} rows")
    if (set(m["decomposition_ids"]) & set(m["update_ids"])
            or m["direction_provenance"]["update_ids"] != m["update_ids"]):
        raise ValueError("Overlapping row IDs or incorrect update provenance")
    keys = WIDE if set(directions) == set(WIDE) else DIRECTIONS
    if set(directions) != set(keys):
        raise ValueError(f"Expected direction keys {DIRECTIONS} or {WIDE}")
    x = np.asarray([directions[k] for k in keys], dtype=float)
    if x.shape != (5, m["n_decomposition"], 9) or not np.isfinite(x).all():
        raise ValueError("Expected five finite n-by-9 arrays")
    if not np.allclose(x[:, :, :6], x[:1, :, :6], atol=0, rtol=1e-7):
        raise ValueError("Per-row Gram terms differ across directions")
    return x.transpose(1, 0, 2)


def paired(x, families):
    names, index = np.unique(families, return_inverse=True)
    n = len(names)
    if n < 2:
        raise ValueError("Need at least two families")
    # Pool the original normal equations. Every draw resamples entire families
    # with replacement, using the same counts for all five directions.
    totals = np.zeros((n, 5, 9))
    np.add.at(totals, index, x)
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    sums = (np.vstack([np.ones(n), counts]) @ totals.reshape(n, -1)).reshape(-1, 5, 9)
    gram = sums[:, 0, [0, 3, 3, 1]].reshape(-1, 2, 2)
    rhs = sums[:, :, 6:8].transpose(0, 2, 1)
    ev = np.linalg.eigvalsh(gram)
    ok = ev[:, 0] > 2 * np.finfo(float).eps * ev[:, 1]
    coef = np.full_like(rhs, np.nan)
    coef[ok] = np.linalg.solve(gram[ok], rhs[ok])
    g, h = coef[:, 0], coef[:, 1]
    valid = np.isfinite(coef).all(axis=1) & (np.abs(g) > 1e-12 * np.abs(coef).max(axis=1))
    if not valid[0].all():
        raise ValueError("Invalid pooled fit or near-zero shared coefficient")
    kappa = np.abs(np.divide(h, g, out=np.full_like(g, np.nan), where=valid))
    estimates = {
        name: dict(shared=float(g[0, i]), pair=float(h[0, i]), kappa_hat=float(kappa[0, i]),
                   failed_draws=int((~valid[1:, i]).sum()))
        for i, name in enumerate(DIRECTIONS)
    }
    contrasts = []
    for i, j in CONTRASTS:
        keep = valid[1:, i] & valid[1:, j]
        diff = kappa[1:, i][keep] - kappa[1:, j][keep]
        contrasts.append(dict(left=DIRECTIONS[i], right=DIRECTIONS[j],
                              delta_kappa=float(kappa[0, i] - kappa[0, j]),
                              ci95=np.quantile(diff, [.025, .975]).tolist() if len(diff) else None,
                              failed_draws=DRAWS - len(diff)))
    return dict(n_rows=len(x), families=names.tolist(), family_sizes=np.bincount(index).tolist(),
                gram_condition=float(ev[0, 1] / ev[0, 0]), directions=estimates, contrasts=contrasts)


def check_summary(m, result, rows):
    ref = [r for r in rows if r["checkpoint"] == m["checkpoint"] and r["condition"] == m["condition"]
           and r["estimand"] == "pooled_gram" and r["fit"] == "two_component"]
    if len(ref) != 5 or {r["direction"] for r in ref} != set(DIRECTIONS):
        raise ValueError("Expected one pooled two-component CSV reference per direction")
    for r in ref:
        d = r["direction"]
        if (any(int(r[k]) != m[k] for k in ("n_decomposition", "n_update", "family_count"))
                or not np.allclose([float(r["kappa_hat"]), float(r["gram_condition"])],
                                   [result["directions"][d]["kappa_hat"], result["gram_condition"]],
                                   rtol=1e-6, atol=1e-9)):
            raise ValueError(f"CSV reference mismatch for {d}")


def analyze(m, metadata, directions, summary):
    x = validate(m, metadata, directions)
    rows = m["decomposition_rows"]
    families = np.array([r["family_id"] for r in rows])
    if len(set(families)) != m["family_count"]:
        raise ValueError("Manifest family count mismatch")
    main = paired(x, families)
    check_summary(m, main, summary)
    parents = {r["parent_id"] for r in m["update_rows"]}
    keep = np.array([r["parent_id"] not in parents for r in rows])
    return dict(checkpoint=m["checkpoint"], condition=m["condition"], fit="pooled_gram/two_component",
                seed=SEED, draws=DRAWS, bootstrap="paired family percentile, fixed update batch",
                csv_verified=True, full=main,
                excluded_ids=[r["id"] for r, good in zip(rows, keep) if not good],
                parent_disjoint=paired(x[keep], families[keep]) if not keep.all() else main)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("manifest", "gram", "summary", "out", "ids"):
        parser.add_argument("--" + arg, type=Path, required=arg != "ids")
    args = parser.parse_args()
    sources = {k: p.read_bytes() for k, p in vars(args).items() if p and k != "out"}
    m, gram = json.loads(sources["manifest"]), json.loads(sources["gram"])
    if args.ids:
        metadata, directions = json.loads(sources["ids"]), gram
    else:
        metadata, directions = gram, gram["directions"]
    summary = csv.DictReader(sources["summary"].decode("utf-8-sig").splitlines())
    result = analyze(m, metadata, directions, summary)
    result["source_sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
