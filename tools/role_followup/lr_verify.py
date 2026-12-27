"""Check VarTrace LR-control estimates independently from archived sufficient statistics."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np

from . import report


FAMILIES = tuple(f"vt{i:02d}" for i in range(16))
PANELS = {"m": 256, "g1": 256, "g2": 768}
STEPS = (0, 20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
TOLERANCE = 1e-10


def load_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def close(saved, expected, context):
    if expected is None or not np.isfinite(expected):
        if saved not in (None, ""):
            raise ValueError(f"{context}: should be empty, got {saved}")
    elif saved in (None, "") or not math.isclose(float(saved), float(expected), rel_tol=0, abs_tol=TOLERANCE):
        raise ValueError(f"{context}: measured {saved}, recomputed {expected}")


def verify_interval(row, prefix, values):
    valid = values[1:][np.isfinite(values[1:])] if values is not None else np.array([])
    expected = [values[0] if values is not None else None]
    expected.extend(np.percentile(valid, [2.5, 97.5]) if valid.size else (None, None))
    for column, val in zip((prefix, prefix + "_lo95", prefix + "_hi95"), expected, strict=True):
        close(row.get(column), val, f"{row.get('arm', row.get('comparison'))}:{column}")


def projection_estimates(raw, weights, anchors):
    if raw is None:
        return {}, {}
    arms = sorted(raw["update_norms"])
    records = raw["records"]
    if len(records) != 256 or raw.get("hidden_matrices") != 224:
        raise ValueError("Projection dimensions do not match the protocol")
    seen = [[rec[key] for key in ("id", "family_id", "parent_id")] for rec in records]
    if seen != anchors or len({ident for ident, _, _ in seen}) != 256:
        raise ValueError("Projection anchors do not match recorded M rows")
    for i, rec in enumerate(records):
        if rec["swap_seeds"] != [20261225 + 11 * i + 1, 20261225 + 11 * i + 2]:
            raise ValueError(f"Projection seed mismatch at M anchor {i}")
    grouped = {family: tuple(r for r in records if r["family_id"] == family) for family in FAMILIES}
    gram = np.asarray([np.sum([r["gram"] for r in grouped[family]], axis=0, dtype=np.float64)
                       for family in FAMILIES])
    dots = np.asarray([np.sum([[r["projection"][arm] for arm in arms] for r in grouped[family]],
                              axis=0, dtype=np.float64) for family in FAMILIES])
    output = {arm: {} for arm in arms}
    cond = {}
    for width, label in ((2, "two"), (3, "three")):
        g = np.einsum("df,fij->dij", weights, gram[:, :width, :width])
        v = np.einsum("df,fai->dai", weights, dots[:, :, :width])
        eigenvalues = np.linalg.eigvalsh(g)
        valid = ((eigenvalues[:, -1] > 0)
                 & (eigenvalues[:, 0] > np.finfo(np.float64).eps * width * eigenvalues[:, -1]))
        c = np.full((len(weights), len(arms), width), np.nan)
        c[valid] = np.einsum("dij,daj->dai", np.linalg.inv(g[valid]), v[valid])
        cond[label] = float(np.linalg.cond(g[0])) if valid[0] else None
        for index, arm in enumerate(arms):
            coeff = c[:, index]
            shared, pairing = coeff[:, 0], coeff[:, 1]
            ratio = np.full(len(coeff), np.nan)
            nonzero = np.abs(shared) > 1e-12 * np.max(np.abs(coeff), axis=-1)
            np.divide(pairing, shared, out=ratio, where=nonzero)
            values = {"g": shared, "h": pairing, "abs_g": np.abs(shared), "abs_h": np.abs(pairing),
                      "h_over_g": ratio, "kappa": np.abs(ratio)}
            if width == 3:
                values["noise_coefficient"] = coeff[:, 2]
            output[arm].update({f"{key}_{label}": value for key, value in values.items()})
    return output, cond


def behavior(evaluation, weights):
    out = {}
    for probe, n in PANELS.items():
        panel = evaluation["panels"][probe.upper()]
        for metric, by_family in panel["means"].items():
            out[f"{probe}_{metric}_pp"] = np.sum(weights * np.asarray(by_family), axis=1) * 100 / 16
        k = np.sum(weights * np.asarray(panel["valid_counts"]), axis=1)
        if not np.allclose(out[f"{probe}_valid_pp"], k * 100 / n, atol=TOLERANCE, rtol=0):
            raise ValueError(f"{probe}: parent-first and count-based aggregation disagree")
        out[probe + "_counts"] = k
    return out


def locate(epochs):
    if "0" not in epochs:
        return "unavailable", None
    losses = {int(k): r["nll"] for k, r in epochs.items()}
    if losses[0] <= .01:
        return "below at start", None
    for prev, step in zip(STEPS, STEPS[1:]):
        if step not in losses:
            return "unavailable", None
        if losses[step] <= .01 < losses[prev]:
            fraction = np.interp(np.log(.01), [np.log(max(losses[step], 1e-7)), np.log(losses[prev])], [1, 0])
            return "crossed", (prev, step, float(fraction))
    return "not reached", None


def verify(results):
    inputs = report.load(results / "analysis_inputs.json.gz")
    raw_path = results / "projection_stats.json.gz"
    raw = report.load(raw_path) if raw_path.is_file() else None
    summary = report.load(results / "summary.json")
    rng = np.random.default_rng(20261227)
    draws = rng.multinomial(16, [1 / 16] * 16, size=20_000)
    weights = np.concatenate((np.full((1, 16), 1), draws), axis=0)
    projs, cond = projection_estimates(raw, weights, inputs["m_anchors"])
    per_arm = {row["arm"]: row for row in load_csv(results / "per_arm.csv")}
    equal_fit = {row["arm"]: row for row in load_csv(results / "equal_fit.csv")}
    curves = load_csv(results / "training_curves.csv")
    counts = Counter(row["arm"] for row in curves)
    final_rows = {row["arm"]: row for row in curves if int(row["step"]) == 682}
    expected_arms = {f"k{r}-o23_lr{lr}_p{p}" for r, lrs in ((0, ("1e-4", "3e-4", "1e-3")), (2, ("3e-4",)))
                     for lr in lrs for p in ("0", "0.5", "1")}
    if set(per_arm) != expected_arms or set(equal_fit) != expected_arms or set(inputs["arms"]) != expected_arms:
        raise ValueError("Arm inventory disagrees with the frozen design")

    fixed, equal = {}, {}
    for arm, run in inputs["arms"].items():
        recorded, eq = per_arm[arm], equal_fit[arm]
        steps = [int(row["step"]) for row in curves if row["arm"] == arm]
        if counts[arm] != run["trained_steps"] or steps != list(range(1, counts[arm] + 1)):
            raise ValueError(f"Training curve missing/duplicated steps for {arm}")
        epochs = dict(run["epochs"])
        if inputs["baseline"] is not None:
            epochs["0"] = inputs["baseline"]
        close(recorded["m_gold_nll"], epochs.get("682", {}).get("nll"), f"{arm}:682 M NLL")
        if "682" in epochs:
            fixed[arm] = behavior(epochs["682"], weights)
        for probe in PANELS:
            for metric in ("valid", "exact", "answer"):
                key = f"{probe}_{metric}_pp"
                verify_interval(recorded, key, fixed.get(arm, {}).get(key))
        for suffix in ("two", "three"):
            for metric in ("g", "h", "abs_g", "abs_h", "h_over_g", "kappa"):
                key = f"{metric}_{suffix}"
                verify_interval(recorded, key, projs.get(arm, {}).get(key))
            key = f"gram_condition_{suffix}"
            close(recorded[key], cond.get(suffix), f"{arm}:{key}")
        verify_interval(recorded, "noise_coefficient_three", projs.get(arm, {}).get("noise_coefficient_three"))
        if raw is not None and arm in raw["update_norms"]:
            norm = raw["update_norms"][arm]
            close(recorded["update_norm"], norm, f"{arm}:norm")
            close(recorded["relative_update_norm"], norm / raw["base_norm"], f"{arm}:relative norm")
            if arm in final_rows:
                training_norm = float(final_rows[arm]["hidden_cumulative_displacement_norm"])
                if not math.isclose(norm, training_norm, rel_tol=2e-6, abs_tol=1e-8):
                    raise ValueError(f"Final logged hidden displacement differs from projection for {arm}")
            if "682" in epochs and raw["endpoint_sha256"][arm] != epochs["682"]["checkpoint_sha256"]:
                raise ValueError(f"Different evaluation and projection endpoints for {arm}")

        status, hit = locate(epochs)
        if eq["status"] != status:
            raise ValueError(f"{arm}: wrong threshold status {eq['status']}, expected {status}")
        if hit:
            left, right, fraction = hit
            for column, value in (("left_step", left), ("right_step", right), ("fraction", fraction),
                                  ("left_nll", epochs[str(left)]["nll"]), ("right_nll", epochs[str(right)]["nll"])):
                close(eq[column], value, f"{arm}:equal fit {column}")
            pre, post = behavior(epochs[str(left)], weights), behavior(epochs[str(right)], weights)
            equal[arm] = {key: (1 - fraction) * pre[key] + fraction * post[key] for key in pre}
        for probe in PANELS:
            for metric in ("valid", "exact", "answer"):
                key = f"{probe}_{metric}_pp"
                verify_interval(eq, key, equal.get(arm, {}).get(key))

    n_checks = 0
    for row in load_csv(results / "paired_contrasts.csv"):
        metric = row["metric"]
        selected = equal if row["phase"] == "equal_fit" else fixed
        pairs = zip(row["left_arms"].split("|"), row["right_arms"].split("|"), strict=True)
        pair_effects = []
        for left, right in pairs:
            cache = []
            for arm in (left, right):
                if metric in ("interaction_pp", "interaction_logodds", "interaction_logodds_fractional"):
                    data = selected.get(arm)
                    if data is None:
                        cache.append(None)
                        continue
                    if metric == "interaction_pp":
                        cache.append(data["g2_valid_pp"] - data["g1_valid_pp"])
                    else:
                        k1, k2 = data["g1_counts"], data["g2_counts"]
                        if metric == "interaction_logodds":
                            k1, k2 = np.rint(k1), np.rint(k2)
                        cache.append(np.log((k2 + .5) / (768 - k2 + .5))
                                     - np.log((k1 + .5) / (256 - k1 + .5)))
                else:
                    cache.append(selected.get(arm, {}).get(metric, projs.get(arm, {}).get(metric)))
            pair_effects.append(cache[0] - cache[1] if all(x is not None for x in cache) else None)
        values = np.mean(pair_effects, axis=0) if all(x is not None for x in pair_effects) else None
        finite = values[1:][np.isfinite(values[1:])] if values is not None else []
        quantiles = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
        close(row["estimate"], values[0] if values is not None else None, metric)
        close(row["lo95"], quantiles[0], metric)
        close(row["hi95"], quantiles[1], metric)
        close(row["failed_draws"], 20_000 - len(finite) if values is not None else None, metric)
        n_checks += 1
    result = dict(status="pass", tolerance=TOLERANCE, evaluated=len(fixed),
                  projected=sum(bool(np.isfinite(estimate["kappa_two"][0])) for estimate in projs.values()),
                  checked_final_training_norms=len(set(final_rows) & set(projs)),
                  crossed=len(equal), contrast_rows_checked=n_checks, bootstrap_draws=20_000,
                  machine_independent_inputs=True)
    if result["projected"] != summary["completion"]["projected"]:
        raise ValueError("Projection count in summary disagrees with available projections")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    output = verify(args.results)
    report.save(args.results / "verification.json", output)
    print(output)


if __name__ == "__main__":
    main()
