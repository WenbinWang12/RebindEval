"""Preregistered VarTrace Spectral LR control estimates and paired intervals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

if __package__:
    from . import report, spectral_delta
else:
    import report
    import spectral_delta


FAMILIES = tuple(f"vt{i:02d}" for i in range(16))
SIZES = {"M": 256, "G1": 256, "G2": 768}
METRICS = ("valid", "exact", "answer")
STEPS = (0, 20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
POWERS = (0.0, 0.5, 1.0)
BLOCKS = ((0, "3e-4"), (2, "3e-4"), (0, "1e-4"), (0, "1e-3"))
SEED = 20261227
DRAWS = 20_000
TARGET = .01


@dataclass(frozen=True)
class Cell:
    rotation: int
    lr: str
    power: float

    @property
    def label(self):
        return f"k{self.rotation}-o23_lr{self.lr}_p{self.power:g}"

    def metadata(self):
        return dict(arm=self.label, rotation=self.rotation, order_seed=20261023,
                    lr=float(self.lr), p=self.power)


CELLS = tuple(Cell(rotation, lr, p) for rotation, lr in BLOCKS for p in POWERS)
ARMS = tuple(cell.label for cell in CELLS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bootstrap_weights(draws=DRAWS):
    probabilities = np.full(len(FAMILIES), 1 / len(FAMILIES))
    counts = np.random.default_rng(SEED).multinomial(len(FAMILIES), probabilities, size=draws)
    return np.vstack((np.ones(len(FAMILIES)), counts)).astype(np.float64)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_lines(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def identity(row):
    return row["id"], row["family_id"], row["parent_id"]


def panel_stats(rows, probe):
    seen = set()
    parents = defaultdict(list)
    for row in rows:
        ident, family, parent = identity(row)
        require(ident not in seen and family in FAMILIES, f"{probe}: invalid/duplicate item {ident}")
        seen.add(ident)
        values = [row[key] for key in METRICS]
        require(all(type(value) is bool for value in values), f"{probe}: invalid score {ident}")
        parents[family, parent].append(values)
    require(len(rows) == SIZES[probe], f"Wrong {probe} panel size")
    expected_repeats = 3 if probe == "G2" else 1
    require(all(len(values) == expected_repeats for values in parents.values()),
            f"{probe}: inconsistent parent multiplicity")
    require(Counter(family for family, _ in parents) == dict.fromkeys(FAMILIES, 16),
            f"{probe}: expected 16 parents in each family")
    means = {}
    for index, key in enumerate(METRICS):
        means[key] = [
            fmean(fmean(values[index] for values in rows) for (f, _), rows in parents.items() if f == family)
            for family in FAMILIES
        ]
    valid_counts = [sum(values[0] for (f, _), rows in parents.items() if f == family for values in rows)
                    for family in FAMILIES]
    return {"means": means, "valid_counts": valid_counts}, set(parents)


def load_evaluation(path, expected, step, arm):
    value = report.load(path)
    require(value["step"] == step, f"Wrong checkpoint step in {path}")
    require(step == 0 or value["arm"] == arm, f"Wrong arm in {path}")
    panels, parent_keys = {}, {}
    for probe in SIZES:
        rows = value["panels"][probe]
        require([identity(row) for row in rows] == expected[probe], f"Probe order/identities changed in {path}: {probe}")
        panels[probe], parent_keys[probe] = panel_stats(rows, probe)
    require(parent_keys["G1"] == parent_keys["G2"], f"Unmatched G1/G2 parents in {path}")
    losses = []
    for item in value["panels"]["M"]:
        loss = item["gold_nll"]
        tokens = item["target_tokens"]
        require(type(tokens) is int and tokens > 0 and math.isfinite(loss) and loss >= 0
                and math.isclose(item["nll_sum"] / tokens, loss, rel_tol=1e-6, abs_tol=1e-9),
                f"Invalid per-question gold NLL in {path}: {item['id']}")
        losses.append(loss)
    nll = fmean(losses)
    require(math.isclose(value["m_gold_nll"], nll, rel_tol=1e-8, abs_tol=1e-12), f"M NLL mismatch in {path}")
    return dict(step=step, nll=nll, panels=panels, sha256=sha(path),
                checkpoint_sha256=value.get("checkpoint_sha256"))


def load_inputs(root):
    expected = {probe: [identity(row) for row in read_lines(root / "vt" / f"probe_{probe}.jsonl")]
                for probe in SIZES}
    baseline = root / "baseline_eval" / "step-0000.json.gz"
    baseline = load_evaluation(baseline, expected, 0, None) if baseline.is_file() else None
    status_path = root / "status.json"
    states = report.load(status_path).get("jobs", {}) if status_path.is_file() else {}
    arms, curves = {}, []
    for cell in CELLS:
        folder = root / "arms" / cell.label
        state = states.get(cell.label, {})
        metrics_path = folder / "metrics.jsonl"
        metrics = read_lines(metrics_path) if metrics_path.is_file() else []
        require([row["step"] for row in metrics] == list(range(1, len(metrics) + 1)) and len(metrics) <= 682,
                f"Non-consecutive training metrics for {cell.label}")
        epochs = {}
        for step in STEPS[1:]:
            path = folder / "eval" / f"step-{step:04}.json.gz"
            if path.is_file():
                epochs[str(step)] = load_evaluation(path, expected, step, cell.label)
        for row in metrics:
            combined = {**row, **cell.metadata()}
            evaluation = epochs.get(str(row["step"]))
            if evaluation is not None:
                combined["m_gold_nll"] = evaluation["nll"]
                for probe in SIZES:
                    combined.update({f"{probe.lower()}_{metric}_pct": 100 * fmean(values)
                                     for metric, values in evaluation["panels"][probe]["means"].items()})
            curves.append(combined)
        arms[cell.label] = dict(**cell.metadata(), epochs=epochs, trained_steps=len(metrics),
                                phase=state.get("phase", "unrecorded"), stage=state.get("stage"),
                                attempts=state.get("attempts", []))
    return dict(baseline=baseline, arms=arms), curves, expected


def projection_draws(raw, weights, expected_m):
    if raw is None:
        return {}, {}
    records = raw["records"]
    require(len(records) == 256 and [identity(r) for r in records] == expected_m,
            "Bad projection anchor order/identity")
    require(raw["hidden_matrices"] == 224, "Wrong hidden matrix count")
    complete = tuple(arm for arm in ARMS if arm in raw["update_norms"])
    require(bool(complete), "No planned updates in projection")
    for i, row in enumerate(records):
        require(row["swap_seeds"] == [20261225 + 11 * i + j for j in (1, 2)],
                "Wrong gradient permutation seeds")
        require(set(row["projection"]) == set(complete), "Wrong projection columns")
    grams = np.asarray([row["gram"] for row in records], dtype=np.float64)
    rhs = np.asarray([[row["projection"][arm] for arm in complete] for row in records], dtype=np.float64)
    require(grams.shape == (256, 3, 3) and rhs.shape == (256, len(complete), 3)
            and np.isfinite(grams).all() and np.isfinite(rhs).all() and np.array_equal(grams, grams.transpose(0, 2, 1)),
            "Invalid Gram/RHS statistics")
    groups = [FAMILIES.index(row["family_id"]) for row in records]
    require(Counter(groups) == dict.fromkeys(range(16), 16), "Unbalanced M projection families")
    family_grams = np.zeros((16, 3, 3), dtype=np.float64)
    family_rhs = np.zeros((16, len(complete), 3), dtype=np.float64)
    np.add.at(family_grams, groups, grams)
    np.add.at(family_rhs, groups, rhs)
    grams = (weights @ family_grams.reshape(16, -1)).reshape(-1, 3, 3)
    rhs = (weights @ family_rhs.reshape(16, -1)).reshape(-1, len(complete), 3)
    results, conditions = {}, {}
    for name, width in (("two_component", 2), ("three_component_with_noise", 3)):
        matrix = grams[:, :width, :width]
        eig = np.linalg.eigvalsh(matrix)
        valid = (eig[:, -1] > 0) & (eig[:, 0] > eig[:, -1] * np.finfo(np.float64).eps * width)
        coefficients = np.full((len(weights), len(complete), width), np.nan, dtype=np.float64)
        if np.any(valid):
            coefficients[valid] = np.linalg.solve(matrix[valid], rhs[valid, :, :width].transpose(0, 2, 1)).transpose(0, 2, 1)
        norm = np.max(np.abs(coefficients), axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(np.abs(coefficients[:, :, 0]) > 1e-12 * norm,
                             coefficients[:, :, 1] / coefficients[:, :, 0], np.nan)
        conditions[name] = float(eig[0, -1] / eig[0, 0]) if valid[0] else None
        results[name] = {arm: {"g": coefficients[:, index, 0], "h": coefficients[:, index, 1],
                               "abs_g": np.abs(coefficients[:, index, 0]), "abs_h": np.abs(coefficients[:, index, 1]),
                               "h_over_g": ratio[:, index], "kappa": np.abs(ratio[:, index]),
                               **({"noise_coefficient": coefficients[:, index, 2]} if width == 3 else {})}
                         for index, arm in enumerate(complete)}
    for arm in complete:
        d = raw["update_norms"][arm]
        rel = raw["relative_update_norms"][arm]
        require(d > 0 and math.isclose(rel, d / raw["base_norm"], rel_tol=1e-10),
                "Inconsistent update norm receipt")
    return results, conditions


def fit_crossing(trace):
    if not trace:
        return {"status": "unavailable", "reason": "no evaluations"}
    if 0 not in trace:
        return {"status": "unavailable", "reason": "step zero missing"}
    baseline = trace[0]["nll"]
    if baseline <= TARGET:
        return {"status": "below at start", "right_step": 0, "right_nll": baseline}
    prev = trace[0]
    for step in STEPS[1:]:
        if step not in trace:
            return {"status": "unavailable", "reason": f"step {step} missing",
                    "last_step": prev["step"], "last_nll": prev["nll"]}
        nxt = trace[step]
        if nxt["nll"] <= TARGET:
            x, y = math.log(prev["nll"]), math.log(max(nxt["nll"], 1e-7))
            weight = (x - math.log(TARGET)) / (x - y)
            return dict(status="crossed", left_step=prev["step"], right_step=step,
                        left_nll=prev["nll"], right_nll=nxt["nll"], fraction=weight,
                        interpolated_step=prev["step"] + weight * (step - prev["step"]),
                        uses_step_zero=prev["step"] == 0)
        prev = nxt
    return {"status": "not reached", "last_step": prev["step"], "last_nll": prev["nll"]}


def family_behavior(evaluation, weights):
    result = {}
    for probe in SIZES:
        panel = evaluation["panels"][probe]
        result.update({f"{probe.lower()}_{metric}_pp": (100 / 16) * (weights @ values)
                       for metric, values in panel["means"].items()})
        result[f"{probe.lower()}_valid_count"] = weights @ panel["valid_counts"]
    return result


def behavior_draws(inputs, weights):
    final, equal_fit, crossing_rows = {}, {}, {}
    baseline = inputs["baseline"]
    for arm, value in inputs["arms"].items():
        trace = {int(step): evaluation for step, evaluation in value["epochs"].items()}
        if baseline is not None:
            trace[0] = baseline
        trace = dict(sorted(trace.items()))
        if 682 in trace:
            final[arm] = family_behavior(trace[682], weights)
        crossing = fit_crossing(trace)
        crossing_rows[arm] = crossing
        if crossing["status"] == "crossed":
            left = family_behavior(trace[crossing["left_step"]], weights)
            right = family_behavior(trace[crossing["right_step"]], weights)
            fraction = crossing["fraction"]
            equal_fit[arm] = {key: left[key] + fraction * (right[key] - left[key]) for key in left}
            for key in ("m_valid_pp", "g1_valid_pp", "g2_valid_pp"):
                crossing[f"left_{key}"] = float(left[key][0])
                crossing[f"right_{key}"] = float(right[key][0])
    return final, equal_fit, crossing_rows


def interval(values):
    if values is None:
        return dict(estimate=None, lo95=None, hi95=None, failed_draws=None)
    finite = values[1:][np.isfinite(values[1:])]
    lo, hi = np.quantile(finite, [.025, .975]) if finite.size else (None, None)
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                lo95=float(lo) if lo is not None else None, hi95=float(hi) if hi is not None else None,
                failed_draws=len(values) - 1 - finite.size)


def with_interval(row, field, values):
    result = interval(values)
    row[field] = result["estimate"]
    row[f"{field}_lo95"] = result["lo95"]
    row[f"{field}_hi95"] = result["hi95"]


def log_odds(values, n, rounded=True):
    k = np.rint(values) if rounded else values
    return np.log((k + .5) / (n - k + .5))


def ordinal(values, decreasing):
    if any(value is None for value in values):
        return "unavailable"
    diffs = np.diff(values)
    expected = diffs < 0 if decreasing else diffs > 0
    if np.all(expected):
        return "expected"
    if np.all(diffs > 0 if decreasing else diffs < 0):
        return "reverse"
    return "nonmonotone"


def hypotheses(data):
    rules = {
        "H1": ("kappa_two", True),
        "H2": ("g2_valid_pp", False),
        "H3": ("equal_fit_g2_valid_pp", False),
        "H5": ("kappa_three", True),
    }
    result = {}
    for name, (field, decreasing) in rules.items():
        observed = [float(x[0]) if x is not None and np.isfinite(x[0]) else None for x in data[field]]
        expected_ci = None
        if all(x is not None for x in data[field]):
            diffs = [interval(a - b) for a, b in zip(data[field], data[field][1:])]
            if all(x["lo95"] is not None for x in diffs):
                expected_ci = all(x["lo95"] > 0 if decreasing else x["hi95"] < 0 for x in diffs)
        result[name] = dict(values=observed, ordering=ordinal(observed, decreasing),
                            both_adjacent_cis_in_expected_direction=expected_ci)
    return result


def choose_order(data, metric, cells):
    selected = [data.get(cell, {}).get(metric) for cell in cells]
    return selected[0] if len(selected) == 1 else (
        np.mean(np.stack(selected), axis=0) if all(value is not None for value in selected) else None
    )


def summarize(inputs, raw, expected_m, weights=None):
    weights = bootstrap_weights() if weights is None else weights
    projections, conditions = projection_draws(raw, weights, expected_m)
    final, equal_fit, crossings = behavior_draws(inputs, weights)
    rows, equal_rows, contrasts = [], [], []
    phase_maps = {"fixed_budget": final, "equal_fit": equal_fit}
    projections_two = projections.get("two_component", {})
    projections_three = projections.get("three_component_with_noise", {})
    for cell in CELLS:
        arm = cell.label
        info = inputs["arms"][arm]
        last = info["epochs"].get("682", {})
        row = dict(**cell.metadata(), phase=info["phase"], trained_steps=info["trained_steps"],
                   evaluation_steps=len(info["epochs"]), m_gold_nll=last.get("nll"),
                   checkpoint_sha256=last.get("checkpoint_sha256"),
                   update_norm=raw["update_norms"].get(arm) if raw else None,
                   relative_update_norm=raw["relative_update_norms"].get(arm) if raw else None)
        for probe in SIZES:
            for metric in METRICS:
                key = f"{probe.lower()}_{metric}_pp"
                with_interval(row, key, final.get(arm, {}).get(key))
        for fit, suffix, data in (("two_component", "two", projections_two),
                                  ("three_component_with_noise", "three", projections_three)):
            for metric in ("g", "h", "abs_g", "abs_h", "h_over_g", "kappa", "noise_coefficient"):
                if metric != "noise_coefficient" or suffix == "three":
                    with_interval(row, f"{metric}_{suffix}", data.get(arm, {}).get(metric))
            row[f"gram_condition_{suffix}"] = conditions.get(fit)
            row[f"failed_kappa_draws_{suffix}"] = interval(data.get(arm, {}).get("kappa"))["failed_draws"]
        rows.append(row)
        eq = {**cell.metadata(), **crossings[arm]}
        for probe in SIZES:
            for metric in METRICS:
                key = f"{probe.lower()}_{metric}_pp"
                with_interval(eq, key, equal_fit.get(arm, {}).get(key))
        equal_rows.append(eq)

    def contrast(label, phase, key, left, right, pair, metric_name=None):
        row = dict(comparison=label, phase=phase, metric=metric_name or key,
                   left_arms="|".join(a for a, _ in pair), right_arms="|".join(b for _, b in pair))
        if left is None or right is None:
            row.update(interval(None))
            row["status"] = "unavailable"
        else:
            row.update(interval(left - right))
            row["status"] = "ok" if row["estimate"] is not None else "unavailable"
        contrasts.append(row)
        return row

    def contrast_group(label, per_power):
        metrics = {"kappa_two": (projections_two, "kappa"),
                   "kappa_three": (projections_three, "kappa"),
                   "g2_valid_pp": (final, "g2_valid_pp"),
                   "equal_fit_g2_valid_pp": (equal_fit, "g2_valid_pp")}
        desc = hypotheses({name: [choose_order(data, key, cells) for cells in per_power]
                           for name, (data, key) in metrics.items()})
        for p_idx, q_idx in combinations(range(3), 2):
            lefts, rights = per_power[p_idx], per_power[q_idx]
            pair = list(zip(lefts, rights, strict=True))
            for suffix, data in (("two", projections_two), ("three", projections_three)):
                for key in ("kappa", "g", "h", "abs_g", "abs_h"):
                    contrast(label, "fixed_budget", key, choose_order(data, key, lefts),
                             choose_order(data, key, rights), pair, f"{key}_{suffix}")
            for phase, data in phase_maps.items():
                for probe in SIZES:
                    for metric in METRICS:
                        key = f"{probe.lower()}_{metric}_pp"
                        contrast(label, phase, key, choose_order(data, key, lefts),
                                 choose_order(data, key, rights), pair)
                logit = ("interaction_pp", "interaction_logodds", "interaction_logodds_fractional")
                for key in logit:
                    def interaction(arms):
                        values = []
                        for arm in arms:
                            if arm not in data:
                                return None
                            g2, g1 = data[arm]["g2_valid_pp"], data[arm]["g1_valid_pp"]
                            if key != "interaction_pp":
                                rounded = key == "interaction_logodds"
                                g2 = log_odds(data[arm]["g2_valid_count"], SIZES["G2"], rounded)
                                g1 = log_odds(data[arm]["g1_valid_count"], SIZES["G1"], rounded)
                            values.append(g2 - g1)
                        return np.mean(values, axis=0)
                    row = contrast(label, phase, key, interaction(lefts), interaction(rights), pair)
                    if phase == "fixed_budget" and key in logit[:2] and (p_idx, q_idx) == (0, 2):
                        if "H4" not in desc:
                            desc["H4"] = {}
                        desc["H4"][key] = {key: row[key] for key in ("estimate", "lo95", "hi95", "status")}
        return desc

    hypotheses_by_block = {}
    for rotation, lr in BLOCKS:
        hypotheses_by_block[f"k{rotation}-o23_lr{lr}"] = contrast_group(
            f"k{rotation}-o23_lr{lr}", [[Cell(rotation, lr, p).label] for p in POWERS])
    hypotheses_by_block["primary_lr3e-4_fixed_rotations_mean"] = contrast_group(
        "primary_lr3e-4_fixed_rotations_mean",
        [[Cell(rotation, "3e-4", p).label for rotation in (0, 2)] for p in POWERS])

    for power in POWERS:
        for low, high in combinations(("1e-4", "3e-4", "1e-3"), 2):
            left, right = Cell(0, low, power).label, Cell(0, high, power).label
            label = f"k0-o23_p{power:g}_lr{low}_minus_lr{high}"
            for suffix, data in (("two", projections_two), ("three", projections_three)):
                for key in ("kappa", "abs_g", "abs_h"):
                    contrast(label, "fixed_budget", key, data.get(left, {}).get(key),
                             data.get(right, {}).get(key), [(left, right)], f"{key}_{suffix}")
            for phase, data in phase_maps.items():
                key = "g2_valid_pp"
                contrast(label, phase, key, data.get(left, {}).get(key),
                         data.get(right, {}).get(key), [(left, right)])

    primary = {}
    for power in POWERS:
        arms = [Cell(rotation, "3e-4", power).label for rotation in (0, 2)]
        primary[f"{power:g}"] = {
            name: interval(choose_order(table, key, arms))
            for name, table, key in (("kappa_two", projections_two, "kappa"), ("kappa_three", projections_three, "kappa"),
                                     ("g2_valid_pp", final, "g2_valid_pp"), ("equal_fit_g2_valid_pp", equal_fit, "g2_valid_pp"))
        }
    return rows, equal_rows, contrasts, hypotheses_by_block, primary


def correlations(rows, x, y):
    observed = [(row[x], row[y]) for row in rows if row.get(x) is not None and row.get(y) is not None]
    if len(observed) < 2:
        return {"n": len(observed), "pearson_r": None}
    values = np.asarray(observed)
    r = float(np.corrcoef(values.T)[0, 1]) if (values.std(axis=0) > 0).all() else None
    return {"n": len(observed), "pearson_r": r}


def norm_followup(rows):
    by_arm = {row["arm"]: row for row in rows}
    groups = {
        "all_cells": rows,
        **{f"k{r}-o23_lr{lr}": [by_arm[Cell(r, lr, p).label] for p in POWERS] for r, lr in BLOCKS},
        **{f"k0-o23_p{p:g}": [by_arm[Cell(0, lr, p).label] for lr in ("1e-4", "3e-4", "1e-3")]
           for p in POWERS},
    }
    corr = {name: {field: correlations(group, "update_norm", field)
                   for field in ("kappa_two", "kappa_three", "g2_valid_pp")}
            for name, group in groups.items()}
    decomp = {}
    for rotation, lr in BLOCKS:
        block = f"k{rotation}-o23_lr{lr}"
        low, high = (by_arm[Cell(rotation, lr, p).label] for p in (0, 1))
        decomp[block] = {
            f"log_{metric}_p0_minus_p1": (
                math.log(low[metric]) - math.log(high[metric])
                if all(row[metric] is not None and row[metric] > 0 for row in (low, high)) else None
            ) for metric in ("abs_g_two", "abs_h_two", "kappa_two", "update_norm")
        }
    return {"norm_correlations": corr, "p0_p1_log_decomposition": decomp}


def prior_check(path):
    if not path.is_file():
        return {"status": "unavailable"}
    raw = report.load(path)
    fits = spectral_delta.summarize(raw["records"])["two_component"]["arms"]
    expected = (0.398689, 0.386051, 0.378929)
    actual = tuple(fits[arm]["kappa"] for arm in spectral_delta.SPECTRAL_ARMS)
    error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
    require(error < 5e-7, f"Old 300M-AdamW result failed reproduction: {actual}")
    return {"status": "pass", "actual": actual, "expected": expected, "max_abs_error": error}


def write_markdown(path, summary, rows, equal_rows):
    row_lookup = {row["arm"]: row for row in rows}
    eq_lookup = {row["arm"]: row for row in equal_rows}
    fmt = lambda x, digits: f"{x:.{digits}f}" if x is not None else "—"
    ordering = {"expected": "符合预期", "reverse": "反向", "nonmonotone": "非严格单调",
                "unavailable": "不可判定"}
    ordering_fields = ("H1", "H2", "H3", "H5")
    lines = ["# VarTrace Spectral 固定学习率控制实验", "",
             f"固定训练预算 682 步。训练到第 682 步 {summary['completion']['trained']}/12 臂，"
             f"完成全部十个评测节点 {summary['completion']['fully_evaluated']}/12 臂，"
             f"成功计算最终 κ {summary['completion']['projected']}/12 臂。", "",
             "3e-4 的两轮为主要比较。1e-4 和 1e-3 的 rotation 0 比较用于学习率敏感性分析。"
             "准确率为按 parent、家族两级聚合的有效推导率。排序按 p=0、0.5、1。"
             "“符合预期”描述点估计顺序。区间判定另见配对比较和 summary。", "",
             "| 区组 | H1 κ 下降 | H2 G2 上升 | H3 equal-fit G2 上升 | H5 加噪声 κ 下降 | H4 G2−G1 交互（百分点） |",
             "|---|---|---|---|---|---:|"]
    for label, data in summary["hypotheses"].items():
        descriptions = [ordering[data[h]["ordering"]] for h in ordering_fields]
        score = data["H4"]["interaction_pp"]
        h4 = fmt(score["estimate"], 2)
        if score["lo95"] is not None:
            h4 += f" [{fmt(score['lo95'], 2)}, {fmt(score['hi95'], 2)}]"
        lines.append("| " + " | ".join((label, *descriptions, h4)) + " |")
    lines += ["", "## 各臂结果", "",
              "| 训练臂 | κ 双分量 | κ 三分量 | G1 (%) | G2 (%) | |g| | |h| | 隐层更新范数 | Equal-fit 步 | Equal-fit G2 (%) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    # Escape absolute-value bars in Markdown table headers.
    lines[-2] = lines[-2].replace("| |g| | |h| |", "| abs(g) | abs(h) |")
    for cell in CELLS:
        row, eq = row_lookup[cell.label], eq_lookup[cell.label]
        bracket = (f"{eq['left_step']}–{eq['right_step']}" if eq["status"] == "crossed"
                   else eq["status"])
        lines.append("| " + " | ".join((
            cell.label, fmt(row["kappa_two"], 6), fmt(row["kappa_three"], 6),
            fmt(row["g1_valid_pp"], 2), fmt(row["g2_valid_pp"], 2),
            fmt(row["abs_g_two"], 6), fmt(row["abs_h_two"], 6),
            fmt(row["update_norm"], 3), bracket, fmt(eq["g2_valid_pp"], 2))) + " |")
    all_corr = summary["exploratory_update_norm"]["norm_correlations"]["all_cells"]
    lines += ["", "## 解释与复算", "",
              f"跨全部可用设计单元，更新范数与 κ（双分量）的 Pearson r 为 {fmt(all_corr['kappa_two']['pearson_r'], 3)}，"
              f"与 G2 有效推导率的 r 为 {fmt(all_corr['g2_valid_pp']['pearson_r'], 3)}。"
              "这些相关汇合谱指数、学习率和训练顺序，组内趋势及 g/h 分解见 summary。", "",
              "每次只重采样题族。两个 rotation 为预先指定的固定区组。"
              "区间衡量对题族重采样的敏感度，推断范围限定为同一 300M 预训练基座、同一训练种子和本次两种顺序。"
              "Equal-fit 比较还取决于各臂能否跨越阈值。", "",
              "配对差值为低 p 减高 p。H4 负值表示 G2 的增益大于 G1。"
              "对数胜算与插值算法见[预注册分析方案](../../tools/role_followup/SPECTRAL_LR_ANALYSIS.md)。", "",
              "仓库根目录可运行独立复算程序。原始生成与 checkpoint 按服务器实验目录归档。", "",
              "```bash", "python3 -m tools.role_followup.lr_verify --results results/spectral_lr_control_20261227", "```", "",
              "- `training_curves.csv` 含逐步训练指标与评测节点表现。",
              "- `per_arm.csv` 含最终步行为、投影系数、范数与区间。",
              "- `equal_fit.csv` 含阈值两端数据、插值权重与等拟合表现。",
              "- `paired_contrasts.csv` 含固定学习率与跨学习率的配对差值。",
              "- `analysis_inputs.json.gz` 保存复算所需的家族统计及评测摘要。",
              "- `projection_stats.json.gz` 保存逐题 Gram 矩阵与实际更新投影。", ""]
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


def render(root, dest, prior):
    inputs, curves, expected = load_inputs(root)
    raw_path = root / "projection.json.gz"
    raw = report.load(raw_path) if raw_path.is_file() else None
    if raw:
        for arm, digest in raw["endpoint_sha256"].items():
            evaluation = inputs["arms"][arm]["epochs"].get("682")
            if evaluation:
                require(digest == evaluation["checkpoint_sha256"], f"Checkpoint differs between eval and projection for {arm}")
    rows, equal_rows, paired, by_block, primary = summarize(inputs, raw, expected["M"])
    summary = {
        "completion": dict(trained=sum(row["trained_steps"] == 682 for row in rows),
                           fully_evaluated=sum(row["evaluation_steps"] == len(STEPS) - 1 for row in rows),
                           projected=sum(row["kappa_two"] is not None for row in rows)),
        "bootstrap": dict(draws=DRAWS, seed=SEED, strata=list(FAMILIES), unit="family",
                          rotation_scope="fixed study blocks", interval="paired percentile 95%"),
        "cohort": dict(primary=dict(rotations=[0, 2], order_seed=20261023, lr=3e-4),
                       sensitivity=dict(rotation=0, order_seed=20261023, lr=[1e-4, 1e-3])),
        "hypotheses": by_block,
        "primary_fixed_rotation_average": primary,
        "equal_fit_status_counts": dict(Counter(row["status"] for row in equal_rows)),
        "training_statuses": {arm: {key: row[key] for key in ("phase", "stage", "attempts", "trained_steps")}
                              for arm, row in inputs["arms"].items()},
        "exploratory_update_norm": norm_followup(rows),
        "previous_result_acceptance": prior_check(prior),
    }
    dest.mkdir(parents=True, exist_ok=True)
    csv_write(dest / "training_curves.csv", curves)
    csv_write(dest / "per_arm.csv", rows)
    csv_write(dest / "paired_contrasts.csv", paired)
    csv_write(dest / "equal_fit.csv", equal_rows)
    report.save(dest / "summary.json", summary)
    report.save(dest / "analysis_inputs.json.gz", dict(**inputs, m_anchors=expected["M"]))
    if raw:
        report.save(dest / "projection_stats.json.gz", raw)
    if __package__:
        from .lr_plots import draw
    else:
        from lr_plots import draw
    draw(dest, rows, equal_rows)
    write_markdown(dest / "README_zh.md", summary, rows, equal_rows)
    return summary


def main():
    base = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Persistent experiment run directory")
    parser.add_argument("--results", type=Path, default=base / "results/spectral_lr_control_20261227")
    parser.add_argument("--prior", type=Path,
                        default=base / "results/spectral_delta_kappa_20261227/raw/300m-adamw.json.gz")
    parser.add_argument("--check-prior", action="store_true")
    args = parser.parse_args()
    if args.check_prior:
        print(json.dumps(prior_check(args.prior), indent=2))
    else:
        result = render(args.root, args.results, args.prior)
        print(json.dumps(result["completion"], indent=2))


if __name__ == "__main__":
    main()
