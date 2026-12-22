"""Audit matched GSM8K runs and compare test accuracy at fixed fit and compute."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .matched_plan import ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS, cost_bracket, fit_bracket
    from .report import N_TEST, panel, read, test_scores
else:
    from matched_plan import ANCHORS, ARMS, MICRO, RATES, REVISION, SEED, TARGETS, cost_bracket, fit_bracket
    from report import N_TEST, panel, read, test_scores


GROUPS = "ABCDE"
DRAWS = 10_000
BOOTSTRAP_SEED = 20261222


def paired_estimate(scores):
    """Resample seeds and questions independently, with common indices across arms."""
    if not scores:
        return None
    values = np.stack(scores)  # pair, arm, question
    n = len(scores)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((DRAWS, 2))
    for start in range(0, DRAWS, 64):
        size = min(64, DRAWS - start)
        pairs = rng.integers(n, size=(size, n))
        items = rng.integers(N_TEST, size=(size, 1, N_TEST))
        means = values[pairs].mean(axis=1)
        samples[start:start+size] = np.take_along_axis(means, items, axis=2).mean(axis=2)
    point = values.mean(axis=(0, 2)) * 100
    ci = np.percentile(samples * 100, [2.5, 97.5], axis=0)
    result = {arm: dict(accuracy_pct=float(point[i]), ci95_pct=ci[:, i].tolist())
              for i, arm in enumerate(ARMS)}
    delta = 100 * (samples[:, 1] - samples[:, 0])
    result.update(muon_minus_adamw_pp=float(point[1] - point[0]),
                  ci95_pp=np.percentile(delta, [2.5, 97.5]).tolist())
    return result


class Run:
    def __init__(self, root, group, arm, seed):
        self.folder = folder = root / "runs" / f"matched_{group}_{arm}"
        self.cfg = cfg = read(folder / "config.json")
        done = read(folder / "COMPLETE.json")
        expected = dict(optimizer=arm, first=group, seed=seed, lr=RATES[arm], smoke=False)
        if (done["steps"] != 500 or (folder / "FAILED.json").exists()
                or any(row[k] != v for row in (cfg, done) for k, v in expected.items())):
            raise ValueError(f"Unexpected run identity or completion in {folder}")
        if (len(cfg["train_probe_ids"]) != 640 or len(set(cfg["train_probe_ids"])) != 640
                or not all(cfg[k] for k in ("gpu", "main_order_sha256", "code_sha256"))
                or cfg["revision"] != REVISION or cfg["microbatch"] != MICRO):
            raise ValueError(f"Invalid protocol in {folder}")
        self.costs = read(folder / "budget.json")["cumulative"]
        for key in ARMS:
            curve = self.costs[key]
            if (len(curve) != 501 or curve[0] != 0 or any(type(x) is not int for x in curve)
                    or any(a >= b for a, b in zip(curve, curve[1:]))):
                raise ValueError(f"Invalid {key} FLOPs curve in {folder}")
        self.cost = self.costs[arm]
        self.batches = []
        with (folder / "metrics.jsonl").open(encoding="utf-8") as fp:
            for step, line in enumerate(fp, 1):
                row = json.loads(line)
                if (step > 500 or row["step"] != step or row["branch"] != "main" or not row["order_sha256"]
                        or type(row["flops"]) is not int or row["flops"] != self.cost[step]
                        or not 0 <= row["train_loss"] < math.inf or row["target_tokens"] <= 0
                        or row["microbatch"] != cfg["microbatch"]):
                    raise ValueError(f"Invalid training update {step} in {folder}")
                self.batches.append((row["order_sha256"], row["target_tokens"]))
        if len(self.batches) != 500:
            raise ValueError(f"Incomplete training trajectory in {folder}")
        self.probes = {s: panel(folder, f"main_{s:04d}_train", 640)["nll"] for s in range(0, 501, 10)}
        self.tests = {}

    def endpoint(self, step, gold, budget):
        if step not in self.tests:
            self.tests[step] = test_scores(self.folder, f"main_{step:04d}", gold)
        vector, summary = self.tests[step]
        cost = self.cost[step]
        raw = dict(step=step, before_first_pass=step < 100, flops=cost,
                   train_nll=self.probes.get(step), test=summary,
                   accuracy_pct=100 * summary["accuracy"])
        if budget is not None:
            raw.update(budget_error_flops=cost - budget, budget_error_pct=100 * (cost - budget) / budget)
        return raw, vector

    def match(self, bracket, gold, budget):
        left, right, alpha = bracket
        lo, x = self.endpoint(left, gold, budget)
        hi, y = self.endpoint(right, gold, budget)
        estimate = (1 - alpha) * x + alpha * y
        step = left + alpha * (right - left)
        detail = dict(left=lo, right=hi, alpha=alpha, effective_step=step,
                      before_first_pass=step < 100, interpolated_accuracy_pct=100 * float(estimate.mean()))
        return detail, x, estimate


def audit(root):
    pairs = {}
    reference = None
    protocol = read(root / "protocol.json") if (root / "protocol.json").exists() else None
    for i, group in enumerate(GROUPS):
        pair = pairs[group] = {arm: Run(root, group, arm, SEED + i) for arm in ARMS}
        a, m = pair["adamw"], pair["muon"]
        if (a.batches != m.batches or a.costs != m.costs or a.cfg["gpu"] != m.cfg["gpu"]
                or a.cfg["main_order_sha256"] != m.cfg["main_order_sha256"]):
            raise ValueError(f"Unpaired GPU, FLOPs or training schedule in group {group}")
        for run in pair.values():
            if protocol is not None and protocol["code"] != run.cfg["code_sha256"]:
                raise ValueError(f"Code hashes disagree with protocol in {run.folder}")
            reference = reference or run.cfg
            for key in ("revision", "code_sha256", "train_probe_ids", "microbatch", "batch",
                        "warmup", "schedule_steps", "aux_lr", "main_steps", "eval_batch_size"):
                if reference.get(key) != run.cfg.get(key):
                    raise ValueError(f"Inconsistent {key} in {run.folder}")
    return pairs


def compare(pairs, gold, kind, level):
    details, valid, measured, interpolated = {}, [], [], []
    counts = dict.fromkeys(ARMS, 0)
    for group, pair in pairs.items():
        cfg = pair["adamw"].cfg
        row = details[group] = dict(seed=cfg["seed"], gpu=cfg["gpu"])
        budget = None
        if kind == "equal_flops":
            budget = row["budget_flops"] = pair["adamw"].cost[level]
        vectors = {}
        for arm, run in pair.items():
            if kind == "equal_nll":
                bracket = fit_bracket(run.probes, level)
            elif kind == "equal_flops":
                bracket = cost_bracket(run.cost, budget)
            else:
                bracket = (level, level, 0.)
            if bracket is None:
                row[arm] = None
                continue
            counts[arm] += 1
            row[arm], direct, estimate = run.match(bracket, gold, budget)
            vectors[arm] = direct, estimate
        if len(vectors) == 2:
            valid.append(group)
            for k, label, samples in ((0, "measured", measured), (1, "interpolated", interpolated)):
                if (k == 0 and kind == "equal_nll") or (k == 1 and kind == "equal_steps"):
                    continue
                a, m = [vectors[arm][k] for arm in ARMS]
                samples.append((a, m))
                row[label + "_delta_pp"] = 100 * float((m - a).mean())
    result = dict(level=level, n_pairs=len(valid), groups=valid, coverage=counts, by_first_group=details)
    if kind != "equal_nll":
        result["measured"] = paired_estimate(measured)
    if kind != "equal_steps":
        result["interpolated"] = paired_estimate(interpolated)
    return result


def summarize(root):
    pairs, gold = audit(root), {}
    result = dict(pairs=len(pairs), learning_rates=RATES, test_questions=N_TEST,
                  draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED)
    for kind, levels in (("equal_nll", TARGETS), ("equal_flops", ANCHORS), ("equal_steps", ANCHORS)):
        result[kind] = [compare(pairs, gold, kind, level) for level in levels]
    return result


def cells(stats):
    if stats is None:
        return "— | — | —"
    def estimate(point, ci):
        return f"{point:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    values = [estimate(stats[a]["accuracy_pct"], stats[a]["ci95_pct"]) for a in ARMS]
    return " | ".join(values + [estimate(stats["muon_minus_adamw_pp"], stats["ci95_pp"])])


def endpoints(match, flops):
    if match is None:
        return "Unreached"
    def fmt(point):
        x = f'{point["budget_error_pct"]:+.3f}%' if flops else f'{point["train_nll"]:.5g}'
        flag = r"\*" if point["before_first_pass"] else ""
        return f'{point["step"]}{flag}, {x}, {point["accuracy_pct"]:.2f}%'
    text = fmt(match["left"])
    if match["left"]["step"] != match["right"]["step"]:
        text += " → " + fmt(match["right"])
    return text + f' (s = {match["effective_step"]:.2f})'


def markdown(result):
    header = "AdamW (%) | Muon (%) | Muon − AdamW (pp)"
    lines = ["# Matched GSM8K test accuracy", "",
             f"Five paired seeds, {N_TEST:,} questions. Peak learning rates are {RATES['adamw']:g} "
             f"for AdamW and {RATES['muon']:g} for Muon. Brackets show 95% percentile intervals from "
             f"{DRAWS:,} bootstrap draws. Each draw resamples seeds and questions independently, "
             "using shared indices for both arms and both endpoints. Intervals condition on the observed "
             "matching points. Few seeds limit precision.", "",
             "## Matched training NLL", "",
             "For each seed, interpolate test accuracy at the first downward crossing in log NLL on "
             "the fixed 640-question training probe. Only pairs reaching the target in both arms enter "
             "the averages. Unreached targets are never extrapolated.", "",
             f"| Target | Reached (AdamW / Muon) | Pairs | {header} |", "|---:|---:|---:|---:|---:|---:|"]
    for r in result["equal_nll"]:
        c = r["coverage"]
        lines.append(f'| {r["level"]:g} | {c["adamw"]} / {c["muon"]} | {r["n_pairs"]}/5 | '
                     f'{cells(r["interpolated"])} |')
    lines += ["", "## Matched training FLOPs", "",
              "Each seed uses the cumulative AdamW cost at the indicated step. Measured accuracy uses "
              "the last whole update within budget. Linear interpolation in cumulative FLOPs estimates "
              "accuracy at the exact budget. These are analytical training costs including optimizer "
              "updates and excluding evaluation.", "",
              f"| AdamW step | Mean budget (PFLOPs) | Measured {header} | Interpolated {header} |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["equal_flops"]:
        mean_budget = sum(row["budget_flops"] for row in r["by_first_group"].values()) / result["pairs"]
        lines.append(f'| {r["level"]} | {mean_budget / 1e15:.2f} | {cells(r["measured"])} | '
                     f'{cells(r["interpolated"])} |')
    lines += ["", "## Same-step reference", "", f"| Step | {header} |", "|---:|---:|---:|---:|"]
    for r in result["equal_steps"]:
        lines.append(f'| {r["level"]} | {cells(r["measured"])} |')
    lines += ["", "## Measured endpoints by seed", "",
              "Each endpoint lists update, training NLL or signed budget error, and test accuracy. "
              "An asterisk marks updates before step 100, when the model has yet to see all training "
              "questions. The interpolated step is shown as s. [Full results](report.json) include "
              "the raw FLOPs, interpolation weights and seed-level contrasts.", ""]
    for kind, label in (("equal_nll", "NLL"), ("equal_flops", "AdamW step")):
        lines += [f"| Seed | {label} | AdamW | Muon |", "|---:|---:|---|---|"]
        for r in result[kind]:
            for row in r["by_first_group"].values():
                data = " | ".join(endpoints(row[a], kind == "equal_flops") for a in ARMS)
                lines.append(f'| {row["seed"]} | {r["level"]:g} | {data} |')
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = summarize(root)
    for name, body in (("report.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                       ("report.md", markdown(result))):
        dest = root / name
        tmp = dest.with_suffix(dest.suffix + ".partial")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(dest)
        print(dest)
