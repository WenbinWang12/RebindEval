"""Audit formal GSM8K runs and report paired changes. Requires NumPy only."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np


ARMS = ("adamw", "muon")
EPOCHS = tuple(f"main_{epoch:02d}00" for epoch in range(1, 6))
STEPS = ("main_0000", "main_0020", *EPOCHS, "repeat_0100")
N_TEST = 1319
LABELS = {
    "delta_adamw": "AdamW, pass 5 minus pass 1",
    "delta_muon": "Muon, pass 5 minus pass 1",
    "D": "D · Muon minus AdamW, change across passes",
    "repeat_adamw": "AdamW, repeat minus fresh at step 100",
    "repeat_muon": "Muon, repeat minus fresh at step 100",
    "R": "R · Muon minus AdamW, repeat effect",
    "from_fork_adamw": "AdamW, repeat at step 100 minus step 20",
    "from_fork_muon": "Muon, repeat at step 100 minus step 20",
}


def read(path):
    return json.loads(path.read_bytes())


def panel(root, tag, n):
    summary = read(root / f"{tag}.json")
    if summary["n"] != n or not 0 <= summary["nll"] < math.inf:
        raise ValueError(f"Invalid {tag} panel in {root}")
    return summary


def test_scores(root, step, gold):
    tag = f"{step}_test"
    summary = panel(root, tag, N_TEST)
    path = root / f"{tag}.jsonl"
    rows = {}
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            key = r["id"]
            if key in rows or r["correct"] not in (0, 1) or not 0 <= r["nll"] < math.inf:
                raise ValueError(f"Invalid item {key} in {path}")
            rows[key] = r
    answers = {k: r["gold_answer"] for k, r in rows.items()}
    if not gold:
        gold.update(answers)
    if len(rows) != N_TEST or answers != gold:
        raise ValueError(f"Inconsistent test IDs or answers in {path}")
    for total, field in (("accuracy", "correct"), ("nll", "nll"), ("parse_failure_rate", "parse_failed"),
                         ("loose_accuracy", "loose_correct"), ("truncation_rate", "truncated")):
        if not math.isclose(summary[total], fmean(r[field] for r in rows.values()), abs_tol=1e-9):
            raise ValueError(f"Inconsistent {total} in {path}")
    return np.asarray([rows[k]["correct"] for k in sorted(gold)], dtype=np.int8), summary


def load_arm(root, gold):
    read(root / "COMPLETE.json")
    scores, tests, dev, train, first = {}, {}, {}, {}, {}
    for step in STEPS:
        scores[step], tests[step] = test_scores(root, step, gold)
        if step in ("main_0020", "main_0100", "repeat_0100"):
            first[step] = panel(root, f"{step}_first", 128)
        if step in EPOCHS:
            dev[step] = panel(root, f"{step}_dev", 1073)
            train[step] = panel(root, f"{step}_train", 640)
    best = min(EPOCHS, key=lambda t: (-dev[t]["accuracy"], dev[t]["nll"], t))
    metrics = dict(test=tests, dev=dev, train=train, first=first, dev_selected=best,
                   final_minus_dev_selected_pp=100 * float((scores[EPOCHS[-1]] - scores[best]).mean()))
    return scores, metrics


def changes(a, m):
    def contrast(end, start):
        x, y = a[end] - a[start], m[end] - m[start]
        return x, y, y - x

    return np.stack([*contrast("main_0500", "main_0100"),
                     *contrast("repeat_0100", "main_0100"),
                     *contrast("repeat_0100", "main_0020")[:2]])


def bootstrap(values, draws, seed):
    """One common resample of pairs and one of questions for each draw."""
    pairs, metrics, questions = values.shape
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, metrics))
    for start in range(0, draws, 64):
        n = min(64, draws - start)
        pair_indices = rng.integers(pairs, size=(n, pairs))
        question_indices = rng.integers(questions, size=(n, 1, questions))
        pair_means = values[pair_indices].mean(axis=1)
        samples[start:start+n] = np.take_along_axis(pair_means, question_indices, axis=2).mean(axis=2)
    means = 100 * values.mean(axis=(0, 2))
    limits = np.percentile(samples * 100, [2.5, 97.5], axis=0)
    return {k: dict(pp=float(means[i]), ci95_pp=limits[:, i].tolist()) for i, k in enumerate(LABELS)}


def summarize(root, pairs, draws, seed):
    gold, details, values = {}, {}, []
    rates, seeds = {}, set()
    for first in "ABCDE"[:pairs]:
        scores, metrics, configs = {}, {}, {}
        for arm in ARMS:
            folder = root / "runs" / f"formal_{first}_{arm}"
            cfg = configs[arm] = read(folder / "config.json")
            if (cfg["mode"] != "formal" or cfg["smoke"] or cfg["first"] != first or
                    cfg["optimizer"] != arm or cfg["lr"] != rates.setdefault(arm, cfg["lr"])):
                raise ValueError(f"Unexpected formal run or learning rate in {folder}")
            scores[arm], metrics[arm] = load_arm(folder, gold)
        for key in ("seed", "revision", "main_order_sha256", "repeat_order_sha256", "train_probe_ids",
                    "first_probe_ids", "batch", "main_steps", "fork_step", "repeat_end"):
            if configs["adamw"][key] != configs["muon"][key]:
                raise ValueError(f"Unpaired {key} in group {first}")
        if cfg["seed"] in seeds:
            raise ValueError(f"Repeated formal seed in group {first}")
        seeds.add(cfg["seed"])
        metrics["seed"] = cfg["seed"]
        metrics["same_gpu_type"] = configs["adamw"]["gpu"] == configs["muon"]["gpu"]
        v = changes(scores["adamw"], scores["muon"])
        values.append(v)
        metrics["changes_pp"] = dict(zip(LABELS, (100 * v.mean(axis=1)).tolist()))
        details[first] = metrics
    estimates = bootstrap(np.stack(values), draws, seed)
    result = dict(pairs=pairs, test_questions=len(gold), draws=draws, bootstrap_seed=seed, learning_rates=rates,
                  estimates=estimates, by_first_group=details)
    if (root / "search.json").exists():
        search = read(root / "search.json")
        if search["selected"] != rates or read(root / "selected.json") != rates:
            raise ValueError("Formal learning rates disagree with the frozen training sweep")
        for arm in ARMS:
            grid = search["grid"][arm]
            best = min(grid, key=lambda x: (x["train_loss_last10_mean"], x["lr"]))
            tested = [x["lr"] for x in grid]
            if best["lr"] != rates[arm] or not min(tested) < best["lr"] < max(tested):
                raise ValueError(f"Expected an interior training-loss minimum for {arm}")
        result["search"] = search
    return result


def markdown(result):
    pairs, draws = result["pairs"], result["draws"]
    details = result["by_first_group"]
    note = "Preliminary results. " if pairs < 5 else ""
    lines = ["# Five passes over GSM8K", "",
             f"{note}{pairs} paired training seeds and {N_TEST:,} shared test questions. "
             "Accuracy uses the final numeric answer. Unparsed answers count as errors.", "",
             f"Peak learning rates were {result['learning_rates']['adamw']:g} for AdamW "
             f"and {result['learning_rates']['muon']:g} for Muon.", ""]
    if "search" in result:
        lines += ["## Learning rate selection", "",
                  "Each optimizer minimizes the mean training loss over updates 491–500 of a separate "
                  "tuning run. Ties favor the lower rate. Development and test scores have no role in selection.",
                  "", "| Optimizer | Peak LR | Mean training loss | Selected |", "|:--|--:|--:|:--|"]
        for arm, label in zip(ARMS, ("AdamW", "Muon")):
            for row in result["search"]["grid"][arm]:
                mark = "Yes" if row["lr"] == result["learning_rates"][arm] else ""
                lines.append(f"| {label} | {row['lr']:g} | {row['train_loss_last10_mean']:.8g} | {mark} |")
        lines.append("")
    lines += ["## Changes in test accuracy", "",
             "| Comparison | Change (pp) | 95% interval (pp) |", "|:--|--:|--:|"]
    for key, label in LABELS.items():
        estimate = result["estimates"][key]
        lo, hi = estimate["ci95_pp"]
        lines.append(f"| {label} | {estimate['pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["", f"The {draws:,} paired bootstrap draws resample training seeds and question IDs "
              "independently. Each draw uses the same indices across optimizers, checkpoints and branches. "
              "Intervals condition on the selected learning rates. Few seeds limit precision.", "",
              "A negative D can also arise when both models improve. Check each optimizer’s absolute change "
              "alongside its training loss. R compares repeating the first group with seeing four new groups "
              "after step 20. The final two rows measure change from that shared point.", "",
              "## Training and evaluation by pass", "",
              "| Optimizer | Pass | Train NLL | Dev NLL | Test NLL | Test accuracy (%) | Parse failures (%) | Truncated (%) |",
              "|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for arm, label in zip(ARMS, ("AdamW", "Muon")):
        for epoch, step in enumerate(EPOCHS, 1):
            def avg(panel_name, field):
                return fmean(row[arm][panel_name][step][field] for row in details.values())
            nll = " | ".join(f"{avg(p, 'nll'):.5g}" for p in ("train", "dev", "test"))
            rates = " | ".join(f"{avg('test', f)*100:.2f}" for f in ("accuracy", "parse_failure_rate", "truncation_rate"))
            lines.append(f"| {label} | {epoch} | {nll} | {rates} |")
    lines += ["", "## Step 20 and the two paths to step 100", "",
              "| Optimizer | Step | Test accuracy (%) | First-group NLL |",
              "|:--|:--|--:|--:|"]
    for arm, label in zip(ARMS, ("AdamW", "Muon")):
        for step, desc in (("main_0020", "20"), ("main_0100", "100 fresh"), ("repeat_0100", "100 repeat")):
            acc = fmean(row[arm]["test"][step]["accuracy"] for row in details.values())
            nll = fmean(row[arm]["first"][step]["nll"] for row in details.values())
            lines.append(f"| {label} | {desc} | {acc*100:.2f} | {nll:.5g} |")
    lines += ["", "## Paired changes by first training group", "",
              "| Group | AdamW Δ (pp) | Muon Δ (pp) | D (pp) | R (pp) | Best dev pass (AdamW / Muon) |",
              "|:--|--:|--:|--:|--:|:--|"]
    for first, row in details.items():
        changes_pp = " | ".join(f"{row['changes_pp'][k]:+.2f}" for k in ("delta_adamw", "delta_muon", "D", "R"))
        best = " / ".join(str(EPOCHS.index(row[a]["dev_selected"]) + 1) for a in ARMS)
        lines.append(f"| {first} | {changes_pp} | {best} |")
    mismatch = [k for k, x in details.items() if not x["same_gpu_type"]]
    if mismatch:
        lines += ["", "GPU types differed between arms for groups " + ", ".join(mismatch) + "."]
    lines += ["", "The retrospective best dev pass maximizes accuracy across passes 1–5, breaking ties by lower dev NLL "
              "and then earlier pass. [Per-run results](report.json) include test changes from the selected pass.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pairs", type=int, choices=(3, 5), default=5)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    result = summarize(args.root, args.pairs, args.draws, args.seed)
    for name, body in [("report.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                       ("report.md", markdown(result))]:
        dest = args.root / name
        tmp = dest.with_suffix(dest.suffix + ".partial")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(dest)
        print(dest)
