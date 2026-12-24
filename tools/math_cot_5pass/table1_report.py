"""Audit the Table 1 GSM8K runs and report pass- and compute-matched results."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import fmean, stdev

if __package__:
    from . import mathdata
    from .matched_plan import cost_bracket
    from .report import panel, read, test_scores
else:
    import mathdata
    from matched_plan import cost_bracket
    from report import panel, read, test_scores


SIZES = ("130m", "300m", "520m", "1.2b")
ARMS = ("adamw", "muon")
NAMES = {"adamw": "AdamW", "muon": "Muon"}
SEEDS = tuple(range(20261223, 20261228))
STEPS = tuple(range(0, 501, 100))
NLL = ("train_nll", "train_probe_nll", "dev_nll")
HELD_OUT = ("dev_accuracy", "test_accuracy")
RATES = HELD_OUT + tuple(f"{s}_{k}_rate" for s in ("dev", "test") for k in ("parse_failure", "truncation"))
MEASURES = NLL + RATES
COMPUTE_MEASURES = ("dev_nll",) + RATES
PAIR_KEYS = ("repo", "revision", "sha256", "main_order_sha256", "train_probe_ids", "first", "partition",
             "microbatch", "batch", "main_steps", "schedule_steps", "warmup", "aux_lr", "clip",
             "weight_decay", "eval_batch_size", "code_sha256", "data_sha256", "torch", "transformers",
             "fp32_matmul", "autocast", "aux_optimizer", "gpu")


def atomic_text(path, contents):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def optional(path):
    return read(path) if path.is_file() else {}


def gold_answers(root):
    gold = {key: {} for key in ("train", "dev", "test")}
    groups = {name: [] for name in "ABCDE"}
    split = list(csv.DictReader(mathdata.verified(mathdata.HERE / "gsm8k_split.csv").decode().splitlines()))
    for name in ("train", "test"):
        raw = mathdata.verified(root / "data" / f"{name}.jsonl")
        for i, line in enumerate(raw.splitlines()):
            original = json.loads(line)
            group = split[i]["split"] if name == "train" else "test"
            key = f"{name}-{i}"
            if group in groups:
                groups[group].append(key)
            dest = "train" if group in groups else group
            gold[dest][key] = mathdata.fields(original)[1].split("####")[-1].strip()
    gold["train_probe"] = {key: gold["train"][key] for group, ids in groups.items()
                           for key in random.Random(f"gsm8k:probe:{group}").sample(ids, 128)}
    return gold


def audit_panel(folder, tag, gold, generate):
    summary = panel(folder, tag, len(gold))
    fields = {"nll": "nll"}
    if generate:
        fields.update(accuracy="correct", loose_accuracy="loose_correct",
                      parse_failure_rate="parse_failed", truncation_rate="truncated")
        if summary["max_new_tokens"] != 512:
            raise ValueError(f"Unexpected generation limit in {tag}")
    observed = set()
    values = {key: [] for key in fields}
    with (folder / f"{tag}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if (key in observed or gold[key] != row["gold_answer"] or row["gold_tokens"] <= 0
                    or not 0 <= row["nll"] < math.inf):
                raise ValueError(f"Invalid item {key} in {tag}")
            observed.add(key)
            for metric, value in fields.items():
                if value != "nll" and row[value] not in (0, 1):
                    raise ValueError(f"Invalid {value} in {tag} for {key}")
                values[metric].append(row[value])
    if len(observed) != len(gold):
        raise ValueError(f"Incomplete panel {tag}")
    for metric, items in values.items():
        if not math.isclose(fmean(items), summary[metric], abs_tol=1e-9):
            raise ValueError(f"Inconsistent {metric} in {tag}")
    return summary


def evaluated(folder, step, gold, done, include_training):
    prefix = f"main_{step:04d}"
    _, test = test_scores(folder, prefix, gold["test"])
    if test["max_new_tokens"] != 512:
        raise ValueError(f"Unexpected generation limit in {prefix}_test")
    dev = audit_panel(folder, f"{prefix}_dev", gold["dev"], generate=True)
    summaries = {"test": test, "dev": dev}
    if include_training:
        for name in ("train", "train_probe"):
            summaries[name] = audit_panel(folder, f"{prefix}_{name}", gold[name], generate=False)
    for name, summary in summaries.items():
        if done["evaluations"][f"{prefix}_{name}"] != summary:
            raise ValueError(f"Completion record disagrees with {prefix}_{name}")
    metrics = {"dev_nll": dev["nll"]}
    if include_training:
        for name in ("train", "train_probe"):
            metrics[f"{name}_nll"] = summaries[name]["nll"]
    for name, summary in (("dev", dev), ("test", test)):
        for field in ("accuracy", "parse_failure_rate", "truncation_rate"):
            metrics[f"{name}_{field}"] = summary[field]
    return metrics


def verify_run(folder, model, selected, size, source, arm, seed, gold):
    cfg, done = (read(folder / name) for name in ("config.json", "COMPLETE.json"))
    expected = dict(size=size, pretrain=source, optimizer=arm, seed=seed, mode="formal",
                    repo=model["repo"], revision=model["revision"], sha256=model["sha256"],
                    lr=selected["lr"], batch=64, main_steps=500, first="ABCDE"[SEEDS.index(seed)])
    if (model["status"] != "verified" or selected["status"] != "locked" or done["steps"] != 500
            or any(cfg[key] != val for key, val in expected.items()) or "H100" not in cfg["gpu"]
            or "H100" not in done["eval_gpu"] or cfg["aux_optimizer"] != "AdamW"
            or cfg["primary_optimizer"] != {"adamw": "AdamW", "muon": "MuonLM"}[arm]):
        raise ValueError("Unexpected run identity, GPU, learning rate or completion")
    if cfg["train_probe_ids"] != list(gold["train_probe"]):
        raise ValueError("Run training probe differs from the fixed 640 questions")
    budget = read(folder / "budget.json")
    costs = budget["cumulative"][arm]
    adamw_costs = budget["cumulative"]["adamw"]
    if budget["anchors"] != list(STEPS):
        raise ValueError("Unexpected FLOPs reference anchors")
    caps = [adamw_costs[step] for step in STEPS]
    brackets = [cost_bracket(costs, cap) for cap in caps]
    plan = sorted(set(STEPS).union(x for lo, hi, _ in brackets for x in (lo, hi)))
    if (len(costs) != 501 or len(adamw_costs) != 501 or budget["caps"] != caps
            or budget["brackets"] != [list(x) for x in brackets]
            or budget["planned_eval_steps"] != plan):
        raise ValueError("Invalid cumulative FLOPs plan")
    if any(step not in done["checkpoints"] for step in map(str, plan)):
        raise ValueError("Missing requested checkpoint receipt")
    losses, batch_ids = [], []
    with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
        for step, line in enumerate(stream, 1):
            row = json.loads(line)
            if (step > 500 or row["step"] != step or not 0 <= row["train_loss"] < math.inf
                    or row["target_tokens"] < 64 or not row["order_sha256"]
                    or row["microbatch"] != cfg["microbatch"] or row["cumulative_flops"] != costs[step]):
                raise ValueError(f"Invalid training metrics for update {step}")
            losses.append(row["train_loss"])
            batch_ids.append((row["order_sha256"], row["target_tokens"]))
    if len(losses) != 500:
        raise ValueError("Expected 500 updates in metrics.jsonl")
    measured = {step: evaluated(folder, step, gold, done, step in STEPS) for step in plan}
    passes = []
    for i, step in enumerate(STEPS):
        pass_loss = fmean(losses[step-100:step]) if i else None
        passes.append(dict(step=step, online_train_nll=pass_loss, cumulative_flops=costs[step],
                           **measured[step]))
    matched = []
    for anchor, cap, (lo, hi, weight) in zip(budget["anchors"], caps, brackets, strict=True):
        points = [dict(step=s, cumulative_flops=costs[s], budget_error_flops=costs[s] - cap,
                       **{k: measured[s][k] for k in COMPUTE_MEASURES}) for s in (lo, hi)]
        estimate = {k: (1 - weight) * points[0][k] + weight * points[1][k] for k in COMPUTE_MEASURES}
        matched.append(dict(adamw_step=anchor, budget_flops=cap, left=points[0], right=points[1],
                            weight=weight, interpolated=estimate))
    return dict(config=cfg, passes=passes, equal_flops=matched,
                eval_gpu=done["eval_gpu"], eval_devices=done["eval_devices"]), (batch_ids, budget["cumulative"])


def change(x, y, keys):
    return {key: y[key] - x[key] for key in keys}


def overfitting(passes):
    comparisons = [(a, a + 1) for a in range(1, 5)] + [(1, 5)]
    rows = []
    for before, after in comparisons:
        delta = change(passes[before], passes[after], MEASURES)
        direction = dict(dev_nll=delta["dev_nll"] > 0, dev_accuracy=delta["dev_accuracy"] < 0,
                         test_accuracy=delta["test_accuracy"] < 0)
        flags = {key: delta["train_nll"] < 0 and worsened for key, worsened in direction.items()}
        rows.append(dict(from_pass=before, to_pass=after, delta=delta, flags=flags,
                         any_held_out=any(flags.values())))
    return rows


def compare_pair(a, m):
    for key in PAIR_KEYS:
        if a["config"][key] != m["config"][key]:
            raise ValueError(f"Paired configuration differs in {key}")
    passes = [change(x, y, MEASURES) for x, y in zip(a["passes"], m["passes"], strict=True)]
    budget = []
    for x, y in zip(a["equal_flops"], m["equal_flops"], strict=True):
        compare = x["adamw_step"], x["budget_flops"]
        if compare != (y["adamw_step"], y["budget_flops"]):
            raise ValueError("Unequal paired FLOPs reference")
        budget.append(dict(adamw_step=compare[0], budget_flops=compare[1],
                           measured=change(x["left"], y["left"], COMPUTE_MEASURES),
                           interpolated=change(x["interpolated"], y["interpolated"], COMPUTE_MEASURES)))
    return dict(muon_minus_adamw=passes, pass_5_minus_1_difference=change(passes[1], passes[5], MEASURES),
                equal_flops=budget)


def stats(rows, keys):
    return {key: dict(mean=fmean(xs), sd=stdev(xs) if len(xs) > 1 else None, n=len(xs))
            for key in keys if (xs := [r[key] for r in rows if r.get(key) is not None])}


def summarize(root):
    selected = optional(root / "selected.json").get("arms", {})
    protocol = optional(root / "protocol.json")
    for key, expected in (("sizes", SIZES), ("pretraining_sources", ARMS), ("optimizers", ARMS),
                          ("seeds", SEEDS), ("steps", STEPS)):
        if key in protocol and tuple(protocol[key]) != expected:
            raise ValueError(f"Unexpected {key} in protocol.json")
    models = {(m["size"], m["pretrain"]): m for m in optional(root / "model_manifest.json").get("models", [])}
    gold, strata = None, []
    for source in ARMS:
        for size in SIZES:
            group = dict(pretraining_source=source, size=size, arms={}, paired_seeds={}, pairing_errors={})
            strata.append(group)
            model = models.get((size, source), {})
            group["model"] = {k: model[k] for k in ("repo", "revision", "sha256", "status") if k in model}
            registries = {arm: {} for arm in ARMS}
            for arm in ARMS:
                arm_id = f"{size}_{source}_{arm}"
                outcome = group["arms"][arm] = dict(calibration=selected.get(arm_id, {}), seeds={})
                for seed in SEEDS:
                    path = root / "runs" / f"{arm_id}_{seed}"
                    entry = outcome["seeds"][str(seed)] = dict(path=str(path.relative_to(root)))
                    failure = next((path / name for name in ("FAILED.json", "EVAL_FAILED.json")
                                    if (path / name).is_file()), None)
                    if failure:
                        entry.update(status="failed", failure=read(failure))
                    elif (path / "COMPLETE.json").is_file():
                        try:
                            gold = gold if gold is not None else gold_answers(root)
                            run, signature = verify_run(path, model, outcome["calibration"], size, source,
                                                        arm, seed, gold)
                            entry.update(run, status="complete", overfitting=overfitting(run["passes"]))
                            registries[arm][seed] = signature
                        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                            entry.update(status="invalid", error=str(error))
                    elif (path / "TRAINED.json").is_file():
                        entry["status"] = "trained"
                    elif path.is_dir():
                        entry["status"] = "incomplete"
                    else:
                        entry["status"] = "pending"
                valid = [e for e in outcome["seeds"].values() if e["status"] == "complete"]
                outcome["complete_seeds"] = len(valid)
                outcome["pass_summary"] = [stats([e["passes"][i] for e in valid], (*MEASURES, "online_train_nll"))
                                           for i in range(len(STEPS))]
            for seed in sorted(set(registries["adamw"]) & set(registries["muon"])):
                a, m = [group["arms"][arm]["seeds"][str(seed)] for arm in ARMS]
                try:
                    if registries["adamw"][seed] != registries["muon"][seed]:
                        raise ValueError("Paired per-batch order, tokens or FLOPs curves differ")
                    group["paired_seeds"][str(seed)] = compare_pair(a, m)
                except (KeyError, ValueError) as error:
                    group["pairing_errors"][str(seed)] = str(error)
            pairs = list(group["paired_seeds"].values())
            group["paired_pass_summary"] = [stats([r["muon_minus_adamw"][i] for r in pairs], MEASURES)
                                            for i in range(len(STEPS))]
            group["paired_pass_5_minus_1"] = stats([r["pass_5_minus_1_difference"] for r in pairs], MEASURES)
            group["paired_equal_flops"] = [dict(adamw_step=s, **{
                kind: stats([m[kind] for r in pairs for m in r["equal_flops"] if m["adamw_step"] == s],
                            COMPUTE_MEASURES) for kind in ("measured", "interpolated")}) for s in STEPS[1:]]
    records = [outcome for group in strata for outcome in group["arms"].values()]
    arms = sum(r["complete_seeds"] == len(SEEDS) for r in records)
    runs = sum(r["complete_seeds"] for r in records)
    pairs = sum(len(g["paired_seeds"]) for g in strata)
    return dict(status="complete" if runs == 80 and pairs == 40 else "incomplete", complete_arms=arms,
                complete_runs=runs, complete_pairs=pairs, strata=strata)


def value(x, percent=False, signed=False):
    if x is None:
        return "—"
    return f"{100 * x:{'+' if signed else ''}.2f}" if percent else f"{x:{'+' if signed else ''}.5g}"


def average(summary, key, signed=False):
    return value(summary.get(key, {}).get("mean"), percent=key in RATES, signed=signed)


def markdown(result):
    lines = ["# Table 1 · Five passes over GSM8K", "",
             f"Completed {result['complete_arms']}/16 optimizer arms, {result['complete_runs']}/80 seed runs "
             f"and {result['complete_pairs']}/40 audited pairs.", "",
             "Training NLL is the mean per-question NLL on all 6,400 training examples at each checkpoint. "
             "The fixed probe uses 640 training examples. Online training NLL averages the 100 update losses "
             "within each pass and is available from pass 1. The test split contains the 1,319 official problems. "
             "Accuracy uses the strict final numeric answer and counts unparsed answers as errors.", "",
             "Learning rates are selected using the mean training loss at updates 491–500, with ties resolved "
             "in favor of the smaller rate. The run records retain the grid, calibration scores and locked rates.", ""]
    for source in ARMS:
        groups = [g for g in result["strata"] if g["pretraining_source"] == source]
        lines += [f"## {NAMES[source]} pretraining source", "",
                  "| Size | Fine-tuning | Calibration | Peak LR | Audited seeds | Seed status |",
                  "|:--|:--|:--|--:|--:|:--|"]
        for g in groups:
            for arm, outcome in g["arms"].items():
                calibration = outcome["calibration"]
                status = ", ".join(f"{s} {r['status']}" for s, r in outcome["seeds"].items())
                lines.append(f"| {g['size']} | {NAMES[arm]} | {calibration.get('status', 'pending')} | "
                             f"{value(calibration.get('lr'))} | {outcome['complete_seeds']}/5 | {status} |")
        if not any(o["complete_seeds"] for g in groups for o in g["arms"].values()):
            lines += [""]
            continue
        lines += ["", "### Pass results", "",
                  "Means use the audited seeds for each arm. The seed-level values and dev/test parse failure "
                  "and truncation rates are in `report.json`.", "",
                  "| Size | Fine-tuning | Pass | Train NLL | Train probe NLL | Online train NLL | Dev NLL | Dev accuracy (%) | Test accuracy (%) |",
                  "|:--|:--|--:|--:|--:|--:|--:|--:|--:|"]
        for g in groups:
            for arm, outcome in g["arms"].items():
                if not outcome["complete_seeds"]:
                    continue
                for i, summary in enumerate(outcome["pass_summary"]):
                    data = " | ".join(average(summary, k) for k in
                                      (*NLL[:2], "online_train_nll", NLL[2], *HELD_OUT))
                    lines.append(f"| {g['size']} | {NAMES[arm]} | {i} | {data} |")
        lines += ["", "### Paired differences", "",
                  "Values are Muon minus AdamW within seed. Δ across passes is the paired difference in the "
                  "pass 5 minus pass 1 change.", "",
                  "| Size | Pass | Pairs | Train NLL | Train probe NLL | Dev NLL | Dev accuracy (pp) | Test accuracy (pp) |",
                  "|:--|:--|--:|--:|--:|--:|--:|--:|"]
        for g in groups:
            count = len(g["paired_seeds"])
            if not count:
                continue
            for name, summary in [*enumerate(g["paired_pass_summary"]), ("Δ across passes", g["paired_pass_5_minus_1"])]:
                data = " | ".join(average(summary, k, signed=True) for k in (*NLL, *HELD_OUT))
                lines.append(f"| {g['size']} | {name} | {count} | {data} |")
        lines += ["", "### Overfitting from pass 1 to pass 5", "",
                  "An indicator counts a seed only when training NLL falls and the stated held-out metric "
                  "worsens. The JSON includes individual changes for all adjacent post-first-pass comparisons.", "",
                  "| Size | Fine-tuning | Seeds | Train Δ NLL | Dev Δ NLL | Dev Δ accuracy (pp) | Test Δ accuracy (pp) | Dev NLL worsens | Dev accuracy worsens | Test accuracy worsens |",
                  "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for g in groups:
            for arm, outcome in g["arms"].items():
                diagnostics = [e["overfitting"][-1] for e in outcome["seeds"].values() if e["status"] == "complete"]
                if not diagnostics:
                    continue
                fields = ("train_nll", "dev_nll", *HELD_OUT)
                means = stats([d["delta"] for d in diagnostics], fields)
                delta = " | ".join(average(means, k, signed=True) for k in fields)
                flags = " | ".join(str(sum(d["flags"][k] for d in diagnostics)) for k in ("dev_nll", *HELD_OUT))
                lines.append(f"| {g['size']} | {NAMES[arm]} | {len(diagnostics)} | {delta} | {flags} |")
        lines += ["", "### Equal cumulative training FLOPs", "",
                  "Each seed uses AdamW's cumulative cost at the indicated pass. The measured contrast uses "
                  "the last update within that budget. Interpolated contrasts use the adjacent measured "
                  "updates and their cumulative FLOPs. Costs include optimizer arithmetic and exclude evaluation.", "",
                  "| Size | AdamW pass | Pairs | Measured test difference (pp) | Interpolated test difference (pp) | Interpolated dev difference (pp) |",
                  "|:--|--:|--:|--:|--:|--:|"]
        for g in groups:
            count = len(g["paired_seeds"])
            if not count:
                continue
            for row in g["paired_equal_flops"]:
                if not row["interpolated"]:
                    continue
                data = " | ".join(average(row[kind], metric, signed=True) for kind, metric in
                                  (("measured", "test_accuracy"), ("interpolated", "test_accuracy"),
                                   ("interpolated", "dev_accuracy")))
                lines.append(f"| {g['size']} | {row['adamw_step'] // 100} | {count} | {data} |")
        links = [f"[{g['size']} curves]({g['plot']})" for g in groups if g.get("plot")]
        lines += ["", " · ".join(links), ""]
    failures = []
    for group in result["strata"]:
        for arm, outcome in group["arms"].items():
            for seed, entry in outcome["seeds"].items():
                details = entry.get("error") or entry.get("failure")
                if details:
                    failures.append(f"- {entry['path']} · {entry['status']} · `{details}`")
        for seed, error in group["pairing_errors"].items():
            failures.append(f"- {group['size']} {group['pretraining_source']} seed {seed} · {error}")
    if failures:
        lines += ["## Failures and audit issues", "", *failures, ""]
    lines += ["[Complete per-seed data and audit status](report.json)", ""]
    return "\n".join(lines)


def plot(root, result):
    folder = root / "plots"
    folder.mkdir(exist_ok=True)
    if not result["complete_runs"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = (("train_nll", "Training NLL"), ("train_probe_nll", "Training probe NLL"),
             ("dev_nll", "Dev NLL"), ("dev_accuracy", "Dev accuracy (%)"),
             ("test_accuracy", "Test accuracy (%)"))
    colors = {"adamw": "#29658a", "muon": "#ad4e32"}
    for group in result["strata"]:
        if not any(o["complete_seeds"] for o in group["arms"].values()):
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained", sharex=True)
        fig.suptitle(f"{group['size']} · {NAMES[group['pretraining_source']]} pretraining source")
        for ax, (metric, label) in zip(axes.flat, plots):
            factor = 100 if metric in RATES else 1
            for arm, outcome in group["arms"].items():
                if not outcome["complete_seeds"]:
                    continue
                for entry in outcome["seeds"].values():
                    if entry["status"] == "complete":
                        ax.plot(range(6), [p[metric] * factor for p in entry["passes"]],
                                color=colors[arm], alpha=.2, linewidth=.8)
                values = [p[metric]["mean"] * factor for p in outcome["pass_summary"]]
                ax.plot(range(6), values, "o-", color=colors[arm],
                        label=f"{NAMES[arm]} (n={outcome['complete_seeds']})", markersize=3)
            ax.set_title(label)
        axes[0, 0].legend(frameon=False)
        paired = axes[1, 2]
        paired.axhline(0, color=".6", linewidth=.8)
        if group["paired_seeds"]:
            for pair in group["paired_seeds"].values():
                paired.plot(range(6), [100 * p["test_accuracy"] for p in pair["muon_minus_adamw"]],
                            color="black", alpha=.2, linewidth=.8)
            paired.plot(range(6), [100 * p["test_accuracy"]["mean"] for p in group["paired_pass_summary"]],
                        "o-", color="black", markersize=3)
        paired.set_title(f"Test accuracy, Muon − AdamW (pp) · n={len(group['paired_seeds'])}")
        for ax in axes.flat:
            ax.grid(alpha=.18)
            ax.set_xticks(range(6))
        for ax in axes[1]:
            ax.set_xlabel("Pass")
        name = f"{group['size']}_{group['pretraining_source']}.png"
        temp = folder / f"{name}.partial"
        fig.savefig(temp, format="png", dpi=180)
        plt.close(fig)
        temp.replace(folder / name)
        group["plot"] = f"plots/{name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root)
    plot(args.root, result)
    atomic_text(args.root / "report.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    atomic_text(args.root / "report.md", markdown(result))
    print(args.root / "report.md", result["status"], flush=True)
    return int(args.require_complete and result["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
