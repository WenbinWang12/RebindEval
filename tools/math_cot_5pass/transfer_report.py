"""Audit direct GSM8K generations and report pass@k for paired checkpoints."""
import argparse
from decimal import Decimal
import json
from math import comb
from pathlib import Path
import re

import numpy as np


METRICS = ("prediction", "strict", "loose")
ARMS = ("adamw", "muon")
DRAWS = 10_000
BOOTSTRAP_SEED = 20261223
NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


def read(path):
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path}")
    return data


def design(protocol):
    n, ks, q = protocol["n"], protocol["ks"], protocol["questions"]
    if (any(type(v) is not int or v < 1 for v in (n, q)) or not ks
            or any(type(k) is not int or not 1 <= k <= n for k in ks)
            or len(ks) != len(set(ks))):
        raise ValueError("Invalid sample count, pass@k levels or question count")
    blocks, names = {}, set()
    for spec in protocol["models"]:
        name, arm, block = spec["name"], spec["arm"], spec["block"]
        if (not isinstance(name, str) or not name or name in names or name in (".", "..")
                or "/" in name or "\\" in name or arm not in (*ARMS, "base")
                or not isinstance(block, str) or not block):
            raise ValueError(f"Invalid or duplicate model {name}")
        names.add(name)
        group = blocks.setdefault(block, {})
        if arm in group:
            raise ValueError(f"Duplicate {arm} for {block}")
        group[arm] = name
    # A common base may have its own block. A source-specific base can
    # instead share its block with the two fine-tuned checkpoints.
    if set(blocks.get("base", {})) == {"base"}:
        del blocks["base"]
    if not blocks or any(not set(ARMS).issubset(b) for b in blocks.values()):
        raise ValueError("Each training block needs one AdamW and one Muon model")
    return blocks


def numeric(value):
    if not isinstance(value, str) or not NUMBER.fullmatch(value.strip()):
        raise ValueError(f"Invalid parsed number {value!r}")
    return Decimal(value.strip().replace(",", ""))


def pass_table(n, ks):
    """Probability of at least one success in k draws from n with c successes."""
    return np.array([[(comb(n, k) - comb(n - c, k)) / comb(n, k) for k in ks]
                     for c in range(n + 1)])


def audit_model(folder, spec, n, gold, table):
    done = read(folder / "COMPLETE.json")
    expected = dict(name=spec["name"], block=spec["block"], arm=spec["arm"],
                    n=n, questions=len(gold))
    if (any(done.get(k, v) != v for k, v in expected.items())
            or (folder / "FAILED.json").exists()):
        raise ValueError(f"Invalid completion for {folder}")
    seen = np.zeros((len(gold), n), dtype=bool)
    correct = np.zeros((len(METRICS), len(gold)), dtype=int)
    parsed = np.zeros(len(METRICS), dtype=int)
    truncated = 0
    with (folder / "samples.jsonl").open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            q, d = row["id"], row["draw"]
            if (type(q) is not int or not 0 <= q < len(gold)
                    or type(d) is not int or not 0 <= d < n or seen[q, d]
                    or type(row["truncated"]) is not bool):
                raise ValueError(f"Invalid or duplicate draw in {folder}, line {line_no}")
            seen[q, d] = True
            truncated += row["truncated"]
            answer = numeric(row["gold"])
            if gold[q] is not None and gold[q] != answer:
                raise ValueError(f"Gold mismatch for question {q} in {folder}")
            gold[q] = answer
            for i, metric in enumerate(METRICS):
                if row[metric] is not None:
                    parsed[i] += 1
                    correct[i, q] += numeric(row[metric]) == answer
    if not seen.all():
        raise ValueError(f"Missing {seen.size - seen.sum()} draws in {folder}")
    # metric x k x question. Keep the question axis until after pairing.
    scores = table[correct].transpose(0, 2, 1)
    return scores, np.append(parsed, truncated) / seen.size


def rates(scores, diagnostics, ks):
    points = 100 * scores.mean(axis=-1)
    return dict(pass_pct={metric: {str(k): float(p) for k, p in zip(ks, row)}
                          for metric, row in zip(METRICS, points)},
                parse_pct={metric: float(100 * p) for metric, p in zip(METRICS, diagnostics)},
                truncated_pct=float(100 * diagnostics[-1]))


def bootstrap(gaps, resample_blocks):
    """Paired percentile intervals in pp. All contrasts share question indices."""
    blocks, _, _, questions = gaps.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((DRAWS, *gaps.shape[:-1]))
    overall = np.empty((DRAWS, *gaps.shape[1:-1])) if resample_blocks else None
    for start in range(0, DRAWS, 128):
        size = min(128, DRAWS - start)
        # Question multiplicities avoid a large array of copied passages.
        ids = rng.integers(questions, size=(size, questions))
        ids += np.arange(size)[:, None] * questions
        weights = np.bincount(ids.ravel(), minlength=size * questions).reshape(size, questions)
        means = np.einsum("sq,bmkq->sbmk", weights, gaps) / questions
        draws[start:start+size] = means
        if resample_blocks:
            indices = rng.integers(blocks, size=(size, blocks))
            overall[start:start+size] = means[np.arange(size)[:, None], indices].mean(axis=1)
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    if resample_blocks:
        return ci, np.percentile(overall, [2.5, 97.5], axis=0)
    return ci, ci[:, 0] if blocks == 1 else None


def paired(gaps, ci, ks):
    points = gaps.mean(axis=-1)
    return {metric: {str(k): dict(muon_minus_adamw_pp=float(points[i, j]),
                                 ci95_pp=None if ci is None else ci[:, i, j].tolist())
                     for j, k in enumerate(ks)}
            for i, metric in enumerate(METRICS)}


def summarize(root, protocol=None):
    """Summarize one cohort using its entries in the shared runs directory."""
    if protocol is None:
        protocol = read(root / "protocol.json")
    blocks = design(protocol)
    n, ks, questions = protocol["n"], protocol["ks"], protocol["questions"]
    table, gold = pass_table(n, ks), [None] * questions
    scores, diagnostics, models = {}, {}, {}
    for spec in protocol["models"]:
        name = spec["name"]
        scores[name], diagnostics[name] = audit_model(root / "runs" / name, spec, n, gold, table)
        models[name] = dict(arm=spec["arm"], block=spec["block"],
                            **rates(scores[name], diagnostics[name], ks))
    arms = {}
    for arm in ARMS:
        keys = [b[arm] for b in blocks.values()]
        arms[arm] = rates(np.mean([scores[k] for k in keys], axis=0),
                          np.mean([diagnostics[k] for k in keys], axis=0), ks)
    gaps = 100 * np.stack([scores[b["muon"]] - scores[b["adamw"]] for b in blocks.values()])
    # k0/k2 are training replicates. Distinct pretraining sources are fixed conditions.
    replicas = len(blocks) > 1 and all(re.fullmatch(r"k[0-9]+", b) for b in blocks)
    ci, overall_ci = bootstrap(gaps, replicas)
    by_block = {b: dict(models=names, paired=paired(gaps[i], ci[:, i], ks))
                for i, (b, names) in enumerate(blocks.items())}
    return dict(n=n, ks=ks, questions=questions, blocks=list(blocks), draws=DRAWS,
                bootstrap_seed=BOOTSTRAP_SEED, resample_blocks=replicas, models=models,
                arms=arms, by_block=by_block, paired=paired(gaps.mean(axis=0), overall_ci, ks))


def markdown(result):
    labels = ("Primary answer", "Strict (####)", "Loose (last number)")
    levels = [str(k) for k in result["ks"]]
    rows = ["# Direct GSM8K transfer", "",
            f"{result['questions']:,} questions, {result['n']} samples per question per model. "
            "Pass@k averages the probability of at least one correct answer among k samples "
            "drawn without replacement from each question's completions. Missing parses count as errors.",
            "", "Each block uses paired question resampling for the Muon minus AdamW difference. "
            f"Brackets give pointwise 95% percentile intervals from {result['draws']:,} draws "
            "conditional on the collected generations."]
    if result["resample_blocks"]:
        rows.append("The overall interval resamples training blocks and questions independently. "
                    "Few blocks limit precision.")
    elif len(result["blocks"]) > 1:
        rows.append("The mean across pretraining sources is descriptive. Each source is a fixed "
                    "condition with its own interval.")
    entries = list(result["models"].items()) + [(f"Mean {a}", r) for a, r in result["arms"].items()]
    by_block = [(b, r["paired"]) for b, r in result["by_block"].items()]
    if len(by_block) > 1:
        by_block.append(("Mean", result["paired"]))
    for metric, label in zip(METRICS, labels):
        header = " | ".join("Pass@" + k for k in levels)
        rows += ["", "## " + label, "", f"| Model (%) | {header} |",
                 "|:--|" + "--:|" * len(levels)]
        for name, model in entries:
            cells = " | ".join(f"{model['pass_pct'][metric][k]:.2f}" for k in levels)
            rows.append(f"| {name} | {cells} |")
        rows += ["", f"| Muon − AdamW (pp) | {header} |", "|:--|" + "--:|" * len(levels)]
        for name, values in by_block:
            cells = []
            for k in levels:
                stat = values[metric][k]
                interval = stat["ci95_pp"]
                cell = f"{stat['muon_minus_adamw_pp']:+.2f}"
                if interval is not None:
                    cell += f" [{interval[0]:+.2f}, {interval[1]:+.2f}]"
                cells.append(cell)
            rows.append(f"| {name} | " + " | ".join(cells) + " |")
    rows += ["", "## Completion diagnostics", "",
             "| Model (%) | Primary parsed | Strict parsed | Loose parsed | Truncated |",
             "|:--|--:|--:|--:|--:|"]
    for name, entry in entries:
        cells = " | ".join(f"{entry['parse_pct'][metric]:.2f}" for metric in METRICS)
        rows.append(f"| {name} | {cells} | {entry['truncated_pct']:.2f} |")
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = summarize(root)
    for name, text in (("report.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                       ("report.md", markdown(result))):
        dest = root / name
        tmp = dest.with_suffix(dest.suffix + ".partial")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)
        print(dest)


if __name__ == "__main__":
    main()
