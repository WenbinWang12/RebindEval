"""Compare paired <name>_adamw and <name>_muon VarTrace runs for one schedule.

Percentile intervals resample the 16 families, keeping both optimizers and all
probes together. They describe family variation conditional on this one block.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import fmean

if __package__:
    from .sources import pretraining
else:
    from sources import pretraining


ARMS = ("adamw", "muon")
FAMILIES = tuple(f"vt{i:02d}" for i in range(16))
EXPOSURES = (10240, 512, 128, 32)
FULL = {"M": 256, "G1": 256, "G2": 768}
METRICS = ("valid", "exact", "answer")
SEED, DRAWS = 20261024, 2000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_config(config, step):
    a, b = (config[arm] for arm in ARMS)
    for arm, c in config.items():
        if c["optimizer"] != arm or c["pretrain_optimizer"] != pretraining(c["repo"]):
            raise ValueError(f"Incorrect optimizer label for {arm}")
    for key in ("repo", "REVISION", "seed", "data", "partition", "steps", "global_batch",
                "schedule_steps", "warmup", "clip", "weight_decay", "aux_lr", "autocast"):
        if a[key] != b[key]:
            raise ValueError(f"Paired runs disagree on {key}")
    data = a["data"]
    if (not a["REVISION"] or a["global_batch"] != 64 or a["schedule_steps"] != 682
            or data["protocol"] != "RR-vartrace-v1-E1" or data["rotation"] not in range(4)
            or data["order_seed"] != a["seed"] or data["schedule"] != f"schedule_k{data['rotation']}_s{a['seed']}"
            or not all(data[k] for k in ("train_sha256", "manifest_sha256", "schedule_sha256"))):
        raise ValueError("Expected a versioned checkpoint and audited VarTrace schedule")
    if not 0 < step <= a["steps"] <= 682:
        raise ValueError(f"Step {step} outside training budget")
    quick = step != a["steps"]
    if quick and any(c["quick_step"] != step for c in config.values()):
        raise ValueError(f"No paired evaluation scheduled at step {step}")
    return quick


def training(directory, config, step):
    losses, tokens = [], []
    # A quick comparison may run while the trainer is still appending lines.
    with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["step"] != i or not math.isfinite(row["train_loss"]) or row["target_tokens"] <= 0:
                raise ValueError(f"Invalid training metric in {directory} at step {i}")
            losses.append(row["train_loss"])
            tokens.append(row["target_tokens"])
            if i == step:
                break
    if len(losses) != step:
        raise ValueError(f"Missing training steps in {directory}")
    return dict(lr=config["lr"], train_loss=losses[-1], train_loss_last10_mean=fmean(losses[-10:]),
                train_loss_mean=fmean(losses), supervised_tokens=sum(tokens)), tokens


def panel(path, n):
    rows = {}
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key, family = row["id"], row["family_id"]
        if key in rows or family not in FAMILIES or row["tier"] != FAMILIES.index(family) % 4:
            raise ValueError(f"Duplicate id or invalid family/tier for {key} in {path}")
        if (any(type(row[k]) is not bool for k in METRICS)
                or not row["exact"] <= row["valid"] <= row["answer"]
                or row["answer"] != (row["gold_answer"] == row["predicted_answer"])):
            raise ValueError(f"Inconsistent scores for {key} in {path}")
        rows[key] = row
        counts[family] += 1
    if counts != {family: n // 16 for family in FAMILIES}:
        raise ValueError(f"Expected {n} family-balanced rows in {path}")
    return rows


def pct(rows, key="valid"):
    return 100 * sum(r[key] for r in rows) / len(rows)


def paired_gap(by_family):
    # Reuse identical family draws for every probe and for the interaction.
    rng = random.Random(SEED)
    draws = sorted(fmean(rng.choices(by_family, k=len(by_family))) for _ in range(DRAWS))

    def quantile(q):
        pos = (DRAWS - 1) * q
        i = int(pos)
        return draws[i] + (draws[i + 1] - draws[i]) * (pos - i)

    return {"gap_pp": fmean(by_family), "ci95_pp": [quantile(.025), quantile(.975)]}


def compare(parent, name, step, *, selected=None):
    dirs = {arm: Path(parent) / (selected[arm] if selected else f"{name}_{arm}") for arm in ARMS}
    cfg = {arm: read(d / "config.json") for arm, d in dirs.items()}
    quick = check_config(cfg, step)
    a, b = (cfg[arm] for arm in ARMS)
    training_stats, tokens, saved = {}, {}, {}
    tag = f"step{step:04d}"
    consumed = step * a["global_batch"]
    for arm, d in dirs.items():
        training_stats[arm], tokens[arm] = training(d, cfg[arm], step)
        saved[arm] = read(d / f"{tag}.json")
        if not quick and (d / "COMPLETE.json").exists():
            done = read(d / "COMPLETE.json")
            if done["step"] != step or done["consumed"] != consumed or done["results"] != saved[arm]:
                raise ValueError(f"Inconsistent completion record in {d}")
    if tokens["adamw"] != tokens["muon"]:
        raise ValueError("Different target token counts by training step")
    if step == 682 and sum(tokens["adamw"]) != a["data"]["supervised_tokens"]:
        raise ValueError("Final token count does not match input audit")

    results, gaps, gate, parents = {}, {}, {}, {}
    for pr, full_n in FULL.items():
        n = 32 if quick else full_n
        rows = {arm: panel(d / f"{tag}_{pr}.jsonl", n) for arm, d in dirs.items()}
        left, right = (rows[arm] for arm in ARMS)
        identity = ("family_id", "parent_id", "tier", "gold_answer")
        if left.keys() != right.keys() or any(left[i][k] != right[i][k] for i in left for k in identity):
            raise ValueError(f"Unmatched {pr} examples")
        parents[pr] = Counter((r["family_id"], r["parent_id"]) for r in left.values())
        scores = {}
        for arm, items in rows.items():
            scores[arm] = {k: pct(items.values(), k) for k in METRICS}
            stored = saved[arm][pr]
            if stored["n"] != n or any(not math.isclose(stored[k], scores[arm][k]) for k in METRICS):
                raise ValueError(f"Saved {arm} {pr} scores disagree with predictions")
            if pr == "G1":
                top = [r for r in items.values() if (r["tier"] + a["data"]["rotation"]) % 4 < 2]
                exact = pct(top, "exact")
                gate[arm] = dict(n=len(top), exact_pct=exact, meets_90_pct=exact >= 90)
        gaps[pr] = [100 * fmean(right[i]["valid"] - r["valid"] for i, r in left.items()
                                if r["family_id"] == f) for f in FAMILIES]
        tiers = {}
        for tier, exposures in enumerate(EXPOSURES):
            valid = {arm: pct([r for r in items.values() if (r["tier"] + a["data"]["rotation"]) % 4 == tier])
                     for arm, items in rows.items()}
            tiers[tier] = dict(exposures=exposures, n=n // 4, **valid,
                               gap_pp=valid["muon"] - valid["adamw"])
        results[pr] = dict(n=n, **scores, valid=paired_gap(gaps[pr]), valid_pct_by_tier=tiers)
    repeats = 1 if quick else 3
    if (any(count != 1 for pr in ("M", "G1") for count in parents[pr].values())
            or parents["G2"] != Counter({key: repeats for key in parents["G1"]})):
        raise ValueError("Unexpected parent counts or unmatched Seen/Rebind parents")
    return dict(repo=a["repo"], revision=a["REVISION"], schedule=a["data"]["schedule"],
                schedule_sha256=a["data"]["schedule_sha256"], step=step, quick=quick,
                consumed_per_arm=consumed, training=training_stats, probes=results,
                seen_top_two_exact=gate, gate_is_final=(step == 682),
                valid_rebind_minus_seen=paired_gap([x - y for x, y in zip(gaps["G2"], gaps["G1"])]),
                bootstrap=dict(unit="family", families=16, blocks=1, draws=DRAWS, seed=SEED,
                               method="paired percentile", gap="Muon minus AdamW, percentage points"),
                differing_settings=[k for k in ("microbatch", "gpu", "torch", "transformers", "cuda",
                                                 "fp32_matmul", "code_sha256") if a.get(k) != b.get(k)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("name")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.parent, args.name, args.step)
        text = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
