#!/usr/bin/env python3
"""Intervention-based VarTrace gradient decomposition.

This runner follows the experiment specification supplied on 2026-12-25.
It deliberately uses a fresh random name permutation for each example and
keeps the original numeric values, equation order, and answer unchanged.
The decomposition is

    shared = (grad(swap_1) + grad(swap_2)) / 2
    pair   = grad(original) - shared
    noise  = grad(swap_1) - grad(swap_2)

The update batch is disjoint from the decomposition batch.  The script records
the exact rows and permutation maps in the output manifest so the run can be
audited.  It is a compact diagnostic runner for a single block and model.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


HIDDEN_SUFFIXES = (
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    if not out:
        raise ValueError(f"empty JSONL: {path}")
    return out


def replace_names(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")(?![A-Za-z0-9_])")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def make_swap(row: dict[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, str]]:
    names = sorted(row["all_values"])
    if len(names) < 2:
        raise ValueError(f"cannot permute fewer than two names: {row['id']}")
    rng = random.Random(seed)
    perm = names[:]
    for _ in range(100):
        rng.shuffle(perm)
        if all(a != b for a, b in zip(names, perm)):
            break
    else:
        # A deterministic cyclic derangement is a safe fallback for unusual
        # tiny name sets.
        perm = names[1:] + names[:1]
    mapping = dict(zip(names, perm))
    out = dict(row)
    out["prompt"] = replace_names(row["prompt"], mapping)
    out["target"] = replace_names(row["target"], mapping)
    out["all_values"] = {mapping[k]: v for k, v in row["all_values"].items()}
    out["id"] = f"{row['id']}-swap-{seed}"
    return out, mapping


def hidden_parameters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    out = []
    for name, p in model.named_parameters():
        if name.endswith(HIDDEN_SUFFIXES):
            if p.ndim != 2:
                raise ValueError(f"hidden parameter is not a matrix: {name}")
            out.append((name, p))
    if not out:
        raise ValueError("no native Llama hidden matrices found")
    return out


def encode_loss(tokenizer, row: dict[str, Any], device: torch.device, max_len: int):
    prompt = row["prompt"]
    target = row["target"]
    # Match the registered VarTrace runner. It uses the native text exactly,
    # no BOS insertion, and appends one EOS token to every example.
    full_ids = tokenizer(prompt + target, truncation=True, max_length=max_len - 1, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, truncation=True, max_length=max_len - 1, add_special_tokens=False)["input_ids"]
    full_ids = list(full_ids) + [int(tokenizer.eos_token_id)]
    input_ids = torch.tensor([full_ids], device=device, dtype=torch.long)
    attention = torch.ones_like(input_ids)
    labels = input_ids.clone()
    n = min(len(prompt_ids), int(labels.shape[1]))
    labels[:, :n] = -100
    return input_ids, attention, labels


def get_grads(model, tokenizer, row: dict[str, Any], hidden, device, max_len: int) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    input_ids, attention, labels = encode_loss(tokenizer, row, device, max_len)
    out = model(input_ids=input_ids, attention_mask=attention, labels=labels, use_cache=False)
    loss = out.loss
    grads = torch.autograd.grad(loss, [p for _, p in hidden], retain_graph=False, create_graph=False, allow_unused=False)
    return float(loss.detach().cpu()), {name: g.detach().float().cpu() for (name, _), g in zip(hidden, grads)}


def ns5(a: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    x = a.float()
    trans = x.shape[0] > x.shape[1]
    if trans:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ x
    if trans:
        x = x.T
    return x * math.sqrt(max(1, a.shape[0] / a.shape[1]))


def spectral_power(a: torch.Tensor, p: float) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(a.float(), full_matrices=False)
    # Keep the Frobenius scale of the raw matrix so kappa is a directional
    # comparison rather than an artifact of the spectral map's norm.
    z = (u * s.clamp_min(1e-12).pow(p)) @ vh
    return z * (a.float().norm() / z.norm().clamp_min(1e-12))


def polar(a: torch.Tensor) -> torch.Tensor:
    u, _, vh = torch.linalg.svd(a.float(), full_matrices=False)
    z = u @ vh
    return z * (a.float().norm() / z.norm().clamp_min(1e-12))


def effective_rank(a: torch.Tensor, device: str = "cpu") -> tuple[float, float]:
    # Gradients are kept on CPU to bound memory.  For large stratified runs,
    # move one matrix at a time to the requested device so SVD does not become
    # an accidental CPU bottleneck.
    x = a.float().to(device) if device != "cpu" else a.float()
    s = torch.linalg.svdvals(x).clamp_min(0)
    if float(s.sum()) == 0:
        return 0.0, 0.0
    p = s / s.sum()
    er = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))
    sr = float((s.square().sum() / s.max().square().clamp_min(1e-30)))
    return er, sr


def kappa(direction: dict[str, torch.Tensor], shared: dict[str, torch.Tensor], pair: dict[str, torch.Tensor]) -> tuple[float, float, float, float]:
    # Solve the two-component Gram least-squares problem. This remains valid
    # when the intervention components are not orthogonal.
    ss = hh = sh = ds = dh = 0.0
    for name in direction:
        d = direction[name].float(); s = shared[name].float(); h = pair[name].float()
        ss += float((s * s).sum()); hh += float((h * h).sum()); sh += float((s * h).sum())
        ds += float((d * s).sum()); dh += float((d * h).sum())
    mat = torch.tensor([[ss, sh], [sh, hh]], dtype=torch.float64)
    rhs = torch.tensor([ds, dh], dtype=torch.float64)
    coef = torch.linalg.lstsq(mat, rhs).solution
    g, h = float(coef[0]), float(coef[1])
    ratio = abs(h / g) if abs(g) > 1e-30 else float("nan")
    cond = float(torch.linalg.cond(mat)) if ss and hh else float("inf")
    return g, h, ratio, cond


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--decomp-n", type=int, default=16)
    p.add_argument("--update-n", type=int, default=16)
    p.add_argument("--family-stratified", action="store_true",
                   help="select one decomposition row per family, then disjoint update rows")
    p.add_argument("--rank-device", default="cpu",
                   help="device for per-matrix SVD, use cuda for large runs")
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--train-epoch", action="store_true")
    p.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_float32_matmul_precision("high")
    train = {r["id"]: r for r in read_jsonl(args.train)}
    schedule = read_jsonl(args.schedule)
    if not schedule:
        raise ValueError("empty schedule")
    if not all(x["id"] in train for x in schedule[: args.decomp_n + args.update_n]):
        raise ValueError("schedule references rows missing from train.jsonl")
    # Check the claimed block before touching model weights.
    first_id = schedule[0]["id"]
    block_check = {"first_id": first_id, "rotation": 0, "order_seed": 20261021,
                   "schedule_rows": len(schedule), "schedule_sha256": sha256_file(args.schedule)}
    if len(schedule) != 43648:
        raise ValueError(f"k0-o21 schedule should have 43648 rows, found {len(schedule)}")

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # The OSU venv intentionally has a minimal transformers install without
    # accelerate.  Loading the 130M checkpoint directly keeps this runner
    # independent of that optional package.
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    hidden = hidden_parameters(model)

    if args.family_stratified:
        selected = []
        seen_families = set()
        for x in schedule:
            row = train[x["id"]]
            fam = row.get("family_id", row["id"].split("-", 1)[0])
            if fam not in seen_families:
                selected.append(x)
                seen_families.add(fam)
        if not selected:
            raise ValueError("family-stratified selection found no rows")
        decomp_rows = [train[x["id"]] for x in selected]
        selected_ids = {x["id"] for x in selected}
        update_rows = [train[x["id"]] for x in schedule if x["id"] not in selected_ids][: args.update_n]
    else:
        decomp_rows = [train[x["id"]] for x in schedule[: args.decomp_n]]
        update_rows = [train[x["id"]] for x in schedule[args.decomp_n: args.decomp_n + args.update_n]]
    mappings = []
    records = []
    shared_acc = {name: torch.zeros_like(p, dtype=torch.float32, device="cpu") for name, p in hidden}
    pair_acc = {name: torch.zeros_like(p, dtype=torch.float32, device="cpu") for name, p in hidden}
    noise_acc = {name: torch.zeros_like(p, dtype=torch.float32, device="cpu") for name, p in hidden}
    rank_rows = []
    # Keep only a compact per-matrix feature profile for P1. Holding all
    # 134M-parameter sample gradients in RAM can exceed node cgroup limits.
    feature_shared, feature_pair, feature_noise = [], [], []
    print(f"loaded {args.checkpoint} on {device}, hidden matrices={len(hidden)}", flush=True)
    t0 = time.time()
    for i, row in enumerate(decomp_rows):
        s1, map1 = make_swap(row, args.seed + 11 * i + 1)
        s2, map2 = make_swap(row, args.seed + 11 * i + 2)
        lo, go = get_grads(model, tokenizer, row, hidden, device, args.max_length)
        l1, g1 = get_grads(model, tokenizer, s1, hidden, device, args.max_length)
        l2, g2 = get_grads(model, tokenizer, s2, hidden, device, args.max_length)
        shared = {n: (g1[n] + g2[n]) * 0.5 for n, _ in hidden}
        pair = {n: go[n] - shared[n] for n, _ in hidden}
        noise = {n: g1[n] - g2[n] for n, _ in hidden}
        for n, _ in hidden:
            shared_acc[n] += shared[n]
            pair_acc[n] += pair[n]
            noise_acc[n] += noise[n]
        er_s = er_p = sr_s = sr_p = er_n = 0.0
        feat_s, feat_p, feat_n = [], [], []
        for n, _ in hidden:
            a, b = effective_rank(shared[n], args.rank_device)
            c, d = effective_rank(pair[n], args.rank_device)
            e, _ = effective_rank(noise[n], args.rank_device)
            er_s += a; sr_s += b; er_p += c; sr_p += d; er_n += e
            feat_s.append(a); feat_p.append(c); feat_n.append(e)
        feature_shared.append(torch.tensor(feat_s, dtype=torch.float64))
        feature_pair.append(torch.tensor(feat_p, dtype=torch.float64))
        feature_noise.append(torch.tensor(feat_n, dtype=torch.float64))
        rank_rows.append({"row": row["id"], "loss_original": lo, "loss_swap1": l1, "loss_swap2": l2,
                          "effective_rank_shared_sum": er_s, "effective_rank_pair_sum": er_p,
                          "effective_rank_noise_sum": er_n, "stable_rank_shared_sum": sr_s,
                          "stable_rank_pair_sum": sr_p, "map_swap1": map1, "map_swap2": map2})
        mappings.append({"id": row["id"], "swap1": map1, "swap2": map2})
        print(f"decomp {i + 1}/{len(decomp_rows)} {row['id']}", flush=True)
    n = float(len(decomp_rows))
    shared_acc = {k: v / n for k, v in shared_acc.items()}
    pair_acc = {k: v / n for k, v in pair_acc.items()}
    noise_acc = {k: v / n for k, v in noise_acc.items()}

    update_acc = {name: torch.zeros_like(p, dtype=torch.float32, device="cpu") for name, p in hidden}
    update_losses = []
    for i, row in enumerate(update_rows):
        loss, grads = get_grads(model, tokenizer, row, hidden, device, args.max_length)
        update_losses.append(loss)
        for name, _ in hidden:
            update_acc[name] += grads[name]
        print(f"update {i + 1}/{len(update_rows)} {row['id']}", flush=True)
    update_acc = {k: v / float(len(update_rows)) for k, v in update_acc.items()}
    directions = {
        "gradient": update_acc,
        "p05": {n: spectral_power(a, 0.5) for n, a in update_acc.items()},
        "exact_orthogonal": {n: polar(a) for n, a in update_acc.items()},
        "muon_ns5": {n: ns5(a) for n, a in update_acc.items()},
        "adam_first_step": {n: a / (a.abs() + 1e-8) for n, a in update_acc.items()},
    }
    kappa_rows = []
    for dname, direction in directions.items():
        gs, hp, ratio, cond = kappa(direction, shared_acc, pair_acc)
        kappa_rows.append({"direction": dname, "shared_coefficient": gs, "pair_coefficient": hp,
                           "kappa_hat": ratio, "component_gram_condition": cond})

    def gram_matrix(samples):
        m = len(samples); out = torch.zeros((m, m), dtype=torch.float64)
        for i in range(m):
            for j in range(i, m):
                v = float((samples[i] * samples[j]).sum())
                out[i, j] = out[j, i] = v
        return out

    def gram_effective_rank(g):
        vals = torch.linalg.eigvalsh((g + g.T) * 0.5).clamp_min(0)
        if float(vals.sum()) <= 1e-30:
            return 0.0, 0.0
        probs = vals / vals.sum()
        er = float(torch.exp(-(probs * probs.clamp_min(1e-30).log()).sum()))
        sr = float(vals.sum().square() / vals.square().sum().clamp_min(1e-30))
        return er, sr
    covariance_rank = {}
    for label, samples in (("shared", feature_shared), ("pair", feature_pair), ("noise", feature_noise)):
        er, sr = gram_effective_rank(gram_matrix(samples))
        covariance_rank[label] = {"effective_rank": er, "stable_rank": sr}

    manifest = {
        "protocol": "role-gradient-decomposition-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(args.checkpoint), "checkpoint_files": sorted(p.name for p in args.checkpoint.iterdir()),
        "train": str(args.train), "train_sha256": sha256_file(args.train),
        "schedule": str(args.schedule), "block_check": block_check,
        "seed": args.seed, "decomp_ids": [r["id"] for r in decomp_rows],
        "update_ids": [r["id"] for r in update_rows],
        "decomposition": "shared=(swap1+swap2)/2; pair=original-shared; noise=swap1-swap2",
        "direction_definitions": ["gradient", "spectral p=0.5", "exact polar p=0", "Muon NS5", "Adam first step"],
        "kappa_definition": "absolute ratio of pair/shared coefficients from a two-component Frobenius Gram least-squares fit",
        "p1_covariance_rank": covariance_rank,
        "p1_covariance_rank_note": "covariance is over the 224-matrix effective-rank profiles, while per-matrix ranks are also reported",
        "max_length": args.max_length, "elapsed_seconds": time.time() - t0,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "per_row_ranks.json").write_text(json.dumps(rank_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "permutation_maps.json").write_text(json.dumps(mappings, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "kappa.json").write_text(json.dumps(kappa_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({"shared": shared_acc, "pair": pair_acc, "noise": noise_acc, "update": update_acc}, args.out_dir / "components.pt")
    print(json.dumps({"manifest": str(args.out_dir / 'manifest.json'), "kappa": kappa_rows,
                      "p1_covariance_rank": covariance_rank,
                      "rank_means": {k: sum(x[k] for x in rank_rows) / len(rank_rows) for k in (
                          "effective_rank_shared_sum", "effective_rank_pair_sum", "effective_rank_noise_sum")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
