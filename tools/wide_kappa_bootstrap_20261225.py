#!/usr/bin/env python3
"""Per-question role-gradient statistics for a wide 130M decomposition run.

This avoids per-matrix SVD during the 512-question pass.  It records pooled
Gram sufficient statistics for each question and direction, then bootstraps
question-level pooled kappa with and without the swap-noise component.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import role_gradient_decomp_20261225 as base


def solve_two(ss, hh, sh, ds, dh):
    G = torch.tensor([[ss, sh], [sh, hh]], dtype=torch.float64)
    b = torch.tensor([ds, dh], dtype=torch.float64)
    c = torch.linalg.solve(G, b)
    return abs(float(c[1])) / max(abs(float(c[0])), 1e-30), float(c[0]), float(c[1]), float(torch.linalg.cond(G))


def solve_three(ss, hh, nn, sh, sn, hn, ds, dh, dn):
    G = torch.tensor([[ss, sh, sn], [sh, hh, hn], [sn, hn, nn]], dtype=torch.float64)
    b = torch.tensor([ds, dh, dn], dtype=torch.float64)
    c = torch.linalg.lstsq(G, b).solution
    return abs(float(c[1])) / max(abs(float(c[0])), 1e-30), float(c[0]), float(c[1]), float(c[2]), float(torch.linalg.cond(G))


def make_directions(update_cpu, names, device):
    update = {n: update_cpu[n].to(device) for n in names}
    directions = {
        "gradient": update,
        "p05": {n: base.spectral_power(a, 0.5) for n, a in update.items()},
        "exact_orthogonal": {n: base.polar(a) for n, a in update.items()},
        "muon_ns5": {n: base.ns5(a) for n, a in update.items()},
        "adam_first_step": {n: a / (a.abs() + 1e-8) for n, a in update.items()},
    }
    return directions


def dot_stats(direction, shared, pair, noise):
    ss = hh = nn = sh = sn = hn = ds = dh = dn = 0.0
    for n in shared:
        s, h, z, d = shared[n], pair[n], noise[n], direction[n]
        ss += float((s * s).sum()); hh += float((h * h).sum()); nn += float((z * z).sum())
        sh += float((s * h).sum()); sn += float((s * z).sum()); hn += float((h * z).sum())
        ds += float((d * s).sum()); dh += float((d * h).sum()); dn += float((d * z).sum())
    return [ss, hh, nn, sh, sn, hn, ds, dh, dn]


def get_grads_gpu(model, tokenizer, row, hidden, device, max_len):
    model.zero_grad(set_to_none=True)
    input_ids, attention, labels = base.encode_loss(tokenizer, row, device, max_len)
    out = model(input_ids=input_ids, attention_mask=attention, labels=labels, use_cache=False)
    loss = out.loss
    grads = torch.autograd.grad(loss, [p for _, p in hidden], retain_graph=False, create_graph=False, allow_unused=False)
    return float(loss.detach().cpu()), {name: g.detach() for (name, _), g in zip(hidden, grads)}


def bootstrap(stats, B, seed):
    # stats has shape [n, 9] and stores one row's three-component Gram terms.
    x = torch.tensor(stats, dtype=torch.float64)
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    # Multinomial counts avoid materializing B x n resampled index arrays.
    idx = torch.randint(n, (B, n), generator=g)
    sums = x[idx].sum(dim=1)
    two, three = [], []
    for row in sums.tolist():
        ss, hh, nn, sh, sn, hn, ds, dh, dn = row
        two.append(solve_two(ss, hh, sh, ds, dh)[0])
        three.append(solve_three(ss, hh, nn, sh, sn, hn, ds, dh, dn)[0])
    return two, three


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--schedule", type=Path, required=True)
    ap.add_argument("--direction-components", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    train = {r["id"]: r for r in base.read_jsonl(args.train)}
    schedule = base.read_jsonl(args.schedule)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hidden = base.hidden_parameters(model)
    names = [n for n, _ in hidden]
    comp = torch.load(args.direction_components, map_location="cpu")
    directions = make_directions(comp["update"], names, device)
    # Keep the step-0 update directions fixed from the existing disjoint batch.
    rows = [train[x["id"]] for x in schedule[:args.n]]
    if len(rows) != args.n:
        raise ValueError(f"requested {args.n} rows but schedule has {len(rows)}")
    records = {k: [] for k in directions}
    losses = []
    t0 = time.time()
    # Accumulate full mean components to report the directly comparable full-n
    # kappa in addition to the question-pooled bootstrap estimator.
    acc = {k: {n: torch.zeros_like(p, device=device) for n, p in hidden} for k in ("shared", "pair", "noise")}
    for i, row in enumerate(rows):
        s1, m1 = base.make_swap(row, args.seed + 11 * i + 1)
        s2, m2 = base.make_swap(row, args.seed + 11 * i + 2)
        lo, go = get_grads_gpu(model, tokenizer, row, hidden, device, args.max_length)
        l1, g1 = get_grads_gpu(model, tokenizer, s1, hidden, device, args.max_length)
        l2, g2 = get_grads_gpu(model, tokenizer, s2, hidden, device, args.max_length)
        shared = {n: (g1[n] + g2[n]) * 0.5 for n in names}
        pair = {n: go[n] - shared[n] for n in names}
        noise = {n: g1[n] - g2[n] for n in names}
        for k, vals in (("shared", shared), ("pair", pair), ("noise", noise)):
            for n in names:
                acc[k][n] += vals[n]
        losses.append([lo, l1, l2])
        for dname, direction in directions.items():
            records[dname].append(dot_stats(direction, shared, pair, noise))
        print(f"row {i + 1}/{len(rows)} {row['id']}", flush=True)
    # Bootstrap and pooled estimates.
    summary = {"n_questions": args.n, "bootstrap_replicates": args.bootstrap, "directions": {}, "loss_mean": [sum(x[j] for x in losses) / len(losses) for j in range(3)]}
    for dname, rows_stats in records.items():
        arr = torch.tensor(rows_stats, dtype=torch.float64)
        total = arr.sum(dim=0).tolist()
        ss, hh, nn, sh, sn, hn, ds, dh, dn = total
        k2, c0, c1, cond2 = solve_two(ss, hh, sh, ds, dh)
        k3, c03, c13, c23, cond3 = solve_three(ss, hh, nn, sh, sn, hn, ds, dh, dn)
        b2, b3 = bootstrap(rows_stats, args.bootstrap, args.seed + 1000 + len(summary["directions"]))
        q = torch.tensor(b2); q3 = torch.tensor(b3)
        summary["directions"][dname] = {
            "question_pooled_two_component": {"kappa_hat": k2, "shared_coefficient": c0, "pair_coefficient": c1, "gram_condition": cond2, "bootstrap_ci95": [float(q.quantile(.025)), float(q.quantile(.975))], "bootstrap_median": float(q.median())},
            "question_pooled_three_component_with_noise": {"kappa_hat": k3, "shared_coefficient": c03, "pair_coefficient": c13, "noise_coefficient": c23, "gram_condition": cond3, "bootstrap_ci95": [float(q3.quantile(.025)), float(q3.quantile(.975))], "bootstrap_median": float(q3.median())},
        }
    torch.save({k: {n: v.detach().cpu() / float(args.n) for n, v in vals.items()} for k, vals in acc.items()}, args.out_dir / "mean_components.pt")
    (args.out_dir / "per_question_gram.json").write_text(json.dumps({k: v for k, v in records.items()}, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps({"protocol": "wide-role-gradient-bootstrap-v1", "checkpoint": str(args.checkpoint), "schedule": str(args.schedule), "direction_components": str(args.direction_components), "n_questions": args.n, "seed": args.seed, "decomposition": "shared=(swap1+swap2)/2; pair=original-shared; noise=swap1-swap2", "direction_source": "fixed update gradient from existing full run", "elapsed_seconds": time.time() - t0}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
