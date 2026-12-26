"""Paired, descriptive projection of actual one-pass updates on VarTrace anchors.

The same base-model decomposition is used for both optimizers. We pool normal
equations over questions, preserving the family clusters in the bootstrap.
Only small sufficient statistics and metadata leave the GPU during the pass.
"""
from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path

import numpy as np


ARMS = ("none", "all")  # AdamW and Muon on the hidden matrices, respectively
SWAP_SEED = 20261225
BOOT_SEED = 20261227
DRAWS = 20_000


def _validate_anchors(anchors):
    if Counter(r["family_id"] for r in anchors) != {f"vt{i:02d}": 16 for i in range(16)}:
        raise ValueError("Expected 16 M anchors per VarTrace family")
    if len({r["id"] for r in anchors}) != 256 or len({r["parent_id"] for r in anchors}) != 256:
        raise ValueError("M anchors must have unique IDs and distinct parents")
    if any(r["probe"] != "M" for r in anchors):
        raise ValueError("Expected the training anchor panel M")


def _encode(tokenizer, row, context):
    """Match train_surface.encode_example's joint encoding and target boundaries."""
    prompt, target = row["prompt"], row["target"]
    text = prompt + target
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    if not target.strip() or not offsets or len(ids) != len(offsets) or tokenizer.eos_token_id is None:
        raise ValueError(f"Missing native offsets, target or EOS for {row['id']}")
    boundary = len(prompt)
    for start, end in offsets:
        if not 0 <= start < end <= len(text) or (start < boundary < end and text[start:boundary].strip()):
            raise ValueError(f"Unsafe prompt/target token for {row['id']}")
    prefix = sum(end <= boundary for _, end in offsets)
    if (not 0 < prefix <= 1024 or not 0 < len(ids) - prefix <= 768
            or len(ids) + 1 > context or offsets[-1][1] != len(text)):
        raise ValueError(f"Invalid length or truncated input for {row['id']}")
    return ids + [int(tokenizer.eos_token_id)], prefix


def _fit(grams, rhs, width):
    """Fit both arms to every pooled draw. Row zero is the original sample."""
    gram, targets = grams[:, :width, :width], rhs[:, :width]
    ev = np.linalg.eigvalsh(gram)
    usable = ev[:, 0] > ev[:, -1] * np.finfo(float).eps * width
    coefficients = np.full_like(targets, np.nan)
    coefficients[usable] = np.linalg.solve(gram[usable], targets[usable])
    g, h = coefficients[:, 0], coefficients[:, 1]
    usable &= np.isfinite(coefficients).all(axis=(1, 2))
    usable &= (np.abs(g) > 1e-12 * np.abs(coefficients).max(axis=1)).all(axis=1)
    if not usable[0]:
        raise ValueError("Pooled Gram is singular or a shared coefficient is effectively zero")
    ratio = h[usable] / g[usable]
    diff = np.abs(ratio[:, 1]) - np.abs(ratio[:, 0])
    result = {
        "gram_condition": float(ev[0, -1] / ev[0, 0]),
        "delta_kappa": float(diff[0]),
        "ci95": np.quantile(diff[1:], [.025, .975]).tolist() if len(diff) > 1 else None,
        "failed_draws": int((~usable).sum()),
    }
    for j, arm in enumerate(ARMS):
        result[arm] = {
            "g": float(g[0, j]), "h": float(h[0, j]),
            "h_over_g": float(ratio[0, j]), "kappa": float(abs(ratio[0, j])),
            "noise": float(coefficients[0, 2, j]) if width == 3 else None,
        }
    return result


def summarize(records, draws=DRAWS, seed=BOOT_SEED):
    """Recompute pooled fits and paired percentile CIs from saved records."""
    if not records or draws < 1:
        raise ValueError("Need records and at least one draw")
    families, idx = np.unique([r["family_id"] for r in records], return_inverse=True)
    gram = np.asarray([r["gram"] for r in records], dtype=np.float64)
    rhs = np.asarray([[r["projection"][k] for k in ARMS] for r in records], dtype=np.float64)
    if (gram.shape != (len(records), 3, 3) or rhs.shape != (len(records), 2, 3)
            or not np.isfinite(gram).all() or not np.isfinite(rhs).all()
            or not np.allclose(gram, gram.transpose(0, 2, 1), atol=0, rtol=1e-12)):
        raise ValueError("Invalid Gram or projection records")
    # Resample whole families with replacement, using identical draws for
    # both directions and both fits. Row zero assigns weight one to each family.
    nf = len(families)
    family_sums = np.zeros((nf, 3, 5))
    np.add.at(family_sums, idx, np.concatenate((gram, rhs.transpose(0, 2, 1)), axis=2))
    counts = np.random.default_rng(seed).multinomial(nf, np.full(nf, 1 / nf), size=draws)
    weights = np.vstack([np.ones(nf), counts])
    totals = (weights @ family_sums.reshape(nf, 15)).reshape(-1, 3, 5)
    return {
        name: _fit(totals[:, :, :3], totals[:, :, 3:], width)
        for width, name in ((2, "two_component"), (3, "three_component_with_noise"))
    }


def _directions(hidden, dirs):
    """Load one endpoint tensor at a time. Keep only the two hidden updates."""
    from safetensors import safe_open
    import torch

    updates, norms = {}, {}
    with torch.no_grad():
        for arm in ARMS:
            path = Path(dirs[arm]) / "model.safetensors"
            pieces = []
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for name, weight in hidden:
                    end = handle.get_tensor(name)
                    if weight.shape != end.shape or end.dtype != torch.float32:
                        raise ValueError(f"Wrong endpoint shape or precision for {arm}/{name}")
                    pieces.append((weight - end.to(weight.device)).flatten())
            norm = torch.stack([torch.dot(p, p) for p in pieces]).sum(dtype=torch.float64).sqrt().item()
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Nonfinite or empty hidden update for {arm}")
            updates[arm], norms[arm] = pieces, norm
    return updates, norms


def _gradient(model, params, encoded, device):
    import torch

    sequence, prefix = encoded
    ids = torch.tensor([sequence], device=device, dtype=torch.long)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    # No padding. The final target is EOS even when pad_id == eos_id.
    loss = torch.nn.functional.cross_entropy(logits[0, prefix - 1:-1].float(), ids[0, prefix:])
    grads = torch.autograd.grad(loss, params)
    return loss.detach(), grads


def _question(model, params, encodings, updates, device):
    import torch

    losses, gradients = zip(*(_gradient(model, params, x, device) for x in encodings))
    # Three gradients stay resident for just one question. Form components
    # matrix by matrix, and reduce on device before transferring 15 scalars.
    terms = []
    for i, (original, first, second) in enumerate(zip(*gradients)):
        s = (first + second).mul_(.5).flatten()
        h = original.flatten() - s
        z = (first - second).flatten()
        row = [torch.dot(x, y) for x, y in ((s, s), (s, h), (s, z), (h, h), (h, z), (z, z))]
        row.extend(torch.dot(updates[arm][i], x) for arm in ARMS for x in (s, h, z))
        terms.append(torch.stack(row))
    dots = torch.stack(terms).sum(dim=0, dtype=torch.float64)
    values = torch.cat([torch.stack(losses).double(), dots]).cpu().numpy()
    if values.shape != (15,) or not np.isfinite(values).all():
        raise ValueError("Nonfinite loss, Gram or projection")
    loss, ss, sh, sz, hh, hz, zz = values[:3].tolist(), *values[3:9].tolist()
    return {
        "loss": loss, "gram": [[ss, sh, sz], [sh, hh, hz], [sz, hz, zz]],
        "projection": dict(zip(ARMS, values[9:].reshape(2, 3).tolist())),
        "target_tokens": [len(seq) - start for seq, start in encodings],
    }


def compute(base, tokenizer, anchors, dirs, device):
    """Measure -delta = W_base - W_end on the two full-optimizer endpoints."""
    import torch

    path = Path(__file__).resolve().parents[1] / "role_gradient_decomp_20261225.py"
    spec = importlib.util.spec_from_file_location("vt_intervention", path)
    intervention = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(intervention)
    anchors = list(anchors)
    _validate_anchors(anchors)
    hidden = intervention.hidden_parameters(base)
    if len(hidden) != 224:
        raise ValueError(f"Expected 224 hidden matrices, found {len(hidden)}")
    params = [p for _, p in hidden]
    device = torch.device(device)
    if any(p.dtype != torch.float32 or p.device.type != device.type or
           (device.index is not None and p.device.index != device.index) for p in params):
        raise ValueError("Expected the FP32 base on the requested device")
    context = min(2048, base.config.max_position_embeddings)
    records = []
    training, grad_flags = base.training, [p.requires_grad for p in params]
    try:
        base.eval()
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
            for p in params:
                p.requires_grad_(True)
            updates, norms = _directions(hidden, dirs)
            for i, row in enumerate(anchors):
                seeds = [SWAP_SEED + 11 * i + j for j in (1, 2)]
                swaps = [intervention.make_swap(row, seed)[0] for seed in seeds]
                enc = [_encode(tokenizer, r, context) for r in (row, *swaps)]
                records.append(dict(id=row["id"], family_id=row["family_id"], parent_id=row["parent_id"],
                                    swap_seeds=seeds, **_question(base, params, enc, updates, device)))
                if (i + 1) % 16 == 0:
                    print(f"Actual update projections {i+1}/{len(anchors)}", flush=True)
            del updates
    finally:
        for p, flag in zip(params, grad_flags):
            p.requires_grad_(flag)
        base.train(training)
    return {
        "n_questions": len(records), "n_families": 16, "hidden_matrices": len(hidden),
        "panel": "M (training anchors)", "arms": {"none": "AdamW", "all": "Muon"},
        "direction": "W_base - W_end", "update_norms": norms,
        "components": ["shared=(swap1+swap2)/2", "pair=original-shared", "noise=swap1-swap2"],
        "bootstrap": {"draws": DRAWS, "seed": BOOT_SEED, "unit": "family",
                      "contrast": "abs(h/g)_all - abs(h/g)_none", "interval": "paired percentile 95%"},
        "pooled": summarize(records), "records": records,
    }
