"""Three-arm pooled projection of actual VarTrace Spectral updates."""
from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path

import numpy as np


SPECTRAL_ARMS = ("spectral_p0", "spectral_p05", "spectral_p1")
VALIDATION_ARMS = ("none", "all")
ARM_LABELS = {
    "spectral_p0": "p=0",
    "spectral_p05": "p=0.5",
    "spectral_p1": "p=1",
}
SWAP_SEED = 20261225
BOOT_SEED = 20261227
DRAWS = 20_000
CONTRASTS = (
    ("p0_minus_p1", "spectral_p0", "spectral_p1"),
    ("p0_minus_p05", "spectral_p0", "spectral_p05"),
    ("p05_minus_p1", "spectral_p05", "spectral_p1"),
)


def _directions(hidden, dirs):
    """Load and retain actual FP32 W_base - W_end updates for each arm."""
    from safetensors import safe_open
    import torch

    updates = {}
    norms = {}
    with torch.no_grad():
        for arm, folder in dirs.items():
            path = Path(folder) / "model.safetensors"
            pieces = []
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for name, weight in hidden:
                    end = handle.get_tensor(name)
                    if weight.shape != end.shape or end.dtype != torch.float32:
                        raise ValueError(f"Wrong endpoint shape or precision for {arm}/{name}")
                    pieces.append((weight - end.to(weight.device)).flatten())
            norm = torch.stack([torch.dot(piece, piece) for piece in pieces]).sum(
                dtype=torch.float64
            ).sqrt().item()
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Nonfinite or empty hidden update for {arm}")
            updates[arm] = pieces
            norms[arm] = norm
    return updates, norms


def _question(model, params, encodings, updates, device):
    import torch

    losses, gradients = zip(*(  # one original and two identical-schedule swaps
        _gradient(model, params, encoded, device) for encoded in encodings
    ))
    terms = []
    arms = tuple(updates)
    for index, (original, first, second) in enumerate(zip(*gradients)):
        shared = (first + second).mul_(0.5).flatten()
        pairing = original.flatten() - shared
        noise = (first - second).flatten()
        basis = (shared, pairing, noise)
        row = [
            torch.dot(left, right)
            for left, right in (
                (shared, shared),
                (shared, pairing),
                (shared, noise),
                (pairing, pairing),
                (pairing, noise),
                (noise, noise),
            )
        ]
        for arm in arms:
            row.extend(torch.dot(updates[arm][index], component) for component in basis)
        terms.append(torch.stack(row))

    dots = torch.stack(terms).sum(dim=0, dtype=torch.float64)
    values = torch.cat((torch.stack(losses).double(), dots)).cpu().numpy()
    expected_width = 9 + len(arms) * 3
    if values.shape != (expected_width,) or not np.isfinite(values).all():
        raise ValueError("Nonfinite loss, Gram or projection")
    loss = values[:3].tolist()
    ss, sh, sn, hh, hn, nn = values[3:9].tolist()
    projections = values[9:].reshape(len(arms), 3)
    return {
        "loss": loss,
        "gram": [[ss, sh, sn], [sh, hh, hn], [sn, hn, nn]],
        "projection": {
            arm: projections[index].tolist() for index, arm in enumerate(arms)
        },
        "target_tokens": [len(sequence) - prefix for sequence, prefix in encodings],
    }


def _gradient(model, params, encoded, device):
    import torch

    sequence, prefix = encoded
    ids = torch.tensor([sequence], device=device, dtype=torch.long)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits[0, prefix - 1:-1].float(), ids[0, prefix:])
    return loss.detach(), torch.autograd.grad(loss, params)


def compute(base, tokenizer, anchors, dirs, device, resume_records=None, on_progress=None):
    """Compute each anchor's pooled Gram and all requested update projections."""
    import torch

    if not set(SPECTRAL_ARMS).issubset(dirs):
        raise ValueError(f"Missing Spectral directions {SPECTRAL_ARMS}")
    if len(dirs) != len(set(dirs)):
        raise ValueError("Duplicate update direction label")

    intervention_path = Path(__file__).resolve().parents[1] / "role_gradient_decomp_20261225.py"
    spec = importlib.util.spec_from_file_location("vt_intervention", intervention_path)
    intervention = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(intervention)

    anchors = list(anchors)
    if __package__:
        from . import delta
    else:
        import delta
    delta._validate_anchors(anchors)
    hidden = intervention.hidden_parameters(base)
    if len(hidden) != 224:
        raise ValueError(f"Expected 224 hidden matrices, found {len(hidden)}")
    params = [parameter for _, parameter in hidden]
    device = torch.device(device)
    if any(
        parameter.dtype != torch.float32
        or parameter.device.type != device.type
        or (device.index is not None and parameter.device.index != device.index)
        for parameter in params
    ):
        raise ValueError("Expected the FP32 base on the requested device")

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    context = min(2048, base.config.max_position_embeddings)
    records = list(resume_records or [])
    if len(records) > len(anchors):
        raise ValueError("Progress file contains more rows than the anchor panel")
    for index, record in enumerate(records):
        if (record.get("id") != anchors[index]["id"]
                or record.get("family_id") != anchors[index]["family_id"]
                or record.get("swap_seeds") != [SWAP_SEED + 11 * index + 1,
                                                  SWAP_SEED + 11 * index + 2]):
            raise ValueError(f"Progress row {index} does not match the fixed anchor order")
    training = base.training
    grad_flags = [parameter.requires_grad for parameter in params]
    try:
        base.eval()
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(
            device.type, enabled=False
        ):
            for parameter in params:
                parameter.requires_grad_(True)
            updates, norms = _directions(hidden, dirs)
            for index in range(len(records), len(anchors)):
                row = anchors[index]
                seeds = [SWAP_SEED + 11 * index + offset for offset in (1, 2)]
                swaps = [intervention.make_swap(row, seed)[0] for seed in seeds]
                encodings = [delta._encode(tokenizer, item, context) for item in (row, *swaps)]
                records.append(
                    dict(
                        id=row["id"],
                        family_id=row["family_id"],
                        parent_id=row["parent_id"],
                        swap_seeds=seeds,
                        **_question(base, params, encodings, updates, device),
                    )
                )
                if (index + 1) % 16 == 0 or index + 1 == len(anchors):
                    print(f"Actual Spectral update projections {index + 1}/{len(anchors)}", flush=True)
                    if on_progress is not None:
                        on_progress(records)
            del updates
    finally:
        for parameter, flag in zip(params, grad_flags):
            parameter.requires_grad_(flag)
        base.train(training)

    return {
        "n_questions": len(records),
        "n_families": 16,
        "hidden_matrices": len(hidden),
        "panel": "M (training anchors)",
        "arms": {arm: ARM_LABELS.get(arm, arm) for arm in dirs},
        "direction": "W_base - W_end",
        "update_norms": norms,
        "components": [
            "shared=(swap1+swap2)/2",
            "pair=original-shared",
            "noise=swap1-swap2",
        ],
        "bootstrap": {
            "draws": DRAWS,
            "seed": BOOT_SEED,
            "unit": "family",
            "interval": "paired percentile 95%",
        },
        "pooled": summarize(records),
        "records": records,
    }


def _fit(grams, rhs, arms, width):
    """Solve pooled normal equations and paired family-bootstrap draws."""
    coefficients = np.full((len(grams), len(arms), width), np.nan, dtype=np.float64)
    valid = np.zeros(len(grams), dtype=bool)
    conditions = np.full(len(grams), np.nan, dtype=np.float64)

    for index, gram in enumerate(grams):
        eigenvalues = np.linalg.eigvalsh(gram[:width, :width])
        largest, smallest = eigenvalues[-1], eigenvalues[0]
        if not np.isfinite(eigenvalues).all() or largest <= 0:
            continue
        conditions[index] = largest / smallest if smallest > 0 else np.inf
        if smallest <= largest * np.finfo(np.float64).eps * width:
            continue
        try:
            coefficients[index] = np.linalg.solve(
                gram[:width, :width], rhs[index, :, :width].T
            ).T
        except np.linalg.LinAlgError:
            continue
        scale = np.max(np.abs(coefficients[index]))
        if not np.isfinite(coefficients[index]).all() or scale == 0:
            continue
        if np.any(np.abs(coefficients[index, :, 0]) <= 1e-12 * scale):
            continue
        valid[index] = True

    if not valid[0]:
        raise ValueError("Observed pooled Gram is singular or a shared coefficient is zero")
    kappas = np.abs(coefficients[:, :, 1] / coefficients[:, :, 0])
    usable_bootstrap = valid[1:]
    if not usable_bootstrap.any():
        raise ValueError("Every paired family-bootstrap draw failed")

    arm_results = {}
    for index, arm in enumerate(arms):
        coefficient = coefficients[0, index]
        arm_results[arm] = {
            "g": float(coefficient[0]),
            "h": float(coefficient[1]),
            "h_over_g": float(coefficient[1] / coefficient[0]),
            "kappa": float(kappas[0, index]),
            "kappa_ci95": np.quantile(
                kappas[1:, index][usable_bootstrap], [0.025, 0.975]
            ).tolist(),
            "noise_coefficient": float(coefficient[2]) if width == 3 else None,
        }

    contrast_results = {}
    for label, left, right in CONTRASTS:
        left_index, right_index = arms.index(left), arms.index(right)
        differences = kappas[:, left_index] - kappas[:, right_index]
        contrast_results[label] = {
            "estimate": float(differences[0]),
            "ci95": np.quantile(
                differences[1:][usable_bootstrap], [0.025, 0.975]
            ).tolist(),
        }

    kappas_observed = [arm_results[arm]["kappa"] for arm in SPECTRAL_ARMS]
    return {
        "gram_condition": float(conditions[0]),
        "failed_bootstrap_draws": int((~usable_bootstrap).sum()),
        "arms": arm_results,
        "contrasts": contrast_results,
        "strictly_monotone_decreasing": bool(
            kappas_observed[0] > kappas_observed[1] > kappas_observed[2]
        ),
    }


def summarize(records, draws=DRAWS, seed=BOOT_SEED, arms=SPECTRAL_ARMS):
    """Refit all arms using shared family resamples and FP64 Gram solves."""
    if not records or draws < 1 or not set(SPECTRAL_ARMS).issubset(arms):
        raise ValueError("Need records, Spectral arms and at least one bootstrap draw")
    families, family_index = np.unique(
        [record["family_id"] for record in records], return_inverse=True
    )
    arm_count = len(arms)
    gram_rows = np.asarray([record["gram"] for record in records], dtype=np.float64)
    rhs_rows = np.asarray(
        [[record["projection"][arm] for arm in arms] for record in records],
        dtype=np.float64,
    )
    if (
        gram_rows.shape != (len(records), 3, 3)
        or rhs_rows.shape != (len(records), arm_count, 3)
        or not np.isfinite(gram_rows).all()
        or not np.isfinite(rhs_rows).all()
        or not np.allclose(gram_rows, gram_rows.transpose(0, 2, 1), atol=0, rtol=1e-12)
    ):
        raise ValueError("Invalid Gram or projection records")

    family_sums = np.zeros((len(families), 9 + arm_count * 3), dtype=np.float64)
    per_question = np.concatenate(
        (gram_rows.reshape(len(records), 9), rhs_rows.reshape(len(records), arm_count * 3)),
        axis=1,
    )
    np.add.at(family_sums, family_index, per_question)
    counts = np.random.default_rng(seed).multinomial(
        len(families), np.full(len(families), 1.0 / len(families)), size=draws
    )
    weights = np.vstack((np.ones(len(families), dtype=np.int64), counts))
    totals = weights @ family_sums
    grams = totals[:, :9].reshape(-1, 3, 3)
    rhs = totals[:, 9:].reshape(-1, arm_count, 3)
    return {
        "two_component": _fit(grams, rhs, arms, 2),
        "three_component_with_noise": _fit(grams, rhs, arms, 3),
    }
