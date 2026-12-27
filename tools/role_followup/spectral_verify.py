"""Independently re-hash checkpoints and refit saved Spectral sufficient statistics."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__:
    from . import panel, report, run, sources, spectral_delta, spectral_report
else:
    import panel
    import report
    import run
    import sources
    import spectral_delta
    import spectral_report


def _fit_from_records(records, draws, seed):
    arms = spectral_delta.SPECTRAL_ARMS
    families = sorted({record["family_id"] for record in records})
    family_index = {family: index for index, family in enumerate(families)}
    sufficient = np.zeros((len(families), 18), dtype=np.float64)
    for record in records:
        gram = np.asarray(record["gram"], dtype=np.float64)
        projections = np.asarray([record["projection"][arm] for arm in arms], dtype=np.float64)
        if gram.shape != (3, 3) or projections.shape != (3, 3):
            raise ValueError(f"Wrong sufficient-statistic shape for {record['id']}")
        if not np.isfinite(gram).all() or not np.isfinite(projections).all():
            raise ValueError(f"Nonfinite sufficient statistics for {record['id']}")
        if not np.array_equal(gram, gram.T):
            raise ValueError(f"Nonsymmetric Gram for {record['id']}")
        row = np.concatenate((gram.ravel(), projections.ravel()))
        sufficient[family_index[record["family_id"]]] += row

    random = np.random.default_rng(seed)
    counts = random.multinomial(
        len(families), np.full(len(families), 1.0 / len(families)), size=draws
    )
    weights = np.concatenate((np.ones((1, len(families))), counts), axis=0)
    totals = weights @ sufficient
    grams = totals[:, :9].reshape(-1, 3, 3)
    rhs = totals[:, 9:].reshape(-1, 3, 3)
    output = {}

    for method, width in (("two_component", 2), ("three_component_with_noise", 3)):
        coefficients = np.empty((len(totals), 3, width), dtype=np.float64)
        conditions = np.empty(len(totals), dtype=np.float64)
        valid = np.ones(len(totals), dtype=bool)
        for index, (gram, projection) in enumerate(zip(grams, rhs, strict=True)):
            small = gram[:width, :width]
            eigenvalues = np.linalg.eigvalsh(small)
            if (
                not np.isfinite(eigenvalues).all()
                or eigenvalues[-1] <= 0
                or eigenvalues[0] <= eigenvalues[-1] * np.finfo(np.float64).eps * width
            ):
                valid[index] = False
                conditions[index] = np.inf
                coefficients[index] = np.nan
                continue
            conditions[index] = eigenvalues[-1] / eigenvalues[0]
            try:
                coefficients[index] = np.linalg.solve(small, projection[:, :width].T).T
            except np.linalg.LinAlgError:
                valid[index] = False
                coefficients[index] = np.nan
                continue
            if not np.isfinite(coefficients[index]).all():
                valid[index] = False
                continue
            threshold = 1e-12 * np.max(np.abs(coefficients[index]))
            if np.any(np.abs(coefficients[index, :, 0]) <= threshold):
                valid[index] = False

        if not valid[0] or not valid[1:].any():
            raise ValueError(f"Invalid pooled or bootstrap fit for {method}")
        ratio = coefficients[:, :, 1] / coefficients[:, :, 0]
        kappa = np.abs(ratio)
        arms_result = {}
        for arm_index, arm in enumerate(arms):
            arms_result[arm] = {
                "g": float(coefficients[0, arm_index, 0]),
                "h": float(coefficients[0, arm_index, 1]),
                "h_over_g": float(ratio[0, arm_index]),
                "kappa": float(kappa[0, arm_index]),
                "kappa_ci95": np.quantile(kappa[1:, arm_index][valid[1:]], [0.025, 0.975]).tolist(),
                "noise_coefficient": float(coefficients[0, arm_index, 2]) if width == 3 else None,
            }
        contrast_values = {}
        for label, left, right in spectral_delta.CONTRASTS:
            left_index = arms.index(left)
            right_index = arms.index(right)
            difference = kappa[:, left_index] - kappa[:, right_index]
            contrast_values[label] = {
                "estimate": float(difference[0]),
                "ci95": np.quantile(difference[1:][valid[1:]], [0.025, 0.975]).tolist(),
            }
        observed = [arms_result[arm]["kappa"] for arm in arms]
        output[method] = {
            "gram_condition": float(conditions[0]),
            "failed_bootstrap_draws": int((~valid[1:]).sum()),
            "arms": arms_result,
            "contrasts": contrast_values,
            "strictly_monotone_decreasing": observed[0] > observed[1] > observed[2],
        }
    return output


def _compare(left, right, path, tolerance=1e-10):
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Independent refit keys differ at {path}")
        for key in left:
            _compare(left[key], right[key], f"{path}.{key}", tolerance)
    elif isinstance(left, list):
        if len(left) != len(right):
            raise ValueError(f"Independent refit lengths differ at {path}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _compare(a, b, f"{path}[{index}]", tolerance)
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if abs(left - right) > tolerance:
            raise ValueError(f"Independent refit differs at {path}: {left} vs {right}")
    elif left != right:
        raise ValueError(f"Independent refit differs at {path}: {left!r} vs {right!r}")


def verify(root: Path):
    root = Path(root).resolve()
    panel.validate(root / "vt")
    frozen = report.load(root / "protocol.json")
    final_summary = report.load(root / "summary.json")
    expected_ids = [row["id"] for row in panel.rows(root / "vt" / "probe_M.jsonl")]
    checked = {}
    for group in spectral_report.GROUPS:
        raw = report.load(root / "raw" / f"{group}.json.gz")
        if raw.get("protocol") != frozen.get("protocol_sha256"):
            raise ValueError(f"Raw protocol mismatch for {group}")
        records, norms, _ = spectral_report._validate_raw(group, raw, expected_ids)
        if raw.get("base_revision_known") != (group in spectral_report.FORMAL_GROUPS):
            raise ValueError(f"Base revision provenance flag mismatch for {group}")
        receipts = raw["checkpoint_receipts"]
        rehashed = {}
        export_audit = {}
        for arm in ("base", *spectral_delta.SPECTRAL_ARMS):
            _, receipt = sources.stage(group, arm)
            if receipt != receipts[arm]:
                raise ValueError(f"Re-staged checkpoint receipt changed for {group}/{arm}")
            rehashed[arm] = receipt["sha256"]["model.safetensors"]
            if arm != "base":
                export_path = sources.download(group, arm, "EXPORT.json")
                export = json.loads(export_path.read_bytes())
                export_audit[arm] = {
                    "sha256": sources.sha(export_path),
                    "base_repo": export["base_repo"],
                    "base_revision": export["base_revision"],
                    "cell": export["cell"],
                }
        independent = _fit_from_records(
            records, spectral_delta.DRAWS, spectral_delta.BOOT_SEED
        )
        _compare(independent, raw["pooled"], f"{group}.worker")
        _compare(independent, final_summary["groups"][group]["fits"], f"{group}.report")
        checked[group] = {
            "questions": len(records),
            "families": len({record["family_id"] for record in records}),
            "endpoints_rehashed": len(spectral_delta.SPECTRAL_ARMS),
            "sha256": {arm: rehashed[arm] for arm in spectral_delta.SPECTRAL_ARMS},
            "export_audit": export_audit,
            "base_model_sha256": rehashed["base"],
            "maximum_fit_difference": 0.0,
        }
    result = {
        "status": "pass",
        "method": "independent FP64 family-sum and pooled-Gram refit",
        "bootstrap_draws": spectral_delta.DRAWS,
        "bootstrap_seed": spectral_delta.BOOT_SEED,
        "groups": checked,
        "endpoints_rehashed": sum(entry["endpoints_rehashed"] for entry in checked.values()),
        "checkpoint_models_rehashed": sum(
            entry["endpoints_rehashed"] + 1 for entry in checked.values()
        ),
        "question_records_rechecked": sum(entry["questions"] for entry in checked.values()),
    }
    report.save(root / "verification.json", result)
    return result


def _maximum_difference(first, second):
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Independent gradient recheck produced invalid shapes or values")
    return float(np.max(np.abs(left - right), initial=0.0))


def gradient_worker(root: Path, group: str):
    import torch

    root = Path(root).resolve()
    target = root / "gradient_recheck" / f"{group}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    frozen = report.load(root / "protocol.json")
    raw = report.load(root / "raw" / f"{group}.json.gz")
    if raw.get("protocol") != frozen.get("protocol_sha256"):
        raise ValueError(f"Raw protocol mismatch for {group}")
    expected_ids = [row["id"] for row in panel.rows(root / "vt" / "probe_M.jsonl")]
    records, _, _ = spectral_report._validate_raw(group, raw, expected_ids)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each gradient recheck worker must see one allocated GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")

    folders = {}
    for arm in ("base", *spectral_delta.SPECTRAL_ARMS):
        folder, receipt = sources.stage(group, arm)
        if receipt != raw["checkpoint_receipts"][arm]:
            raise ValueError(f"Checkpoint receipt changed during gradient recheck: {group}/{arm}")
        folders[arm] = folder

    model, tokenizer = run.load_model(folders["base"], device)
    try:
        repeated = spectral_delta.compute(
            model,
            tokenizer,
            panel.rows(root / "vt" / "probe_M.jsonl"),
            {arm: folders[arm] for arm in spectral_delta.SPECTRAL_ARMS},
            device,
        )
    finally:
        del model, tokenizer
        torch.cuda.empty_cache()

    maximum = {"loss": 0.0, "gram": 0.0, "projection": 0.0, "update_norm": 0.0}
    for old, new in zip(records, repeated["records"], strict=True):
        for key in ("id", "family_id", "parent_id", "swap_seeds", "target_tokens"):
            if old[key] != new[key]:
                raise ValueError(f"Gradient recheck input metadata changed for {group}/{old['id']}")
        maximum["loss"] = max(maximum["loss"], _maximum_difference(old["loss"], new["loss"]))
        maximum["gram"] = max(maximum["gram"], _maximum_difference(old["gram"], new["gram"]))
        for arm in spectral_delta.SPECTRAL_ARMS:
            maximum["projection"] = max(
                maximum["projection"],
                _maximum_difference(old["projection"][arm], new["projection"][arm]),
            )
    for arm in spectral_delta.SPECTRAL_ARMS:
        maximum["update_norm"] = max(
            maximum["update_norm"],
            abs(raw["update_norms"][arm] - repeated["update_norms"][arm]),
        )
    if max(maximum.values()) > 1e-10:
        raise ValueError(f"Gradient recheck differs for {group}: {maximum}")
    result = {
        "group": group,
        "status": "pass",
        "questions": len(records),
        "spectral_endpoints_recomputed": len(spectral_delta.SPECTRAL_ARMS),
        "max_abs_difference": maximum,
        "tolerance": 1e-10,
        "gradient_rechecks": "FP32 eager, TF32 disabled, repeated on the same fixed base and panel",
    }
    report.save(target, result)
    return result


def launch_gradient_rechecks(root: Path, gpus):
    import torch

    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Pass distinct visible GPU indices for the independent gradient pass")
    if any(index < 0 or index >= torch.cuda.device_count() for index in gpus):
        raise ValueError("GPU index is not visible to this process")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else [
        str(index) for index in range(torch.cuda.device_count())
    ]
    logs = Path(root) / "logs"
    logs.mkdir(exist_ok=True)
    groups = spectral_report.GROUPS

    def lane(lane_index):
        failures = []
        for group in groups[lane_index::len(gpus)]:
            environment = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=devices[gpus[lane_index]],
                TOKENIZERS_PARALLELISM="false",
            )
            with (logs / f"gradient-recheck-{group}.log").open("a", encoding="utf-8") as log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--root",
                        str(Path(root).resolve()),
                        "--gradient-worker",
                        "--group",
                        group,
                    ],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if process.returncode:
                failures.append(group)
        return failures

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        failures = [group for group_list in pool.map(lane, range(len(gpus))) for group in group_list]
    if failures:
        raise RuntimeError(f"Gradient recheck failures: {failures}")

    verification_path = Path(root) / "verification.json"
    verification = report.load(verification_path)
    checks = {
        group: report.load(Path(root) / "gradient_recheck" / f"{group}.json")
        for group in groups
    }
    if any(check.get("status") != "pass" for check in checks.values()):
        raise ValueError("Not all independent gradient rechecks passed")
    verification["gradient_recheck"] = {
        "status": "pass",
        "groups": checks,
        "spectral_endpoints_recomputed": sum(
            check["spectral_endpoints_recomputed"] for check in checks.values()
        ),
    }
    report.save(verification_path, verification)
    return verification["gradient_recheck"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/spectral_delta_kappa_20261227"))
    parser.add_argument("--recompute-gradients", action="store_true")
    parser.add_argument("--gradient-worker", action="store_true")
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--group", choices=spectral_report.GROUPS)
    args = parser.parse_args()
    if args.gradient_worker:
        if not args.group:
            parser.error("--gradient-worker requires --group")
        print(gradient_worker(args.root, args.group))
        return
    if args.recompute_gradients:
        if not args.gpus:
            parser.error("--recompute-gradients requires --gpus")
        print(launch_gradient_rechecks(args.root, args.gpus))
        return
    print(verify(args.root))


if __name__ == "__main__":
    main()
