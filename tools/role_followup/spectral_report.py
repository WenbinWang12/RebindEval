"""Recompute and report the archived three-arm Spectral delta study."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from . import panel, spectral_delta, sources
else:
    import panel
    import spectral_delta
    import sources


GROUPS = (
    "130m-adamw",
    "130m-muon",
    "300m-adamw",
    "300m-muon",
    "520m-adamw",
    "520m-muon",
)
FORMAL_GROUPS = ("300m-adamw", "300m-muon", "520m-adamw", "520m-muon")
EXPLORATORY_GROUPS = ("130m-adamw", "130m-muon")
SPECTRAL_ARMS = spectral_delta.SPECTRAL_ARMS
ARM_POWER = {"spectral_p0": 0.0, "spectral_p05": 0.5, "spectral_p1": 1.0}
G2_COUNTS = {
    "130m-adamw": (81, 93, 105),
    "130m-muon": (102, 190, 213),
    "300m-adamw": (153, 182, 202),
    "300m-muon": (147, 261, 277),
    "520m-adamw": (123, 274, 334),
    "520m-muon": (181, 373, 400),
}
G2_DENOMINATOR = 768
FIT_NAMES = ("two_component", "three_component_with_noise")
FIT_LABELS = {
    "two_component": "双分量",
    "three_component_with_noise": "加入噪声分量",
}
CONTRAST_LABELS = {
    "p0_minus_p1": "κ(p=0)−κ(p=1)",
    "p0_minus_p05": "κ(p=0)−κ(p=0.5)",
    "p05_minus_p1": "κ(p=0.5)−κ(p=1)",
}
GROUP_COLORS = {
    "130m-adamw": "#386cb0",
    "130m-muon": "#f0027f",
    "300m-adamw": "#7fc97f",
    "300m-muon": "#beaed4",
    "520m-adamw": "#fdc086",
    "520m-muon": "#bf5b17",
}


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _atomic_text(path, payload)


def _atomic_text(path: Path, payload: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".part"
    ) as stream:
        temp_path = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, path)


def _atomic_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False, suffix=".part"
    ) as stream:
        temp_path = Path(stream.name)
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="raise", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, path)


def _load_json_gzip(path: Path):
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _receipt_map(raw):
    receipts = raw.get("checkpoint_receipts", raw.get("receipts", {}))
    if not isinstance(receipts, dict):
        raise ValueError("checkpoint receipts must be a mapping")
    return receipts


def _validate_receipts(group, receipts):
    required = {"base", *SPECTRAL_ARMS}
    if not required.issubset(receipts):
        raise ValueError(f"Missing checkpoint receipts for {group}: {sorted(required - set(receipts))}")
    expected_power = {"spectral_p0": 0.0, "spectral_p05": 0.5, "spectral_p1": 1.0}
    for arm in required:
        receipt = receipts[arm]
        hashes = receipt.get("sha256", {})
        model_hash = hashes.get("model.safetensors")
        if not isinstance(model_hash, str) or len(model_hash) != 64:
            raise ValueError(f"Missing model.safetensors hash in {group}/{arm}")
        if receipt.get("revision") != sources.REVISIONS.get(sources.GROUPS[group]["size"]):
            if arm != "base":
                raise ValueError(f"Wrong endpoint revision in {group}/{arm}")
        if arm == "base":
            continue
        cell = receipt.get("cell", {})
        expected = {
            "arm": arm,
            "steps": 682,
            "rotation": 0,
            "order_seed": 20261021,
            "spectral_power": expected_power[arm],
            "spectral_anneal_steps": 0,
        }
        if any(cell.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong training cell metadata in {group}/{arm}")


def _validate_raw(group, raw, expected_ids):
    if raw.get("group") != group:
        raise ValueError(f"Wrong result group in {group}: {raw.get('group')!r}")
    records = raw.get("records")
    if not isinstance(records, list) or len(records) != 256:
        raise ValueError(f"Expected all 256 M anchors in {group}")
    if [record.get("id") for record in records] != list(
        dict.fromkeys(record.get("id") for record in records)
    ):
        raise ValueError(f"Duplicate or missing anchor IDs in {group}")
    if [record.get("id") for record in records] != expected_ids:
        raise ValueError(f"Anchor IDs or original order differ from probe_M in {group}")
    if any(set(SPECTRAL_ARMS) - set(record.get("projection", {})) for record in records):
        raise ValueError(f"A spectral projection is missing in {group}")
    counts = {family: 0 for family in (f"vt{i:02d}" for i in range(16))}
    for record in records:
        family = record.get("family_id")
        if family not in counts:
            raise ValueError(f"Unexpected family {family!r} in {group}")
        counts[family] += 1
    if set(counts.values()) != {16}:
        raise ValueError(f"Expected 16 anchors per family in {group}")
    norms = raw.get("update_norms", {})
    if any(not np.isfinite(norms.get(arm, np.nan)) or norms[arm] <= 0 for arm in SPECTRAL_ARMS):
        raise ValueError(f"Missing or invalid update norm in {group}")
    receipts = _receipt_map(raw)
    _validate_receipts(group, receipts)
    return records, norms, receipts


def _check_worker_summary(raw, recomputed):
    old = raw.get("pooled")
    if old is None:
        return {"checked": False, "max_abs_difference": None}
    differences = []
    for method in FIT_NAMES:
        if method not in old:
            raise ValueError(f"Worker pooled fit missing {method}")
        for arm in SPECTRAL_ARMS:
            for key in ("g", "h", "h_over_g", "kappa"):
                difference = abs(old[method]["arms"][arm][key] - recomputed[method]["arms"][arm][key])
                differences.append(difference)
            differences.extend(
                abs(left - right)
                for left, right in zip(
                    old[method]["arms"][arm]["kappa_ci95"],
                    recomputed[method]["arms"][arm]["kappa_ci95"],
                    strict=True,
                )
            )
        for contrast in CONTRAST_LABELS:
            differences.append(
                abs(
                    old[method]["contrasts"][contrast]["estimate"]
                    - recomputed[method]["contrasts"][contrast]["estimate"]
                )
            )
            differences.extend(
                abs(left - right)
                for left, right in zip(
                    old[method]["contrasts"][contrast]["ci95"],
                    recomputed[method]["contrasts"][contrast]["ci95"],
                    strict=True,
                )
            )
        if abs(old[method]["gram_condition"] - recomputed[method]["gram_condition"]) > 1e-10:
            raise ValueError(f"Gram condition changed during independent refit for {method}")
    maximum = max(differences, default=0.0)
    if maximum > 1e-10:
        raise ValueError(f"Worker and independent pooled fits differ by {maximum}")
    return {"checked": True, "max_abs_difference": maximum}


def _per_arm_rows(group, fits, norms, receipts):
    cohort = "正式" if group in FORMAL_GROUPS else "探索性"
    g2_counts = G2_COUNTS[group]
    rows = []
    for fit_name in FIT_NAMES:
        fit = fits[fit_name]
        for arm, count in zip(SPECTRAL_ARMS, g2_counts):
            result = fit["arms"][arm]
            cell = receipts[arm]["cell"]
            lower, upper = result["kappa_ci95"]
            rows.append(
                {
                    "group": group,
                    "cohort": cohort,
                    "fit": fit_name,
                    "fit_label": FIT_LABELS[fit_name],
                    "arm": arm,
                    "p": ARM_POWER[arm],
                    "main_lr": cell["main_lr"],
                    "aux_lr": cell["aux_lr"],
                    "kappa": result["kappa"],
                    "kappa_ci95_lower": lower,
                    "kappa_ci95_upper": upper,
                    "g": result["g"],
                    "h": result["h"],
                    "h_over_g": result["h_over_g"],
                    "noise_coefficient": result["noise_coefficient"],
                    "update_norm": norms[arm],
                    "gram_condition": fit["gram_condition"],
                    "failed_bootstrap_draws": fit["failed_bootstrap_draws"],
                    "g2_valid_count": count,
                    "g2_denominator": G2_DENOMINATOR,
                    "g2_accuracy": count / G2_DENOMINATOR,
                    "g2_accuracy_pct": 100 * count / G2_DENOMINATOR,
                }
            )
    return rows


def _contrast_rows(group, fits):
    cohort = "正式" if group in FORMAL_GROUPS else "探索性"
    rows = []
    for fit_name in FIT_NAMES:
        fit = fits[fit_name]
        for name, label in CONTRAST_LABELS.items():
            result = fit["contrasts"][name]
            rows.append(
                {
                    "group": group,
                    "cohort": cohort,
                    "fit": fit_name,
                    "fit_label": FIT_LABELS[fit_name],
                    "contrast": name,
                    "contrast_label": label,
                    "difference": result["estimate"],
                    "ci95_lower": result["ci95"][0],
                    "ci95_upper": result["ci95"][1],
                    "gram_condition": fit["gram_condition"],
                    "failed_bootstrap_draws": fit["failed_bootstrap_draws"],
                }
            )
    return rows


def _question_rows(group, records):
    rows = []
    for index, record in enumerate(records):
        gram = np.asarray(record["gram"], dtype=np.float64)
        row = {
            "group": group,
            "question_index": index,
            "question_id": record["id"],
            "family_id": record["family_id"],
            "parent_id": record["parent_id"],
            "loss_original": record["loss"][0],
            "loss_swap1": record["loss"][1],
            "loss_swap2": record["loss"][2],
            "G_ss": gram[0, 0],
            "G_sh": gram[0, 1],
            "G_sn": gram[0, 2],
            "G_hh": gram[1, 1],
            "G_hn": gram[1, 2],
            "G_nn": gram[2, 2],
        }
        for arm in SPECTRAL_ARMS:
            projection = record["projection"][arm]
            label = ARM_POWER[arm]
            suffix = str(label).replace(".", "p")
            row[f"proj_g_p{suffix}"] = projection[0]
            row[f"proj_h_p{suffix}"] = projection[1]
            row[f"proj_n_p{suffix}"] = projection[2]
        rows.append(row)
    return rows


def _plot_kappa(path, results):
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    x = np.asarray([0.0, 0.5, 1.0])
    for axis, method in zip(axes, FIT_NAMES):
        for group in GROUPS:
            fit = results[group]["fits"][method]
            values = np.asarray([fit["arms"][arm]["kappa"] for arm in SPECTRAL_ARMS])
            lower = np.asarray([fit["arms"][arm]["kappa_ci95"][0] for arm in SPECTRAL_ARMS])
            upper = np.asarray([fit["arms"][arm]["kappa_ci95"][1] for arm in SPECTRAL_ARMS])
            axis.plot(x, values, marker="o", linewidth=1.5, color=GROUP_COLORS[group], label=group)
            axis.vlines(x, lower, upper, linewidth=1.0, color=GROUP_COLORS[group])
            axis.hlines(lower, x - 0.025, x + 0.025, linewidth=1.0, color=GROUP_COLORS[group])
            axis.hlines(upper, x - 0.025, x + 0.025, linewidth=1.0, color=GROUP_COLORS[group])
        axis.set_title(
            "Two-component fit" if method == "two_component" else "Fit with noise component"
        )
        axis.set_xlabel("Spectral exponent p")
        axis.set_xticks(x, ["0", "0.5", "1"])
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("κ = |h/g|")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_rebind(path):
    figure, axis = plt.subplots(figsize=(8.3, 5.3))
    x = np.asarray([0.0, 0.5, 1.0])
    for group in GROUPS:
        values = 100 * np.asarray(G2_COUNTS[group], dtype=float) / G2_DENOMINATOR
        axis.plot(x, values, marker="o", linewidth=1.6, color=GROUP_COLORS[group], label=group)
    axis.set_xlabel("Spectral exponent p")
    axis.set_ylabel("G2 valid-trace accuracy (%)")
    axis.set_xticks(x, ["0", "0.5", "1"])
    axis.set_ylim(0, 65)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_correspondence(path, results):
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    markers = {"spectral_p0": "o", "spectral_p05": "s", "spectral_p1": "^"}
    for axis, method in zip(axes, FIT_NAMES):
        for group in GROUPS:
            values = results[group]["fits"][method]["arms"]
            for arm, count in zip(SPECTRAL_ARMS, G2_COUNTS[group]):
                axis.scatter(
                    values[arm]["kappa"],
                    100 * count / G2_DENOMINATOR,
                    marker=markers[arm],
                    s=50,
                    color=GROUP_COLORS[group],
                    edgecolor="black",
                    linewidth=0.35,
                    label=group if arm == SPECTRAL_ARMS[0] else None,
                )
        axis.set_title(
            "Two-component fit" if method == "two_component" else "Fit with noise component"
        )
        axis.set_xlabel("κ = |h/g|")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("G2 valid-trace accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _monotonic_counts(results, cohorts):
    selected = [group for group in GROUPS if results[group]["cohort"] in cohorts]
    return {
        method: {
            "n": len(selected),
            "strictly_decreasing_groups": [
                group
                for group in selected
                if results[group]["fits"][method]["strictly_monotone_decreasing"]
            ],
            "count": sum(
                results[group]["fits"][method]["strictly_monotone_decreasing"]
                for group in selected
            ),
        }
        for method in FIT_NAMES
    }


def _markdown_table(results, groups):
    lines = [
        "| 基座 | κ(p=0) | κ(p=0.5) | κ(p=1) | 严格递减 |",
        "|---|---:|---:|---:|---|",
    ]
    for group in groups:
        fit = results[group]["fits"]["two_component"]
        values = [fit["arms"][arm]["kappa"] for arm in SPECTRAL_ARMS]
        intervals = [fit["arms"][arm]["kappa_ci95"] for arm in SPECTRAL_ARMS]
        numbers = [f"{value:.6f} [{ci[0]:.6f}, {ci[1]:.6f}]" for value, ci in zip(values, intervals)]
        lines.append(
            f"| {group} | {numbers[0]} | {numbers[1]} | {numbers[2]} | "
            f"{'是' if fit['strictly_monotone_decreasing'] else '否'} |"
        )
    return "\n".join(lines)


def _readme(results, summary):
    counts_two = summary["monotonic_counts"]["all_groups"]["two_component"]
    counts_three = summary["monotonic_counts"]["all_groups"]["three_component_with_noise"]
    formal_two = summary["monotonic_counts"]["formal"]["two_component"]
    formal_three = summary["monotonic_counts"]["formal"]["three_component_with_noise"]
    acceptance = summary["legacy_two_arm_validation"]
    positive_intervals = sum(row["ci95_lower"] > 0 for row in summary["paired_contrasts"])
    lines = [
        "# VarTrace Spectral 实际更新投影补充实验",
        "",
        "设置为 VarTrace E4F、block `k0-o21`、rotation 0、order_seed 20261021、step 682，谱退火步数为 0。每个基座使用原顺序的 256 个 probe_M 训练锚点，每家族 16 题。方向是实际训练位移 `D_p = W_base - W_end,p`，使用 224 个 hidden matrices、FP32、eager attention，并关闭 TF32。三个梯度分别为原题与两次名字置换，随机种子为 `20261225 + 11*i + 1/2`。",
        "",
        "主拟合使用 `D_p ≈ gS + hH`，报告 `κ = |h/g|`。噪声稳健性拟合增加 `nN`。Gram 与投影跨题汇总后用 FP64 求解。20,000 次 paired family bootstrap 以 16 个家族为重采样单位，seed 为 20261227，三谱指数共享抽样。置信区间为 percentile 95% CI。",
        "",
        "300M 与 520M 四组列为正式分析。130M 两组的原始 EXPORT 未给出明确 base_revision，因此列为探索性结果。谱指数对应 checkpoint 使用各自归档学习率，结果是机制一致性证据。",
        "",
        "## 正式结果",
        "",
        _markdown_table(results, FORMAL_GROUPS),
        "",
        "## 探索性结果",
        "",
        _markdown_table(results, EXPLORATORY_GROUPS),
        "",
        f"双分量严格递减为 {counts_two['count']}/{counts_two['n']} 组，加入噪声分量后为 {counts_three['count']}/{counts_three['n']} 组。正式四组分别为 {formal_two['count']}/4 与 {formal_three['count']}/4。",
        f"两种拟合合计 {positive_intervals}/{len(summary['paired_contrasts'])} 项 κ 差的配对 95% CI 完全位于零以上。",
        "",
        "G2 有效推理准确率使用已核验的 768 条分母和用户提供的六组计数。κ 与准确率的对应图为描述性对应关系。",
        f"G2 准确率严格递增为 {summary['g2_accuracy_monotonic_groups']['count']}/{summary['g2_accuracy_monotonic_groups']['n']} 组。各 arm 的 main_lr 与 aux_lr 记录在 `per_arm.csv`。不同的归档学习率将结论限定为机制一致性证据。",
        "",
        "## 验收与复算",
        "",
        f"300m-adamw 双臂验收复现的 Muon−AdamW Δκ 为 {acceptance['two_component_delta_kappa']:+.10f}，加入噪声后为 {acceptance['three_component_delta_kappa']:+.10f}，两项均达到 0.0001 的误差要求。",
        "",
        "若结果目录缺少 `vt/`，先从仓库根目录生成数据，再从已归档的逐题统计重算报告。最后一个命令使用固定 checkpoint 复验哈希并独立求解 pooled Gram。",
        "",
        "```bash",
        'OUT=results/spectral_delta_kappa_20261227',
        'python3 tools/e4f_code/vartrace/vt_generate.py --out "$OUT/vt"',
        'python3 -m tools.role_followup.spectral_report --root "$OUT"',
        'HF_ENDPOINT=https://hf-mirror.com python3 -m tools.role_followup.spectral_verify --root "$OUT"',
        "```",
        "",
        "## 文件",
        "",
        "- `summary.json` 保存每组拟合、配对对比、严格单调计数及独立复算检查。",
        "- `per_arm.csv` 保存每个基座、谱指数、拟合方式的 κ、95% CI、g、h、h/g、噪声系数、更新范数和 Gram 条件数。",
        "- `paired_contrasts.csv` 保存三个 κ 差及配对 95% CI。",
        "- `per_question_gram_projection.csv` 保存逐题 Gram 和投影 sufficient statistics。",
        "- `raw/` 保存 256 题结果记录、checkpoint receipt 与输入哈希。",
        "- `verification.json` 保存独立 FP64 复算与 18 个 Spectral checkpoint 的复验哈希。",
        "- `gradient_recheck/` 保存第二轮逐题梯度、Gram、投影与更新范数复算差值。",
        "- `kappa_by_p.png`、`rebind_accuracy_by_p.png`、`kappa_vs_rebind_accuracy.png` 为结果图。",
        "",
        "三个 CSV 与 summary 由逐题记录重新生成，并检查了记录数、家族计数、checkpoint receipt 与运行器内 pooled fit。",
    ]
    return "\n".join(lines) + "\n"


def build(root: Path):
    root = Path(root).resolve()
    raw_dir = root / "raw"
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    per_arm = []
    contrasts = []
    question_rows = []
    receipt_summary = {}
    acceptance = None
    panel.validate(root / "vt")
    expected_ids = [row["id"] for row in panel.rows(root / "vt" / "probe_M.jsonl")]

    for group in GROUPS:
        source_path = raw_dir / f"{group}.json.gz"
        raw = _load_json_gzip(source_path)
        if group == "300m-adamw":
            acceptance = raw["legacy_two_arm_validation"]
            if not acceptance["passed"]:
                raise ValueError("300m-adamw two-arm acceptance failed")
        records, norms, receipts = _validate_raw(group, raw, expected_ids)
        fits = spectral_delta.summarize(records, draws=spectral_delta.DRAWS, seed=spectral_delta.BOOT_SEED)
        independent_check = _check_worker_summary(raw, fits)
        cohort = "正式" if group in FORMAL_GROUPS else "探索性"
        result = {
            "cohort": cohort,
            "fits": fits,
            "update_norms": {arm: norms[arm] for arm in SPECTRAL_ARMS},
            "base_revision_known": group in FORMAL_GROUPS,
            "checkpoint_receipts": receipts,
            "independent_refit_check": independent_check,
            "n_questions": len(records),
            "family_counts": {
                family: sum(record["family_id"] == family for record in records)
                for family in sorted({record["family_id"] for record in records})
            },
        }
        results[group] = result
        receipt_summary[group] = receipts
        per_arm.extend(_per_arm_rows(group, fits, norms, receipts))
        contrasts.extend(_contrast_rows(group, fits))
        question_rows.extend(_question_rows(group, records))

    monotonic_counts = {
        "all_groups": _monotonic_counts(results, {"正式", "探索性"}),
        "formal": _monotonic_counts(results, {"正式"}),
        "exploratory": _monotonic_counts(results, {"探索性"}),
    }
    g2_accuracy_monotonic_groups = {
        "n": len(GROUPS),
        "groups": [
            group
            for group in GROUPS
            if G2_COUNTS[group][0] < G2_COUNTS[group][1] < G2_COUNTS[group][2]
        ],
        "count": sum(
            G2_COUNTS[group][0] < G2_COUNTS[group][1] < G2_COUNTS[group][2]
            for group in GROUPS
        ),
    }
    summary = {
        "experiment": "VarTrace Spectral actual-update kappa decomposition",
        "setting": {
            "task": "VarTrace E4F",
            "block": "k0-o21",
            "rotation": 0,
            "order_seed": 20261021,
            "step": 682,
            "spectral_anneal_steps": 0,
            "panel": "probe_M.jsonl",
            "questions": 256,
            "families": 16,
            "questions_per_family": 16,
            "hidden_matrices": 224,
            "direction": "W_base - W_end,p",
            "bootstrap_draws": spectral_delta.DRAWS,
            "bootstrap_seed": spectral_delta.BOOT_SEED,
        },
        "cohorts": {"formal": list(FORMAL_GROUPS), "exploratory": list(EXPLORATORY_GROUPS)},
        "g2_rebind": {
            group: {
                arm: {"valid_count": count, "denominator": G2_DENOMINATOR,
                      "accuracy": count / G2_DENOMINATOR}
                for arm, count in zip(SPECTRAL_ARMS, G2_COUNTS[group])
            }
            for group in GROUPS
        },
        "g2_mean_accuracy_pct": {
            arm: float(
                np.mean(
                    [G2_COUNTS[group][index] / G2_DENOMINATOR * 100 for group in GROUPS]
                )
            )
            for index, arm in enumerate(SPECTRAL_ARMS)
        },
        "monotonic_counts": monotonic_counts,
        "g2_accuracy_monotonic_groups": g2_accuracy_monotonic_groups,
        "legacy_two_arm_validation": acceptance,
        "paired_contrasts": contrasts,
        "groups": results,
        "checkpoint_receipts": receipt_summary,
    }

    _atomic_json(root / "summary.json", summary)
    _atomic_csv(
        root / "per_arm.csv",
        [
            "group", "cohort", "fit", "fit_label", "arm", "p", "kappa",
            "main_lr", "aux_lr",
            "kappa_ci95_lower", "kappa_ci95_upper", "g", "h", "h_over_g",
            "noise_coefficient", "update_norm", "gram_condition", "failed_bootstrap_draws",
            "g2_valid_count", "g2_denominator", "g2_accuracy", "g2_accuracy_pct",
        ],
        per_arm,
    )
    _atomic_csv(
        root / "paired_contrasts.csv",
        [
            "group", "cohort", "fit", "fit_label", "contrast", "contrast_label",
            "difference", "ci95_lower", "ci95_upper", "gram_condition",
            "failed_bootstrap_draws",
        ],
        contrasts,
    )
    _atomic_csv(
        root / "per_question_gram_projection.csv",
        [
            "group", "question_index", "question_id", "family_id", "parent_id",
            "loss_original", "loss_swap1", "loss_swap2", "G_ss", "G_sh", "G_sn",
            "G_hh", "G_hn", "G_nn", "proj_g_p0p0", "proj_h_p0p0", "proj_n_p0p0",
            "proj_g_p0p5", "proj_h_p0p5", "proj_n_p0p5", "proj_g_p1p0",
            "proj_h_p1p0", "proj_n_p1p0",
        ],
        question_rows,
    )
    _plot_kappa(root / "kappa_by_p.png", results)
    _plot_rebind(root / "rebind_accuracy_by_p.png")
    _plot_correspondence(root / "kappa_vs_rebind_accuracy.png", results)
    _atomic_text(root / "README_zh.md", _readme(results, summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/spectral_delta_kappa_20261227"),
    )
    args = parser.parse_args()
    summary = build(args.root)
    print(json.dumps(summary["monotonic_counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
