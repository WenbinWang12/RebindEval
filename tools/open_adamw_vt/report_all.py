"""Rebuild a local report from completed, integrity-checked evaluation files."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from audit_selection import LITTLE_HARDWARE, audit, check_little_gpu
from compare import ARMS, FULL, compare, read
from first_answer import diagnostic
from grid_report import baseline, check_pair_devices, save
from interaction import across_blocks, interaction
from rescore import rescore, vt_rescore
from sources import MODELS, ORIGINAL, pretraining


def fmt(rate):
    return f"{rate:.0e}".replace("e-0", "e-")


def interval(value, ci):
    return f"{value:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def release_name(repo):
    name = repo.split("/")[-1].split("-intermediate")[0].replace("1_8B", "1.8B")
    return {"unfiltered-1.3b-base": "LittleLearner-1.3B 未过滤",
            "unfiltered-5b-base": "LittleLearner-5B 未过滤"}.get(name, name)


def status(d):
    if d["missing"]:
        return "待完成"
    if d["unresolved_boundary"]:
        return "边界未定"
    if d["extend_lr"]:
        return "待扩展"
    return "已选定" if d["final"] else "无合格率"


def pattern(metrics):
    p = metrics["probes"]
    if max(abs(p[k]["gap_pp"]) for k in ("M", "G1")) > 3:
        return "拟合差距超过 3 pp"
    gap = p["G2"]["gap_pp"]
    return "拟合接近，Muon 较低" if gap < 0 else "拟合接近，Muon 较高" if gap > 0 else "拟合接近，持平"


def highlights(details):
    completed = [m for m in details.values() if "across_blocks" in m]
    if not completed:
        return []
    matched = []
    for m in completed:
        if all(m[k]["pattern"] == "拟合接近，Muon 较低" for k in ("grid", "replicate")):
            matched.append(release_name(m["repo"]))
    n = len(completed)
    gap = [m["across_blocks"]["probes"]["G2"]["gap_pp"] for m in completed]
    eff = [m["across_blocks"]["interaction_logodds"] for m in completed]
    def counts(values):
        return (sum(v["mean"] < 0 for v in values), sum(v["ci95"][1] < 0 for v in values))
    g, gc = counts(gap)
    e, ec = counts(eff)
    rows = [m[k]["valid_output_format"][a][p] for m in details.values()
            for k in ("grid", "replicate") if k in m for a in ARMS for p in FULL]
    return [
        "## 主要结果", "",
        f"已完成两轮的 {n} 款基座中，{len(matched)} 款在两轮都满足 Train、Seen 各差不超过 3 个百分点，"
        "且 Muon 微调的 Rebind 有效推导率更低。" + ("符合者为 " + "、".join(matched) + "。" if matched else ""), "",
        f"按每款基座的两轮均值计，Rebind 差值有 {g}/{n} 为负，{gc}/{n} 的 95% 区间完全低于零。"
        f"对应的对数胜算交互项有 {e}/{n} 为负，{ec}/{n} 的 95% 区间完全低于零。"
        "各基座共用题目，计数仅作描述。此处仅比较完整一轮训练后的结果，未做等训练损失比较。", "",
        f"入选配对共 {len(rows) // (len(ARMS) * len(FULL))} 组。微调后判为有效的 "
        f"{sum(r['valid'] for r in rows):,} 条生成中，{sum(r['valid_without_lines'] for r in rows)} 条没有识别出赋值行，"
        f"{sum(r['valid'] - r['standalone_integer'] for r in rows)} 条的答案字段含独立整数以外的内容。", "",
        "[结果图](scan.pdf) · [模型来源与实验说明](README.md)", "",
    ]


def format_check(cell, step):
    """Describe valid outputs without changing their official scores."""
    result = {}
    for probe in FULL:
        counts = Counter()
        standalone = 0
        file = cell / f"step{step:04d}_{probe}.jsonl"
        with file.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row["valid"]:
                    prefix, _, answer = row["generated_text"].partition("Answer:")
                    counts[len(vt_rescore.LINE.findall(prefix))] += 1
                    standalone += bool(re.fullmatch(r"-?\d+", answer.strip()))
        result[probe] = dict(valid=sum(counts.values()), standalone_integer=standalone,
                             valid_without_lines=counts[0], lines_histogram=dict(counts))
    return result


def measure(folder, data, model, chosen, base, rates, schedule):
    result = compare(folder, model, 682, selected=chosen)
    check_pair_devices(folder, model, chosen, result)
    if (result["schedule"] != schedule or result["revision"] != base["revision"]
            or result["repo"] != base["repo"]):
        raise ValueError(f"Inconsistent pairing in {folder.name}/{model}")
    for arm, cell in chosen.items():
        config = read(folder / cell / "config.json")
        zero = read(folder.parent / "grid" / (model + "_base") / "config.json")
        allowed_device = (zero["gpu"] in LITTLE_HARDWARE if model == "little5b"
                          else config["gpu"] == zero["gpu"])
        if (not allowed_device or any(config[k] != zero[k] for k in ("torch", "transformers", "autocast"))
                or config["data"]["eos_token_id"] != zero["eos_token_id"]
                or any(config["code_sha256"][k] != zero["code_sha256"][k]
                       for k in ("probes.py", "vt_task.py", "vt_generate.py", "vt_rescore.py"))):
            raise ValueError(f"Evaluation settings changed since step zero for {model}/{arm}")
        selected = read(folder.parent / "grid" / cell / "config.json")
        expected_code = dict(selected["code_sha256"])
        if folder.name == "replicate":
            # The second block has no validation pass.
            expected_code.pop("selection_probes.py")
            # The two earliest sweeps had rotation 0 hard-coded. Their frozen
            # trainer acquired only the --rotation argument for these repeats.
            if (model in ORIGINAL and expected_code["train.py"] ==
                    "3ff223ce4f7e0eae6a696c9549f461b68858f7e6908334a86e9ab374eb10c8a7"):
                expected_code["train.py"] = "f3892d3a217befc64a1e9d99093a3fd01f7ba5c7746d8b3df036a26f6471bc3d"
        if (config["lr"] != rates[arm] or config["aux_lr"] != 3e-5 or config["weight_decay"]
                or config["code_sha256"] != expected_code or config["with_val"] != (folder.name == "grid")
                or any(config[k] != selected[k] for k in (
                    "microbatch", "offload", "partition", "cuda", "fp32_matmul",
                    "warmup", "schedule_steps", "clip"))):
            raise ValueError(f"Inconsistent training or device for {model}/{arm}")
    rescore(data, folder, model, 682, selected=chosen)
    extra = interaction(folder, chosen)
    primary = extra["metrics"]["valid"]
    for pr in FULL:
        if abs(result["probes"][pr]["valid"]["gap_pp"] - primary["probes"][pr]["gap_pp"]) > 1e-8:
            raise ValueError(f"Scoring conflict for {pr}")
    result["selected_cells"] = chosen
    result["valid_output_format"] = {a: format_check(folder / key, 682) for a, key in chosen.items()}
    result["interaction"] = extra
    result["pattern"] = pattern(primary)
    return result


def report(grid, data, out):
    out.mkdir(exist_ok=True, parents=True)
    audit_result = audit(grid, data)
    decisions = {(d["model"], d["arm"]): d for d in audit_result["decisions"]}
    bases, sweep, pairs, state, averages, diagnostics = [], [], [], [], [], []
    details, hardware = {}, []
    for model, (repo, rev) in MODELS.items():
        label = release_name(repo)
        source = pretraining(repo)
        lr = {arm: decisions[model, arm] for arm in ARMS}
        entry = details[model] = dict(repo=repo, revision=rev, pretrain_optimizer=source, selection=lr)
        label = f"{label} | {source}"
        for arm, d in lr.items():
            for row in d["rows"]:
                mark = "入选" if d["final"] and row["cell"] == d["best_cell"] else ("合格" if row["eligible"] else "未达门槛")
                sweep.append(f"| {label} | {arm} | {fmt(row['lr'])} | {row['g1']:.2f} | "
                             f"{row['g1_all']:.2f} | {row['namex']:.2f} | {row['bothx']:.2f} | {row['score']:.2f} | {mark} |")
        ready = (grid / (model + "_base") / "COMPLETE.json").exists()
        if ready:
            b = entry["base"] = baseline(grid, data, model)
            if model == "little5b":
                device = read(grid / (model + "_base") / "config.json")["gpu"]
                if device not in LITTLE_HARDWARE:
                    raise ValueError("Unexpected LittleLearner-5B baseline GPU")
                b["gpu"] = device
                hardware.append(f"| 零步 | — | — | {device} |")
                candidates = entry["candidate_gpus"] = {}
                for arm, decision in lr.items():
                    for row in decision["rows"]:
                        cell = row["cell"]
                        gpu = check_little_gpu(read(grid / cell / "config.json"))
                        candidates[cell] = gpu
                        hardware.append(f"| k0 候选 | {arm} | {fmt(row['lr'])} | {gpu} |")
            entry["base_output_format"] = format_check(grid / (model + "_base"), 0)
            if b["revision"] != rev:
                raise ValueError(f"Unexpected base for {model}")
            loose = entry["first_answer"] = diagnostic(data, grid, model)
            for pr, s in b["probes"].items():
                first = loose["probes"][pr]
                bases.append(f"| {label} | {pr} | {s['n']} | {s['valid']:.2f} | {s['exact']:.2f} | "
                             f"{s['parsed']} | {s['answer']:.2f} | {s['token_cap']} | {first['matched']} | "
                             f"{first['correct_pct']:.2f} |")
        progress = ["%d 档，%s" % (len(d["rows"]), status(d)) for d in lr.values()]
        for folder in ("grid", "replicate"):
            if not ready or not all(d["final"] for d in lr.values()):
                progress.append("未选定")
                continue
            chosen = {a: d["best_cell"] for a, d in lr.items()}
            rates = {a: d["best_lr"] for a, d in lr.items()}
            src = grid.parent / folder
            if not all((src / cell / "COMPLETE.json").is_file() for cell in chosen.values()):
                progress.append("待完成")
                continue
            schedule = "schedule_k0_s20261022" if folder == "grid" else "schedule_k2_s20261021"
            r = entry[folder] = measure(src, data, model, chosen, b, rates, schedule)
            progress.append(r["pattern"])
            main = r["interaction"]["metrics"]["valid"]
            p = main["probes"]
            block = "k0" if folder == "grid" else "k2"
            if model == "little5b":
                for arm, gpu in r["gpu_by_arm"].items():
                    hardware.append(f"| {block} 配对 | {arm} | {fmt(rates[arm])} | {gpu} |")
            def pair(pr):
                return f"{p[pr]['adamw_pct']:.2f} / {p[pr]['muon_pct']:.2f}"
            delta = interval(p["G2"]["gap_pp"], p["G2"]["gap_ci95_pp"])
            contrast = interval(main["interaction_logodds"], main["ci95"])
            pairs.append(f"| {label} | {block} | {fmt(rates['adamw'])} / {fmt(rates['muon'])} | "
                         f"{pair('M')} | {pair('G1')} | {pair('G2')} | {delta} | {contrast} | {r['pattern']} |")
            gates = " / ".join(f"{r['seen_top_two_exact'][a]['exact_pct']:.2f}" for a in ARMS)
            tiers = r["probes"]["G2"]["valid_pct_by_tier"]
            by_exposure = " | ".join(f"{tiers[t]['gap_pp']:+.2f}" for t in range(4))
            alternate = " | ".join(f"{r['interaction']['metrics'][m]['probes']['G2']['gap_pp']:+.2f}"
                                   for m in ("exact", "answer"))
            diagnostics.append(f"| {label} | {block} | {gates} | {by_exposure} | {alternate} |")
        if "replicate" in entry:
            results = [entry[k]["interaction"]["metrics"]["valid"] for k in ("grid", "replicate")]
            avg = entry["across_blocks"] = across_blocks([grid, grid.parent / "replicate"], chosen, results)
            p = avg["probes"]
            delta = p["G2"]["gap_pp"]
            contrast = avg["interaction_logodds"]
            averages.append(f"| {label} | {p['M']['gap_pp']['mean']:+.2f} | {p['G1']['gap_pp']['mean']:+.2f} | "
                            f"{p['G2']['adamw_pct']:.2f} / {p['G2']['muon_pct']:.2f} | "
                            f"{interval(delta['mean'], delta['ci95'])} | {interval(contrast['mean'], contrast['ci95'])} |")
        state.append(f"| {label} | {'已测' if ready else '待测'} | " + " | ".join(progress) + " |")
    summary = {k: v for k, v in audit_result.items() if k != "decisions"}
    summary["models"] = details
    save(out / "scan.json", summary)
    lines = [
        "# 公开基座的 AdamW 和 Muon 微调学习率扫描",
        "",
        f"当前快照包含 {len(details)} 个候选基座，已逐项复核 {summary['cells']} 个完整候选的 "
        f"{summary['checked_rows']:,} 条 Seen 和 Val 记录。表中只汇总已通过复核的完整结果。"
        "固定学习率先导另列在[实验说明](README.md)，不参与选率。",
        "",
        *highlights(details),
        "下表的方向仅指 Rebind 有效推导率。拟合接近指 Train 与 Seen 两项差距的绝对值均不超过 3 个百分点。",
        "",
        "| 基座 | 预训练 | 零步 | AdamW 微调 | Muon 微调 | k0 的 Rebind | k2 的 Rebind |",
        "|---|---|---|---|---|---|---|", *state, "",
        "## 独立选率后的配对结果",
        "",
        "每格先列 AdamW，再列 Muon。准确率为有效推导百分比。差值为 Muon 减 AdamW，单位为百分点。"
        "交互项按论文表 1，先给各臂的正确和错误题数各加 0.5，再算 Rebind 的对数胜算差减 Seen 的对数胜算差。"
        "两列区间为 16 个题族的 10,000 次配对自助抽样 95% 区间，未涵盖训练随机性和选率波动，也未做多重比较校正。",
        "",
        "描述性同向要求 Train 和 Seen 的差距绝对值均不超过 3 个百分点，且 Rebind 的差值为负。"
        "该方向不代表对数胜算交互项的符号或显著性。k0 使用轮换 0、种子 20261022。k2 保持选定学习率，使用轮换 2、种子 20261021。"
        "复测将每个题族的曝光从高频换到低频或反向互换，沿用相同测试题。",
        "",
        "| 基座 | 预训练 | 轮换 | 峰值学习率 | Train | Seen | Rebind | Rebind 差值及区间 | 交互项及区间 | 描述性结果 |",
        "|---|---|---|---|---|---|---|---|---|---|", *pairs, "",
        "## 两次配对的平均结果",
        "",
        "以下为完成两轮的模型。先在每轮内计算差值和交互项，再等权平均。按论文方法对区组和题族分别有放回抽样，"
        "同一抽样中的两臂、各题组和各区组共享所抽题族。95% 区间使用 10,000 次抽样。"
        "仅有两个训练区组，无法可靠估计训练波动。各区间以 k0 入选学习率为条件，未做多重比较校正。"
        "训练顺序与曝光同时改变，不能单独归因。各轮是否满足三点标准见上表。",
        "",
        "| 基座 | 预训练 | Train 差值 | Seen 差值 | Rebind，AdamW / Muon | Rebind 差值及区间 | 交互项及区间 |",
        "|---|---|---|---|---|---|---|", *averages, "",
        "## 曝光频率与辅助评分",
        "",
        "高频 Seen 列为两臂的精确匹配率（AdamW / Muon，%）。选率只使用 k0 的门槛，k2 原样保留。"
        "其余各列均为 Rebind 上 Muon 减 AdamW 的差值，单位为百分点。中间四列按每题族实际训练曝光次数分组，"
        "每档 4 个题族、192 题，使用有效推导率。末两列按全部 768 题改用完整推导精确匹配和最终答案准确率。"
        "同一轮内各档对应不同题族，不能据此分离频率与题目难度的影响。",
        "",
        "| 基座 | 预训练 | 轮换 | 高频 Seen | 10,240 次 | 512 次 | 128 次 | 32 次 | 精确匹配 | 最终答案 |",
        "|---|---|---|---|---|---|---|---|---|---|", *diagnostics, "",
        "## 微调前",
        "",
        "M、G1、G2 分别对应 Train、Seen、Rebind。有效、精确、答案和首答为百分比。标准解析、触及上限与宽松解析为题数。"
        "首答为事后补充的格式诊断，所有题均计入分母，无论是否能解析。它不进入模型比较。"
        "原有效推导评分允许省略步骤。各组得分输出中的赋值行数与答案格式已记录到完整数值文件。",
        "",
        "| 基座 | 预训练 | 题组 | 题数 | 有效 | 精确 | 标准解析 | 答案 | 触及上限 | 宽松解析 | 首答 |",
        "|---|---|---|---|---|---|---|---|---|---|---|", *bases, "",
        "## 逐档验证",
        "",
        "各列均为精确匹配百分比。高频 Seen 至少 90% 才合格。Val 为 namex 与 bothx 的宏平均。"
        "同分取较小学习率。一个优化器尚未完成搜索时，不按暂时最高分报告 Rebind。",
        "",
        "| 基座 | 预训练 | 微调 | 主学习率 | 高频 Seen | 全部 Seen | namex | bothx | Val | 结果 |",
        "|---|---|---|---|---|---|---|---|---|---|", *sweep, "",
        *(["## LittleLearner-5B 运行设备", "",
           "为加快搜索，允许 LittleLearner-5B 的后续任务使用 H100 NVL 和 H200 NVL。"
           "每条轨迹只用一张卡，微批为 2，全局批量为 64。学习率仍仅由 Seen 门槛和 Val 得分确定。"
           "以下列出已完成的候选及已完成的配对。k0 配对复用入选的候选训练。"
           "若同一对的设备不同，硬件引起的数值差异也可能影响结果。其他基座仍要求同一设备型号。", "",
           "| 阶段 | 微调 | 峰值学习率 | GPU |", "|---|---|---|---|", *hardware, ""] if hardware else []),
        "[完整数值](scan.json) · [AdamW 证据](SOURCES.md) · [Muon 证据](MUON_SOURCES.md) · "
        "[扫描规则](../../tools/open_adamw_vt/AMENDMENT_EXPAND_20261216.md) · "
        "[Muon 补充规则](../../tools/open_adamw_vt/AMENDMENT_MUON_20261216.md) · "
        "[原始两款的复测](../../tools/open_adamw_vt/AMENDMENT_REPEAT_20261217.md) · "
        "[新增两款来源](RECENT_SOURCES.md) · "
        "[新增两款方案](../../tools/open_adamw_vt/AMENDMENT_RECENT_20261217.md) · "
        "[显存调整](../../tools/open_adamw_vt/MEMORY_20261217.md)", "",
    ]
    (out / "SCAN.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.grid, args.data, args.out)
