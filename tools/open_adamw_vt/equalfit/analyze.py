"""Offline VarTrace equal-fit audit. Run with Python 3.10+, NumPy and ROOT OUT.

ROOT contains plan.json and runs/<id>/{gold_nll.jsonl,COMPLETE.json,step*_G?.jsonl}.
On partial campaigns only fully measured pairs contribute comparisons. Invalid
completed files are flagged separately in the reports and cause exit code 2.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tempfile

import numpy as np


TARGET = .01
STEPS = (0, 20, 30, 45, 70, 100, 150, 220, 320, 460, 682)
BLOCKS = {"k0": (0, 20261022), "k2": (2, 20261021)}
ARMS = ("adamw", "muon")
SIZES = {"G1": 256, "G2": 768}
FAMILIES = tuple(f"vt{i:02d}" for i in range(16))
# SHA256 over sorted (id, family_id, parent_id, tier, gold_answer) from probe_G{1,2}.jsonl.
# This fixes the paired items across checkpoints, optimizers and blocks.
PANEL_IDS = {
    "G1": "939f6dd7165a9f4cb2911012533e0c77c84551f3690ac1aa4cca3bdaf9874e32",
    "G2": "8639c7a2879535b7bfc532ea1ea526c06047f472c41efbd3fe8ce161b27ac08d",
}
SEED, DRAWS = 20261130, 10000
TRAIN_IDS = {
    0: "c603b0aaea3919694cf6a277747bd4912a3da7a9b16a55704791b36b33821fe4",
    2: "8cc3f75a89b4bdce2f3c0992147b17126fe9eb9d37dac01a85fc914c39346043",
}


def check_train(row, rotation):
    details = row["items"]
    ids = sorted(t["id"] for t in details)
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(len(details) == 64 and digest == TRAIN_IDS[rotation], "Unexpected top-tier Train panel")
    for t in details:
        require(t["gold_tokens"] > 0 and math.isfinite(t["gold_nll"]) and t["gold_nll"] >= 0,
                "Invalid Train item")
    require(math.isclose(statistics.fmean(t["gold_nll"] for t in details), row["gold_nll"],
                         rel_tol=1e-12, abs_tol=1e-14), "Train NLL does not match item average")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_plan(jobs):
    seen = set()
    plans = {}
    for job in jobs:
        key, block, arm = job["model"], job["block"], job["optimizer"]
        require(job["id"] == f"{key}_{block}_{arm}" and Path(job["id"]).name == job["id"],
                "Unexpected job identifier")
        require(job["id"] not in seen, "Duplicate job identifier")
        seen.add(job["id"])
        require(block in BLOCKS and (job["rotation"], job["seed"]) == BLOCKS[block],
                "Unregistered rotation or seed")
        require(arm in ARMS and math.isfinite(job["lr"]) and job["lr"] > 0, "Invalid optimizer or LR")
        plans.setdefault(key, {})[block, arm] = job
    require(plans, "Empty plan")
    for model, plan in plans.items():
        require(len(plan) == 4, f"Need two optimizers in each of two blocks for {model}")
        for field in ("repo", "revision", "pretrain_optimizer"):
            require(len({j[field] for j in plan.values()}) == 1, f"Inconsistent {field} for {model}")
        for arm in ARMS:
            require(plan['k0', arm]['lr'] == plan['k2', arm]['lr'], f"Changed selected LR for {model}")
    return plans


def locate(rows):
    """Find the first scheduled down-crossing, without using generation quality."""
    require(rows and tuple(r["step"] for r in rows) == STEPS[:len(rows)], "Missing or out-of-order NLL step")
    for r in rows:
        loss = r["gold_nll"]
        require(type(loss) in (float, int) and math.isfinite(loss) and loss >= 0, "Invalid gold NLL")
    hit = next((i for i, r in enumerate(rows) if r["gold_nll"] <= TARGET), None)
    if hit is None:
        require(rows[-1]["step"] == STEPS[-1], "Stopped before crossing or reaching the final step")
        return {"status": "no_crossing"}
    if hit == 0:
        return {"status": "below_at_start"}
    left, right = rows[hit - 1:hit + 1]
    x = math.log(left["gold_nll"])
    y = math.log(max(right["gold_nll"], 1e-7))
    fraction = (x - math.log(TARGET)) / (x - y)
    return dict(status="crossed", left_step=left["step"], right_step=right["step"],
                left_nll=left["gold_nll"], right_nll=right["gold_nll"], fraction=fraction,
                interpolated_step=left["step"] + fraction * (right["step"] - left["step"]),
                uses_step_zero=left["step"] == 0)


def read_endpoint(directory, step):
    by_probe, parents = {}, {}
    for probe, n in SIZES.items():
        path = directory / f"step{step:04d}_{probe}.jsonl"
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        require(len(records) == n and len({r["id"] for r in records}) == n, f"{path.name} missing/duplicate rows")
        identities = sorted((r["id"], r["family_id"], r["parent_id"], r["tier"], r["gold_answer"])
                            for r in records)
        digest = hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()
        require(digest == PANEL_IDS[probe], f"{path.name} does not match the fixed probe")
        parents[probe] = Counter((r["family_id"], r["parent_id"]) for r in records)
        counts = Counter()
        for r in records:
            require(type(r["valid"]) is bool and not (r["valid"] and r.get("answer") is False),
                    f"{path.name} invalid score")
            counts[r["family_id"]] += int(r["valid"])
        by_probe[probe] = [counts[f] for f in FAMILIES]
    require(len(parents["G1"]) == SIZES["G1"] and parents["G2"] == Counter({p: 3 for p in parents["G1"]}),
            "Expected three G2 rows for each G1 parent")
    return by_probe


def inspect(root, job, plan_hash):
    run = root / "runs" / job["id"]
    out = {key: job[key] for key in ("id", "model", "repo", "pretrain_optimizer", "revision",
                                     "block", "optimizer", "lr", "seed", "rotation")}
    receipt = run / "COMPLETE.json"
    if not receipt.is_file():
        out["status"] = "failed" if (run / "FAILED").exists() else ("running" if run.is_dir() else "queued")
        return out
    try:
        require(not (run / "FAILED").exists(), "Both FAILED and COMPLETE markers")
        done = json.loads(receipt.read_bytes())
        require(done["id"] == job["id"], "Completion marker belongs to another job")
        if "sha256" in done:
            for filename, digest in done["sha256"].items():
                require(Path(filename).name == filename and
                        hashlib.sha256((run / filename).read_bytes()).hexdigest() == digest,
                        f"Changed file {filename}")
        if (run / "config.json").exists():
            cfg = json.loads((run / "config.json").read_bytes())
            require(all(cfg[k] == v for k, v in job.items()) and cfg["plan_sha256"] == plan_hash,
                    "Run configuration does not match the frozen plan")
        rows = [json.loads(line) for line in (run / "gold_nll.jsonl").read_bytes().splitlines()]
        for r in rows:
            if "items" in r:
                check_train(r, job["rotation"])
        crossing = locate(rows)
        for key in ("status", "left_step", "right_step"):
            require(done[key] == crossing.get(key), f"Completion marker disagrees on {key}")
        out["nll_curve"] = [{"step": r["step"], "gold_nll": r["gold_nll"]} for r in rows]
        if crossing["status"] == "crossed":
            left = read_endpoint(run, crossing["left_step"])
            right = read_endpoint(run, crossing["right_step"])
            out["probes"] = {}
            for probe, size in SIZES.items():
                a, b = sum(left[probe]), sum(right[probe])
                k = a + crossing["fraction"] * (b - a)
                out["probes"][probe] = dict(n=size, left_by_family=left[probe], right_by_family=right[probe],
                                            interpolated_correct=k, rounded_correct=round(k), valid_pct=100*k/size)
        out.update(crossing)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as err:
        out.update(status="invalid", reason=str(err) if not isinstance(err, OSError) else type(err).__name__)
    return out


def estimate(values):
    return {"mean": float(values[0]), "ci95": np.percentile(values[1:], [2.5, 97.5]).tolist()}


def compare(runs, blocks, draws=DRAWS):
    """The first row is the observed sample. Resample families and blocks jointly.

    All observations from the same resampled block/family use the same draw.
    Counts are pooled within block *before* rounding or computing logits.
    """
    rng = np.random.default_rng(SEED)
    nb, nf = len(blocks), len(FAMILIES)
    bs = np.vstack([np.arange(nb), rng.integers(0, nb, (draws, nb))])
    fs = np.vstack([np.arange(nf), rng.integers(0, nf, (draws, nf))])
    ordered = [runs[b, a] for b in blocks for a in ARMS]
    fractions = np.array([r["fraction"] for r in ordered]).reshape(nb, 2)
    out, delta, sensitivity = {}, {}, {}
    for probe, n in SIZES.items():
        # Each family has 16 Seen and 48 Rebind items. All draws preserve both panel sizes.
        endpoints = np.array([[r["probes"][probe][k] for k in ("left_by_family", "right_by_family")]
                              for r in ordered]).reshape(nb, 2, 2, nf)
        # Sum over the shared family draws, then gather sampled blocks.
        totals = endpoints.transpose(0, 3, 1, 2)[bs[:, :, None], fs[:, None, :]].sum(axis=2)
        k = totals[..., 0] + fractions[bs] * (totals[..., 1] - totals[..., 0])
        pct = k.mean(axis=1) * (100 / n)
        def difference(counts):
            logits = np.log((counts + .5) / (n - counts + .5))
            return (logits[..., 1] - logits[..., 0]).mean(axis=1)
        delta[probe] = difference(np.rint(k))
        sensitivity[probe] = difference(k)
        out[probe] = dict(adamw_pct=float(pct[0, 0]), muon_pct=float(pct[0, 1]),
                          gap_pp=estimate(pct[:, 1] - pct[:, 0]), delta_logodds=estimate(delta[probe]))
    return dict(probes=out, interaction_logodds=estimate(delta["G2"] - delta["G1"]),
                fractional_interaction_logodds=estimate(sensitivity["G2"] - sensitivity["G1"]),
                uses_step_zero=any(r["uses_step_zero"] for r in ordered),
                bootstrap=dict(blocks=nb, families=nf, draws=draws, seed=SEED))


def analyze(root):
    raw = (root / "plan.json").read_bytes()
    plan = json.loads(raw)
    require(tuple(plan.get("steps", STEPS)) == STEPS and plan.get("target", TARGET) == TARGET and
            plan.get("primary", "valid") == "valid", "Unrecognized measurement rule")
    plans = validate_plan(plan["jobs"])
    plan_hash = hashlib.sha256(raw).hexdigest()
    models, trajectories = {}, []
    for key, plan in plans.items():
        runs = {i: inspect(root, j, plan_hash) for i, j in plan.items()}
        trajectories.extend(runs.values())
        first = plan["k0", "adamw"]
        entry = models[key] = {k: first[k] for k in ("repo", "pretrain_optimizer", "revision")}
        entry["lr"] = {a: plan["k0", a]["lr"] for a in ARMS}
        entry["states"] = {b: {a: runs[b, a]["status"] for a in ARMS} for b in BLOCKS}
        entry["blocks"] = {b: compare(runs, [b]) for b in BLOCKS
                           if all(runs[b, a]["status"] == "crossed" for a in ARMS)}
        if len(entry["blocks"]) == len(BLOCKS):
            entry["across_blocks"] = compare(runs, list(BLOCKS))
    counts = Counter(r["status"] for r in trajectories)
    state = ("running" if counts["running"] + counts["queued"] else
             "complete" if counts["crossed"] == len(trajectories) else "partial")
    return dict(state=state, counts=dict(counts), total=len(trajectories), plan_sha256=plan_hash,
                target_nll=TARGET, steps=STEPS, family_order=FAMILIES, models=models, trajectories=trajectories)


def flat_rows(result):
    for key, info in result["models"].items():
        for block in [*BLOCKS, "k0+k2"]:
            if block == "k0+k2":
                score = info.get("across_blocks")
                status = "complete" if score else "incomplete"
            else:
                score = info["blocks"].get(block)
                status = "/".join(info["states"][block][a] for a in ARMS)
            row = dict(model=key, repo=info["repo"], pretrain_optimizer=info["pretrain_optimizer"],
                       block=block, status=status, adamw_lr=info["lr"]["adamw"], muon_lr=info["lr"]["muon"],
                       uses_step_zero=score and score["uses_step_zero"])
            for probe in SIZES:
                for arm in ARMS:
                    row[f"{probe}_{arm}_pct"] = score and score["probes"][probe][arm+"_pct"]
                add_estimate(row, probe+"_gap_pp", score and score["probes"][probe]["gap_pp"])
            for field in ("interaction_logodds", "fractional_interaction_logodds"):
                add_estimate(row, field, score and score[field])
            yield row


def add_estimate(row, field, item):
    row[field] = item and item["mean"]
    row[field+"_lo95"], row[field+"_hi95"] = item["ci95"] if item else [None, None]


def trajectory_rows(result):
    for run in result["trajectories"]:
        row = {k: run.get(k) for k in ("id", "model", "block", "optimizer", "lr", "seed", "rotation",
                                       "status", "left_step", "right_step", "left_nll", "right_nll",
                                       "fraction", "interpolated_step", "uses_step_zero", "reason")}
        last = run.get("nll_curve", [{}])[-1]
        row.update(last_logged_step=last.get("step"), last_gold_nll=last.get("gold_nll"))
        for probe in SIZES:
            stats = run.get("probes", {}).get(probe, {})
            for metric in ("valid_pct", "interpolated_correct", "rounded_correct"):
                row[f"{probe}_{metric}"] = stats.get(metric)
        yield row


def csv_text(rows):
    first = next(rows)
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=first)
    w.writeheader()
    w.writerow(first)
    w.writerows(rows)
    return "\ufeff"+f.getvalue()


def interval(item):
    return f"{item['mean']:+.3f} [{item['ci95'][0]:+.3f}, {item['ci95'][1]:+.3f}]"


def markdown(result):
    labels = {"queued": "排队", "running": "运行中", "crossed": "已跨越", "below_at_start": "零步已达",
              "no_crossing": "未达到", "failed": "失败", "invalid": "核验失败"}
    counts = result["counts"]
    desc = "，".join(f"{text} {counts.get(k,0)} 条" for k, text in labels.items() if counts.get(k,0))
    n = sum("across_blocks" in m for m in result["models"].values())
    lines = ["# VarTrace 开源模型的 Equal fit 复测", "",
             f"计划 {result['total']} 条轨迹。{desc}。{n} 款模型可计算两轮均值。", "",
             "表中差值为 Muon 微调减 AdamW 微调。k0 和 k2 分别报告两臂都跨过阈值的结果。"
             "只有两轮均完成时才汇总。空缺表示数据不足。", "",
             "| 模型 | 预训练 | k0 交互 | k2 交互 | 两轮交互与 95% 区间 | 不取整的交互 | Rebind 差值（百分点） |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key, model in result["models"].items():
        row = [key, model["pretrain_optimizer"]]
        for block in BLOCKS:
            s = model["blocks"].get(block)
            row.append(f"{s['interaction_logodds']['mean']:+.3f}" if s else "—")
        m = model.get("across_blocks")
        row.extend([interval(m["interaction_logodds"]), f"{m['fractional_interaction_logodds']['mean']:+.3f}",
                    f"{m['probes']['G2']['gap_pp']['mean']:+.2f}"] if m else ["—"]*3)
        lines.append("| "+" | ".join(row)+" |")
    lines += ["", "## 各臂首次跨越区间与有效推导率", "",
              "步数列给出左右实测步。星号表示采用 0 到 20 步的补充区间。", "",
              "| 模型 | 区组 | 微调 | 学习率 | 状态 | 步数 | 插值步 | Seen (%) | Rebind (%) |",
              "|---|---|---|---:|---|---|---:|---:|---:|"]
    for r in result["trajectories"]:
        vals = ["—"]*4
        if r["status"] == "crossed":
            vals = [f"{r['left_step']}–{r['right_step']}"+(" ★" if r["uses_step_zero"] else ""),
                    f"{r['interpolated_step']:.2f}", *[f"{r['probes'][p]['valid_pct']:.2f}" for p in SIZES]]
        lines.append(f"| {r['model']} | {r['block']} | {r['optimizer']} | {r['lr']:g} | "
                     f"{labels[r['status']]} | "+" | ".join(vals)+" |")
    lines += ["", "## 计算口径", "",
              "- 每个训练区组使用当轮曝光最高的四个题族，各取 16 道固定 Train 题。"
              "先对每题标准解及 EOS 的 token 负对数似然取均值，再对 64 题等权平均。"
              "训练步的批次损失不参与匹配。",
              "- 每臂独立寻找该均值首次由大于 0.01 降至不超过 0.01 的相邻评测步。"
              "在对数损失上对两端的 Seen、Rebind 有效推导率做线性插值。"
              "零步已达到或第 682 步仍未达到时留空，不外推。",
              "- Seen 有 256 题，Rebind 有 768 题。对各题组插值后的总正确数四舍五入到最近整数"
              "（恰好一半时取偶），正确和错误数各加 0.5 后取自然对数胜算。"
              "每轮计算 Rebind 的优化器差减去 Seen 的优化器差，再对两轮等权平均。"
              "另列保留非整数正确数的敏感性结果。准确率和百分点差值始终使用未取整的插值。",
              f"- 区间为 {DRAWS:,} 次配对自助抽样的 2.5% 和 97.5% 分位数。"
              "单轮重采样 16 个题族。两轮汇总时另重采样两个区组，各区组、两臂、两侧评测步和"
              "题组共用同一组抽取的题族。学习率及交点固定。仅两轮可用，未校正多重比较。",
              "", "[两轮及逐轮汇总](summary.csv) · [逐轨迹数据](trajectories.csv) · [完整数值与输入状态](summary.json)"]
    return "\n".join(lines)+"\n"


def write_reports(result, output):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name, content in [("README.md", markdown(result)),
                              ("summary.csv", csv_text(flat_rows(result))),
                              ("trajectories.csv", csv_text(trajectory_rows(result))),
                              ("summary.json", json.dumps(result, indent=2, allow_nan=False)+"\n")]:
            path = Path(tmp)/name
            path.write_text(content, encoding="utf-8", newline="")
            path.replace(output/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(args.root)
    write_reports(result, args.out)
    print(json.dumps({k: result[k] for k in ("state", "total", "counts")}))
    if result["counts"].get("invalid"):
        raise SystemExit(2)
