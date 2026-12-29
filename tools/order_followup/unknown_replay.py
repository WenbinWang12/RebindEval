"""CPU-only replay of the first false, out-of-problem LHS in the archived k0-o21 ladder.

python -m tools.order_followup.unknown_replay --root ORDER --out REPORT --tokenizer tokenizer.json
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import infer, order, probes, stats

PROTOCOL = "197fedab5a1c8d313d81b0b991c92851d2760869bdad92de9019e85feb25e495"
SCHEDULE = "schedules/schedule_k0_s20261021.jsonl"
SCHEDULE_SHA = "7832b23b7d44528690868634b713dac46029d975cc6568fe00b42b5859c825b8"
GROUPS = [f"{s}-{p}" for s in ("130m", "300m", "520m", "1.2b") for p in ("adamw", "muon")]
ARMS = {"none": "adamw", "all": "muon"}
CONDITIONS = ("all", "novel")
BASELINE = ("valid", "early_false", "ready_false", "unknown_false", "no_false_invalid")
ORIGINS = ("outside", "other_family", "same_family")
MATCHES = ("matched", "exact")
COUNTS = ["n", *BASELINE, *ORIGINS, "clean", "clean_same", "due_hit"]
for tag in MATCHES:
    COUNTS.extend([tag, tag+"_hit", tag+"_expected", tag+"_excess"])


def exposure(families, events=None):
    """Number of training problems containing each family/name/slot, NOT token counts."""
    maps = {(f, probes.vt_task.digest(m)): m for f, fam in families.items() for m in fam["train_maps"]}
    counts = (Counter((r["family_id"], r["name_mapping_sha256"]) for r in events)
              if events is not None else Counter(maps.keys()))
    if counts.keys() != maps.keys():
        raise ValueError("Training map support disagrees with schedule")
    local = {f: defaultdict(Counter) for f in families}
    total = Counter()
    for key, names in maps.items():
        for slot, name in enumerate(names):
            local[key[0]][name][slot] += counts[key]
            total[name] += counts[key]
    return local, total


def check_panel(rows, local, total):
    """Exactly one observation per parent for each arm, base and condition."""
    parents = {c: {} for c in CONDITIONS}
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate ladder id")
    for row in rows:
        c = row["k"]
        if c not in CONDITIONS:
            continue
        names, fid, pid = row["names"], row["family_id"], row["parent_id"]
        if (len(set(names)) != len(names) or set(names) != order.premises(row["prompt"]).keys()
                or (fid, pid) in parents[c]):
            raise ValueError(f"Bad parent or names: {row['id']}")
        if c == "all" and any(n not in local[fid] or s in local[fid][n] for s,n in enumerate(names)):
            raise ValueError("ALL is not fully displaced")
        if c == "novel" and set(names).intersection(total):
            raise ValueError("NOVEL contains trained name")
        parents[c][fid,pid] = ([row["all_values"][n] for n in names], row["answer"],
                               [names.index(g[0]) for g in row["gold_lines"]])
    if parents["all"] != parents["novel"]:
        raise ValueError("Unpaired ALL / NOVEL")
    return Counter(f for f,_ in parents["all"])


def controls(local, observed, due, present, length, exact):
    """Return a symmetric matched stratum including the emitted name, even for a miss."""
    def key(n):
        count = sum(local[n].values())
        return length(n), count if exact else math.floor(math.log(count, 1.25))

    target = key(observed)
    pool = sorted(n for n in local if n not in present and key(n) == target)
    return [n for n in pool if due in local[n]], [n for n in pool if due not in local[n]]


def classify(row, text, local, total, length, counter):
    """Called only for unknown_false. Require a clean prefix before defining a reference slot."""
    w = order.walk(row, text)
    if w["first"] != "unknown":
        raise ValueError("Not a first unknown")
    i = w["first_index"]
    name = w["lines"][i][0]
    origin = "same_family" if name in local else "other_family" if name in total else "outside"
    counter[origin] += 1
    gold = row["gold_lines"]
    start = list(order.LINE.finditer(text))[i].start()
    # Reject reordered but true prefixes, unparsed fragments and post-reference lines.
    clean = i < len(gold) and order.norm(text[:start]) == order.norm(" ".join(g[1] for g in gold[:i]))
    due = row["names"].index(gold[i][0]) if clean else None
    history = local.get(name, {})
    hit = due in history if clean else None
    info = dict(first_index=i, name=name, origin=origin, global_count=total.get(name, 0),
                family_count=sum(history.values()), pieces=length(name), clean=clean,
                due_slot=due, due_hit=hit, due_count=history.get(due, 0) if clean else None)
    counter["clean"] += int(clean)
    if clean and history:
        counter["clean_same"] += 1
        counter["due_hit"] += int(hit)
    for tag in MATCHES:
        pos, neg = [], []
        if clean and history:
            pos, neg = controls(local, name, due, row["names"], length, tag == "exact")
        info[tag+"_old"] = " ".join(pos)
        info[tag+"_negative"] = " ".join(neg)
        if pos and neg:
            expected = len(pos)/(len(pos)+len(neg))
            counter[tag] += 1
            counter[tag+"_hit"] += int(hit)
            counter[tag+"_expected"] += expected
            counter[tag+"_excess"] += int(hit) - expected
    return info


def verify_record(row, rec):
    if rec["stop_reason"] not in ("eos", "token_cap", "answer_line"):
        raise ValueError("Bad stop reason")
    rescore = infer.generation_record(row, rec["generated_text"], rec["stop_reason"] == "eos")
    for k, v in rescore.items():
        if k != "stop_reason" and rec[k] != v:
            raise ValueError(f"Record mismatch {row['id']}: {k}")


def replay(rows, raw, local, total, length):
    condition_counts, events = defaultdict(Counter), []
    for row, rec in zip(rows, raw["rows"], strict=True):
        verify_record(row, rec)
        if row["k"] not in CONDITIONS:
            continue
        c, f = row["k"], row["family_id"]
        counts = condition_counts[c,f]
        counts["n"] += 1
        for k in BASELINE:
            counts[k] += int(rec[k])
        if rec["unknown_false"]:
            detail = classify(row, rec["generated_text"], local[f], total, length, counts)
            events.append(dict(group=raw["group"], arm=ARMS[raw["arm"]], condition=c, family=f,
                               parent=row["parent_id"], id=row["id"], **detail))
    for x in condition_counts.values():
        if sum(x[k] for k in BASELINE) != x["n"] or sum(x[k] for k in ORIGINS) != x["unknown_false"]:
            raise ValueError("First-error partition failed")
    return [dict(group=raw["group"], arm=ARMS[raw["arm"]], condition=c, family=f,
                 **{k:x[k] for k in COUNTS}) for (c,f),x in sorted(condition_counts.items())], events


def rates():
    for k in COUNTS[1:]:
        yield k, "n"
    for k in (*ORIGINS, "clean", "clean_same", "due_hit", *MATCHES):
        yield k, "unknown_false"
    yield "clean_same", "clean"
    yield "due_hit", "clean"
    yield "due_hit", "clean_same"
    for tag in MATCHES:
        yield tag, "clean_same"
        for suffix in ("_hit", "_expected", "_excess"):
            yield tag+suffix, tag


def interval(x):
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(x, [.025, .975]).tolist() if len(x) else (None, None)
    return dict(lo=lo, hi=hi, draws=len(x))


def metrics(counts):
    """Full balanced grid lets us sum counts before paired resampling by family.

    Conditional proportions are ratios of the two macro means, not means after
    independently dropping families with no unknowns in an arm.
    """
    families = sorted({r["family"] for r in counts})
    groups = sorted({r["group"] for r in counts})
    grid = {(r["condition"], r["arm"], r["family"], r["group"]): r for r in counts}
    if len(grid) != len(counts) or len({r["n"] for r in counts}) != 1:
        raise ValueError("Duplicated or imbalanced cells")
    weights = np.vstack([np.ones(len(families))/len(families), stats.weights(len(families))])
    def reduce(c, arm):
        x = np.array([[sum(grid[c,arm,f,g][k] for g in groups) for k in COUNTS] for f in families])
        avg = np.einsum("ij,jk->ik", weights, x)
        return {k:(float(col.sum()), out) for k,col,out in zip(COUNTS, x.T, avg.T)}

    def value(x):
        return float(x[0]) if np.isfinite(x[0]) else None

    outcomes = {(c,a): reduce(c,a) for c in CONDITIONS for a in ARMS.values()}
    results = []
    for num, den in rates():
        effects = {}
        for c in CONDITIONS:
            row = dict(condition=c, metric=num, denominator=den)
            ratios = {}
            for arm in ARMS.values():
                v = outcomes[c,arm]
                a, b = v[num][1], v[den][1]
                y = np.divide(100*a, b, out=np.full_like(a, np.nan), where=b>0)
                ratios[arm] = y
                row[arm+"_num"], row[arm+"_den"] = v[num][0], v[den][0]
                row[arm] = value(y)
                row.update({arm+"_"+k:t for k,t in interval(y[1:]).items()})
            effects[c] = gap = ratios["muon"] - ratios["adamw"]
            results.append(dict(**row, gap=value(gap), **interval(gap[1:])))
        delta = effects["all"] - effects["novel"]
        results.append(dict(dict.fromkeys(results[-1]), condition="all_minus_novel", metric=num,
                            denominator=den, gap=value(delta), **interval(delta[1:])))
    return results


def verify_macro(metrics_rows, baseline):
    ref = {(r["condition"], r["metric"]): r for r in baseline
           if r["task"] == "ladder" and r["group"] == "macro"}
    checked = 0
    for r in metrics_rows:
        if r["condition"] in CONDITIONS and r["metric"] in BASELINE and r["denominator"] == "n":
            b = ref[r["condition"],r["metric"]]
            for k in ("adamw","muon","gap","lo","hi"):
                if not math.isclose(r[k], float(b[k]), abs_tol=1e-8):
                    raise ValueError(f"Macro discrepancy {r['condition']} {r['metric']} {k}")
            checked += 1
    if checked != len(BASELINE)*len(CONDITIONS):
        raise ValueError("Missing macro checks")
    return checked


def markdown(results, history):
    data = {(r["condition"], r["metric"], r["denominator"]): r for r in results}

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    def show(r, a):
        return f"{r[a+'_num']:g}/{r[a+'_den']:g} ({fmt(r[a])}%)"

    def gap(r):
        return f"{fmt(r['gap'])} [{fmt(r['lo'])}, {fmt(r['hi'])}]"

    lines = ["# 题外变量首错来自哪里", "",
             "ALL 为熟悉名字全部错位，NOVEL 为微调池外新名。每个条件每个优化器包含 8 个基座 × 256 道母题。",
             "首错按原始评分器第一条错误等式归类，题外名只统计左侧变量不在题中且该行就是首错的情况。",
             "明确位置要求此前文本与参考解逐行一致（忽略空白），并且下一参考行存在。其他合法顺序不计入槽位分析。",
             "", f"曝光依据为{history}。是否见过仅指这次微调。旧槽命中指题外名曾在本题族占过下一参考槽。",
             "匹配池含实际写出的名字，只取同题族、本题未出现、前导空格加名字及等号的词元数相同的名字。",
             "主分析将题族内曝光按 1.25 的幂分箱，严格分析要求完全相同。两组均须同时有占过和未占过该槽的名字。",
             "均匀参照是匹配池里旧槽名的比例，超额为实际命中减均匀参照。它不控制全局词频，也不能识别因果中介。",
             "", "表内为次数/分母（百分比）。差值为 Muon 减 AdamW，单位为百分点。区间按 16 个题族配对重采样 20,000 次。",
             "条件比例用两项总体均值之比。分母为零的抽样不计入相应区间，有效抽样数见 metrics.csv。",
             "题族内母题等权，8 个固定基座等权。区间不包含训练种子不确定性。"]
    for c in CONDITIONS:
        lines.extend(["", "## "+c.upper(), "", "|指标|AdamW|Muon|差值 [95% 区间]|",
                      "|---|---:|---:|---:|"])
        for name, k, den in [
            ("题外首错 / 全部","unknown_false","n"),
            ("微调池外 / 全部","outside","n"),
            ("仅其他题族 / 全部","other_family","n"),
            ("本题族 / 全部","same_family","n"),
            ("微调池外 / 题外首错","outside","unknown_false"),
            ("仅其他题族 / 题外首错","other_family","unknown_false"),
            ("本题族 / 题外首错","same_family","unknown_false"),
            ("明确位置 / 题外首错","clean","unknown_false"),
            ("明确位置且本题族 / 题外首错","clean_same","unknown_false"),
            ("旧槽命中 / 全部","due_hit","n"),
            ("旧槽命中 / 明确位置且本题族","due_hit","clean_same"),
        ]:
            r = data[c,k,den]
            lines.append(f"|{name}|{show(r,'adamw')}|{show(r,'muon')}|{gap(r)}|")
        for tag, label in (("matched","相近曝光"), ("exact","等曝光")):
            r = data[c,tag,"clean_same"]
            lines.append(f"|{label}覆盖 / 明确位置且本题族|{show(r,'adamw')}|{show(r,'muon')}|{gap(r)}|")
            for suffix, label2 in (("_hit","命中率"), ("_expected","均匀参照"), ("_excess","超额（百分点）")):
                r = data[c,tag+suffix,tag]
                lines.append(f"|{label}{label2}|{fmt(r['adamw'])}|{fmt(r['muon'])}|{gap(r)}|")
    lines.extend(["", "metrics.csv 含 ALL 减 NOVEL 的配对交互、各臂区间及实际分母。counts.csv 按基座与题族分列。",
                  "unknown.csv 列出每个题外首错和候选组。provenance.json 记录校验信息和参数。", ""])
    return "\n".join(lines)


def run(root, out, tokenizer):
    import tokenizers
    inputs = {}

    def checked(path, expected=None):
        buf = (root/path).read_bytes()
        inputs[path] = hashlib.sha256(buf).hexdigest()
        if expected is not None and hashlib.sha256(buf.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"File mismatch: {path}")
        return gzip.decompress(buf) if path.endswith(".gz") else buf

    plan = json.loads(checked("plan.json"))
    if probes.vt_task.digest(plan) != PROTOCOL or plan["arm_map"] != ARMS:
        raise ValueError("Wrong order experiment protocol")
    inputs["tokenizer.json"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if inputs["tokenizer.json"] != plan["tokenizer"]:
        raise ValueError("Wrong tokenizer")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))

    @lru_cache(None)
    def length(name):
        return len(tok.encode(f" {name} =", add_special_tokens=False).ids)

    panel = json.loads(checked("order_panel.json.gz"))
    if (probes.vt_task.digest([panel["sites"],panel["ladder"]]) != plan["panel"]
            or panel["sha256"] != plan["panel"] or json.loads(checked("flow.json")) != panel["flow"]):
        raise ValueError("Bad panel/flow")
    families = json.loads(checked("vt/eval_plan.json", plan["hashes"]["eval_plan.json"]))["families"]
    events = None
    if (root/"vt"/SCHEDULE).is_file():
        lines = checked("vt/"+SCHEDULE, SCHEDULE_SHA).splitlines()
        events = (json.loads(line) for line in lines)
    local, total = exposure(families, events)
    history = ("k0-o21 实际训练题出现次数，含重复训练题" if events is not None else
               "每个训练映射计一次的近似次数，未找到 k0-o21 日程，不能视作实际训练曝光")
    support = check_panel(panel["ladder"], local, total)
    if len(support) != 16 or set(support.values()) != {16}:
        raise ValueError("Expected 16 families x 16 paired parents")
    counts, errors = [], []
    for group in GROUPS:
        size, pretrain = group.split("-")
        for arm in ARMS:
            path = f"raw/ladder-{group}-{arm}.json.gz"
            raw = json.loads(checked(path))
            endpoint = raw["endpoint"]
            cell = endpoint["cell"]
            key = (raw["protocol"], raw["kind"], raw["group"], raw["arm"], raw["smoke"])
            if (key != (PROTOCOL, "ladder", group, arm, False)
                    or endpoint["revision"] != plan["revisions"][size]
                    or endpoint["subfolder"] != f"pretrain-{pretrain}_arm-{arm}"
                    or cell["arm"] != arm or cell["optimizer"] != ARMS[arm]
                    or cell["steps"] != 682 or cell["schedule_sha256"] != SCHEDULE_SHA):
                raise ValueError(f"Wrong endpoint: {path}")
            part, detail = replay(panel["ladder"], raw, local, total, length)
            counts.extend(part)
            errors.extend(detail)
    results = metrics(counts)
    checked_rows = verify_macro(results, csv.DictReader(checked("macro.csv").decode("utf-8-sig").splitlines()))
    code = {p.name:probes.sha(p) for p in map(Path, [__file__, order.__file__, probes.__file__,
                                                     stats.__file__, infer.__file__, probes.vt_task.__file__])}
    provenance = dict(protocol=PROTOCOL, panel=plan["panel"], inputs_sha256=inputs, code_sha256_lf=code,
                      exposure=history, global_names=len(total), parents_by_family=support,
                      draws=stats.DRAWS, seed=stats.SEED, macro_rows_verified=checked_rows,
                      python=platform.python_version(), numpy=np.__version__, tokenizers=tokenizers.__version__)
    out.mkdir(exist_ok=True, parents=True)
    stats.save_csv(out/"counts.csv", counts)
    stats.save_csv(out/"unknown.csv", errors)
    stats.save_csv(out/"metrics.csv", results)
    (out/"provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (out/"README.md").write_text(markdown(results, history), encoding="utf-8")
    print(f"Verified {checked_rows} macro rows. Wrote {len(errors)} first-unknown records to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "out", "tokenizer"):
        p.add_argument("--"+option, type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out, args.tokenizer)
