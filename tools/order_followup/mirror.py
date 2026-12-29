"""Crossover of old-slot names at two correct prefixes of the same VarTrace question.

All eight mixed endpoints receive identical prompts. Mirror 0 trained y in
both s and s+1, and x only in s. Mirror 1 reversed these two histories.
The earlier unrelated position is a negative control for next-name scores.
Its free continuation can still encounter the later position.
"""
import math
from pathlib import Path

from . import infer, mixed, mixed_data, order, panels, probes, stats

WORDS = ("x", "y")
POSITIONS = ("target", "earlier")
METRICS = ("lure_log_odds", "lure_top", "valid", "answer")
SUPPORT = {"all": (672, 256, 16), "length_matched": (208, 160, 10)}
PANEL = "7facfce019c6d5111e652ea1f67673b6ba293b5d21e61c6159f0afc50573ddf9"


def _forced(row, pos):
    return "".join(" " + line for _, line, _ in row["gold_lines"][:pos])


def _sites(v1, encode):
    """Follow the frozen feasibility count, including its deterministic tie breaks."""
    m0, m1 = [mixed_data.design(v1["families"], m) for m in (0, 1)]
    for src in v1["G1"]:
        fid, pid = src["family_id"], src["parent_id"]
        fam = v1["families"][fid]
        consts = probes.consts_of(fam, src, probes.source_names(fam, src))
        slots = fam["template"]["slots"]
        path, _ = probes.roles(fam["template"])
        for i, due in enumerate(path):
            s = (due - 1) % len(slots)
            earlier = [j for j in range(i) if path[j] not in (s, due)]
            early = [t for t in path[i:] if t not in (s, due)
                     and set(slots[t]["args"]).difference(path[:i])]
            if s not in path or not earlier or not early:
                continue
            j, t = earlier[-1], early[0]
            x, y = m0[fid]["fixed"][s], m0[fid]["rotating"][s]
            for design, ctrl, old in ((m0[fid], x, y), (m1[fid], y, x)):
                held = design["held"]
                if (held[ctrl] != [s] or set(held[old]) != {s, due}
                        or not {path[j], t}.isdisjoint(held[old])
                        or not set(slots[t]["args"]).difference(path[:j])):
                    raise ValueError(f"Invalid crossover {pid}/{i}")
            # Free s for the name displaced from t. Vary only the name in t.
            names = m0[fid]["fixed"].copy()
            names[s] = names[t]
            site = dict(id=f"{pid}/p{i}", family_id=fid, parent_id=pid, s=s, t=t,
                        positions=dict(target=[i, due], earlier=[j, path[j]]),
                        texts={}, lengths={})
            for key, word in zip(WORDS, (x, y)):
                names[t] = word
                row = probes.render(fam, consts, names, src["order_index"])
                if len(set(names)) != len(slots) or row["answer"] != src["answer"]:
                    raise ValueError(f"Bad name assignment {site['id']}")
                site["texts"][key] = row
                site["lengths"][key] = {}
                for point, (pos, ref) in site["positions"].items():
                    prefix = row["prompt"] + _forced(row, pos)
                    head = encode(prefix)
                    tail = encode(prefix + " " + word + " =")
                    if (not head or len(tail) <= len(head) or tail[:len(head)] != head
                            or row["gold_lines"][pos][0] != names[ref]):
                        raise ValueError(f"Bad continuation boundary {site['id']}")
                    site["lengths"][key][point] = [len(head), len(tail) - len(head)]
            for field in ("prompt", "target"):
                if panels.replace_word(site["texts"]["x"][field], x, y) != site["texts"]["y"][field]:
                    raise ValueError(f"Unpaired text {site['id']}")
            site["length_matched"] = site["lengths"]["x"] == site["lengths"]["y"]
            yield site


def _subset(sites, label):
    group = [s for s in sites if label == "all" or s["length_matched"]]
    support = (len(group), len({s["parent_id"] for s in group}), len({s["family_id"] for s in group}))
    if support != SUPPORT[label] or len({s["id"] for s in group}) != len(group):
        raise ValueError(f"Changed mirror support for {label}: {support}")
    return group


def build(v1, tokenizer):
    """Construct one panel using either a fast HF tokenizer or tokenizers.Tokenizer."""
    def encode(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return getattr(tokens, "ids", tokens)

    sites = list(_sites(v1, encode))
    for label in SUPPORT:
        _subset(sites, label)
    if mixed.digest(sites) != PANEL:
        raise ValueError("Unexpected mirror panel. Verify the v1 inputs and tokenizer.")
    return dict(sites=sites, sha256=PANEL)


def _queries(sites):
    for site in sites:
        for key in WORDS:
            row = site["texts"][key]
            for point in POSITIONS:
                pos, _ = site["positions"][point]
                yield dict(row, id=f"{site['id']}/{key}/{point}", parent_id=site["parent_id"],
                           family_id=site["family_id"], prefix=row["prompt"] + _forced(row, pos))


def _metrics(site, key, point, result):
    """The same slot-order tie break as the earlier next-variable comparisons."""
    row = site["texts"][key]
    pos, ref = site["positions"][point]
    t = site["t"]
    lp, lengths = result["logp"], result["lengths"]
    if (len(lp) != len(row["names"]) or len(lengths) != len(lp) or min(lengths) < 1
            or lengths[t] != site["lengths"][key][point][1]
            or not all(math.isfinite(v) and v <= 1e-5 for v in lp)):
        raise ValueError(f"Invalid candidate scores {site['id']}")
    text = result["generated_text"]
    if not text.startswith(_forced(row, pos)):
        raise ValueError(f"Missing fixed prefix {site['id']}")
    answer = order.ANSWER.search(text)
    return dict(lure_log_odds=lp[t] - lp[ref],
                lure_top=100. * (max(range(len(lp)), key=lp.__getitem__) == t),
                valid=100. * order.valid(row, text),
                answer=100. * (answer is not None and int(answer.group(1)) == row["answer"]))


def evaluate(model, tokenizer, panel, batch=16):
    """Rescore whole candidate strings and independently decode from the same boundary."""
    sites = panel["sites"]
    queries = list(_queries(sites))
    scores = infer.continuations(model, tokenizer, queries, batch=batch)
    decoded = infer.generate(model, tokenizer, [dict(q, prompt=q["prefix"]) for q in queries], batch=batch)
    records = [dict(site=s, predictions={key: {} for key in WORDS}) for s in sites]
    index = ((r, key, point) for r in records for key in WORDS for point in POSITIONS)
    for (r, key, point), q, score, pred in zip(index, queries, scores, decoded, strict=True):
        if q["id"] != score["id"] or q["id"] != pred["id"]:
            raise ValueError("Misaligned mirror predictions")
        # infer.generate returns only the suffix. Its validity flags omit
        # the teacher-forced lines, so rescore the complete solution here.
        forced = q["prefix"][len(q["prompt"]):]
        result = dict(score, generated_text=forced + pred["generated_text"],
                      stop_reason=pred["stop_reason"])
        result["metrics"] = _metrics(r["site"], key, point, result)
        r["predictions"][key][point] = result
    return dict(sha256=panel["sha256"], rows=records)


def _checked(outputs):
    if set(outputs) != set(mixed.JOBS):
        raise ValueError("Require all eight mixed endpoints")
    cells = {}
    for job, cell in mixed.JOBS.items():
        packet = outputs[job]
        sites = [r["site"] for r in packet["rows"]]
        if packet["sha256"] != PANEL or mixed.digest(sites) != PANEL:
            raise ValueError(f"Changed or unpaired panel in {job}")
        cells[cell] = {}
        for r in packet["rows"]:
            site = r["site"]
            vals = {}
            for key in WORDS:
                for point in POSITIONS:
                    result = r["predictions"][key][point]
                    metrics = _metrics(site, key, point, result)
                    if (result["id"] != f"{site['id']}/{key}/{point}"
                            or metrics != result["metrics"]):
                        raise ValueError(f"Corrupt mirror output in {job}")
                    vals[key, point] = metrics
            cells[cell][site["id"]] = vals
    return sites, cells


def _estimates(subset, cells, metric):
    # Same sites in every cell. Paired differences commute with these
    # linear means. All estimates remain vectors indexed by family.
    series = {}
    for (block, m, arm), vals in cells.items():
        old, control = ("y", "x") if m == 0 else ("x", "y")
        table = {}
        for point in POSITIONS:
            means = {key: stats.reduce_families(
                (s["family_id"], s["parent_id"], vals[s["id"]][key, point][metric]) for s in subset)
                for key in WORDS}
            table[point + "_old"] = means[old]
            table[point + "_control"] = means[control]
            table[point + "_y_minus_x"] = stats.diff(means["y"], means["x"])
            table[point + "_old_minus_control"] = stats.diff(means[old], means[control])
        table["target_minus_earlier"] = stats.diff(table["target_old_minus_control"],
                                                   table["earlier_old_minus_control"])
        series[block, m, arm] = table
    for block in ("all", *probes.SCHEDULES):
        for mirror in ("all", 0, 1):
            for contrast in next(iter(series.values())):
                arms = {arm: stats.average([table[contrast] for (b, m, a), table in series.items()
                                           if a == arm and block in ("all", b) and mirror in ("all", m)])
                        for arm in mixed.LR}
                arms["muon_minus_adamw"] = stats.diff(arms["muon"], arms["adamw"])
                for arm, families in arms.items():
                    yield block, mirror, arm, contrast, families


def report(outputs, out):
    """Fixed blocks and mirrors, paired family bootstrap for both panels."""
    sites, cells = _checked(outputs)
    summary = dict(sha256=PANEL, jobs=mixed.JOBS, draws=stats.DRAWS, seed=stats.SEED,
                   weighting="sites within parent, parents within family, equal families, mirrors and blocks",
                   unit="natural log odds for lure_log_odds, percent or percentage points otherwise",
                   old="y on mirror 0 and x on mirror 1",
                   primary="target_minus_earlier = (old-control) at target minus (old-control) earlier",
                   caution="The earlier rollout can still encounter the target. Its final validity is descriptive.",
                   panels={})
    rows = []
    for label, (n, parents, families) in SUPPORT.items():
        subset = _subset(sites, label)
        pooled = {}
        summary["panels"][label] = dict(sites=n, parents=parents, families=families, pooled=pooled)
        for metric in METRICS:
            for b, m, arm, contrast, fs in _estimates(subset, cells, metric):
                lo, hi = stats.ci(fs)
                mean = math.fsum(fs.values()) / len(fs)
                rows.append(dict(panel=label, block=b, mirror=m, optimizer=arm, contrast=contrast,
                                 metric=metric, sites=n, parents=parents, families=families,
                                 mean=mean, lo95=lo, hi95=hi))
                if b == m == "all":
                    pooled.setdefault(arm, {}).setdefault(contrast, {})[metric] = dict(
                        mean=mean, ci95=[lo, hi], by_family=fs)
    stats.save_csv(Path(out) / "contrasts.csv", rows)
    mixed.save(Path(out) / "summary.json", summary)
    return summary
