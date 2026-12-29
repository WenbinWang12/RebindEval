"""Paired Seen/Rebind and training loss for branches of the mirror-trained 300M models.

The released G1 probes supply the parent, constants and premise order only.
Seen and Rebind share the same names, and both texts are common across mirrors.
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
import math

from . import infer, mixed_data, order, probes

ARMS = ("seen", "rebind")
METRICS = ("valid", "answer", "early_false", "unknown_false", "ready_false", "no_false_invalid")


def panel(q, rotation, mirror, rows, ids, seen_by=341):
    """Use the actual mixed training rows and the ordered event IDs of this parent run."""
    if rotation not in (0, 2) or mirror not in (0, 1) or not 0 < seen_by <= 682:
        raise ValueError("Invalid mirror, rotation or branch step")
    if len(ids) != 682 * 64 or set(ids) != set(rows):
        raise ValueError("Training schedule mismatch")
    v1 = probes.load(Path(q) / "order/vt")
    families = v1["families"]
    ds = [mixed_data.design(families, m) for m in (0, 1)]
    for r in rows.values():
        names = ds[mirror][r["family_id"]]["maps"][r["name_mapping_index"]]
        if r["names"] != names or r["name_mapping_sha256"] != mixed_data.digest(names):
            raise ValueError("Different training design " + r["id"])
    prefix = ids[:seen_by * 64]
    events = Counter((rows[i]["family_id"], rows[i]["name_mapping_index"]) for i in prefix)
    training_parents = {r["parent_id"] for r in rows.values()}
    heldout = {r["parent_id"] for r in v1["G1"]}
    if heldout & training_parents or len(heldout) != len(v1["G1"]) or len(heldout) != 256:
        raise ValueError("Expected 256 distinct held-out parents")

    # Map j of mirror 0 is identical to map j XOR 1 of mirror 1 for j=0,1.
    # Within each family every premise order occurs twice. Give it both maps.
    transfer = []
    uses = Counter()
    for src in v1["G1"]:
        fid, pid, oi = src["family_id"], src["parent_id"], src["order_index"]
        f = families[fid]
        consts = probes.consts_of(f, src, probes.source_names(f, src))
        j = (src["name_mapping_index"] + uses[fid, oi]) % 2
        uses[fid, oi] += 1
        base = ds[0][fid]["maps"][j]
        if base != ds[1][fid]["maps"][j ^ 1] or events[fid, j ^ mirror] < 1:
            raise ValueError(f"Unseen or non-identical map at fork {fid} {j}")
        held = [d[fid]["held"] for d in ds]
        rng = probes.vt_task.rng_for("ch-transfer-v1", pid)
        moved = probes._draw(rng, list(base), list(range(len(base))), base,
                             lambda slot, x: all(slot not in h[x] for h in held))
        if (moved is None or sorted(base) != sorted(moved)
                or any(i in h[x] for h in held for i, x in enumerate(moved))):
            raise ValueError("Failed full displacement " + pid)
        for arm, names in zip(ARMS, (base, moved), strict=True):
            r = probes.render(f, consts, names, oi, id=f"{pid}/transfer/{arm}", family_id=fid,
                              parent_id=pid, common_map=j, arm=arm)
            r["order_index"] = oi
            if (r["answer"] != src["answer"] or not order.valid(r, r["target"])
                    or [x[2] for x in r["gold_lines"]] != [x[2] for x in src["gold_lines"]]):
                raise ValueError("Changed problem " + pid)
            transfer.append(r)
    counts = Counter((r["family_id"], r["common_map"], r["order_index"])
                     for r in transfer if r["arm"] == "seen")
    if len(counts) != 256 or set(counts.values()) != {1} or set(uses.values()) != {2}:
        raise ValueError("Unbalanced maps and premise orders")

    # M indexes the first trained variant of each of 16 training parents per family.
    # Keep its row ID but use the actual mixed-training prompt and target.
    training = []
    for orig in v1["M"]:
        r = rows[orig["id"].removesuffix("-m")]
        if any(r[k] != orig[k] for k in ("family_id", "parent_id", "variant_id", "order_index", "answer")):
            raise ValueError("M row mismatch " + orig["id"])
        training.append(r)
    if (len({r["parent_id"] for r in training}) != 256
            or Counter(r["family_id"] for r in training) != Counter({fid: 16 for fid in families})):
        raise ValueError("Unbalanced training monitor")
    seen_ids = set(prefix)
    audit = dict(rotation=rotation, mirror=mirror, seen_by=seen_by, parents=len(heldout),
                 families=len(families), transfer_sha256=mixed_data.digest(transfer),
                 monitor_sha256=mixed_data.digest(training), monitor_rows=len(training),
                 monitor_seen_at_fork=sum(r["id"] in seen_ids for r in training),
                 common_map_counts_at_fork={fid: [events[fid, j ^ mirror] for j in (0, 1)]
                                            for fid in sorted(families)})
    return dict(transfer=transfer, monitor=training, audit=audit)


def summarize(predictions):
    """Pair all parents before computing equally weighted family means, in fractions."""
    pairs = defaultdict(dict)
    for r in predictions:
        key = (r["family_id"], r["parent_id"])
        if r["arm"] not in ARMS or r["arm"] in pairs[key]:
            raise ValueError("Duplicate or unrecognized arm")
        pairs[key][r["arm"]] = r
    families = defaultdict(list)
    for (fid, _), pair in pairs.items():
        if set(pair) != set(ARMS):
            raise ValueError("Incomplete transfer pair")
        families[fid].append(pair)
    means = {a: {k: fmean(fmean(p[a][k] for p in group) for group in families.values())
                 for k in METRICS} for a in ARMS}
    means["rebind_minus_seen"] = {k: means["rebind"][k] - means["seen"][k] for k in METRICS}
    return means


def evaluate(model, tokenizer, panel, batch=32):
    """Full greedy continuations. Use the caller's inference backend and precision."""
    rows = panel["transfer"]
    training, side, pad = model.training, tokenizer.padding_side, tokenizer.pad_token
    try:
        preds = infer.generate(model, tokenizer, rows, batch=batch)
    finally:
        model.train(training)
        tokenizer.padding_side = side
        if tokenizer.pad_token != pad:
            tokenizer.pad_token = pad
    for r, p in zip(rows, preds, strict=True):
        if (any(p[k] != r[k] for k in ("id", "family_id", "parent_id"))
                or p["valid"] != order.valid(r, p["generated_text"])):
            raise ValueError("Transfer prediction mismatch " + r["id"])
        p.update({k: r[k] for k in ("arm", "common_map", "order_index", "names", "prompt", "target")})
    return dict(audit=panel["audit"], macro=summarize(preds), predictions=preds)


def monitor(model, tokenizer, panel, batch=8):
    """Original gold M NLL. Mean over supervised tokens incl EOS, then rows, then families."""
    import torch
    import train_surface as tr
    if Path(tr.__file__).resolve() != (probes.VT / "train_surface.py").resolve() or batch < 1:
        raise ValueError("Invalid trainer or batch size")
    monitor_rows = panel["monitor"]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    by_family = defaultdict(list)
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for i in range(0, len(monitor_rows), batch):
                rows = monitor_rows[i:i+batch]
                enc = [tr.encode_example(r, tokenizer, max_context=2048,
                                         max_prompt_tokens=1024, max_target_tokens=768) for r in rows]
                b = tr._collate(enc, pad)
                logits = model(input_ids=b["input_ids"].to(model.device),
                               attention_mask=b["attention_mask"].to(model.device), use_cache=False).logits
                labels = b["labels"][:, 1:].to(model.device)
                losses = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2),
                                                           labels, reduction="none", ignore_index=-100)
                means = losses.sum(-1) / labels.ne(-100).sum(-1)
                for r, nll in zip(rows, means.tolist(), strict=True):
                    if not math.isfinite(nll):
                        raise ValueError("Non-finite monitor loss " + r["id"])
                    by_family[r["family_id"]].append(nll)
                del logits
    finally:
        model.train(training)
    return fmean(fmean(values) for values in by_family.values())
