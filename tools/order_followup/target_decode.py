"""One intervention at the first variable after a shared VarTrace prefix.

Native greedy decoding determines whether the target or placebo arm changes.
Only the complete first LHS and its delimiter may be replaced. Both arms
score the same candidate strings, irrespective of role, readiness or answer.
"""
import re

from . import infer, order

HEAD = re.compile(r" ([a-z]{3}) =")
FIELDS = ("word", "background", "pos", "due", "s")


class _ForceHead:
    """Apply a finite prefix in generation space, sharing the 256-token cap."""

    def __init__(self, width, tails, device):
        import torch
        self.width = width
        self.steps = []
        for step in range(max(map(len, tails), default=0)):
            pairs = [(i, ids[step]) for i, ids in enumerate(tails) if step < len(ids)]
            self.steps.append(torch.tensor(pairs, device=device).T)

    def __call__(self, input_ids, scores):
        step = input_ids.size(1) - self.width
        if 0 <= step < len(self.steps):
            rows, ids = self.steps[step]
            scores[rows, :] = -float("inf")
            scores[rows, ids] = 0.
        return scores


class _Override:
    """Adapter for a single infer.generate batch; never edit model config."""

    def __init__(self, model, tails):
        self.model = model
        self.tails = tails
        self.device, self.config = model.device, model.config

    def eval(self):
        self.model.eval()
        return self

    def generate(self, input_ids, **kw):
        if input_ids.size(0) != len(self.tails):
            raise ValueError("Misaligned forced trajectories")
        hook = _ForceHead(input_ids.size(1), self.tails, self.device)
        return self.model.generate(input_ids=input_ids, logits_processor=[hook], **kw)


def _check(row):
    names = row["names"]
    if not row["prefix"].startswith(row["prompt"]):
        raise ValueError("Prefix changed question")
    forced = row["prefix"][len(row["prompt"]):]
    written = [name for name, _ in order.produced(forced)]
    prem = order.premises(row["prompt"])
    t, u = row["t"], row["u"]
    if (set(names) != set(prem) or len(names) != len(prem)
            or not (0 <= t < len(names) and 0 <= u < len(names)) or t == u
            or names[t] in written or names[u] in written
            or len(set(written)) != len(written) or not set(written) <= set(names)
            or forced != "".join(" "+s for _, s, _ in row["gold_lines"][:len(written)])
            or row.get("pos", len(written)) != len(written)):
        raise ValueError("Unexpected forced prefix or defective target pair")
    # The choice procedure receives only the available names in premise order.
    return forced, [n for n in prem if n not in written]


def _full(row, forced, result):
    if result["id"] != row["id"]:
        raise ValueError("Wrong generation ID")
    # infer.generate already removed the final newline for answer_line.
    scored = infer.generation_record(row, forced + result["generated_text"],
                                     result["stop_reason"] == "eos")
    scored["stop_reason"] = result["stop_reason"]
    return scored


def _tail(tok, prefix, name, length):
    head = tok.encode(prefix, add_special_tokens=False)
    target = " "+name+" ="
    full = tok.encode(prefix+target, add_special_tokens=False)
    tail = full[len(head):]
    if (not head or full[:len(head)] != head or len(tail)!=length or not 0 < length < 256
            or tok.eos_token_id in tail or tok.decode(tail, skip_special_tokens=False,
                    clean_up_tokenization_spaces=False) != target):
        raise ValueError("Cannot force complete LHS at this token boundary")
    return tail


def _intervene(model, tok, prompts, original, edits, batch):
    """Re-run just the triggers, alongside an unchanged greedy control.

    A packed batch can have a different padding shape. If a near tie changes
    an unedited rollout, redo the whole affected batch at its original shape.
    """
    def generate(indices, tails):
        rows = [prompts[i] for i in indices]
        return infer.generate(_Override(model, tails), tok, rows, batch)

    changed, fallback = {}, set()
    indices = list(edits)
    for start in range(0, len(indices), batch):
        part = indices[start:start+batch]
        replay = generate(part, [[] for _ in part])
        redo = generate(part, [edits[i] for i in part])
        for i, unchanged, replacement in zip(part, replay, redo, strict=True):
            if unchanged != original[i]:
                fallback.add(i // batch)
            changed[i] = replacement
    for b in sorted(fallback):
        part = list(range(b*batch, min((b+1)*batch, len(prompts))))
        replay = generate(part, [[] for _ in part])
        if replay != original[b*batch:(b+1)*batch]:
            raise ValueError("No-op replay differed even at the original batch shape")
        redo = generate(part, [edits.get(i, []) for i in part])
        for i, replacement in zip(part, redo, strict=True):
            if i in edits:
                changed[i] = replacement
    return changed, fallback


def evaluate(model, tok, rows, batch=32):
    """Return one record per prompt, retaining all non-triggered parents."""
    if batch < 1 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Need a positive batch and unique prompt IDs")
    if not rows:
        return []
    checked = [_check(row) for row in rows]
    prompts = [dict(r, prompt=r["prefix"]) for r in rows]
    original = infer.generate(model, tok, prompts, batch)
    scores = infer.continuations(model, tok, rows, batch)
    edits, records = {}, []
    for i, (row, native, score) in enumerate(zip(rows, original, scores, strict=True)):
        forced, available = checked[i]
        names, t, u = row["names"], row["t"], row["u"]
        match = HEAD.match(native["generated_text"])
        name = match[1] if match else None
        hit_t, hit_u = name==names[t], name==names[u]
        arm = "targeted" if hit_t else "placebo" if hit_u else None
        if score["id"] != row["id"] or not len(names)==len(score["logp"])==len(score["lengths"]):
            raise ValueError("Wrong score panel")
        candidates, replacement = [], None
        if arm:
            candidates = [n for n in available if n != name]
            # Never select using a reference, slot order, or dependencies.
            lp = dict(zip(names, score["logp"], strict=True))
            replacement = max(candidates, key=lp.__getitem__)
            edits[i] = _tail(tok, row["prefix"], replacement, score["lengths"][names.index(replacement)])
        baseline = _full(row, forced, native)
        records.append(dict(id=row["id"], family_id=row["family_id"], parent_id=row["parent_id"],
                            t=t, u=u, native_name=name, trigger=arm, hit_t=hit_t, hit_u=hit_u,
                            candidates=candidates, replacement=replacement,
                            logp=score["logp"], lengths=score["lengths"],
                            baseline=baseline, targeted=baseline, placebo=baseline,
                            replay_checked=False, replay_fallback=False,
                            **{k:row[k] for k in FIELDS if k in row}))
    changed, fallback = _intervene(model, tok, prompts, original, edits, batch)
    for i, pred in changed.items():
        rec = records[i]
        if not pred["generated_text"].startswith(" "+rec["replacement"]+" ="):
            raise ValueError("Override did not force exactly the chosen LHS")
        rec[rec["trigger"]] = _full(rows[i], checked[i][0], pred)
        rec.update(replay_checked=True, replay_fallback=i // batch in fallback)
    return records
