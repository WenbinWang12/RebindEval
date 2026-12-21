"""GSM8K reference NLL and greedy final-answer scoring for the five-pass study."""
import json
import math
from pathlib import Path
import random
import re
import statistics

import numpy as np
import torch
import torch.nn.functional as F


MAX_NEW_TOKENS = 512
_NUMBER = re.compile(r"([+-]?)([0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.([0-9]+))?")
_LOOSE = re.compile(r"[+-]?[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?")


def _numeric(value):
    """Canonical decimal string without rounding, or None for an invalid number."""
    match = _NUMBER.fullmatch(value.strip())
    if not match:
        return None
    sign, integer, fraction = match.groups()
    integer = integer.replace(",", "").lstrip("0") or "0"
    fraction = (fraction or "").rstrip("0")
    magnitude = integer + ("." + fraction if fraction else "")
    return "-" + magnitude if sign == "-" and magnitude != "0" else magnitude


def parse_answer(text, loose=False):
    """Require a complete number after the last ####. Loose scoring uses the last number anywhere."""
    if loose:
        numbers = _LOOSE.findall(text)
        return _numeric(numbers[-1]) if numbers else None
    _, marker, tail = text.rpartition("####")
    return _numeric(tail) if marker else None


def _reference(model, batch, pad, device):
    # Right padding cannot affect the earlier causal positions. Only project
    # supervised tokens, in chunks, to bound the cost of a large vocabulary.
    width = max(len(r["ids"]) for r in batch)
    inputs = torch.tensor([r["ids"] + [pad] * (width - len(r["ids"])) for r in batch],
                          device=device, dtype=torch.long)
    positions = [(i, j) for i, r in enumerate(batch) for j in range(r["start"], len(r["ids"]))]
    b, t = torch.tensor(positions, device=device, dtype=torch.long).unbind(1)
    hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state
    losses = []
    for bi, ti in zip(b.split(512), t.split(512)):
        logits = model.lm_head(hidden[bi, ti - 1]).float()
        losses.append(F.cross_entropy(logits, inputs[bi, ti], reduction="none"))
        del logits
    values = torch.cat(losses).tolist()
    result, offset = [], 0
    for row in batch:
        count = len(row["ids"]) - row["start"]
        nll = statistics.fmean(values[offset:offset + count])
        if not math.isfinite(nll):
            raise FloatingPointError(f"Nonfinite reference NLL for {row['id']}")
        result.append(dict(nll=nll, gold_tokens=count))
        offset += count
    return result


def _decode(model, tokenizer, batch, pad, device, max_new_tokens):
    # Construct left padding directly so tokenizer state is never modified.
    eos = tokenizer.eos_token_id
    width = max(r["start"] for r in batch)
    ids, mask = [], []
    for row in batch:
        start = row["start"]
        ids.append([pad] * (width - start) + row["ids"][:start])
        mask.append([0] * (width - start) + [1] * start)
    generated = model.generate(
        input_ids=torch.tensor(ids, device=device, dtype=torch.long),
        attention_mask=torch.tensor(mask, device=device, dtype=torch.long),
        do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
        pad_token_id=pad, eos_token_id=eos, return_dict_in_generate=False,
    )
    suffixes = generated[:, width:].tolist()
    clean = [s[:s.index(eos)] if eos in s else s for s in suffixes]
    texts = tokenizer.batch_decode(clean, skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
    result = []
    for row, text, tokens, suffix in zip(batch, texts, clean, suffixes):
        gold = _numeric(row["answer"])
        pred = parse_answer(text)
        loose = parse_answer(text, loose=True)
        result.append(dict(generated_text=text, generated_tokens=len(tokens),
                           predicted_answer=pred, correct=pred == gold,
                           loose_answer=loose, loose_correct=loose == gold,
                           parse_failed=pred is None, truncated=eos not in suffix))
    return result


def _run_batches(rows, records, batch_size, length, run, token_budget=None):
    """Bucket by length, keep original order in the output, retry smaller CUDA batches."""
    order = sorted(range(len(rows)), key=lambda i: length(rows[i]))
    offset = 0
    while offset < len(order):
        size = min(batch_size, len(order) - offset)
        if token_budget:
            while size > 1 and size * length(rows[order[offset + size - 1]]) > token_budget:
                size -= 1
        indices = order[offset:offset + size]
        try:
            updates = run([rows[i] for i in indices])
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            batch_size = size // 2
            continue
        for i, update in zip(indices, updates, strict=True):
            records[i].update(update)
        offset += size


@torch.no_grad()
def evaluate(model, tokenizer, rows, out_dir, tag, generate=True, batch_size=32,
             max_new_tokens=MAX_NEW_TOKENS):
    """Write per-item JSONL and a summary JSON. All rates are fractions of all rows."""
    if not rows or batch_size < 1:
        raise ValueError("Need nonempty rows and a positive batch_size")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"max_new_tokens must be in 1..{MAX_NEW_TOKENS}")
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("GSM8K evaluation requires an EOS token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    for row in rows:
        if (not 0 < row["start"] < len(row["ids"]) or row["ids"][-1] != eos
                or _numeric(row["answer"]) is None):
            raise ValueError(f"Invalid GSM8K row {row['id']}")
    records = [dict(id=r["id"], gold_answer=r["answer"]) for r in rows]
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    modes = [(m, m.training) for m in model.modules()]
    old_precision = torch.get_float32_matmul_precision()
    py_rng, np_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index] if cuda else []):
            model.eval()
            # The SFT model keeps FP32 weights. Disable training autocast and
            # TF32 for loss crossings, including very small late-training NLLs.
            torch.set_float32_matmul_precision("highest")
            with torch.autocast(device.type, enabled=False):
                _run_batches(rows, records, batch_size, lambda r: len(r["ids"]),
                             lambda batch: _reference(model, batch, pad, device),
                             token_budget=8192)
            if generate:
                torch.set_float32_matmul_precision(old_precision)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                    _run_batches(rows, records, batch_size, lambda r: r["start"],
                                 lambda batch: _decode(model, tokenizer, batch, pad, device,
                                                       max_new_tokens))
    finally:
        for module, training in modes:
            module.training = training
        torch.set_float32_matmul_precision(old_precision)
        random.setstate(py_rng)
        np.random.set_state(np_rng)

    def rate(key):
        return sum(r[key] for r in records) / len(records) if generate else None

    summary = dict(n=len(rows), nll=statistics.fmean(r["nll"] for r in records),
                   max_new_tokens=max_new_tokens if generate else None,
                   accuracy=rate("correct"), loose_accuracy=rate("loose_correct"),
                   parse_failure_rate=rate("parse_failed"), truncation_rate=rate("truncated"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    details, stats = out / f"{tag}.jsonl", out / f"{tag}.json"
    tmp = details.with_suffix(".jsonl.partial")
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)
    tmp.replace(details)
    tmp = stats.with_suffix(".json.partial")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(stats)
    return summary
