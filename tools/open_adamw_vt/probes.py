"""Greedy VarTrace probes for the Qwen3 pilot. Scores are percentages."""
import json
import re
from collections import Counter
from pathlib import Path

import torch

import vt_generate
import vt_rescore
import vt_task


_SIZES = {"M": 256, "G1": 256, "G2": 768}
_ANSWER_LINE = re.compile(r"Answer:\s*-?\d+\s*\n")


def _panel(path, probe, quick):
    rows = []
    counts = Counter()
    parents = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            family = row["family_id"]
            if quick and (counts[family] >= 2 or row["parent_id"] in parents):
                continue
            parents.add(row["parent_id"])
            counts[family] += 1
            rows.append(row)
    per_family = 2 if quick else _SIZES[probe] // 16
    if counts != {f"vt{i:02d}": per_family for i in range(16)}:
        raise ValueError(f"Unexpected {probe} panel counts: {counts}")
    return rows


def _record(row, text, eos, families):
    # Truncate after decoding to avoid synchronizing GPU and CPU on every token.
    end = _ANSWER_LINE.search(text)
    if end:
        text = text[:end.end()].rstrip("\n")
    family = row["family_id"]
    category, error = vt_rescore.score(row, text, families[family])
    checked = vt_task.check(row, text)
    return {
        "id": row["id"], "family_id": family, "parent_id": row["parent_id"],
        "tier": row["tier"], "generated_text": text,
        "stop_reason": "answer_line" if end else ("eos" if eos else "token_cap"),
        "gold_answer": row["answer"], "predicted_answer": checked["predicted_answer"],
        "valid": category == "valid", "answer": checked["answer_correct"],
        "exact": checked["solution_correct"], "error": error,
    }


@torch.no_grad()
def evaluate(model, tokenizer, data_dir, out_dir, step, quick):
    """Score the first two distinct parents per family per probe, or all three panels."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    families = vt_rescore.family_maps(vt_task, vt_generate)
    examples = [(pr, row) for pr in _SIZES
                for row in _panel(data_dir / f"probe_{pr}.jsonl", pr, quick)]
    results = {pr: [] for pr in _SIZES}
    batch_size = 96 if quick else 64
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("VarTrace evaluation requires an EOS token")
    pad = tokenizer.pad_token_id
    was_training, padding_side = model.training, tokenizer.padding_side
    model.eval()
    try:
        tokenizer.padding_side = "left"
        if pad is None:
            tokenizer.pad_token = tokenizer.eos_token
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(examples), batch_size):
                batch = examples[start:start + batch_size]
                inputs = tokenizer([row["prompt"] for _, row in batch],
                                   padding=True, add_special_tokens=False,
                                   return_tensors="pt").to(model.device)
                width = inputs["input_ids"].shape[1]
                generated = model.generate(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
                    return_dict_in_generate=False,
                )
                suffixes = generated[:, width:].tolist()
                clean = [ids[:ids.index(eos)] if eos in ids else ids for ids in suffixes]
                texts = tokenizer.batch_decode(clean, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False)
                for (pr, row), text, ids in zip(batch, texts, suffixes):
                    results[pr].append(_record(row, text, eos in ids, families))
    finally:
        model.train(was_training)
        tokenizer.padding_side = padding_side
        if pad is None:
            tokenizer.pad_token = None

    summary = {}
    for pr, records in results.items():
        n = len(records)
        if n != (32 if quick else _SIZES[pr]):
            raise RuntimeError(f"Incomplete {pr} predictions: {n}")
        path = out_dir / f"step{step:04d}_{pr}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary[pr] = {"n": n, **{key: 100.0 * sum(r[key] for r in records) / n
                                  for key in ("valid", "answer", "exact")}}
    return summary
