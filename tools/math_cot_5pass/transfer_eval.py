"""Sample GSM8K completions directly from a frozen checkpoint. No GSM8K fitting."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import mathdata
else:
    import mathdata


PROMPT = ("Solve the math problem using ordinary arithmetic. Show your work. "
          "End with a separate line containing #### followed by the numerical answer.\n\n"
          "Question: {question}\nAnswer:\n")
SETTINGS = dict(temperature=0.7, top_p=0.95, top_k=0, max_new_tokens=512,
                do_sample=True, num_beams=1, use_cache=True)
SEED = 20261223
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
MARKER = re.compile(r"(?:####\s*|(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*:?|[:=])\s*)"
                    r"\$?(" + NUMBER + r")\s*(?:[.!])?", re.I)
BOX = re.compile(r"\\boxed\{\s*(" + NUMBER + r")\s*\}[.]?")
NEXT = re.compile(r"(?im)^[ \t]*(?:question|problem|q)\s*(?:[0-9]+)?\s*:")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def save(path, record):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def numeric(text):
    if not re.fullmatch(NUMBER, text.strip()):
        return None
    value = Decimal(text.strip().replace(",", ""))
    digits = format(value, "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return "0" if value == 0 else digits


def answers(completion):
    """Score only the first problem. Never search for a number matching the gold."""
    text = NEXT.split(completion, maxsplit=1)[0].strip()
    _, marker, tail = text.rpartition("####")
    strict = numeric(tail) if marker else None
    numbers = re.findall(NUMBER, text)
    loose = numeric(numbers[-1]) if numbers else None
    last = text.splitlines()[-1].strip() if text else ""
    match = MARKER.fullmatch(last) or BOX.fullmatch(last)
    primary = strict or (numeric(match[1]) if match else numeric(last))
    return dict(prediction=primary, strict=strict, loose=loose)


def questions(root):
    raw = mathdata.verified(root / "data" / "test.jsonl")
    rows = []
    for i, line in enumerate(raw.splitlines()):
        item = json.loads(line)
        gold = numeric(item["answer"].split("####")[-1])
        if gold is None or item["answer"].count("####") != 1:
            raise ValueError(f"Invalid reference {i}")
        rows.append(dict(id=i, prompt=PROMPT.format(question=item["question"].strip()), gold=gold))
    if len(rows) != 1319 or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Unexpected GSM8K test split")
    return rows


def part_rows(records, ids, rows, n):
    expected = [(i, j) for i in ids for j in range(n)]
    if [(r["id"], r["draw"]) for r in records] != expected:
        raise ValueError("Wrong question or sample order")
    for r in records:
        if r["gold"] != rows[r["id"]]["gold"] or any(
                r[k] != v for k, v in answers(r["text"]).items()):
            raise ValueError("A reference or parsed answer changed")
    return len(records)


def load(path, weights=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        use_safetensors=True)
    if weights is not None:
        receipt = json.loads((weights.parent / "VERIFIED.json").read_bytes())
        if sha(weights) != receipt["weights_sha256"]:
            raise ValueError("Replay weights differ from their receipt")
        state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
        model.load_state_dict(state, strict=True)
        del state
    if tokenizer.eos_token_id is None or len(tokenizer) > model.config.vocab_size:
        raise ValueError("Unexpected tokenizer")
    return model.eval(), tokenizer


def generate(model, tokenizer, inputs, n, seed, settings=None):
    """Pass only question tokens to the model. Expand n independent samples per input."""
    import torch
    from transformers import GenerationConfig
    params = settings or SETTINGS
    width = max(map(len, inputs))
    if width + params["max_new_tokens"] > model.config.max_position_embeddings:
        raise ValueError("A question exceeds the context budget")
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    ids = [[pad] * (width - len(x)) + x for x in inputs]
    masks = [[0] * (width - len(x)) + [1] * len(x) for x in inputs]
    cfg = GenerationConfig(**params, num_return_sequences=n, pad_token_id=pad, eos_token_id=eos)
    torch.manual_seed(seed)
    with torch.inference_mode():
        y = model.generate(input_ids=torch.tensor(ids, device=model.device),
                           attention_mask=torch.tensor(masks, device=model.device),
                           generation_config=cfg)
    suffixes = y[:, width:].tolist()
    tokens = [s[:s.index(eos)] if eos in s else s for s in suffixes]
    texts = tokenizer.batch_decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return [dict(text=text, generated_tokens=len(ids), truncated=eos not in suffix,
                 **answers(text)) for text, ids, suffix in zip(texts, tokens, suffixes, strict=True)]


def evaluate(root: Path, job: dict, protocol: dict, source: Path, weights=None):
    import torch
    import transformers
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Allocate exactly one visible BF16 GPU per process")
    out = root / "runs" / job["name"]
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True, parents=True)
    rows = questions(root)
    model, tok = load(source, weights)
    model.cuda()
    n, batch = protocol["n"], protocol["batch_questions"]
    encoded = tok([r["prompt"] for r in rows], add_special_tokens=False, padding=False,
                  truncation=False, return_attention_mask=False)["input_ids"]
    order = sorted(range(len(rows)), key=lambda i: (len(encoded[i]), i))
    if weights is not None:
        identity = {"weights_sha256": json.loads((weights.parent / "VERIFIED.json").read_bytes())["weights_sha256"]}
    elif job["kind"] == "published":
        identity = {"weights_sha256": job["source"]["sha256"]["model.safetensors"]}
    else:
        identity = {"base_index_sha256": sha(source / "model.safetensors.index.json")}
    fingerprint = dict(job=job, protocol_sha256=sha(root / "protocol.json"), **identity,
                       gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       transformers=transformers.__version__, dtype="bf16")
    cfg = out / "config.json"
    if cfg.exists() and json.loads(cfg.read_bytes()) != fingerprint:
        raise RuntimeError("Configuration changed. Use a new output directory.")
    save(cfg, fingerprint)
    partial = out / "samples.jsonl.partial"
    count = 0
    with partial.open("wb") as merged:
        for off in range(0, len(order), batch):
            ids = order[off:off + batch]
            part = chunks / f"{off:04d}.jsonl"
            if not part.exists():
                samples = generate(model, tok, [encoded[i] for i in ids], n, SEED + off)
                if len(samples) != n * len(ids):
                    raise RuntimeError("Incomplete generation batch")
                tmp = part.with_suffix(".partial")
                with tmp.open("w", encoding="utf-8") as stream:
                    for j, sample in enumerate(samples):
                        i = ids[j // n]
                        record = dict(id=i, draw=j % n, gold=rows[i]["gold"], **sample)
                        print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)
                tmp.replace(part)
            raw = part.read_bytes()
            count += part_rows([json.loads(line) for line in raw.splitlines()], ids, rows, n)
            merged.write(raw)
            print(f"{job['name']}  {count // n}/{len(rows)} questions", flush=True)
    if count != protocol["questions"] * n:
        raise ValueError("Incomplete question coverage")
    output = out / "samples.jsonl"
    partial.replace(output)
    save(out / "COMPLETE.json", dict(name=job["name"], count=count, arm=job["arm"],
                                    block=job["block"], questions=len(rows), n=n,
                                    samples_sha256=sha(output), config_sha256=sha(cfg)))
