"""Load the audited VarTrace E1 schedule and encode its distinct examples once."""

from collections import Counter
import hashlib
import json
from pathlib import Path


def _read_checked(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}")
    return content


def _encode(tokenizer, rows):
    """Match train_surface.encode_example, with the mask given by ids[prompt_len:]."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("A native EOS token is required")
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        texts = [r["prompt"] + r["target"] for r in batch]
        tokens = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True,
                           truncation=False, padding=False, return_attention_mask=False)
        for row, text, ids, offsets in zip(batch, texts, tokens["input_ids"],
                                           tokens["offset_mapping"], strict=True):
            boundary = len(row["prompt"])
            if len(ids) != len(offsets) or not row["target"].strip():
                raise ValueError(f"Missing target or offsets for {row['id']}")
            prefix = 0
            for i, (left, right) in enumerate(offsets):
                if not 0 <= left < right <= len(text):
                    raise ValueError(f"Invalid tokenizer offset for {row['id']}")
                if left < boundary < right and text[left:boundary].strip():
                    raise ValueError(f"Token crosses prompt boundary for {row['id']}")
                if right <= boundary:
                    if prefix != i:
                        raise ValueError("Non-contiguous prompt mask")
                    prefix += 1
            if not (0 < prefix <= 1024 and 0 < len(ids) - prefix <= 768 and len(ids) < 2048):
                raise ValueError(f"Invalid prompt or target length for {row['id']}")
            yield row["id"], (list(ids) + [int(eos)], prefix)


def load_data(tokenizer, data_dir, order_seed=20261022, rotation=0):
    """Return (token ids with EOS, prefix length) per event and the input audit."""
    root = Path(data_dir)
    audit = json.loads((root / "DATA_AUDIT.json").read_bytes())
    manifest = json.loads(_read_checked(root / "manifest.json", audit["manifest_sha256"]))
    levels = [10240, 512, 128, 32]
    if (audit["status"] != "pass" or manifest["status"] != "pass"
            or manifest["protocol"] != "RR-vartrace-v1-E1" or manifest["levels"] != levels):
        raise ValueError("Expected an audited VarTrace v1 E1 dataset")
    key = f"schedule_k{rotation}_s{order_seed}"
    spec = manifest["files"][key]
    meta = manifest["schedules"][key]
    if (meta["rotation"], meta["seed"], meta["steps"], meta["events"]) != (
            rotation, order_seed, 682, 43648):
        raise ValueError(f"Unexpected schedule metadata for {key}")

    # Use the portable filenames even when the registered absolute paths have moved.
    train = _read_checked(root / "train.jsonl", manifest["train"]["sha256"])
    _read_checked(root / "dev_monitor.jsonl", manifest["dev"]["sha256"])
    schedule = _read_checked(root / "schedules" / f"{key}.jsonl", spec["sha256"])
    rows = [json.loads(line) for line in train.splitlines()]
    by_id = {r["id"]: r for r in rows}
    if not len(by_id) == len(rows) == manifest["train"]["rows"] == 16384:
        raise ValueError("Missing or duplicate E1 training rows")
    order = []
    counts = Counter()
    for index, line in enumerate(schedule.splitlines()):
        event = json.loads(line)
        row = by_id[event["id"]]
        fields = ("parent_id", "family_id", "tier", "variant_id",
                  "name_mapping_sha256", "order_signature_sha256")
        if index != event["position"] or any(event[k] != row[k] for k in fields):
            raise ValueError(f"Schedule and training row disagree at position {index}")
        counts[row["family_id"]] += 1
        order.append(row["id"])
    if (len(order) != meta["events"] or set(counts) != set(meta["quotas"])
            or any(counts[f] != q["exposures"] or counts[f] != levels[(q["tier"] + rotation) % 4]
                   for f, q in meta["quotas"].items())):
        raise ValueError(f"Wrong exposures for {key}")
    distinct = [by_id[rid] for rid in dict.fromkeys(order)]
    lookup = dict(_encode(tokenizer, distinct))
    encoded = [lookup[rid] for rid in order]
    info = dict(protocol=manifest["protocol"], manifest_sha256=audit["manifest_sha256"],
                train_sha256=manifest["train"]["sha256"], dev_sha256=manifest["dev"]["sha256"],
                schedule_sha256=spec["sha256"], schedule=key, order_seed=order_seed,
                rotation=rotation, events=len(order), train_rows=len(rows),
                distinct_rows=len(distinct), family_exposures=dict(counts),
                scheduler_horizon=meta["steps"], eos_token_id=int(tokenizer.eos_token_id),
                max_length=max(len(ids) for ids, _ in encoded),
                supervised_tokens=sum(len(ids) - n for ids, n in encoded))
    return encoded, info
