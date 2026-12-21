"""Prepare and verify OpenAI GSM8K main and the fixed five-way training split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
HASHES = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "gsm8k_split.csv": "578c95fb9bd524331344bff5f1fcab2bad5250ca94e4f2040cc4f62bd5c2ed05",
    "tokenizer.json": "ab4da6b2aa68247e9c0fa9b97fc7fcc796505038d01f7e144522a65ce0dbd2e5",
}


def verified(path, download=False):
    if download and not path.exists():
        with urlopen(SOURCE + path.name, timeout=60) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Unexpected content at {SOURCE + path.name}")
        with path.open("xb") as stream:
            stream.write(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[path.name]:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def fields(row):
    prompt = "Question: " + row["question"].strip() + "\nAnswer:\n"
    answer = re.sub(r"<<[^<>]*>>", "", row["answer"]).strip()
    if answer.count("####") != 1 or "<<" in answer or ">>" in answer:
        raise ValueError("Malformed GSM8K reference")
    return prompt, answer


def load_data(tokenizer, data_dir):
    if tokenizer.eos_token != "<|end_of_text|>":
        raise ValueError("Expected the base SmolLM3 tokenizer")
    split = list(csv.DictReader(verified(HERE / "gsm8k_split.csv").decode().splitlines()))
    panels = {name: [] for name in (*"ABCDE", "dev", "test")}
    for name, n in (("train", 7473), ("test", 1319)):
        raw = verified(Path(data_dir) / f"{name}.jsonl")
        pairs = [fields(json.loads(line)) for line in raw.splitlines()]
        if len(pairs) != n:
            raise ValueError(f"Unexpected {name} size")
        prompts, answers = zip(*pairs)
        def encode(texts):
            return tokenizer(list(texts), add_special_tokens=False, padding=False,
                             truncation=False, return_attention_mask=False)["input_ids"]
        for i, (p, y) in enumerate(zip(encode(prompts), encode(answers), strict=True)):
            y.append(tokenizer.eos_token_id)
            panel = "test"
            if name == "train":
                meta = split[i]
                panel = meta["split"]
                if (i, len(p), len(y)) != tuple(int(meta[k]) for k in
                    ("train_index_0based", "prompt_tokens", "target_tokens_incl_eos")):
                    raise ValueError(f"Token count mismatch at {i}")
            panels[panel].append(dict(id=f"{name}-{i}", ids=p+y, start=len(p),
                                      answer=answers[i].split("####")[-1].strip()))
    if [len(rows) for rows in panels.values()] != [1280]*5 + [1073, 1319]:
        raise ValueError("Unexpected split sizes")
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "test.jsonl"):
        verified(args.data_dir / name, download=True)
    verified(args.model / "tokenizer.json")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    panels = load_data(tok, args.data_dir)
    for name, rows in panels.items():
        print(name, len(rows), sum(r["start"] for r in rows),
              sum(len(r["ids"])-r["start"] for r in rows))
