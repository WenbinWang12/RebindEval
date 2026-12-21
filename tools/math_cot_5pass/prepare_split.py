"""Reconstruct the GSM8K split in memory and verify the published CSV.

Run with Python 3.10 and tokenizers 0.22.1. Both inputs are local directories.
"""
import argparse
from collections import Counter
from csv import writer
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
import re
from unicodedata import normalize

from tokenizers import Tokenizer


MANIFEST = Path(__file__).with_name("gsm8k_split.csv")
SHA256 = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "tokenizer.json": "ab4da6b2aa68247e9c0fa9b97fc7fcc796505038d01f7e144522a65ce0dbd2e5",
}


def checked_bytes(path):
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != SHA256[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}, got {digest}")
    return data


def pattern(question):
    text = re.sub(r"\d+(?:[.,]\d+)*", "#", normalize("NFKC", question).casefold())
    return " ".join(re.findall("[a-z]+|#", text))


def fields(row):
    prompt = "Question: " + row["question"].strip() + "\nAnswer:\n"
    answer = re.sub(r"<<[^<>]*>>", "", row["answer"]).strip()
    if (answer.count("####") != 1 or "<<" in answer or ">>" in answer
            or not re.fullmatch(r"[+-]?[\d,]+(?:\.\d+)?", answer.split("####")[-1].strip())):
        raise ValueError("Invalid reference solution")
    return prompt, answer


def reconstruct(data_dir, model):
    train, test = [[json.loads(line) for line in checked_bytes(data_dir / name).splitlines()]
                   for name in ("train.jsonl", "test.jsonl")]
    tokenizer = Tokenizer.from_str(checked_bytes(model / "tokenizer.json").decode("utf-8"))
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError("Unexpected GSM8K split sizes")
    if tokenizer.token_to_id("<|end_of_text|>") is None:
        raise ValueError("Missing EOS token")

    keys = [pattern(r["question"]) for r in train]
    if not set(keys).isdisjoint(pattern(r["question"]) for r in test):
        raise ValueError("A normalized question pattern occurs in both train and test")
    freq = Counter(keys)
    # Leave both members of the single duplicate pair in the development set.
    if [i for i, key in enumerate(keys) if freq[key] > 1] != [1314, 5162]:
        raise ValueError("Unexpected duplicate patterns in the training file")
    unique = [i for i, key in enumerate(keys) if freq[key] == 1]
    rng = random.Random(20261221)
    rng.shuffle(unique)
    selected = unique[:6400]

    prompts, answers = zip(*(fields(r) for r in train))
    p = [len(e.ids) for e in tokenizer.encode_batch(list(prompts), add_special_tokens=False)]
    y = [len(e.ids) + 1 for e in tokenizer.encode_batch(list(answers), add_special_tokens=False)]
    # Put one item from each length stratum into each group.
    selected.sort(key=lambda i: (y[i], p[i]))
    strata = [selected[i:i + 5] for i in range(0, len(selected), 5)]
    best, split = float("inf"), None
    for _ in range(128):
        bins = [[] for _ in range(5)]
        for group in strata:
            # Preserve the original in-place shuffle order across trials.
            rng.shuffle(group)
            for bucket, i in zip(bins, group):
                bucket.append(i)
        totals = [[sum(lengths[i] for i in bucket) for bucket in bins] for lengths in (p, y)]
        score = max((max(v) - min(v)) / (sum(v) / 5) for v in totals)
        if score < best:
            best, split = score, bins

    assignment = {i: letter for letter, ids in zip("ABCDE", split) for i in ids}
    if len(assignment) != 6400 or any(len(bucket) != 1280 for bucket in split):
        raise ValueError("Unbalanced split")
    result = StringIO()
    csv = writer(result, lineterminator="\n")
    csv.writerow(["train_index_0based", "split", "prompt_tokens", "target_tokens_incl_eos"])
    for i in range(len(train)):
        csv.writerow([i, assignment.get(i, "dev"), p[i], y[i]])
    return result.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing GSM8K train.jsonl and test.jsonl")
    parser.add_argument("model", type=Path, help="SmolLM3-3B-Base directory containing tokenizer.json")
    args = parser.parse_args()
    rebuilt = reconstruct(args.data_dir, args.model)
    if rebuilt != MANIFEST.read_text(encoding="utf-8"):
        raise SystemExit(f"Reconstructed split differs from {MANIFEST.name}")
    print(f"Matched {MANIFEST.name} for all 7,473 rows (5 x 1,280 train, 1,073 dev).")


if __name__ == "__main__":
    main()
