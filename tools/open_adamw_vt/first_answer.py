"""Post hoc diagnostic of direct answers at step zero, separate from VarTrace."""
import argparse
import json
from pathlib import Path
import re

from compare import FULL, panel, read
from lr_select import MODELS


def direct_answer(prompt, text):
    """Read one initial claim only. Do not search explanations or later questions."""
    query = re.search(r"Question: What is the value of (\w+)\?\nSolution:$", prompt)
    if not query:
        raise ValueError("Unexpected query format")
    var = re.escape(query[1])
    line = text.strip().partition("\n")[0].strip()
    # A period in an equation can follow an intermediate number, e.g. "5. + 1.".
    # Only accept a period as a terminator if followed by prose or end-of-line.
    end = r"\s*(?:\(\s*mod\s+23\s*\))?\s*(?:$|\.(?=\s*(?:[A-Za-z]|$)))"
    for kind, prefix in (
        ("variable", rf"(?:the\s+value\s+of\s+)?{var}\s+is\s+"),
        ("equation", rf"{var}\s*=(?:[\w\s.()+*/%\-]+=)*\s*"),
        ("answer", r"(?:the\s+answer\s+is\s+|answer:\s*)"),
        ("number", ""),
    ):
        match = re.match(prefix + r"(-?[0-9]+)" + end, line, re.I)
        if match:
            return int(match[1]), kind
    return None, None


def diagnostic(data, grid, model):
    root = grid / f"{model}_base"
    cfg = read(root / "config.json")
    if cfg["step"] or cfg["consumed"] or cfg["repo"] != MODELS[model]:
        raise ValueError("Expected an untreated checkpoint")
    results = {}
    for pr, n in FULL.items():
        bank = {}
        for line in (data / f"probe_{pr}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in bank:
                raise ValueError("Duplicate prompt")
            bank[row["id"]] = row
        rows = panel(root / f"step0000_{pr}.jsonl", n)
        if rows.keys() != bank.keys():
            raise ValueError("Mismatched prompt IDs")
        matches = correct = 0
        forms = {}
        for key, record in rows.items():
            source = bank[key]
            if record["gold_answer"] != source["answer"]:
                raise ValueError("Mismatched gold answer")
            prediction, kind = direct_answer(source["prompt"], record["generated_text"])
            if kind:
                matches += 1
                forms[kind] = forms.get(kind, 0) + 1
                correct += prediction == source["answer"]
        results[pr] = dict(n=n, matched=matches, matched_pct=100*matches/n, forms=forms,
                           correct=correct, correct_pct=100*correct/n)
    return dict(repo=cfg["repo"], revision=cfg["REVISION"], step=0, probes=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = {m: diagnostic(args.data, args.grid, m) for m in MODELS
              if (args.grid / f"{m}_base" / "COMPLETE.json").exists()}
    if not result:
        p.error("No complete baselines")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
