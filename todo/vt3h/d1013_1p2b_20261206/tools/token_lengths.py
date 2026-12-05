"""Token lengths of prompts and gold targets of compiled VarTrace data, against the evaluator's
generation cap (vt2_eval.py: max_new_tokens=256) and the trainer's limits (prompt 1024, target 768,
context 2048). Read-only; loads a tokenizer, no model, no evaluation output.

usage: token_lengths.py <source manifest json> <regime dir | data dir holding w0..w2> [...]
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

CAP = 256
FILES = ("train", "dev_monitor", "probe_M", "probe_CF", "probe_G1", "probe_G2", "probe_SW", "probe_S")
src = json.load(open(sys.argv[1]))["sources"]
tok = AutoTokenizer.from_pretrained(src["A"]["path"])
print("tokenizers of source A and source M share one vocabulary:",
      tok.get_vocab() == AutoTokenizer.from_pretrained(src["M"]["path"]).get_vocab())
print("cap on generated tokens:", CAP)
for arg in sys.argv[2:]:
    base = Path(arg)
    dirs = [base] if (base / "manifest.json").exists() else sorted(p.parent for p in base.glob("w*/*/manifest.json"))
    tot = {"rows": 0, "target_max": 0, "prompt_max": 0, "sum_max": 0, "over": 0}
    for d in dirs:
        depths = json.load(open(d / "manifest.json"))["design"]["query_depths"]
        for f in FILES:
            rows = [json.loads(l) for l in open(d / f"{f}.jsonl", encoding="utf-8")]
            t = [len(x) for x in tok([r["target"] for r in rows], add_special_tokens=False)["input_ids"]]
            p = [len(x) for x in tok([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]]
            over = sum(x > CAP for x in t)
            tot["rows"] += len(rows); tot["over"] += over
            tot["target_max"] = max(tot["target_max"], max(t)); tot["prompt_max"] = max(tot["prompt_max"], max(p))
            tot["sum_max"] = max(tot["sum_max"], max(a + b for a, b in zip(p, t)))
            if len(dirs) == 1:
                print("  %-12s n=%5d depths=%s target median=%d max=%d over cap=%d (%.1f%%) prompt max=%d"
                      % (f, len(rows), depths, sorted(t)[len(t) // 2], max(t), over, 100 * over / len(t), max(p)))
    print("%s: %d regime dirs, %d rows, longest target %d, longest prompt %d, longest prompt+target %d, targets over cap %d"
          % (base, len(dirs), tot["rows"], tot["target_max"], tot["prompt_max"], tot["sum_max"], tot["over"]))
