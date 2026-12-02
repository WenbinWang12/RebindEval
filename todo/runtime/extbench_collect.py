"""Collect the external-benchmark results into one table (DESIGN_EXTBENCH_20261201.json).

Reads every <report root>/<key>/*/results*.json written by lm-eval and emits

  EXTBENCH_RESULTS.json  per model and task: acc, acc_norm, stderr, n
  EXTBENCH_RESULTS.md    a readable table, plus the two difference columns the design asks for:
                         the drop from each fine-tuned model to its own pretrained source, and
                         the Muon-fine-tuned minus AdamW-fine-tuned difference from the same source

Model keys are pre-<opt>-<size> for the pretrained sources and
vt-<size>-p<pretrain opt>-f<finetune opt> / ig-<size>-p..-f.. for the fine-tuned models.

Usage: python extbench_collect.py <report root> [out dir]
"""
import glob
import json
import os
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT

TASKS = ["lambada_openai", "sciq", "piqa", "arc_easy", "hellaswag", "openbookqa",
         "wsc273", "winogrande", "boolq", "arc_challenge", "copa", "commonsense_qa"]
# chance baselines, for deciding later which columns carry information at these scales
CHANCE = {"lambada_openai": 0.0, "sciq": 0.25, "piqa": 0.5, "arc_easy": 0.25, "hellaswag": 0.25,
          "openbookqa": 0.25, "wsc273": 0.5, "winogrande": 0.5, "boolq": 0.5,
          "arc_challenge": 0.25, "copa": 0.5, "commonsense_qa": 0.2}
SIZES = ["130m", "300m", "520m", "1.2b"]


def read_one(key):
    # The two 130M pretrained cells were the calibration run against Wen et al., which covers only
    # their ten benchmarks; sciq and commonsense_qa were added afterwards and live in <key>-extra.
    files = sorted(glob.glob(os.path.join(ROOT, key, "*", "results*.json")))
    if not files:
        files = sorted(glob.glob(os.path.join(ROOT, key, "results*.json")))
    extra = sorted(glob.glob(os.path.join(ROOT, key + "-extra", "*", "results*.json")))
    if not files and not extra:
        return None
    merged = {}
    for f in ([files[-1]] if files else []) + ([extra[-1]] if extra else []):
        merged.update(json.load(open(f)).get("results") or {})
    d = {"results": merged}
    out = {}
    for t, v in (d.get("results") or {}).items():
        rec = {}
        for m in ("acc,none", "acc_norm,none", "acc_stderr,none", "acc_norm_stderr,none",
                  "perplexity,none"):
            if v.get(m) is not None:
                rec[m.split(",")[0]] = v[m]
        if rec:
            out[t] = rec
    return out or None


def pick(rec, task):
    """The metric to report: acc_norm where the task defines it, else acc.

    lm-eval reports both for the cloze tasks; acc_norm (length-normalised) is the one the
    published tables for these checkpoints line up with, checked against Wen et al. at 130M.
    """
    if rec is None or task not in rec:
        return None
    r = rec[task]
    return r.get("acc_norm", r.get("acc"))


def main():
    keys = sorted(k for k in (os.path.basename(os.path.dirname(p))
                             for p in glob.glob(os.path.join(ROOT, "*", "DONE")))
                  if not k.endswith("-extra"))
    data = {k: read_one(k) for k in keys}
    data = {k: v for k, v in data.items() if v}

    res = {"models": {}, "tasks": TASKS, "chance": CHANCE}
    for k, rec in data.items():
        res["models"][k] = {t: {"value": pick(rec, t),
                                "acc": rec.get(t, {}).get("acc"),
                                "acc_norm": rec.get(t, {}).get("acc_norm"),
                                "stderr": rec.get(t, {}).get("acc_stderr"),
                                "perplexity": rec.get(t, {}).get("perplexity")}
                            for t in TASKS if t in rec}

    lines = ["# External benchmarks: pretrained sources and the 2x2 of fine-tuning", "",
             f"Models with results: {len(data)}. Metric: acc_norm where the task defines it, else acc.",
             "", "## Raw scores", "",
             "| model | " + " | ".join(t.replace('_', ' ') for t in TASKS) + " |",
             "|" + "---|" * (len(TASKS) + 1)]
    for k in sorted(data):
        row = [f"{pick(data[k], t):.3f}" if pick(data[k], t) is not None else "--" for t in TASKS]
        lines.append(f"| {k} | " + " | ".join(row) + " |")

    # the two differences the design asks for
    lines += ["", "## Fine-tuned minus its own pretrained source (points)", "",
              "Negative means fine-tuning on the narrow synthetic task cost general ability.", "",
              "| model | " + " | ".join(t.replace('_', ' ') for t in TASKS) + " |",
              "|" + "---|" * (len(TASKS) + 1)]
    for task_pfx in ("vt", "ig"):
        for s in SIZES:
            for p in ("adamw", "muon"):
                for f in ("adamw", "muon"):
                    k = f"{task_pfx}-{s}-p{p}-f{f}"
                    base = f"pre-{p}-{s}"
                    if k not in data or base not in data:
                        continue
                    row = []
                    for t in TASKS:
                        a, b = pick(data[k], t), pick(data[base], t)
                        row.append(f"{100*(a-b):+.1f}" if a is not None and b is not None else "--")
                    lines.append(f"| {k} | " + " | ".join(row) + " |")

    lines += ["", "## Muon-fine-tuned minus AdamW-fine-tuned, same source (points)", "",
              "The external analogue of the paper's rebinding interaction. The paper's account",
              "predicts no reliable difference here, because the rebinding deficit is specific to",
              "re-reading operands through new bindings rather than a loss of general ability.", "",
              "| task/size/source | " + " | ".join(t.replace('_', ' ') for t in TASKS) + " |",
              "|" + "---|" * (len(TASKS) + 1)]
    for task_pfx in ("vt", "ig"):
        for s in SIZES:
            for p in ("adamw", "muon"):
                km, ka = f"{task_pfx}-{s}-p{p}-fmuon", f"{task_pfx}-{s}-p{p}-fadamw"
                if km not in data or ka not in data:
                    continue
                row = []
                for t in TASKS:
                    a, b = pick(data[km], t), pick(data[ka], t)
                    row.append(f"{100*(a-b):+.1f}" if a is not None and b is not None else "--")
                lines.append(f"| {task_pfx} {s} {p}-source | " + " | ".join(row) + " |")

    json.dump(res, open(os.path.join(OUT, "EXTBENCH_RESULTS.json"), "w"), indent=1)
    open(os.path.join(OUT, "EXTBENCH_RESULTS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
