"""External standard benchmarks for RebindEval (DESIGN_EXTBENCH_20261201.json).

Evaluates a pretrained source or a fine-tuned model from the Hub with lm-eval-harness and writes
one results.json per model. Inference only; nothing is trained and no registered campaign is touched.

The A100 cannot reach huggingface.co but reaches hf-mirror.com, so HF_ENDPOINT must be set; this
script refuses to start if it is not, rather than hanging on a download.

It runs in the OVERLAY venv (/dev/shm/lmeval_venv), never the project venv: lm_eval pulls in
`datasets` and can upgrade `transformers`, and the registered evaluators depend on 4.46.3.

Usage:
  python extbench_run.py --model-key <key> --repo <hf repo> [--subdir <path in repo>] \
      --out-root <dir> [--tasks a,b,c] [--batch-size auto] [--limit N]

Writes <out-root>/<model-key>/results.json and MODEL.json (repo, resolved revision, task list).
Refuses to overwrite an existing results.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# The ten benchmarks Wen et al. report for exactly our pretrained checkpoints, so the pretrained
# cells can be checked against their published tables; plus commonsense_qa, which their text names
# but their tables omit; plus sciq and triviaqa for the closed-book memory axis the user asked for;
# plus wikitext for general language modelling after fine-tuning on narrow synthetic data.
DEFAULT_TASKS = [
    "arc_easy", "arc_challenge", "boolq", "copa", "hellaswag", "lambada_openai",
    "openbookqa", "piqa", "wsc273", "winogrande", "commonsense_qa",
    "sciq", "triviaqa", "wikitext",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=True, help="short name for the output directory")
    ap.add_argument("--repo", required=True, help="Hugging Face repo id")
    ap.add_argument("--subdir", default=None, help="subfolder inside the repo, for the multi-model repos")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="items per task; for smoke runs only")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    if "hf-mirror" not in os.environ.get("HF_ENDPOINT", ""):
        sys.exit("HF_ENDPOINT must point at hf-mirror.com on this host; huggingface.co is unreachable")

    out = Path(a.out_root) / a.model_key
    if (out / "results.json").is_file():
        sys.exit(f"{out/'results.json'} exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    model_args = f"pretrained={a.repo}"
    if a.subdir:
        model_args += f",subfolder={a.subdir}"
    model_args += ",dtype=bfloat16,trust_remote_code=False"

    cmd = [sys.executable, "-m", "lm_eval",
           "--model", "hf",
           "--model_args", model_args,
           "--tasks", a.tasks,
           "--batch_size", str(a.batch_size),
           "--device", a.device,
           "--output_path", str(out),
           "--seed", "20261201"]
    if a.limit:
        cmd += ["--limit", str(a.limit)]

    meta = {"model_key": a.model_key, "repo": a.repo, "subdir": a.subdir,
            "tasks": a.tasks.split(","), "command": cmd, "started": time.time(),
            "hf_endpoint": os.environ.get("HF_ENDPOINT"), "limit": a.limit}
    (out / "MODEL.json").write_text(json.dumps(meta, indent=2) + "\n")

    print("running:", " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, stdout=sys.stdout, stderr=subprocess.STDOUT)
    meta["returncode"] = rc
    meta["seconds"] = time.time() - t0
    (out / "MODEL.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== {a.model_key} rc={rc} in {meta['seconds']:.0f}s", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
