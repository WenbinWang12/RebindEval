"""Make lm-eval's arithmetic tasks loadable behind the hf-mirror endpoint.

`EleutherAI/arithmetic` is a script dataset, and its loader hardcodes

    _BASE_URL = "https://huggingface.co/datasets/EleutherAI/arithmetic/resolve/main/data"

so it bypasses HF_ENDPOINT entirely and fails with ConnectionError on a host that can only reach
hf-mirror. The data itself IS on the mirror and downloads fine through hf_hub_download.

This writes a local task directory that reads the same JSONL files from disk: same documents, same
prompts, no script execution. The doc_to_text/doc_to_target are copied from the installed
arithmetic_1dc.yaml so the scoring is unchanged -- only the loader differs.

The tasks are given a `_local` suffix on purpose. `--include_path` does NOT override a built-in
task of the same name: a first attempt with the plain names loaded the packaged YAML instead and
blocked on `EleutherAI___arithmetic/.../builder.lock`, visible in the process's open files. A
distinct name is what actually selects the local copy.

Usage: python fix_arithmetic_tasks.py <out dir>     (default /dev/shm/lmeval_tasks)
Then:  lm_eval --include_path <out dir> --tasks arithmetic_2ds_local,arithmetic_3da_local
"""
import json
import os
import sys

TASKS = {"arithmetic_2ds_local": "two_digit_subtraction.jsonl",
         "arithmetic_3da_local": "three_digit_addition.jsonl"}

out = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/lmeval_tasks"
os.makedirs(out, exist_ok=True)

from huggingface_hub import hf_hub_download  # noqa: E402

for task, fname in TASKS.items():
    src = hf_hub_download("EleutherAI/arithmetic", "data/" + fname, repo_type="dataset")
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    # the loader exposes exactly these two fields; keep the names so doc_to_text is unchanged
    dst = os.path.join(out, task + ".jsonl")
    with open(dst, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"context": r["context"], "completion": r["completion"]}) + "\n")
    yaml = """task: {task}
dataset_path: json
dataset_name: null
dataset_kwargs:
  data_files:
    validation: {dst}
output_type: loglikelihood
validation_split: validation
doc_to_text: "{{{{context}}}}"
doc_to_target: "{{{{completion}}}}"
should_decontaminate: true
doc_to_decontamination_query: "{{{{context}}}}"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
""".format(task=task, dst=dst)
    open(os.path.join(out, task + ".yaml"), "w").write(yaml)
    print("wrote %-16s %5d docs -> %s" % (task, len(rows), dst))

print("\ninclude with: --include_path " + out)
