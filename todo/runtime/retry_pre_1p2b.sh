#!/bin/bash
# The two 1.2B pretrained sources failed on 2026-12-01 with
#   ValueError: Converting from Tiktoken failed ...
# which transformers raises when tokenizer.json is absent. It is NOT absent from the repo: the file
# list of adamw_1.2b_4 matches adamw_520m_4, which evaluated fine, and both tokenizer.json files are
# the same 17,209,920 bytes. The cache was therefore incomplete -- the same 429 window that cost the
# two iGSM 1.2B cells their config.json. So: fetch the repo with snapshot_download first, check the
# tokenizer and the weights are on disk, and evaluate from the local path.
set -u
V=/dev/shm/lmeval_venv
R=/home/wenbin/Muon_reasoning
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/dev/shm/hf_cache HF_DATASETS_TRUST_REMOTE_CODE=1
OUT=$R/reports/RR_EXTBENCH_20261201
MDL=/dev/shm/extbench_models
TASKS=arc_easy,arc_challenge,boolq,copa,hellaswag,lambada_openai,openbookqa,piqa,wsc273,winogrande,sciq,commonsense_qa

for spec in "pre-adamw-1.2b:OptimizerStudy/adamw_1.2b_4:6" "pre-muon-1.2b:OptimizerStudy/muon_1.2b_4:7"; do
  key=${spec%%:*}; rest=${spec#*:}; repo=${rest%:*}; gpu=${rest##*:}
  d=$OUT/$key; rm -rf "$d" "$MDL/$key"; mkdir -p "$d"
  for att in 1 2 3; do
    echo "$(date '+%H:%M:%S') DL $key attempt $att"
    "$V/bin/python" -I - "$repo" "$MDL/$key" <<'PY' >> "$d/download.log" 2>&1
import sys, time
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1:3]
for i in range(3):
    try:
        snapshot_download(repo_id=repo, local_dir=dest, max_workers=1,
                          ignore_patterns=["*.md", ".gitattributes"])
        break
    except Exception as e:
        print("retry", i, type(e).__name__, e, flush=True); time.sleep(30)
PY
    [ -f "$MDL/$key/tokenizer.json" ] && [ -f "$MDL/$key/model.safetensors" ] && \
      [ -f "$MDL/$key/config.json" ] && break
    sleep 30
  done
  mp=$MDL/$key
  for f in tokenizer.json model.safetensors config.json; do
    [ -f "$mp/$f" ] || { echo "$(date '+%H:%M:%S') DLFAIL $key (no $f)"; continue 2; }
  done
  echo "$(date '+%H:%M:%S') START $key gpu$gpu  ($(du -sh "$mp" | cut -f1))"
  "$V/bin/python" -m lm_eval --model hf --model_args "pretrained=$mp,dtype=bfloat16" \
     --tasks $TASKS --batch_size 16 --device "cuda:$gpu" \
     --output_path "$d" --seed 20261201 --trust_remote_code > "$d/run.log" 2>&1
  if ls "$d"/*/results*.json >/dev/null 2>&1; then touch "$d/DONE"; echo "$(date '+%H:%M:%S') OK $key"
  else echo "$(date '+%H:%M:%S') FAIL $key"; tail -4 "$d/run.log" | cut -c1-150; fi
  rm -rf "$MDL/$key"
done
echo "=== pretrained sources now $(ls -d $OUT/pre-*/DONE 2>/dev/null | grep -vc extra)/8"
