#!/bin/bash
# Panel 2 of the external-benchmark campaign (DESIGN_EXTBENCH_20261201.json), all 36 models.
#
# Panel 1 failed the question that was asked: across 22 models its 12 tasks correlate 0.69 on
# average (50 of 66 pairs above 0.70), so they all load on general ability. Panel 2 is chosen so
# each task loads on one thing:
#   parametric memory : triviaqa, nq_open, webqs   closed-book recall, no reasoning step
#   language modelling: wikitext                   continuous, cannot floor at an MC chance level
#   pure procedure    : arithmetic_2ds/3da, logiqa no world knowledge; VarTrace is itself arithmetic
# wsc273 and winogrande (binding) are already in panel 1 and are not repeated.
#
# Two differences from the first draft of this script:
#  - The three QA tasks are generate_until, not loglikelihood. TriviaQA alone has 17,944 validation
#    documents; generating all of them for 36 models would take days. They are capped at 2,000
#    documents, which at an accuracy of ~3% gives a standard error of 0.4 points -- far finer than
#    any difference this panel could resolve. The cap is applied to the QA pass only, so wikitext,
#    the arithmetic tasks and logiqa are still scored in full.
#  - Downloads are serialized behind one flock while four GPUs evaluate. Four parallel downloads
#    rate-limited hf-mirror with HTTP 429 during panel 1, which cost five cells a retry.
set -u
V=/dev/shm/lmeval_venv
R=/home/wenbin/Muon_reasoning
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/dev/shm/hf_cache HF_DATASETS_TRUST_REMOTE_CODE=1
OUT=$R/reports/RR_EXTBENCH_20261201
MDL=/dev/shm/extbench_models
LOCK=/tmp/extbench_dl.lock
mkdir -p "$OUT" "$MDL"; : > "$LOCK"

# Task set verified reachable on this host on 2026-12-02.
QA=triviaqa,nq_open,webqs
QA_LIMIT=2000
# arithmetic_2ds/3da are LOCAL copies. EleutherAI/arithmetic is a script dataset whose loader
# hardcodes https://huggingface.co/..., bypassing HF_ENDPOINT, so it cannot be built behind the
# mirror. fix_arithmetic_tasks.py downloads the same JSONL through hf_hub_download and writes task
# YAMLs that read it from disk, with scoring copied from the packaged arithmetic_1dc.yaml. The
# _local suffix is required: --include_path does NOT override a built-in task of the same name, and
# the first attempt silently loaded the packaged YAML and blocked on its builder lock.
# logiqa is DROPPED: its loader fetches raw.githubusercontent.com, unreachable here, and every
# logiqa repo on the Hub is a script dataset with the same problem.
REST=wikitext,arithmetic_2ds_local,arithmetic_3da_local
INCLUDE=/dev/shm/lmeval_tasks

run_model() {   # key  repo  subdir(may be empty)  gpu
  local key=$1 repo=$2 sub=$3 gpu=$4
  local d=$OUT/${key}-p2
  [ -f "$d/DONE" ] && { echo "$(date '+%H:%M:%S') skip $key"; return 0; }
  mkdir -p "$d"
  local mp="$repo"
  if [ -n "$sub" ]; then
    mp=$MDL/$key/$sub
    rm -rf "$MDL/$key"
    flock "$LOCK" "$V/bin/python" - "$repo" "$sub" "$MDL/$key" <<'PY' >> "$d/download.log" 2>&1
import sys, time
from huggingface_hub import snapshot_download
repo, sub, dest = sys.argv[1:4]
for i in range(4):
    try:
        snapshot_download(repo_id=repo, allow_patterns=[sub + "/*"], local_dir=dest, max_workers=2)
        break
    except Exception as e:
        print("retry", i, type(e).__name__, e, flush=True); time.sleep(30)
PY
    if [ ! -f "$mp/config.json" ] || [ ! -f "$mp/model.safetensors" ]; then
      echo "$(date '+%H:%M:%S') DLFAIL $key"; return 1
    fi
  fi
  echo "$(date '+%H:%M:%S') START $key gpu$gpu"
  "$V/bin/python" -m lm_eval --model hf --model_args "pretrained=$mp,dtype=bfloat16" \
     --tasks "$QA" --limit $QA_LIMIT --batch_size 16 --device "cuda:$gpu" \
     --output_path "$d/qa" --seed 20261201 --trust_remote_code > "$d/run_qa.log" 2>&1
  "$V/bin/python" -m lm_eval --model hf --model_args "pretrained=$mp,dtype=bfloat16" \
     --tasks "$REST" --include_path "$INCLUDE" --batch_size 16 --device "cuda:$gpu" \
     --output_path "$d/rest" --seed 20261201 --trust_remote_code > "$d/run_rest.log" 2>&1
  local nq nr
  nq=$(ls "$d"/qa/*/results*.json 2>/dev/null | wc -l)
  nr=$(ls "$d"/rest/*/results*.json 2>/dev/null | wc -l)
  if [ "$nq" -ge 1 ] && [ "$nr" -ge 1 ]; then touch "$d/DONE"; echo "$(date '+%H:%M:%S') OK $key"
  else
    echo "$(date '+%H:%M:%S') FAIL $key qa=$nq rest=$nr"
    tail -3 "$d/run_qa.log" 2>/dev/null | cut -c1-140
    tail -3 "$d/run_rest.log" 2>/dev/null | cut -c1-140
  fi
  [ -n "$sub" ] && rm -rf "$MDL/$key"
  return 0
}

JOBS=()
for s in 130m 300m 520m 1.2b; do
  for o in adamw muon; do JOBS+=("pre-$o-$s|OptimizerStudy/${o}_${s}_4|"); done
done
for s in 130m 300m 520m 1.2b; do
  for p in adamw muon; do for f in adamw muon; do
    JOBS+=("vt-$s-p${p}-f${f}|WUrbane/vartrace-multipass-$s|pretrain-${p}_finetune-${f}_passes-1")
  done; done
done
while IFS='|' read -r key repo sub; do
  [ -z "$key" ] && continue
  JOBS+=("$key|$repo|$sub")
done < /tmp/igsm_jobs.txt

echo "=== panel2: ${#JOBS[@]} models, $(date '+%F %T %Z')"
GPUS=(4 5 6 7); N=${#GPUS[@]}; i=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r key repo sub <<< "$j"
  run_model "$key" "$repo" "$sub" "${GPUS[$((i % N))]}" &
  i=$((i+1)); [ $((i % N)) -eq 0 ] && wait
done
wait
echo "=== panel2 done: $(ls -d $OUT/*-p2/DONE 2>/dev/null | wc -l)/${#JOBS[@]}  $(date '+%F %T %Z')"
