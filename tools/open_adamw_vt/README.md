# VarTrace on twelve public base checkpoints

See [the LR search and baseline protocol](AMENDMENT_LR_20261216.md),
[the original pilot](AMENDMENT_20261216.md) and the source audits for the
[first ten releases](../../analysis/open_weight_vartrace_reading_20261217/SOURCES.md)
and [two later additions](../../analysis/open_weight_vartrace_12_reading_20261217/SOURCES.md). Each
optimizer starts from the same base within a model. The primary measurement
is valid derivation accuracy after all 43,648 scheduled training events.
The [twelve-model reading](../../analysis/open_weight_vartrace_12_reading_20261217/)
covers all 124 learning-rate candidates, 24 fixed-rate repeats and 48
loss-matched replays. The [earlier reading](../../analysis/open_weight_vartrace_reading_20261217/)
preserves the initial ten-model comparison. The data for all twelve are in
`OPEN_WEIGHT_VARTRACE_12_20261217.zip` in
[WUrbane/rebindeval-results](https://huggingface.co/datasets/WUrbane/rebindeval-results).
The sweeps and repeats ran with weight saving disabled. The loss-matched
replays kept the previous model state in host memory only. The released
records support offline verification without model weights.

## Reproduction on Linux

Run from the repository root. The pilot uses Python 3.10, PyTorch 2.5.1
with CUDA 12.1, Transformers 4.57.3, tokenizers 0.22.1, huggingface-hub
0.36.2, safetensors 0.8.0 and NumPy. The commands below use the native
dataset generator and check each release at its pinned revision. Use a
fresh output directory. The generator refuses to replace an existing one.

```bash
set -euo pipefail
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run="$PWD/reports/open_adamw_vt"
src=tools/open_adamw_vt
vt=tools/e4f_code/vartrace
mkdir -p "$run/models"
python "$vt/vt_generate.py" --out "$run/data"
python "$vt/vt_audit.py" --data "$run/data"
gpu=0
```

Set `gpu` to an allocated, idle device. For a shorter run, follow
[the selected-rate instructions](#rerun-the-selected-configurations) after
this setup. To repeat the search, start with the first two releases.

```bash
python "$src/prepare.py" "$run/models" smol3b
python "$src/prepare.py" "$run/models" qwen7b
python "$src/qwen7.py" "$run/models/Qwen-7B"
```

## Untreated bases and learning-rate selection

Use a free H100 NVL or a comparably sized GPU. Match the GPU type across
the sweep. Qwen-7B uses host RAM for optimizer state. Set `gpu` to the
physical index of an allocated idle GPU on Linux. The worker checks the
index against nvidia-smi and sets CUDA_VISIBLE_DEVICES by UUID itself.
Use a clean run directory for each experiment.

```bash
mkdir -p "$run/grid" "$run/summary"
for model in smol3b qwen7b; do
    case "$model" in
      smol3b) weights=SmolLM3-3B-Base ;;
      qwen7b) weights=Qwen-7B ;;
    esac
    CUDA_VISIBLE_DEVICES="$gpu" python "$src/baseline.py" \
        --model "$run/models/$weights" --data-dir "$run/data" \
        --out-dir "$run/grid/${model}_base"
done
python "$src/grid_worker.py" "$run" "$run/data" "$gpu" smol3b qwen7b
python "$src/audit_selection.py" "$run/grid" "$run/data"
python "$src/grid_report.py" "$run/grid" "$run/data" "$run/summary" smol3b qwen7b
python "$src/first_answer.py" "$run/data" "$run/grid" "$run/summary/first_answer.json"
```

For parallel execution, run one worker per allocated GPU sharing the same
run directory. Run the audit and report after the workers finish. A worker
launches `train.py --with-val --quick-step 0 --no-save-weights` for each
candidate, with microbatch 16 for SmolLM3 and microbatch 4 plus `--offload`
for Qwen-7B. It schedules extensions from Seen and Val alone. Inspect
`grid/*.FAILED` and the associated log on interruption. A claimed job
is never silently restarted. Preserve the claim and incomplete files in
a separate archive before retrying a confirmed failed job.

Use `python "$src/lr_select.py" "$run/grid" smol3b adamw` for an individual
decision. Check `final` for both optimizers in each model's `*_lr.json`.
Only a resolved pair produces `*_selected.json`. The local audit rechecks
the 256 Seen and 512 Val strings per candidate before comparing the selected
pairs. The optional first-answer diagnostic was designed after inspecting
the base generations. It uses the first line only, counts missing answers
as incorrect and does not affect selection or the standard scores.

## Six additional bases

The [expanded search](AMENDMENT_EXPAND_20261216.md) adds five initial
rates per optimizer, step zero and a fixed-rate replication at rotation 2
with a second training order. Use the same shell settings and audited data.

```bash
extra=(smol135m smol360m qwen1p8b tiny1p1b olmo1b smol1p7b)
for model in "${extra[@]}"; do
    python "$src/prepare.py" "$run/models" "$model" --curl
done
python "$src/qwen7.py" "$run/models/Qwen-1_8B"
python "$src/expand_worker.py" "$run" "$run/data" "$gpu" "${extra[@]}"
python "$src/report_all.py" "$run/grid" "$run/data" "$run/summary"
```

Use one worker per allocated GPU. Each worker admits jobs only on idle
devices and stops taking new jobs after 24 hours by default. A shared
host record keeps each model on one host, including its baseline and
replication. The first sweep uses `grid`. The fixed-rate replication uses
`replicate` with the same cell names, rotation 2 and seed 20261021.
Inspect both for failed jobs. The report also runs offline on a copy of
these directories with just the original four probe files as its second
argument. It writes `scan.json` with every number and a summary table
`SCAN.md` in Chinese, and works on partial results.
It recomputes validation and eligibility before reading the chosen pair.
The descriptive split by direction follows the three-point criterion.
The paper's interaction on log odds and the raw Rebind gap use a common
set of 10,000 paired family draws. The older per-pair files and summaries
under the `probes` key retain the 2,000-draw intervals for comparison.

## Two Muon sources

The [Muon amendment](AMENDMENT_MUON_20261216.md) applies the expanded
protocol to two other sources. See [the source audit](../../analysis/open_weight_vartrace_reading_20261217/SOURCES.md).
Set `gpu` to the physical index of an allocated GPU as above.

```bash
muon_sources=(osp1p4b little1p3b)
for model in "${muon_sources[@]}"; do
    python "$src/prepare.py" "$run/models" "$model" --curl
done
python "$src/expand_worker.py" "$run" "$run/data" "$gpu" "${muon_sources[@]}"
python "$src/report_all.py" "$run/grid" "$run/data" "$run/summary"
python "$src/plot_scan.py" "$run/summary"
```

The last command requires Matplotlib. For repeated models, the report
also calculates two-way bootstrap intervals across families and training
blocks. With two blocks, uncertainty in the block dimension is poorly
determined. The group label describes the pretraining of the transformer
matrices. Both fine-tunes start from that exact source revision.

## Second block for the two initial releases

The [later follow-up](AMENDMENT_REPEAT_20261217.md) schedules the
original two bases for the same fixed-rate repeat. Run this on an
available GPU of the same type as their baseline. For these two models
the worker only launches repeats. The original grid worker handles
all k0 candidates and any extra learning rates.

```bash
python "$src/expand_worker.py" "$run" "$run/data" "$gpu" qwen7b smol3b
python "$src/report_all.py" "$run/grid" "$run/data" "$run/summary"
python "$src/plot_scan.py" "$run/summary"
```

For unattended reporting on Linux use
`python "$src/finish_report.py" "$run" "$run/data" "$run/overnight" --hours 10`
alongside the workers. It polls every five minutes, refreshes after
completed runs, and writes a status file with SHA256 checksums and
any failure flags. A partial result preserves unresolved cases.

## OLMo 3 7B and LittleLearner 5B

The [two-model extension](AMENDMENT_RECENT_20261217.md) adds an OLMo 3
base pretrained with SkipStepAdamW and a LittleLearner base pretrained
with Muon. The [capacity check](MEMORY_20261217.md) set their training
microbatches to 8 and 2, respectively. Use H200 NVL for the commands
below. The [device record](AMENDMENT_DEVICES_20261217.md) documents
the original LittleLearner search across H100 NVL and H200 NVL, including
the early computation of some candidates and the fixed-rate repeat.
The public worker runs the same selection rule sequentially on one host.

```bash
recent=(olmo3p7b little5b)
for model in "${recent[@]}"; do
    python "$src/prepare.py" "$run/models" "$model" --curl
done
python "$src/expand_worker.py" "$run" "$run/data" "$gpu" "${recent[@]}"
python "$src/report_all.py" "$run/grid" "$run/data" "$run/summary"
python "$src/plot_scan.py" "$run/summary"
```

## Rerun the selected configurations

Use a fresh run directory with the audited data from the setup above.
`selected.py commands` prints four Linux commands for each requested
model, covering both optimizers and blocks. It checks the revision and
the selected cells in both blocks against the published scan. To keep
the final FP32 state dicts, use `--save-weights`. This removes
`--no-save-weights` from the trainer commands. With `--quick-step 0`
the trainer writes just `weights0682.pt` in each output directory.
These are weights from a new run. GPU kernels can produce different
results from the published runs.

```bash
scan=analysis/open_weight_vartrace_12_reading_20261217/scan.json
models=(olmo3p7b little5b)
for model in "${models[@]}"; do
    python "$src/prepare.py" "$run/models" "$model" --curl
done
python "$src/selected.py" commands "$run" "$scan" "${models[@]}" --save-weights > "$run/selected.sh"
CUDA_VISIBLE_DEVICES="$gpu" bash -e "$run/selected.sh"
```

For all twelve, set `models=(smol135m smol360m smol1p7b smol3b olmo1b
tiny1p1b qwen1p8b qwen7b osp1p4b little1p3b olmo3p7b little5b)`
before preparing the weights. Omit `--save-weights` to reproduce the
original storage settings. If you completed the full learning-rate search,
skip this section and use `scan="$run/summary/scan.json"` and the desired
`models` array in the next section.

## Equal fit

The [measurement protocol](equalfit/PROTOCOL.md) and
[extension](AMENDMENT_DEVICES_20261217.md) specify the first crossing of
0.01 mean gold NLL on the most frequent Train tier. Each replay starts
from the base using the same 682-step learning-rate schedule. The two
states bracketing the crossing are decoded on Seen and Rebind. Interpolation
uses log NLL. A model contributes a two-block estimate only after all four
trajectories cross.

After training the selected pairs, use the same `run`, `scan` and `models`.
The planner checks the local training configuration, source hashes, base
revision and probe files. It writes a new plan and a copy of the training
code under `$run/equalfit`. Keep Python assertions enabled. The following
commands run the replays sequentially on a single allocated H200.

```bash
fit="$run/equalfit"
python "$src/selected.py" plan "$run" "$scan" "${models[@]}" > "$run/jobs.txt"
while read -r job; do
    mkdir -p "$fit/runs/$job"
    CUDA_VISIBLE_DEVICES="$gpu" python "$src/equalfit/run.py" "$run" "$fit" "$run/data" "$job"
done < "$run/jobs.txt"
python "$src/equalfit/analyze.py" "$fit" "$fit/report"
VARTRACE_PROBES="$run/data" python "$src/equalfit/test_analyze.py"
```

The original LittleLearner 5B k2 replays used an H100 NVL for both arms.
To match that choice, select an H100 NVL for `little5b_k2_adamw` and
`little5b_k2_muon`. The public runner accepts a single BF16-capable GPU
with enough memory. The archive contains the original device checks in
`equalfit/run.py` and `recent/fit/run.py`. The twelve-model reading also
explains how to verify the archived results on CPU.

## Fixed-rate pilot only

These earlier commands omit Val. The original Qwen-7B pilot was stopped
after the early check. Use the grid worker above for the full experiment.

```bash
for model in smol3b qwen7b; do
    case "$model" in
      smol3b) weights=SmolLM3-3B-Base; opts=(--microbatch 16) ;;
      qwen7b) weights=Qwen-7B; opts=(--microbatch 4 --offload) ;;
    esac
    for arm in adamw muon; do
        lr=3e-5
        if [[ $arm == muon ]]; then lr=3e-4; fi
        python "$src/train.py" --model "$run/models/$weights" --data-dir "$run/data" \
            --out-dir "$run/${model}_$arm" --optimizer "$arm" --lr "$lr" \
            "${opts[@]}" --no-save-weights
    done
    for step in 64 682; do
        python "$src/rescore.py" "$run/data" "$run" "$model" --step "$step"
        python "$src/compare.py" "$run" "$model" --step "$step" \
            --output "$run/${model}_$step.json"
    done
done
```

## Audit and interpretation

- The original schedule is fixed before batching. Length sorting is confined
  to the same 64 examples in each update. Only supervised positions enter the
  output projection and each example contributes its mean target loss,
  including EOS. Right padding cannot affect earlier causal predictions.
- For first-generation Qwen-7B, the adapter splits Q, K and V along rows,
  maps w2 to the SiLU gate and w1 to the up projection, and loads all
  7,721,324,544 parameters. It uses the Transformers Qwen2 implementation
  only as the short-context computation graph. The original Qwen checkpoint
  provides every weight. Its inference-only context extensions are inactive
  at these lengths. The independent CPU check compares next-token logits
  to a reference using fused QKV weights. The optimizer parity test checks
  five steps of both methods with and without state transfers on small
  tensors before the 7B run.
- The optimizer groups use the seven projections per layer in the original
  trainer. Bias vectors, norms, embeddings and the LM head use auxiliary
  AdamW. Training uses BF16 autocast, FP32 parameters and optimizer states,
  SDPA and fused AdamW. Muon uses the repository's FP32 Newton–Schulz
  implementation with TF32 enabled. The same autocast setting is used
  for greedy generation. These settings differ from the paper's FP32
  evaluation. GPU kernels are not deterministic.
- Each arm stores its input audit, model and code hashes, environment,
  training trace and per-item generations. The pilot omits weight files
  to limit shared storage. The comparison checks paired IDs, gold answers,
  token consumption and scores. The 2,000 paired bootstrap draws resample
  families within one block. A further replication would need independent
  training blocks to measure seed and scheduling variation.
