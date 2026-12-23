# Dual-query GSM8K Rebind on eight H100s

Use [dual_aux.py](dual_aux.py) from a dedicated Linux checkout of `experiment/gsm8k-5pass` at the supplied commit. The auxiliary cluster runs the full experiment independently. Keep a single output directory for its workers, separate from other studies. The OSU idle-device watcher has a different entry point and remains restricted to its assigned machines.

## Prepare on CPU

Use a writable path outside Git that will also be mounted on the compute node. Allow at least 40 GiB free for inputs, predictions, probes and logs. Each worker needs a full H100, four CPU cores and enough host memory for two FP32 model snapshots plus the training process. Plan for about 48–64 GiB of host RAM per worker. Use Python 3.10 and CUDA-enabled PyTorch 2.5.1 in the same environment for preparation and training.

From the repository root, activate the environment and choose a fresh `RUN`. Keep the checkout and base model accessible at the same absolute paths throughout the job.

```bash
set -euo pipefail
export RUN="$HOME/runs/rebindeval_dual_v2_20261223"
export AUX="$PWD/tools/math_cot_5pass/dual_aux.py"
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m pip install 'transformers==4.57.3' 'tokenizers==0.22.1' 'huggingface-hub==0.36.2' numpy safetensors
mkdir -p "$RUN"
python -Bu "$AUX" prepare "$RUN" 2>&1 | tee "$RUN/prepare.log"
```

For offline preparation use the following command in place of the last line. Each option also works independently. Set `TRANSFER` to the earlier transfer run and `GSM_DATA` to a folder containing both official GSM8K files. The earlier transfer run may only have the test split. A previous five-pass training run has both files.

```bash
python -Bu "$AUX" prepare "$RUN" --model "$TRANSFER/sources/smol3b/base" \
  --data-dir "$GSM_DATA" 2>&1 | tee "$RUN/prepare.log"
```

Preparation verifies the [SmolLM3-3B-Base](transfer_replay.py) revision and file hashes, the official GSM8K inputs and the [dual-query archive](dual_inputs/candidate_manifest.json). It stages the frozen source files under `$RUN/tools`, restoring the original JSON line endings and the final line ending of the optimizer source. It checks every staged hash against the [protocol](dual_inputs/protocol.json). The expected SHA-256 of the staged `protocol.json` is `77775226d1e8d797be7e83b23de418a31c25076adde28f93b0b57f379bd9af8f`.

Confirm all 18 CPU tests pass without skips and look for `PREFLIGHT_OK` and `PREPARED`. These checks use real inputs, a real tokenizer, simulated training updates and eight concurrent simulated workers. Preparation never claims a GPU.

## Existing Gemini allocation with eight H100s and 256 GiB of RAM

The submission method is up to the cluster. An existing allocation may be used directly if the platform allows training in that session. A new scheduler job ID is optional in this case. If the allocation only permits development, keep the prepared directory and pass the launch command to an authorized operator. A background process cannot extend or change the allocation.

The RAM guidance above allows for two concurrent model snapshots per worker in the formal stage. Calibration skips these snapshots. The [Gemini launcher](dual_gemini.py) uses all eight allocated H100s for the first eight calibration trajectories in an empty queue. After they finish, it runs the remaining calibration, any boundary extensions and all 60 formal trajectories with at most four workers at once. This changes concurrency only. Actual host and device memory usage still needs to be checked on the node.

Use the original `RUN`, the original Python environment and this updated checkout. The prepared launcher, training sources, data hashes and learning-rate rule from `6f47685` remain unchanged. Skip preparation for an existing verified run. First make sure no other job or worker is using the directory. Confirm the session's time limit, CPU and memory limits, and exclusive access to the eight visible H100s. Keep the current GPU mask.

```bash
set -euo pipefail
export AUX="$PWD/tools/math_cot_5pass/dual_aux.py"
export GEMINI="$PWD/tools/math_cot_5pass/dual_gemini.py"
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -Bu "$GEMINI" "${RUN:?Set RUN to the already prepared directory}" --check
python -Bu "$GEMINI" "$RUN" --parallel 4 2>&1 | tee -a "$RUN/launch.log"
```

Run the second command in the platform's supported job or session manager. Keep it attached to the authorized allocation. Report its instance or job ID, launcher PID, absolute run path and expiration. Confirm distinct claims, active GPU processes and increasing step counts before reporting that training has started. Track peak host memory against the allocation's effective limit. For a planned shutdown, use the STOP procedure below early enough to finish current trajectories. A restart with completed work goes straight to the reduced worker count. A run with interrupted claims requires recovery first.

Use only one launcher on a given run. The standard launcher below is for a separate allocation with room for eight simultaneous formal trajectories.

## Standard eight-worker launch

Submit through the local scheduler with eight identical full H100s visible on one node. Export the paths and thread settings from preparation inside the job, activate the same environment and keep the scheduler's GPU mask. Run this once per allocation.

```bash
set -euo pipefail
python -Bu "$AUX" run "$RUN" --gpus 8 2>&1 | tee -a "$RUN/launch.log"
```

The launcher starts one independent trajectory per visible device. It preserves the order and identities in `CUDA_VISIBLE_DEVICES`. For a distributed allocation with a shared filesystem supporting atomic directory creation, use eight single-GPU tasks instead. On Slurm the equivalent command inside the allocation is `srun --ntasks=8 --gpus-per-task=1 --kill-on-bad-exit=1 python -Bu "$AUX" worker "$RUN"`. Each task must see exactly one H100 of the same type. Use only one launch method.

## Monitor and recover

```bash
python -B "$AUX" status "$RUN"
tail -n 1 "$RUN"/runs/*/metrics.jsonl
# Once the final report exists
python -B "$AUX" verify "$RUN"
```

The status command prints the step count of each unfinished run. A worker can be inside training or evaluation for longer than the heartbeat display window. Confirm progress with the scheduler, `nvidia-smi`, `runs/*/claim.json`, `runs/*/run.log` and advancing `metrics.jsonl` steps. A job ID alone only confirms submission. Workers can wait for the last rates to be selected or for the final report.

Creating `$RUN/STOP` blocks new claims and lets active trajectories finish. `PAUSE` signals a problem. Inspect the logs, `FAILED.json`, `queue_error.json` and `report_error.json` if present. After a preemption, first confirm all previous jobs and processes have exited. Preserve incomplete run folders outside `runs/` before relaunching. Investigate stale `.frequency.lock` or `reporting.json` before moving either. Clear a stop or pause marker only after resolving its cause. Restart the same launch with the same prepared directory. Completed runs are reused. An interrupted trajectory restarts from the base model. Keep the original protocol and microbatch even on OOM.

## Fixed study and deliverables

- Each of natural language and equations has a separate AdamW and Muon calibration. Start with three learning rates per combination. Only mean training loss across updates 491–500 selects the winner, with ties going to the lower learning rate. Extend only a winning edge. Exhausting the grid pauses the study. Neither validation nor test outcomes select rates.
- The 60 formal runs cross two formats, two optimizers, three seeds and five exposure conditions. Four rotations assign 1,280, 64, 16 or 4 training pairs per family. The uniform control uses 341 pairs per family. Each run uses 500 updates with batch 64, microbatch 4 and evaluation batch 32. Training order and numerical facts match across formats.
- Each evaluation contains 2,048 paired-panel queries and 1,319 official test questions. The primary step-500 outcome requires both answers for a parent to be correct. Report the change from original to swapped names for Muon minus the same change for AdamW on the log-odds scale, including the paired 95% interval. Include both formats, their difference, tier results, new-name controls and uniform controls. Intervals depend on three training seeds.
- Secondary comparisons include step 500, common estimated training FLOPs, and the first observed training-probe NLL crossing of 0.01. Report interpolated estimates and the number of complete blocks. See [compute_budget.py](compute_budget.py) for accounting conventions.

Return the scheduler ID, run path, environment versions, errors if any, and the following small archive once verification passes. Keep raw predictions, logs and metrics on the cluster. The experiment saves no model checkpoints. Keep outputs and weights out of Git.

```bash
python -B "$AUX" verify "$RUN" &&
  tar -czf "$RUN/dual_summary.tgz" -C "$RUN" protocol.json selected.json DONE.json results.json results.md
```
