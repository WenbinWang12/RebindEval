# Five passes over GSM8K

For the **paired dual-query GSM8K Rebind experiment**, follow the [eight-H100 launch guide](DUAL.md). It covers train-loss calibration, rotated exposures, uniform controls and matched compute.

For the **direct GSM8K pass@k evaluation of VarTrace and iGSM checkpoints**, use the [eight-GPU transfer guide](TRANSFER.md). It includes the SmolLM3 replay and both released checkpoint series.

The experiments below compare AdamW and Muon during full GSM8K fine-tuning of **SmolLM3-3B-Base**. All outputs stay in a separate working directory.

## Prepare one independent run per cluster

Start in the repository root on Linux. Use one shared, writable filesystem per cluster with atomic directory creation. Keep the checkout fixed for the duration of a run. Use a fresh directory for each independent replication. Avoid an output directory inside a public checkout.

The reference environment uses Python 3.10, PyTorch 2.5.1 with CUDA 12.1, Transformers 4.57.3 and tokenizers 0.22.1. Install a CUDA-enabled PyTorch suitable for the cluster in a dedicated environment. The verification commands below can run on a CPU with internet access. The model is pinned in [sources.py](../open_adamw_vt/sources.py). An existing verified model folder with REVISION and files.json works too.

```bash
set -euo pipefail
export RUN="$HOME/runs/gsm8k_5pass"
export SRC="$PWD/tools/math_cot_5pass"
export MODEL="$RUN/models/SmolLM3-3B-Base"
mkdir -p "$RUN"
python -m pip install 'transformers==4.57.3' 'tokenizers==0.22.1' 'huggingface-hub==0.36.2' 'numpy<2' safetensors
python tools/open_adamw_vt/prepare.py "$RUN/models" smol3b --curl
python tools/open_adamw_vt/prepare.py "$RUN/models" smol3b --verify-only
python "$SRC/mathdata.py" "$RUN/data" "$MODEL"
python "$SRC/prepare_split.py" "$RUN/data" "$MODEL"
```

The first data command downloads [GSM8K main](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) if needed, verifies the raw files and checks token counts. The second independently reconstructs all 7,473 training-file assignments and checks [the CSV](gsm8k_split.csv). For offline nodes, transfer the verified model and both JSONL files to the cluster before launching. The shared directory must contain `data/train.jsonl` and `data/test.jsonl`.

## Launch

Each worker trains on a single BF16-capable GPU. Prefer 80 GB or more GPU memory, 4 CPU cores and 64–96 GiB host RAM per worker. The step-20 branch snapshot stays in host RAM. Disk outputs include per-question generation records, metrics and configurations. The runner does not retain model weights.

**Scheduler allocations.** Give each worker exactly one visible GPU. Keep the scheduler's device mask. The following command runs inside one allocation and can complete the whole experiment alone. For parallel execution start several independent one-GPU workers using the same checkout, environment and RUN. Prefer one GPU model for the entire cluster. Use the local account, partition and wall-time settings. Up to eight workers can share the initial grid. The first two workers run the smoke checks, and others wait at that stage.

```bash
python -u "$SRC/worker.py" "$RUN" --model "$MODEL"
```

For example, in a Slurm batch script after loading the environment and exporting the three paths above, use `srun --ntasks=1 --gpus-per-task=1 python -u "$SRC/worker.py" "$RUN" --model "$MODEL"`. Allocate one GPU per batch job. Multiple jobs can run that same command. Workers create a temporary `.coord.lock` directory to serialize job claims. If an interruption leaves a stale directory, check the recorded owner and archive the directory only after confirming that owner is gone. Keep enough wall time to finish at least one full training and evaluation path.

**Shared machines without a scheduler.** Only on explicitly permitted physical GPUs, use one persistent process per card. For example, on physical GPU 4 use the following command from a detached terminal.

```bash
python -u "$SRC/worker.py" "$RUN" --model "$MODEL" --idle-gpu 4
```

This mode checks GPU utilization, memory and running compute processes for at least 60 seconds. It takes the local project lock, rechecks idleness and selects by UUID before starting a job. It leaves active jobs alone. It is unsuitable for managed allocations.

## Queue and checks

```bash
python "$SRC/worker.py" "$RUN" --status
# After all five pairs finish, regenerate the automatic report if needed.
python "$SRC/report.py" "$RUN"
```

- Two short smoke runs check the code paths using development examples. Each optimizer then gets four full five-pass training runs on the same data order. Rank learning rates by the **lowest arithmetic mean of the logged training loss over steps 491–500**. These ten batches contain the same 640 training questions across candidates. Break exact ties by smaller learning rate. The validation and test sets have no role in learning rate selection, including decisions to expand the grid. The training probe NLL is a separate diagnostic.
- An interior minimum ends the search for that optimizer immediately. If a minimum is at either edge, evaluate the next rate in that direction and repeat for that optimizer. Start the formal pairs only when both winning rates have a measured lower and higher neighbor. Each side allows four additional steps on the logarithmic grid in `protocol.json`. If a minimum still falls on an edge, the worker pauses with status `unresolved`. Use a new run for a wider grid.
- Training order uses seed 20261222 for tuning. The five formal pairs use seeds 20261223 through 20261227, rotating the first group from A to E. The two formal arms of each pair use the same GPU type. The queue records the code hashes, grid and seeds in `protocol.json`, the training scores in `search.json` and the frozen rates in `selected.json`. A run created under the earlier development-based selection rule must stay in a separate directory.
- Each claim creates `runs/<job>/claim.json`. Check `run.log`, `config.json`, `metrics.jsonl` and `COMPLETE.json` in that folder. A failed training process writes `FAILED.json` and pauses new claims. A killed worker may leave an incomplete claim. Verify that both worker and child have exited before archiving that job directory outside `runs/`. Diagnose the log, clear `PAUSE` after resolving the issue and restart missing workers on the unchanged protocol. A failed cell restarts from its base weights.
- `touch "$RUN/STOP"` prevents new claims and lets active cells finish. Check for `DONE.json`, `report.md` and `report.json` for a completed run. The automatic report checks five pairs, matching schedules, all 1,319 test IDs and gold answers, point estimates and 10,000 paired bootstrap draws. For independent clusters use the first fully audited run in its entirety. Do not combine rates or seeds across clusters.

## Study design

Use 6,400 training problems in five groups of 1,280, 1,073 development problems and the official 1,319 test problems. The base prompt is `Question: {question}\nAnswer:\n`. Supervise the natural-language reference solution with calculator annotations removed, the final `####` answer and EOS. Weight each question equally. Score greedy completions of up to 512 tokens by the normalized final number after the last `####`. Count parse failures as errors and report loose scoring and truncation separately.

The seven hidden projection matrices in each layer use the optimizer under study. Other parameters use AdamW at a peak learning rate of 3e-5. The training batch is 64 problems, with ten warmup steps and a cosine schedule to 10% over 500 updates. Use the project's existing [optimizer definitions](../open_adamw_vt/train.py).

| Optimizer | Initial peak learning rates |
|:--|:--|
| AdamW | 1e-6, 3e-6, 1e-5, 3e-5 |
| Muon | 3e-5, 1e-4, 3e-4, 1e-3 |

| Path | Steps 1–20 | 21–40 | 41–60 | 61–80 | 81–100 | 101–500 |
|:--|:--|:--|:--|:--|:--|:--|
| Main, first group A | A | B | C | D | E | Four shuffled passes over all 6,400 |
| Repeated subset | Shared A | A | A | A | A | End |

The branch restores the same weights, optimizer states, step and random state. Across rotations the supervised token budget of the two 100-step paths differs by less than 0.023%. Each formal cell takes 580 updates including both paths.

The primary contrast D measures the pass-5 minus pass-1 change in test accuracy under Muon minus the corresponding change under AdamW. Check the absolute changes and training NLL before interpreting a negative D as overfitting. The secondary contrast R compares the two optimizers' repeat-minus-fresh gaps at step 100. Compare repeat accuracy to step 20 as well, since an opportunity cost from fewer new questions can also produce a negative R. The short branch assesses the effect of repetition under the initial part of this schedule. It does not establish what would happen with 32,000 distinct questions.

## Follow-up at matched training loss and compute

Use a fresh directory with the same verified data and model. The replay fixes the learning rates selected by the training-loss rule above at 3e-5 for AdamW and 3e-4 for Muon. Each of the five pairs reuses the original order, 500-step schedule and microbatch size 8. The replay only runs the main path. It scores all 1,319 test items at each required checkpoint. Temporary copies of the previous probe weights stay in CPU memory.

```bash
MATCHED="${RUN}_matched"
mkdir "$MATCHED"
cp -a "$RUN/data" "$MATCHED/"
# Launch one worker per allocated GPU. On shared hosts, use the idle option described above.
python -u "$SRC/matched_worker.py" "$MATCHED" --model "$MODEL"
python "$SRC/matched_worker.py" "$MATCHED" --status
```

- **Equal fit.** Measure mean per-question NLL on the same 640 training examples every ten steps, including initialization. At the first downward crossing of each target (0.3, 0.1, 0.03, 0.01, 0.003), score both endpoints and interpolate accuracy in log NLL. Exclude unreachable targets pairwise. An endpoint before step 100 can include unseen probe questions.
- **Equal compute.** Use the cumulative AdamW costs at 100, 200, 300, 400 and 500 updates within each pair. Compare measured accuracy at the last update within each cap and separately interpolate between adjacent updates in cumulative FLOPs. Keep the original LR schedule at every point. These comparisons describe progress along a fixed trajectory. They do not measure performance after tuning each optimizer for a shorter horizon.
- [Training FLOPs](compute_budget.py) count a multiply-add as two operations, include padded model matrix products, causal attention, supervised output positions and optimizer arithmetic including five Newton–Schulz iterations, and exclude evaluation. This analytical estimate omits model elementwise operations, kernel overhead and memory traffic. The same-step table holds model-only compute and examples fixed.

The last worker runs [matched_report.py](matched_report.py) and writes `report.md`, `report.json` and `DONE.json`. The report retains the measured endpoints and budget residuals and uses 10,000 paired seed and question bootstrap draws. The intervals condition on the selected crossings.

## Table 1 pretrained bases

`table1_worker.py` runs the five-pass main trajectory for all eight pinned bases listed under `bases` in `transfer_sources.json`. Pass 0 uses the original pinned weights. Each fine-tuning arm retains the remaining pass checkpoints and the extra checkpoints needed to bracket the AdamW cumulative FLOP caps. Evaluation of the frozen states runs separately and writes question-level outputs for train, train probe, dev and test.

Prepare a persistent run directory with `model_manifest.json` containing one verification receipt per base and `data/train.jsonl` and `data/test.jsonl` matching `mathdata.py`. Store the pinned [VarTrace center-value design](https://github.com/WenbinWang12/RebindEval/blob/07d4e451006b5dd79606e907768fcee5753af8f2/designs_4scale/DESIGN_VT3_4SCALE.json) as `logs/DESIGN_VT3_4SCALE.json`. Keep the same frozen checkout and run directory when resuming. The controller uses the eight H100 UUIDs in the cluster's `NVIDIA_VISIBLE_DEVICES` allocation to dispatch one process per GPU.

```bash
REVISION=$(git rev-parse HEAD)
nohup setsid python -u tools/math_cot_5pass/table1_worker.py "$RUN" --revision "$REVISION" \
  </dev/null >"$RUN/logs/controller.log" 2>&1 &
```

The initial grid is each VarTrace center divided by 3, the center, and the center multiplied by 3. Calibration reads steps 491–500 of completed training-only runs and expands a winning boundary up to four times in that direction. Each base starts formal runs when both fine-tuning arms have locked rates. `calibration_results.json`, `selected.json`, `status.json` and `logs/gpu_jobs.jsonl` track the grid, locked rates, paired seeds and GPU assignments. Each failed command gets one automatic retry. A controller restart resumes from saved markers and preserves previous attempts. After diagnosing an exhausted job, archive the failed training directory or the evaluation failure marker and attempt counter before rerunning the controller. `STOP` lets active jobs finish and suspends new launches until that file is removed.

The controller writes `report.md` and `report.json` on completion. To audit or render a snapshot during the run, use `python tools/math_cot_5pass/table1_report.py "$RUN"`.
