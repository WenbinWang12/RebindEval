# Direct transfer to GSM8K on eight H100s

Run this study from the repository root on the `experiment/gsm8k-5pass` branch. It measures how AdamW and Muon checkpoints trained on **other tasks** answer the 1,319 official GSM8K test questions. The evaluation reads only GSM8K `test.jsonl`. There are no demonstrations, GSM8K gradient updates, learning rate searches or test-based checkpoint choices. This measures cross-task transfer. There is no controlled name–role intervention in this experiment.

## Run the three studies together

Use a fresh Linux checkout and a new writable output directory outside it. Allow approximately 220 GB of free disk space for the default study, including 122.4 GB of public weights, the SmolLM3 base, four FP32 replays, generation records and scratch space. Use a shared path with working advisory locks for multiple nodes. The four replays can run concurrently, each with one H100 80 GB and at least 64 GiB of host RAM. A compatible Python 3.10 environment with CUDA-enabled PyTorch 2.5.1 and the following packages reproduces the training environment.

```bash
set -euo pipefail
export RUN="$HOME/runs/rebindeval_gsm8k_transfer"
export SRC="$PWD/tools/math_cot_5pass"
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m pip install 'transformers==4.57.3' 'tokenizers==0.22.1' 'huggingface-hub==0.36.2' 'numpy<2' safetensors
python -m unittest discover -s "$SRC" -p 'test_transfer*.py'
python "$SRC/transfer.py" plan
python "$SRC/transfer.py" prepare "$RUN" --workers 4
```

Preparation runs once, on a CPU node with internet access. The launcher verifies the official [GSM8K test file](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data), generates and audits VarTrace schedules locally, checks [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) and downloads the selected subfolders from the [pinned inventory](transfer_sources.json). Running the same preparation command again reuses verified files. A new protocol or code revision requires a new directory.

Inside a **single node allocation with exactly eight visible H100s**, keep the scheduler's device mask. Run in a persistent job, with the same checkout, environment and paths as preparation.

```bash
python -u "$SRC/transfer.py" run "$RUN" --gpus 8
```

For GPUs distributed across multiple nodes, use one visible GPU per process. For example, inside a suitable Slurm allocation use the following commands in place of the single-node launcher.

```bash
srun --ntasks=8 --gpus-per-task=1 python -u "$SRC/transfer.py" worker "$RUN"
python "$SRC/transfer.py" report "$RUN"
```

Only use allocated GPUs. The worker takes a filesystem lock per checkpoint and runs one job at a time. It schedules the four replays first. Each replay trains on VarTrace and then immediately samples GSM8K from the final frozen weights. All other jobs load existing models directly. The single-node launcher checks worker exit codes and runs the report automatically.

## Fixed comparisons

| Training before GSM8K evaluation | Checkpoints in the default run | Comparisons |
|:--|--:|:--|
| SmolLM3-3B after VarTrace | 4 replays | Two paired training blocks, k0 and k2 |
| [VarTrace](https://huggingface.co/WUrbane/vartrace-multipass-1.2b) | 16 released | 130M, 300M, 520M and 1.2B, each with both pretraining sources and both fine-tuning optimizers |
| [iGSM](https://huggingface.co/WUrbane/igsm-finetune-1.2b) | 12 released | 300M, 520M and 1.2B with the same two-by-two design |
| Unmodified pretrained weights | 9 controls | SmolLM3 and eight OptimizerStudy sources, each evaluated once |

The default run evaluates **41 distinct model states and 432,632 completions**. Each pair shares a starting checkpoint. The published VarTrace and iGSM comparisons use one pass, 682 updates. The available 130M iGSM optimizer-arm ablations lack a full matched AdamW/Muon pair. The two pretraining sources are fixed conditions and receive separate comparisons. They cannot stand in for independent seeds.

The [SmolLM3 campaign](../open_adamw_vt/README.md) saved logs and predictions only. Its four final weights must be recreated. The [replay](transfer_replay.py) uses the original code, revision, order, learning rate schedule and selected peaks of 1e-5 for AdamW and 3e-4 for Muon. These were the original **VarTrace** choices. Block k0 uses rotation 0 and seed 20261022. Block k2 uses rotation 2 and seed 20261021. The replay verifies 682 steps, 43,648 training events, supervised tokens, validation and test panel counts where applicable, and weight metadata. The replay weights are new runs and can differ numerically from the historical runs.

For an optional larger study add `--vt-passes 1 2 4 8` to both `plan` and `prepare` in a fresh directory. This adds 48 released VarTrace models. Allow at least 390 GB total space. Results stay separate by pass count.

## Sampling and scoring

- Use the same fixed [zero-shot prompt](transfer_eval.py) on all models. The prompt requests ordinary arithmetic and a final number. The source tasks use arithmetic modulo 23. No reference text enters generation. Pretraining exposure to GSM8K is unknown.
- Sample eight completions per question at temperature 0.7, top-p 0.95, no top-k filter, BF16, with a 512-token limit. Use the native tokenizer without automatic special tokens, left padding and an attention mask. Batch 16 questions by length with a fixed seed per batch. In a new run the preparation option `--batch-questions 8` can reduce memory use.
- Score only text before a subsequent problem heading. The primary parser accepts a final number after `####`, a labeled answer line, a boxed number or a standalone numeric final line. Report strict `####` and loose last-number scores separately. Missing parses count as incorrect. A generation that reaches the token cap without EOS is flagged as truncated and scored on the available text. Review parsing and truncation rates, especially for models trained on a different output format.
- For c correct samples out of n = 8 on one question, estimate pass@k by `1 − C(n−c,k)/C(n,k)` and average over questions. Report k = 1, 2, 4 and 8. Pass@1 is sampled accuracy. Pass@8 measures whether any sample succeeds, with no answer selector. Neither quantity estimates the previous greedy GSM8K fine-tuning accuracy.
- Report Muon minus AdamW in percentage points. Intervals use 10,000 paired question resamples conditional on the generated samples. The SmolLM3 pooled interval also resamples its two blocks, so uncertainty across training runs is poorly resolved. Intervals are pointwise. Treat differences across sizes, tasks and prompts as descriptive.

## Monitor, resume and deliver

```bash
python "$SRC/transfer.py" status "$RUN"
# After all jobs finish, audit again if needed.
python "$SRC/transfer.py" report "$RUN"
```

Inspect `logs/<job>.log`, `replay/<block>_<arm>/run.log` and `runs/<job>/chunks/`. A `STOP` file in the run directory blocks new claims and lets current jobs finish. For an interrupted evaluation, rerun the same launch after confirming the earlier processes have exited. The worker reuses complete jobs, verified replays and completed sampling batches. It checks question IDs, sample indices, gold answers and saved predictions. An interrupted VarTrace training job must be restarted from base weights. Preserve its incomplete replay directory elsewhere after confirming the job is inactive, then restart with the same protocol. Do not combine results across different protocols.

Check `DONE.json`, `report.md`, `report.json` and the eight per-study reports under `reports/`. Preserve `protocol.json`, all per-question samples and replay receipts on the cluster. Return the job IDs, run location, reports and any exceptions to the requester. Keep model files and experimental outputs out of Git.

After reviewing the direct transfer results, design the paired GSM8K evaluation separately. Keep numbers, relations, requested quantity and gold answer fixed. Check each substitution for grammatical and semantic validity. Establish which name–role assignments actually occurred in the relevant training history before calling a pair a rebinding test. Without that evidence, label it a name-swap robustness test. Freeze pair eligibility before inspecting model predictions on the modified items.
