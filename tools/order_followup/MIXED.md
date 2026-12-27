# Experiment 4 · fixed and rotating names within a family

This follow-up asks whether a swap of two on-path names hurts more when
those names always held a single training role. The core contrast is within
one trained model. An optimizer interaction then compares the two penalties
from a common initialization. This is a new training intervention and needs
eight independent one-pass jobs.

## Design

* Start from the pinned 300M AdamW-pretrained base in
  `tools/math_cot_5pass/transfer_sources.json`. Cross AdamW and Muon
  fine-tuning with schedules `k0-o22`, `k2-o22` and two complementary
  assignments of the names to treatments. Verify all input hashes before
  training. No learning rate is selected using these probes.
* Reuse the E4F training functions and the Table 3 reassignment settings.
  The main rates are 0.0001 and 0.001 for AdamW and Muon, respectively.
  Both use auxiliary AdamW at 0.00003. Each job starts from the same base
  and processes all 43,648 scheduled events in 682 steps. The global
  batch is 64, microbatch 16, warmup 48, seed 20261022, gradient clip 1
  and weight decay 0. Training uses FP32 with TF32 matmuls and SDPA.
  Greedy generation uses eager FP32 with TF32 off.
* For n slots in a family, reserve n fixed and n rotating names. Each name
  occurs in exactly half of the family's premise lists. The fixed names
  each use one slot and the rotating names each split their exposures
  equally across two adjacent slots. Name pools are disjoint across families.
  The split construction in `probes.py` has four unique maps among eight
  indices. The original schedule gives unequal frequencies to the indices
  in some families. To remove that confound, hash-sort the scheduled row IDs
  within each family and repetition count and cycle through the four maps.
  Keep event order, repetitions, arithmetic, graph and premise order fixed.
  The mirror exchanges fixed and rotating name lists and flips the parity
  of the assigned training map.
* For all 256 G1 parents, pick two query-path slots that can exchange
  both kinds of names without either receiving a previously held role.
  Evaluate a Seen map and a two-name swap for each kind, at **the same
  two slots**. For each parent the mirror presents exactly the same four
  prompts and targets, with treatment status reversed. No evaluation
  parent appears in training. This yields 1,024 matched rows per job.
  The `diagnostic` panel has 1,504 additional rows from `split_probes`,
  including replacements by rotating names absent from the current map
  and a full reassignment. Its coverage varies and it is descriptive only.

## Estimands

For each outcome calculate swap minus Seen in percentage points, then
fixed minus rotating, then Muon minus AdamW. The primary entry is
`contrasts["all/muon_minus_adamw/fixed_minus_rotating"]["valid"]` in
`mixed/summary.json`. A negative value means Muon incurs a larger extra
validity penalty for moving fixed names. For `first_early` a positive
interaction means more first false lines written before all their operands
are available. Check `first_ready`, `first_unknown`, and `empty` alongside
`in_order`, which counts an empty trace as vacuously in dependency order.
Report both directions even when they disagree.

Average paired parents within each family, then average mirrors and both
fixed schedules equally. The 20,000 family bootstrap draws (seed 20261227)
preserve all pairings, and give conditional percentile intervals. The
second analysis `both_always_path` drops vt03, the only family where a
selected rotating name can also occupy a distractor slot in training.
Equal counts refer to presence in the premise lists. Multiplicity of
references in the computations and subword counts can still differ.
The role intervention also changes the training context of other names.
This experiment does not isolate internal storage or establish mediation.

## Running

Run from the repository root on Linux with Python 3.10+, NumPy, PyTorch
with CUDA, Transformers, safetensors and huggingface_hub. The local CPU
tests use a miniature Llama if PyTorch and Transformers are present.
Use one process per allocated, idle GPU and a persistent shared output
directory. Allow roughly 20 GB for base cache and retained model weights.
The first invocation generates VarTrace under `$OUT/vt` if absent. A
verified copy of the v1 data may also be placed there.

```bash
set -e
export OUT="$PWD/runs/order_mixed"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest tools.order_followup.test_mixed
python -m tools.order_followup.mixed prepare --root "$OUT"

# Example only, assuming a scheduler-provided single visible GPU.
python -m tools.order_followup.mixed worker --root "$OUT" --smoke
python -m tools.order_followup.mixed worker --root "$OUT"
python -m tools.order_followup.mixed report --root "$OUT"
```

Smoke runs take one update per optimizer and score ten rows each. They are
isolated under `mixed/smoke`. For parallel jobs, run the worker command
without `--smoke` on each assigned device with a single GPU UUID visible
per process. A shared advisory lock prevents duplicate claims. Workers
skip completed packets, reuse verified trained weights after interruptions
in scoring and restart incomplete training from the original base. Use
`--job k0-o22-m0-adamw` to run one cell. Run the report only after
all workers finish. It rejects missing or inconsistent packets.

Keep weights and local logs on the server. To reproduce the summary,
retain `mixed/plan.json` and the eight `mixed/runs/*/scored.json.gz`
files alongside the matching v1 inputs. The summary also records each
training configuration, realized target token count and final minibatch
loss. Keep these new results separate from original VarTrace v1 cells.
