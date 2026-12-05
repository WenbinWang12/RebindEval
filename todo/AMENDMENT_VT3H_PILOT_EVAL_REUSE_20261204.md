# Amendment: reuse the pilot's evaluations for the two shared 300M cells (2026-12-04)

Applies to `reports/RR_VT3H_20261203/main_300m_A` (campaign sha256 `d206a205…`, unchanged).
No registered file of either campaign is modified.

## What happened

The 300M source-A grid stopped on 2026-12-03 18:06 CST at
`rrvt3h-300m-w0-anchor_unc-A-adamw-lr1e-4`: the evaluate stage raised
`FileNotFoundError: …/weights-0020.pt`. Its Muon twin never got a worker directory.

Both cells are the pilot pair. The pilot and the main grid share `run_root`, so the main grid
intended to reuse their training. That intent works for the training stage — but not for the
evaluation stage: the pilot scored all ten eval steps with `--delete-weights`, and `vt2_eval`
unlinks each per-step weight file once that step is scored. By the time the main grid reached the
cells, the weights the evaluation needs were gone; only `checkpoint-0682/-best/-final` remain. A
relaunch would hit the same error, because the driver rebuilds its queue from every claimed cell
whose STATUS is not complete.

## Evidence checked before deciding (read-only)

* The pilot's evaluation for both cells is complete: `step0020 … step0682`, 10/10, `status: pass`,
  and every `weights_sha256` equals the `weights_index.json` receipt for the same step (10/10 both
  cells). All 214 evaluation files still match their own recorded sha256.
* Pilot and main agree on `code_files`, `evaluator`, `trainer_protocol`, `lrs`, `run_root` and the
  w0/anchor_unc data files. The two cells differ between the campaigns only in `export`.
* `vt3_analyze.py` reads `eval_root/<cell>/stepNNNN/{COMPLETE.json, <probe>.jsonl}` and checks no
  campaign hash; `prune_archived_checkpoints.py` requires each step's passing receipt and the
  `S/<cell>/COMPLETE.json` selection receipt.

## Decision

Reuse the pilot's scored steps as main's evaluation of those two cells. Do not retrain.

Reasons: the measurements are of the identical weights (sha256-matched at every step) by the
identical evaluator; retraining would not restore the registered model but substitute another draw
from the same recipe — exactly the substitution the reuse path exists to avoid — and would replace
the models the pilot gate was read on. The design file's `full_grid_after_the_pilot` says "compile
and run the full grid at this setting, unchanged", and the grid includes this cell pair.

## Procedure

`todo/runtime/reuse_pilot_evaluations_20261204.py` (copy on the A100, `--dry-run` first):

1. Re-verifies the sha256 matches above and refuses on any difference.
2. Symlinks `main_300m_A/evaluations/<cell>/stepNNNN` to the pilot's step directories, and
   `main_300m_A/S/<cell>` to the pilot's selection receipt.
3. Writes `workers/<cell>/REUSED_FROM_PILOT.json` (pilot campaign path and sha256, per-step weight
   hashes, amendment name) and `workers/<cell>/STATUS.json` with `status: complete`, attempt 2,
   the failed attempt 1 preserved for the AdamW cell, and the evaluate stage marked
   `reused_evaluations_from` rather than a fabricated return code.

The main grid then resumes through `run_vt3h_full.sh --read mean --scales "300m"`: the ten
unaffected cells run normally, and source M's 24 cells follow.

## Open consequence

The linked `stepNNNN/COMPLETE.json` files carry the pilot campaign's sha256 (`33cae9c3…`), not
main's. That is recorded here and in `REUSED_FROM_PILOT.json`; nothing rewrites them.

## Addendum, 2026-12-06

The same decision was extended to source M's pilot pair (`main_300m_M`, campaign sha256
`a1b7870a…`) in `AMENDMENT_VT3H_PILOT_EVAL_REUSE_M_20261206.md`. The tool's receipts name this
file for both sources; for source M the 12-06 file is the record.
