# Amendment: reuse the pilot's evaluations for source M's two shared 300M cells (2026-12-06)

Applies to `reports/RR_VT3H_20261203/main_300m_M` (campaign sha256 `a1b7870a…`, unchanged).
Extends `AMENDMENT_VT3H_PILOT_EVAL_REUSE_20261204.md`, which took the same decision for
`main_300m_A`. No registered file of any campaign is modified.

## What happened

The 300M source-M grid stopped on 2026-12-05 08:26 CST at
`rrvt3h-300m-w0-anchor_unc-M-adamw-lr1e-5`, with 12 of 24 cells complete (the `_cov` regimes of
w0, w1 and w2). The evaluate stage raised `FileNotFoundError: …/weights-0020.pt` after 8.8 s; the
training stage had been reused (`reused_complete_training: true`). The driver stopped at 08:32 (it
fails closed), and the 520M wait chain refused at 08:33 on reading `failed`, as designed. GPUs 4–7
then sat idle until this amendment, about 19 hours.

The cause is the one recorded on 12-04 for source A. `w0-anchor_unc`, both optimizers, is the
pilot's own cell pair (`pilot_main_M`, campaign sha256 `d956947f…`). Pilot and main share
`run_root`; the pilot scored all ten steps with `--delete-weights`, so the per-step weights are
gone and only `checkpoint-0682/-best/-final` remain. A plain relaunch would fail the same way,
because `run_vt2.py` rebuilds its queue from every claimed cell whose STATUS is not complete.

The 12-04 amendment treated source A only. Source M's pair was already in the same state that
day, and nothing was done about it; that is why the grid stopped a second time. (This sentence is
the writer's own assessment of the earlier work, not a finding of the tools.)

## Evidence checked before deciding (read-only, 2026-12-06, about 03:09 CST)

* The pilot's evaluation of both cells is complete: `step0020 … step0682`, 10/10, `status: pass`,
  and every `weights_sha256` equals the `weights_index.json` receipt of the same step (10/10 in
  both cells). Both pilot selection receipts `S/<cell>/COMPLETE.json` read `pass`.
* `pilot_main_M` and `main_300m_M` agree on `code_files`, `evaluator`, `trainer_protocol`, `lrs`,
  `run_root` and `size`. All 14 data files the pilot lists are in main's list with the same
  sha256 (main lists 146; the others belong to other cells). The two cell records differ between
  the campaigns only in `export`.
* `main_300m_M/evaluations` and `main_300m_M/S` hold nothing for either cell. The Muon twin
  `rrvt3h-300m-w0-anchor_unc-M-muon-lr3e-4` has no worker directory; it was never started.
* `reuse_pilot_evaluations_20261204.py --dry-run` (unmodified, sha256 `fd92ccd3…`) verified both
  cells and wrote nothing.

## Decision

The same as on 12-04, under the same operator instruction ("pick the optimal plan and proceed";
the main results are what is needed, not the pilot's evaluation): the pilot's scored steps stand
as main's evaluation of these two cells. Nothing is retrained. The reasons are those of the 12-04
amendment and are not repeated here.

## Procedure

1. `reuse_pilot_evaluations_20261204.py --apply`, the unmodified tool, with
   `--main …/main_300m_M/CAMPAIGN.json --pilot …/pilot_main_M/CAMPAIGN.json`. It re-verifies the
   hashes above, symlinks `main_300m_M/evaluations/<cell>/stepNNNN` and `main_300m_M/S/<cell>` to
   the pilot, and writes `workers/<cell>/STATUS.json` (`complete`, attempt 2, the failed attempt 1
   preserved for the AdamW cell) and `workers/<cell>/REUSED_FROM_PILOT.json`.
   The tool's amendment name is a constant, so both receipts name the 12-04 file. This file is the
   one that covers source M; an addendum at the end of the 12-04 file points here.
2. The stopped driver log is kept as `main_300m_M/driver_a100.stopped_20261205T003233Z.log`.
3. Relaunch through the unmodified `run_vt3h_full.sh --read mean --scales "300m"` (sha256
   `e06251e4…`), which re-checks the pilot gate. That script drives source A before source M. A is
   complete, so its pass is a no-op, but `run_vt2.py` rewrites `started`, `finished` and `pid` in
   A's `RUN_STATE_a100.json` and the script truncates A's driver log. Both originals are copied
   first, to `main_300m_A/RUN_STATE_a100.before_resume_20261206.json` and
   `main_300m_A/driver_a100.before_resume_20261206.log`.
4. `_vt3h_wait_520m.sh` is armed again once source M reads `running`. It is the same script; it
   refused on 12-05 because source M read `failed`.

## Open consequence

As for source A: the linked `stepNNNN/COMPLETE.json` files carry the pilot campaign's sha256
(`d956947f…`), not main's. That is recorded here and in `REUSED_FROM_PILOT.json`; nothing rewrites
them.

## Executed, 2026-12-06 (recorded after the fact)

* This file was on the A100 volume (sha256 `0ada8336…` as first uploaded) before anything was
  changed; the paragraph you are reading and the corrected time in the evidence heading were added
  afterwards.
* `--apply` returned 0. Both cells read `complete`, attempt 2; the AdamW cell keeps its failed
  attempt 1 under `previous_attempts`. Ten step links per cell, all resolving; both selection
  receipts `pass`. `main_300m_M/CAMPAIGN.json` still hashes to `a1b7870a…`.
* Relaunched 03:10:45 CST, log `vt3h_full_300m_resume_M_20261206.log`: pilot gate `accept`
  (A 50.5, M 53.3), smoke passed, source A `complete` with nothing run, source M driving.
  At 03:11 CST source M read 14 complete, 2 training (`w0-perm_unc`, both optimizers), 8 not
  started; unit `w0-perm_unc` was claimed by the new driver.
* `_vt3h_wait_520m.sh` (sha256 `13602178…`) armed 03:11:05 CST; its first poll read
  `A=complete M=running`.
