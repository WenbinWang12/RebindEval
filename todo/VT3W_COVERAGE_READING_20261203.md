# VarTrace v3 coverage, six worlds at 130M: source A and source M are both read (M added 2026-12-04, see PROGRESS_20261204.md)

The 130M coverage top-up doubles the number of blocks from three worlds to six. Source **A** is
complete on both halves and read below with the registered estimator. Source **M** is at 16 of 24
and running when this section was written; its reading is in todo/PROGRESS_20261204.md.

## 1. Source A, six worlds — the registered reading

`merge_vt3_campaigns.py` joined the two halves into a view of 48 cells / 24 Muon-AdamW pairs:

| half | campaign | worlds | cells |
|---|---|---|---|
| original | `RR_4SCALE_20261121/VT3/130m/main_A` | 0, 1, 2 | 24 |
| top-up | `RR_VT3W_130M_20261203/main_130m_A` | 3, 4, 5 | 24 |

The merge refuses unless `study`, `task`, `size` and `evaluator` all agree, and all four do. It
writes a combined `CAMPAIGN.json` plus an `eval_root` of symlinks; nothing is copied and no
registered file is modified. The rate check matters here and passed: the two 130M sources carry
**different** learning rates by design (A: AdamW 1e-4 / Muon 1e-3; M: AdamW 3e-5 / Muon 3e-4), so
merging across sources would silently produce a reading that is not the protocol's. The merged view
is one source at one rate pair, `{'A/adamw': 1e-4, 'A/muon': 1e-3}`.

Read with the **unmodified** `vt3_analyze.py` (sha `caa92e51…`), which carries the pre-registered
`EQUIV = 0.29`, and `vt_rescore.py` from its own registered directory (sha `7019dec4…`) — the
outcome the design names, "G2 valid-derivation accuracy at the final step (`vt_rescore.score`, as in
v2)".

**Primary quantity I_P, G2 valid at the final step, log-odds:**

| sample | I_P | 95% CI | CI width | verdict |
|---|---:|---|---:|---|
| 3 worlds (w0–w2), 12 pairs | **−0.08** | [−0.20, +0.04] | 0.25 | no predictability effect |
| **6 worlds (w0–w5), 24 pairs** | **−0.08** | **[−0.17, +0.02]** | **0.19** | **no predictability effect** |

This is what a top-up is supposed to look like. The point estimate did not move at all, the
interval narrowed by about a quarter — close to the √2 the extra blocks buy — and the
pre-registered verdict is unchanged: the CI lies inside (−0.29, +0.29), so the rule reads **no
predictability effect**. The null is now a tighter null rather than a different answer.

`I_C` behaves the same way: −0.08 [−0.22, +0.03] over three worlds, −0.08 [−0.17, +0.00] over six.

Supporting numbers, six worlds: every regime's D is positive, so Muon is ahead of AdamW
everywhere — anchor_cov +0.15 [+0.07, +0.24], perm_cov +0.23 [+0.13, +0.35], anchor_unc +0.08
[−0.02, +0.18], perm_unc +0.15 [+0.05, +0.26]. In points: AdamW 55.2 / Muon 58.9 (anchor_cov),
66.9 / 71.6 (perm_cov), 49.3 / 51.2 (anchor_unc), 65.0 / 68.3 (perm_unc). **The optimizer gap is
real and consistent; what the pre-registered test finds absent is the interaction with name-role
predictability**, which is the question this design was built to answer.

Data integrity of the merged read: `complete_pairs: 24`, `missing: []`, 4608 items per regime-arm,
and foreign-item rates of 12–38 per 4608 (0.3–0.8%), in line with the three-world read.

### What is worth flagging, not hiding

* **w1 is the outlier that the wider sample dilutes.** Per-world I_P is w0 −0.15, w1 **+0.19**,
  w2 −0.26, w3 +0.09, w4 −0.11, w5 −0.20. In the three-world sample w1 was one of three blocks; in
  six it is one of six. That is the honest reason the interval narrowed — more blocks, not a better
  world — and it is also why the "every world < 0" clause of the effect rule was never close to
  satisfied in either sample.
* **SW is the one probe whose I_P excludes zero**: −0.16 [−0.28, −0.05]. The analyzer prints why
  this cannot be read as support — "SW is coverage-confounded: perm sees SW slot-name pairs ~20x
  more". It is reported for completeness and carries no weight.
* The hierarchical interval, which is the more conservative of the two the analyzer prints, is
  [−0.23, +0.09] at six worlds. Still inside the equivalence band, so the verdict does not depend
  on which interval is used.

## 2. Source M: stopped on a shared-GPU OOM, resumed

Source M reached 16 of 24 and the driver stopped itself at 09:42 UTC with "a cell failed; driver
stopped". That is the design: `run_vt2.py` fails closed after any failed cell rather than carrying
on.

The cell was `rrvt3-130m-w3-anchor_unc-M-muon-lr3e-4`. **Training passed** (returncode 0, 1297.7 s);
the `evaluate` stage died with `torch.OutOfMemoryError` in `vt2_eval.gold_nll`, needing 4.28 GiB
with 2.87 GiB free, because the log records *"Process 4067849 has 79.97 GiB memory in use"*. Our own
worker child was PID 4067682, and `RUN_STATE` shows our driver placed exactly one cell per GPU
throughout, so that 80 GiB was not ours — this is a shared host and another user was logged in at
the time. Nothing about the cell, the model or the code was at fault.

Resuming was safe to do and was checked before doing it, because the alternative would have been
serious: **training on this project is not reproducible** (no deterministic kernels), so silently
retraining would substitute a different model into a registered cell.

* `worker_vt2.training_complete()` verifies the run manifest's status and step count,
  `committed_events == steps*64`, and the consumption record, then marks the train stage
  `reused_complete_training: True` and skips it. Confirmed in the live STATUS after the relaunch.
* All ten `weights-NNNN.pt` files were still present, because `--delete-weights` unlinks a weight
  file only after that step is scored and the eval died before scoring any step. `vt2_eval`
  re-checks each file's sha256 against the run manifest before loading it.
* The retry is recorded rather than overwriting: `attempt: 2`, a new `evaluate.attempt2.log`, and
  attempt 1 with its error preserved in `previous_attempts`.

The stopped driver log and run-state were copied aside first (`run_vt2.py` overwrites
`driver_h100.log`) with a `WHY_RESUMED_*.txt` next to them. `CAMPAIGN.json` is untouched, sha256
`37f24bcf…`.

**One self-inflicted detour, recorded because it cost a cycle:** the first relaunch passed the
campaign as a *relative* path. The driver hands that path to the worker, which runs with `cwd` set
to the code directory, so the worker died on `FileNotFoundError` before touching anything. The
original `run_vt3w_130m_osu.sh` uses an absolute path and that is why. No GPU work was done and no
STATUS was altered; the second launch with the absolute path is running correctly.

## 3. What is still open

* Source M's remaining cells are all `w4`/`w5` `*_unc` and run at roughly 8 min each.
* **The source-M merge and reading are armed and gated**, in `_vt3w_merge_M.sh` on the OSU H100.
  Compatibility is already verified against `RR_VARTRACE_V3_COV_20261026/main` (worlds 0-2, source
  M, 24 cells, all trained): `study`, `task`, `size` and `evaluator` all match, both halves are
  source M alone, and the rates are identical on both sides -- `adamw 3e-5`, `muon 3e-4`.

  The gate is the point. It fires **only at a clean 24/24** and refuses if the driver has failed.
  Reading 15 of 24 would mean unbalanced worlds and incomplete Muon/AdamW pairs, and it would need
  `merge_vt3_campaigns.py --allow-incomplete` to build the view at all -- which is exactly the flag
  not to reach for when the reading is pre-registered. A partial number is worse than no number,
  because it can be mistaken for the result.

  **The merge must not cross sources.** That is the specific mistake this pair of campaigns makes
  easy, because the two 130M sources carry different rates by design, and the tool refuses it.
* **The shared-GPU risk is accepted, not fixed.** `run_vt2.py` probes that a GPU is free before
  claiming it, but nothing can protect a cell from a neighbour that arrives mid-run, which is what
  happened here. The operator's decision on 2026-12-03 is to leave it: a mid-run arrival is not
  solvable from our side of a shared host. It is a cheap failure to absorb -- the driver fails
  closed, training is reused rather than repeated, and only the evaluation re-runs, about 80
  seconds. The standing instruction to use GPUs 0-3 on this host stays as is. What matters is that
  the failure is *loud*: the driver stops, nothing is left silently half-evaluated, and a retry is
  a numbered attempt that preserves the first one's error rather than overwriting it.
