# Amendment: H5, the iGSM spectral arms at 520M, moves from H100X to the A100 (2026-12-07)

Written and pushed before anything of H5 was registered on any host. It changes **which host runs**
an already-designed set of cells. The design (`DESIGN_E4F.json`, `spectral_arms`), the selection
rule, the selector, the trainer and the panel are those of H1 at 300M.

## For H100X — read this first

- **Do not start H5.** From this commit it belongs to the A100. Your note of 12-07 lists H3, H5 and
  H6 as not started; nothing else of yours changes: the H1 continuation, H3, H4 and H6 stay with
  you, in your order.
- `todo/igsm520m_delta_20261205/` is no longer needed on your side, and
  `igsm_spectral_h100x.py` does not need to be extended to 520M for this (H3 still needs 1.2B).
- **If you had already registered anything of H5 when you read this**, say so in your next status
  file with the campaign path and sha256, and keep it running. This side fetches `origin/main` once
  more immediately before it registers the 520M grid and does not register if your status shows an
  H5 registration. Should the two cross anyway, the registration with the earlier `created_utc`
  stands, the other is stopped and recorded as stopped, and no cell is run twice to completion.
- The 520M decision is published from this side as `analysis/…/IGSM_520M_FINAL_DECISION.json` when
  it is final. You do not need it: the 520M 4× cells of E1X4 run on the OSU H100, and your H6 needs
  the 1.2B decision of H3.

## Why

| | state on 2026-12-07, 14:20 CST |
|---|---|
| A100, GPUs 4–7 | idle since the last harder-variant case finished; nothing else of this side is unblocked for them. The operator said on 12-07 that the remaining work may be queued on the OSU cards and the A100. |
| H100X | the H1 continuation (17 cells) and H4 (16 cells at 1.2B) are running; H3 (the 1.2B grid and its blocks, 36 cells or more) is ahead of H5 in the order. By this side's estimate H5 would start there in about two days. |
| OSU H100, GPUs 0–3 | finishing the last role-wise 520M cell today; its next tranche, E1X4 spectral at 4× and 520M, waits for exactly the decision H5 produces. |

So an idle host can produce today's blocking decision about a day and a half earlier, and H100X
reaches H3 and H6 sooner by the length of H5.

There is also a design reason. The 520M component arms of blocks k0-o21, k0-o22 and k2-o21 ran on
the A100, so on H100X every 520M spectral cell would be compared with references from another host
class (waived on 12-05). On the A100 three of the four blocks are compared within one host class.
Block k2-o22's component arms ran on the A800 container (an A800 is an A100 with a reduced
interconnect); the operator ruled on 11-27 that A800 cells may enter a block's own contrasts.

## What runs

`DESIGN_E4F.json`, `spectral_arms`, unchanged, as H1 ran it at 300M:

1. the learning-rate grid on block k0-o22, 16 cells, **with panel S scored**: p = 0.5 and p = 1 at
   the source's Muon rate × {1/10, 1/3, 1, 3} snapped to the {1, 3} × 10^k grid, that is
   1e-4, 3e-4, 1e-3, 3e-3 from the AdamW source and 3e-5, 1e-4, 3e-4, 1e-3 from the Muon source;
2. selection: score = mean of `namex` and `bothx` on panel S at step 682, eligible at final Seen
   family-macro accuracy of at least 90% over all families, ties to the smaller rate, an edge adds
   one half-decade, at most three extension rounds, no eligible point means unresolved and that arm
   is not run on the other blocks;
3. p = 0 on k0-o22 (2 cells), then p = 0, 0.5 and 1 on k0-o21, k2-o21 and k2-o22 (up to 18 cells).

## With what

Everything that trains, scores or selects is a file that has already done so in this project:

| role | file | sha256 |
|---|---|---|
| registrar | `scripts/rr_e4f_stage_tools_20261121/prepare_e4f_campaign.py` on the A100, unmodified | as frozen in each campaign |
| trainer | `scripts/rr_e4f_igsm_20261121/train_surface.py` | `2a7b5081…`, the trainer of the 300M selection and of the 520M component arms |
| panel S evaluator | `scripts/rr_e4f_igsm_20261121/eval_s_panel_opfix.py` | `601d277a…`, the file that scored the 520M main-experiment grid on this host |
| selection rule | `scripts/rr_e4f_igsm_20261121/select_lr_scale.py` (imported) | `061991ed…`, as the 300M decision records |
| selector | `todo/runtime/e4f_select_spectral_lr.py`, `--task igsm` | `09a82bcd…`, as the 300M decision records |
| template | the 520M main-experiment campaign `RR_SURFACE_V5_SCALE_20261024/520m/e1` | `b974607c…`; it freezes panel S (`496a6cbc…`); TF32, microbatch 8, as the 520M component arms |
| smoke | `igsm/520m/smoke_a100`, 2026-11-25 | `pass`, host class `a100`, this trainer; no new smoke is needed |

One file is new: the chain that strings these together on the A100. The host's own
`e4f_spectral_followup.sh` cannot be used for iGSM as it is, for the reason the 300M grid of 12-01
could not be selected on: the chain deletes a cell's checkpoints within four minutes of its
completion, and the panel S evaluator needs the final checkpoint. The new chain keeps the final
checkpoint until that cell's S result exists, scores S on a permitted idle card under the per-card
lock all our jobs share, uses the iGSM gate script and the derived selector, and is otherwise the
follow-up script. It is described, with its sha256 and its rehearsal, in the next section, which
was added to this file before the grid was registered.

## The chain, its rehearsal and the dry run (added 2026-12-07 14:36 CST, before registration)

Files, here under `todo/runtime/igsm_spectral_a100_20261207/` and on the A100 under
`scripts/rr_e4f_igsm_spectral_tools_20261207/`:

| file | sha256 | role |
|---|---|---|
| `e4f_igsm_spectral_select_a100.sh` | `987ba7b92ae64b64df41c17a97e84f0045f86e2b28c25d81ebde5247c7e96cc7` | the chain: grid with panel S, selection, extension rounds, final decision, then the rest chain |
| `e4f_select_spectral_lr.py` | `09a82bcd2f3b9afac77b52e732055c929be603ce6d045beb4a69020b0c43f517` | copy of `todo/runtime/e4f_select_spectral_lr.py`; the chain refuses any other bytes |
| `a100_igsm_520m_spectral_select.env` | `80c16857097180813cf0c1aa8e635d4aa1e5d343f450f895d8b7498bd52704d2` | grid and selection: 520M, cards 4–7, microbatch 8, the template above |
| `a100_igsm_520m_spectral_rest.env` | `9a92387571c674677a47c30e0a9a585eee82f5ba4a73b95bce3f90d5982c0e5c` | for the unmodified `e4f_chain.sh`: p = 0 on k0-o22, then the three arms on k2-o22, k0-o21, k2-o21 |
| `rehearsal/rehearse.sh` | `d5b741e24c1a1814fd83d4b4dab9350232e54f7935bd654169c6e4d4ccdbe187` | the rehearsal below |

What the chain does that the host's follow-up script does not, in full:

- it registers and runs the grid itself (same registrar call as `e4f_chain.sh`), without the
  four-minute checkpoint pruner;
- while the driver runs and after it, every completed cell is scored on panel S by the unmodified
  `eval_s_panel_opfix.py` into `<campaign>/S/<cell>/`, on one of cards 4–7 that shows under 1 GiB in
  use, **holding `/tmp/rr_surface_gpu<g>.lock`**, the lock the driver and every worker of ours test,
  so an evaluation and a training cell never share a card. An evaluation takes about four minutes;
  a card that loses the race to the driver is simply tried again;
- of a completed cell, `checkpoint-0682.pt` is deleted once its S result exists, and
  `checkpoint-best.pt` and `checkpoint-final.pt` once the keep process holds the cell's final-step
  weights; every deletion is logged in `RETENTION.jsonl` with its reason. A 520M cell leaves three
  checkpoints of 7 to 9 GB, so sixteen unpruned cells would not fit on the disk (424 GB free);
- a failed S evaluation stops further S evaluations, lets the running cells finish, keeps the final
  checkpoints of all unscored cells, stops the chain with a `FAILED` marker and is **not retried
  automatically**;
- each selection round is written to `E4F_SPECTRAL_LR_DECISION.round<r>.json` and never overwritten;
  the last one is copied to `E4F_SPECTRAL_LR_DECISION.json`.

**Rehearsal** (A100, CPU only, 14:31 CST, scratch directory, discarded): the real chain script and the
real selector with the host's real `select_lr_scale.py`, against stub registrar, gate, driver and
evaluator that write files of the real shapes; the stub driver holds the per-card lock while a cell
"runs", as the real worker does. **57 of 57 checks passed**, in seven scenarios:

1. the whole chain on a made-up score landscape that needs two extension rounds and leaves one case
   unresolved: 16 + 2 + 1 cells, the expected points in each round, the expected decision, one
   decision file per round, the final one identical to the last round, 19 S results, no S evaluation
   overlapping a cell or another evaluation on the same card, retention as described, the rest chain
   started with its env file;
2. an S evaluation that fails: no further evaluation, the driver runs to its end, final checkpoints
   kept for every unscored cell, no selection, chain stopped;
3. the same chain started again after the failure note is removed: the grid driver is not started
   a second time, the missing S results are scored, and the result equals scenario 1;
4. a cell that fails in training: the chain stops and does not wait for cells that never complete;
5. a second instance while the first holds the chain lock: refused;
6. a selector with other bytes: refused before anything is registered;
7. a wrong host name: refused.

**Dry run with the real registrar** (scratch report directory, discarded): the 520M grid registers
with the 16 expected cells at the rates listed above, TF32, microbatch 8, cards 4–7; its 49 code
files and 18 data files are byte-identical to those of the registered 520M component campaign
k0-o22; a grid cell differs from that campaign's Muon cell only in the arm fields, the learning
rate, the id, the unit and the run directory; the real gate passes it on the existing `a100` smoke;
an extension registration with `--lrs` gives the two cells asked for; the selector's self-test
passes with this host's rule file; and the selector run on a grid without results exits 2 and
writes nothing.

What the rehearsal does not cover: the real panel S evaluator on a 520M spectral checkpoint. It is
the file that scored the 520M main-experiment grid on this host and the 300M spectral grid on
H100X, but its first run inside this chain is on the first grid cell to finish, several hours in.
If it fails there, nothing is lost: the cells keep training and keep their final checkpoints.

The update spectra the design asks for are taken by the host's `e4f_keep_spectra_a100.py`, as for
every E4F cell here. Its two processes (CPU only) were stopped when the E4F chains ended; they are
started again for this chain and stopped when it ends.

## Limits kept

- GPUs 4–7 only, idle cards only. GPUs 0–3 of this host are not ours.
- Nothing is pooled across host classes without saying so: the 300M decision was made on H100X, the
  520M one is made on the A100, with the same selector, rule, evaluator, panel and trainer.
- At 520M there is one execution of the grid, so the question of which copy is authoritative, which
  300M had, does not arise.

## Cost, as an estimate to be replaced

A 300M grid cell took 3.2 h of training and 0.9 h of scoring on this host. At 520M about 6 to 7 h a
cell is expected: the grid in a little over a day on four cards, each extension round about 7 h, the
remaining blocks about a day and a half.

## Executed (recorded after launch, 2026-12-07 14:40 CST)

Everything above this section (sha256 `28d78a346428da82b8f7b3763b7286e9a14f06ac2f26d9144f22599d93531d9b`,
11,528 bytes) was placed in `reports/RR_E4F_20261121/` on the A100 at 14:35 CST, when neither
`igsm/520m/spectral_lr` nor `igsm/520m/spectral` nor a 520M decision file existed (the launch script
checks this and stops otherwise). `origin/main` was fetched at 14:35 CST: no commit after `8009c90`,
and H100X's latest note lists H5 as not started.

| step | time (CST, 12-07) | record |
|---|---|---|
| cards 4–7 idle, their locks free, no driver or chain of ours on the host, 424 GB free | 14:35:38 | |
| the five files of the section above on the host, hashes verified | 14:35:38 | `scripts/rr_e4f_igsm_spectral_tools_20261207/` |
| keep processes started (`e4f_keep_spectra_a100.py --mode keep`, `--mode work --threads 8`) | 14:35:38 | `keep_spectra_alibaba-10.log`; no cell of an earlier campaign was touched |
| chain started (`nohup setsid`) | 14:35:43 | `chain_a100_igsm_520m_spectral_select.log` |
| grid registered | 14:35:43 | campaign `040912f7ceb2aede28f2dfb09ee06f9b250bab530c901cea9cb45fdd3518afe5`, 16 cells in 16 units |
| gate `pass` on the `a100` smoke of 11-25, driver started | 14:35:50 | microbatch 8, cards 4–7 |

Owed on this side, in order: the first panel S result (the one step the rehearsal could not cover);
the decision, published under `analysis/` as soon as it is final; the 520M tranche of E1X4 spectral
on the OSU H100 from that decision; the result package; and stopping the two keep processes when the
rest chain has ended.
