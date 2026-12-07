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
follow-up script. Its name, its sha256 and a rehearsal record are added to this file **before the
grid is registered**.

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

## Executed

(Filled in after launch.)
