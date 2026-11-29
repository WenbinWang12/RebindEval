# OSU paused — 2026-11-29, GPUs released

All OSU GPUs were released at 11:43–11:44 EST (16:43 UTC) because another user needed the cards.
Nothing was deleted. This is what was running, what it cost, and how to pick it up again.

## State at release

| host | GPUs | ours before | ours after |
|---|---|---|---|
| h100 | 4 | all 4 | **0** |
| h200 | 8 (ours: 4–7) | 4 | **0** |

Verified after the fact: no process of ours holds a card on either host, and no chain, driver or
worker is alive. The h200's GPUs 2 and 3 are another user's work, unrelated to us.

The **keep/work daemons were deliberately left running** — 4 on the h100, 2 on the h200. They hold
no GPU; they hard-link final weights and compute dW spectra on CPU. Stopping them is what cost
twenty cells of iGSM 520M k2-o21 their spectra on 2026-11-28, when the retention policy deleted
weights before the spectra existed. They should stay up.

## What was interrupted

Eight cells of the VarTrace 520M spectral arms, all in training, none yet evaluating:

| host | cell | train step | ran for |
|---|---|---:|---|
| h100 | M-spectral_p0, rotation 0 / seed 20261021 | 528 / 682 | 2h58 |
| h100 | M-spectral_p05, rotation 0 / seed 20261021 | 523 / 682 | 2h54 |
| h100 | M-spectral_p1, rotation 0 / seed 20261021 | 518 / 682 | 2h54 |
| h100 | A-spectral_p0, rotation 0 / seed 20261021 | 485 / 682 | 2h47 |
| h200 | M-spectral_p0, rotation 2 / seed 20261022 | 532 / 682 | 2h53 |
| h200 | M-spectral_p05, rotation 2 / seed 20261022 | 489 / 682 | 2h41 |
| h200 | M-spectral_p1, rotation 2 / seed 20261022 | 429 / 682 | 2h21 |
| h200 | A-spectral_p0, rotation 2 / seed 20261022 | 411 / 682 | 2h17 |

**About 20 GPU-hours of training are lost.** They will be re-run from step 0 when the work
resumes: a partially trained checkpoint is not a result, and the driver treats a cell without a
complete STATUS as not done. No scored result, no spectrum and no campaign file was touched.

This is a deliberate trade — the operator needed the cards now, and 20 GPU-hours is about four
hours of wall clock on four cards. Had any cell been in its evaluation phase it would have been
worth waiting a few minutes; none was.

## What was already finished and is safe

Released *after* the spectral decision was settled, so the hard part is not lost:

- `vartrace/520m/E4F_SPECTRAL_LR_DECISION.FINAL` is written. The four rates are
  **A/spectral_p05 1e-4, A/spectral_p1 1e-4, M/spectral_p05 3e-5, M/spectral_p1 3e-5**, with
  `complete: true` and nothing unresolved.
- `chain_h200_520m_vartrace_spectral_select.DONE` is written.
- The extension cell that blocked everything for five days is complete, with both its step-682
  evaluation and its S-panel result on disk.

So resuming does not repeat the selection; it only re-runs the eight interrupted cells and
continues down the queue.

## How to resume

Start the chains again; they are idempotent and skip every cell whose STATUS says complete.

```
# h200 — the 520M spectral rest
bash $R/scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh \
     $R/scripts/rr_e4f_stage_tools_20261121/h200_520m_vartrace_spectral_rest.env

# h100 — the 520M rest, then 1.2B spectral, then iGSM 130M
bash $R/scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh \
     $R/scripts/rr_e4f_stage_tools_20261121/h100_520m_vartrace_spectral_rest.env
```

The h100 chains for `h100_1p2b_vartrace_spectral_rest.env` and `h100_130m_igsm.env` were waiting
behind markers that now exist, so they can be started directly rather than through
`e4f_wait_then_chain.sh`.

**Before restarting, check that the cards are actually free** — another user had them at the time
of writing. `run_e1.py` already refuses to claim a busy card, so a premature start will simply
wait, but it is better not to queue against someone else's job.

**On the h200 use only GPUs 4–7**, per the operating rule of 2026-11-29. GPUs 0–3 belong to another
project.

## Unaffected

- A100: still running its own VarTrace 300M spectral work; untouched by this.
- h100x: still running the iGSM 130M 144-cell campaign; untouched.
- Disk: the h100's NFS mount stays at 89% with 1.2 TB free after yesterday's cleanup.
