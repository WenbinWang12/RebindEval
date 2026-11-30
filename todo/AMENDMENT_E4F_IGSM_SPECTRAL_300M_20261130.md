# Amendment: iGSM spectral arms at 300M on the A100 — 2026-11-30

Written before any run, as the project requires for a new campaign.

## What is registered

The iGSM spectral learning-rate grid at 300M, `DESIGN_E4F.json` `spectral_arms`: 16 cells, two
sources × two arms (`p=0.5`, `p=1`) × four learning rates, on block k0-o22, which is the block the
registrar asserts for this stage. The arm `p=0` takes the Muon rate of its source by rule and
needs no grid.

The six main spectral cells per block follow only after the grid resolves and a decision file
exists; they are not registered here.

## Why now, and why 300M rather than 130M

iGSM spectral was blocked until 2026-11-29 for one reason: `e4f_select_spectral_lr.py` accepted
`--task vartrace` only, and no iGSM selection rule had been validated.

That block is gone. The historical E4CLR decision record (sha256
`f149ba2f3bba71113ce0f0a7cf095f72c035970a7750b8c4249c87f35f1c38cb`, 1241 bytes) carries all 20
per-rate measurements that chose the rates E4S reused, and the rule as written in `DESIGN_E4F.json`
reproduces every one of the four known answers from them:

| case | tested | eligible (final G1 ≥ 90%) | rule picks | project used |
|---|---|---|---|---|
| A/spectral_p05 | 1e-4 … 1e-2 | 1e-3, 3e-3 | **1e-3** | 1e-3 |
| A/spectral_p1 | 1e-4 … 1e-2 | 3e-4 | **3e-4** | 3e-4 |
| M/spectral_p05 | 1e-5 … 1e-3 | 3e-4 | **3e-4** | 3e-4 |
| M/spectral_p1 | 1e-5 … 1e-3 | 1e-4 | **1e-4** | 1e-4 |

This is a known-answer test, not a replay: real measurements, the rule as specified, four answers
it was not fitted to. The h100x collaborator independently confirmed it against the selector
implementation as well as the written rule and hardened the test
(`todo/runtime/verify_spectral_selector_130m.py`).

**130M is not re-run.** Its spectral column is already filled by E4S
(`RR_SURFACE_V4_E4S_20261027`). The 130M work was a CPU known-answer check, which has passed.

## Host

| | |
|---|---|
| host class | a100 |
| hostname | the A100 server |
| GPUs | 4–7 only |
| run root | `/dev/shm` under the project's run directory |

GPUs 0–3 belong to another project and are never used. At the time of writing, GPUs 0, 5 and 6
carry that project's work (`train_step_ce.py`) and **4 and 7 are free**, so this campaign starts on
at most those two and waits for the others. `run_e1.py` claims only cards whose memory is free and
only when `min_free_to_claim` is met, so no card is taken from the other project.

The run root is `/dev/shm` (466 GB free) rather than the data disk (88% full), following the
existing E4F campaigns on this host.

## Code and data

Unchanged and frozen. The campaign is registered by `prepare_e4f_campaign.py --stage spectral_lr`
from the existing 300M iGSM components campaign as template, which already names
`surface_eval_scale_opfix.py` as its evaluator:

```
S-opfix evaluator sha256  1060674ff544ec15947674cbed094daa35af523d3494211ea401b04a3b73b988
```

That hash is identical in `scripts/rr_e4f_igsm_20261121/` and
`scripts/rr_surface_v5_scale_20261024/`, so the scale study and E4F score the S panel with the same
bytes.

No registered `CAMPAIGN.json` is rewritten. No checkpoint is pruned before its dW spectra exist —
the keep and work daemons must be running before the first cell completes, which is the omission
that cost twenty cells their spectra on 2026-11-28.

## Orchestration

`todo/runtime/igsm_spectral_h100x.py`, written by the h100x collaborator, is used in its default
**read-only preflight** mode first. Its own documentation says "no actual spectral campaign has
tested this runner", so its refusals are treated as information, not obstacles: whatever it reports
missing is supplied or explained in writing before `--execute` is considered.

It also requires task01/task02 acceptance receipts, which belong to the h100x host's own work. If
those are not available here, the grid is registered by the ordinary route
(`prepare_e4f_campaign.py` + `e4f_chain.sh`) that every other E4F campaign on this host used, and
the orchestrator is kept for the hosts it was written for. Either way the registrar, driver,
worker, gate and evaluator are the frozen ones.

## Stopping conditions

- Any `.FAILED` marker under `RR_E4F_20261121` stops the chain; it is not cleared without
  understanding what produced it. (On 2026-11-28 a marker was cleared on a step-30 pass while no
  step-682 result existed; that must not recur.)
- At most three extension rounds, per the design.
- If no grid point is eligible for a case, it is reported unresolved and its arm is not run on the
  other blocks, rather than being forced.

## What this unblocks

`tab:vtspec` has 50 dashes of 90. iGSM has no spectral entry above 130M at all. This grid is the
first step of that column, and the 300M main cells behind it are 24 further cells.
