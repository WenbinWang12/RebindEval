# Role-wise iGSM 130M — launched 2026-12-02

24 cells (12 units × 2 optimizers) running on OSU, h100 GPUs 0–3 and h200 GPUs 4–7.
Campaign `reports/RR_ROLEWISE_130M_20261202`, sha256 `2cae5ba67af5c30ac914b3935f4a0746984f40bbaf8a30c1ad7b0e7d9e6dff2c`,
gate passed for both host classes.

## What runs

Blocks: rotations k0 and k2 × order seeds o21/o22/o23 = 6; sources A (AdamW-pretrained) and M
(Muon-pretrained); both fine-tuning optimizers. 682 steps of global batch 64, evaluations at
20/30/45/70/100/150/220/320/460/682. Learning rates are the iGSM one-pass rates of this scale and
source, taken from the design and not re-selected.

## Data

`data/rr_rolewise_v1`: 16,384 training rows, probe M 256, G1 256, G2 512 (256 `G2_trained_pairs`
+ 256 `G2_heldout_pairs`, carried as `probe_unit`). Name plan sha256
`7f00619ca3bb759890b76b5c146e6c674a5f909628aba65dcb138c74c3271b13`. Compiled twice from scratch
and reproduced byte-for-byte; the compiler's own audit and the independent row-level audit both
pass, the latter re-deriving the hold-out property from each row's own `transformation` block and
re-running the official validator on sampled gold.

## Runtime

`scripts/rr_rolewise_20261202`, derived from `rr_surface_v4_e1s_20261021`. Only the protocol
identity string differs (`surface_contract.py`, the second hard-coded copy in `surface_eval_e1.py`,
and the test asserting that message). `train_surface.py`, `run_e1.py`, `worker_e1.py`,
`surface_symbols.py` and `reuse/*` are byte-identical, so the scoring path is the one that ran the
main experiment. See `RUNTIME_PROVENANCE.json`.

## Three registrations were voided before this one

A registered CAMPAIGN.json is never rewritten, so each failed smoke was moved aside with a WHY.txt
and re-registered. None was read for results; all failed in registration or setup, not in training
outcome.

1. `_failed_smoke_r1` — steps=20 is outside the trainer's smoke allowance (1/2/4).
2. `_failed_smoke_rolewise_r2` — `surface_eval_e1.py` carries a second copy of the protocol string.
3. `_failed_smoke_rolewise_r3` — the evaluator rebuilds its BuilderV2 from `eval_plan.json`, which
   the role-wise compiler had not written under that name.

Smoke `…_20261202d` (h100) and `…_20261202d_h200` both ran `train:0, evaluate:0` to completion.

## Disk

~14 GB per cell while running (a 3.19 GB training checkpoint, hardlinked three ways, plus ten
1.06 GB per-step weight files), so ~330 GB for all 24 against 1.2 TB free on a shared volume at
89%. Slim completed cells rather than waiting for the end.

## When it finishes

Primary: D = G2_trained_pairs − G2_heldout_pairs per optimizer, then D(Muon) − D(AdamW), over the
10 full-contrast families, 95% two-way cluster bootstrap over families and blocks, 2000 draws, seed
20261121. Secondary, registered in advance: the same over the 7 families feasible under the original
rule. Report the `moved_fraction` distribution alongside, and test whether the deficit grows with it.
