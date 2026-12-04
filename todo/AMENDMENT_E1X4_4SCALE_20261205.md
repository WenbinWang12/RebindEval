# Amendment: E1X4 4-scale on OSU H100/H200, per-budget data contracts

Date: 2026-12-05. Campaign root: `reports/RR_E1X4_4SCALE_20261205/` on the shared OSU volume
(`/research/nfs_liu_1736/wang.21020/Muon_reasoning`). Design: `designs_4scale/DESIGN_E1X4_4SCALE.json`.

## 1. Host waiver

`DESIGN_E1X4_4SCALE.json` binds `execution.host_class` to A100-class hosts. The registrant (user)
authorised on 2026-12-05 that the remaining E1X4 4-scale work may run on the OSU hosts, with the standing
constraint that **on the OSU H200 node only GPUs 4-7 may be used**. Nothing else in the design changes:
same data, same learning rates, same blocks, same evaluation steps, same gate evidence. This waiver covers
the host class only.

Capacity at first launch (2026-12-05): the A100 had GPU 0 free and 1-2, 3-7 busy with other chains; the OSU
H100's GPUs 0-3 were held by another job of this account; the OSU H200 had 6 and 7 free inside the
permitted 4-7 range. The smoke therefore runs on `h200`.

## 2. Data

No new data is compiled. The two budgets were already built and audited on the OSU volume:

| budget | data root | protocol | levels | passes | horizon |
|---|---|---|---|---|---|
| 2x | `data/rr_surface_v4_E1long` | `RR-surface-v4-E1long` | 20480/1024/256/64 | 2 | 1364 |
| 4x | `data/rr_surface_v4_E1x4` | `RR-surface-v4-E1x4` | 40960/2048/512/128 | 4 | 2728 |

Both are `status: pass`, share the audited `rr_surface_v3_SC_o20261022` training rows, and carry
`schedule_k0_s20261022` / `schedule_k2_s20261022` at seed 20261022.

## 3. Trainer stack and the contract swap (the 2026-12-05 failure)

The first smoke (`.../300m/e1long/smoke_h200`, campaign sha `71c15a41…`) failed in both workers in
`surface_contract.validate_manifest`:

```
ValueError: E1 training requires a passing RR-surface-v4-E1 manifest
```

The 4-scale stack (`scripts/rr_e1x4_4scale_20261205/`) had been copied from the v5 scale study, whose
`surface_contract.py` is the **1-pass E1** contract (`PROTOCOL="RR-surface-v4-E1"`, levels
10240/512/128/32, sha `d9d5b871…`). A 2x or 4x budget is a different contract: its level set is the
E1 levels times `passes`, and below 256 events a parent must appear exactly `passes` times.

Fix: one frozen stack per budget, differing from the base stack in exactly two files and nothing else
(`diff -rq` checked):

| stack | `surface_contract.py` | sha |
|---|---|---|
| `scripts/rr_e1x4_4scale_20261205_e1long/` | copy of the registered `scripts/rr_surface_v4_e1long_20261023/surface_contract.py` | `c3e78d2e…` |
| `scripts/rr_e1x4_4scale_20261205_e1x4/` | copy of the registered `scripts/rr_surface_v4_e1x4_20261027/surface_contract.py` | `d42bd9be…` |

`train_surface.py` (sha `2a7b5081…`) is byte-identical in all three stacks; it imports only
`EventLedger` and `validate_manifest` from the contract, so the budget rule is entirely in that module.
Each budget stack's `TRAINER_CODE_SHA256.json` has its `surface_contract.py` entry updated to the copied
file's sha, appends one provenance sentence to `base`, and adds a machine-readable `budget_contract`
block naming the registered source path and sha. The trainer's own startup self-check (every listed file
against its sha) passes for both stacks.

The 1-pass base stack `scripts/rr_e1x4_4scale_20261205/` is left untouched as the E1 682-step stack;
no campaign is registered against it for this extension.

## 4. Gate

`scripts/rr_e1x4_4scale_20261205_<budget>/gate_e1x4_4scale.py` is protocol-aware: it verifies every
frozen code/data sha, selects the data audit of the campaign's own protocol
(`reports/RR_SURFACE_V4_E1LONG_20261023` or `reports/RR_SURFACE_V4_E1X4_20261027`), requires that audit
to pass for this exact `manifest.json`, requires the CPU-test log to end `OK`, and requires every E1
stop-equivalence check to pass. A non-SMOKE campaign additionally needs a passing
`SMOKE_SUMMARY.json` of this same `train_surface.py` at the same size, on each host class it uses.

## 5. What was registered

- SMOKE (2 cells, M source, rotation k0, 4 steps, LR = 0.3x the design value), budget 2x, host `h200`:
  `reports/RR_E1X4_4SCALE_20261205/300m/e1long/smoke_h200_r2/CAMPAIGN.json`,
  sha `f70741e49c09fa4840cb7c3245118e9879a5da4b4753ab18881ae2ef2d145b90`.
- The earlier `smoke_h200` (sha `71c15a41…`) is kept as the record of the contract failure; `smoke_h100`
  was registered but never launched (the H100 was fully occupied) and holds no result.

Learning rates are the design's 682-step selections, not retuned for the longer budgets
(`DESIGN_E1X4_4SCALE.json` learning_rates). Main cells follow only after the smoke summary passes.

## 6. Queue

In design order after the 300M-2x smoke: 300M-2x main (8 cells), 300M-4x, 520M-2x, 520M-4x, 1.2B-2x,
1.2B-4x. Spectral arms stay deferred until an E4F spectral decision exists. The 1x cells are not re-run
(they are the main-experiment cells of the same blocks).

## 7. Smoke r3, main registration, and the queue (recorded 2026-12-05)

The second smoke (`.../300m/e1long/smoke_h200_r3`, campaign sha `c5396acf…`) passed end to end on the OSU
H200: both cells `train` rc 0 (185 s / 171 s) and `evaluate` rc 0 (402 s / 381 s), `validated: true` at
step 4, weights deleted after scoring at both steps; `smoke_h200_r3/SMOKE_SUMMARY.json` has `status: pass`
on host class `h200` (trainer sha `2a7b5081…`). The r2 `ValueError` is gone with the evaluator's
`REGISTERED_PROTOCOL` import.

All campaigns are registered with `host: h200`:

| campaign | report | sha |
|---|---|---|
| 300M-2x SMOKE | `300m/e1long/smoke_h200_r3` | `c5396acf…` (summary pass) |
| 300M-2x main | `300m/e1long/main_h200` | `c496b72f…` |
| 300M-4x SMOKE | `300m/e1x4/smoke_h200` | `f053d01c…` |
| 300M-4x main | `300m/e1x4/main_h200` | `234f5731…` |
| 520M-2x SMOKE | `520m/e1long/smoke_h200` | `532f4ece…` |
| 520M-2x main | `520m/e1long/main_h200` | `755778c2…` |
| 520M-4x SMOKE | `520m/e1x4/smoke_h200` | `22909621…` |
| 520M-4x main | `520m/e1x4/main_h200` | `089c7cbb…` |
| 1.2B-2x SMOKE | `1.2b/e1long/smoke_h200` | `94c49224…` |
| 1.2B-2x main | `1.2b/e1long/main_h200` | `464e7756…` |
| 1.2B-4x SMOKE | `1.2b/e1x4/smoke_h200` | `524aa2f7…` |
| 1.2B-4x main | `1.2b/e1x4/main_h200` | `135a43b1…` |

The 4-scale study has no per-size smoke history behind one trainer: `RR_4SCALE_20261121` smoked 130m and
1.2b separately. So every size/budget pair here gets its own smoke, and a main is gated only after its own
`SMOKE_SUMMARY.json` exists. This matters because the gate's `s.get("size", campaign["size"])` fallback
would otherwise let one 300M summary cover every size (the summary carries no `size` key).

The 300M-2x main driver was started by hand (`RUN_STATE_h200.json`, pid 3091173) and waits for registered
GPUs 4-7. The other ten campaigns run through
`scripts/rr_e1x4_4scale_20261205_queue/RUN_QUEUE.sh` (nohup setsid, log
`reports/RR_E1X4_4SCALE_20261205/queue.log`): it waits for the 300M-2x driver to finish `complete`, then does
each remaining pair as SMOKE → summary → main, one driver at a time, in design order, stopping on the first
failure. Every permitted H200 GPU has been held by other jobs since the smoke finished (4-5 another chain of this account,
6-7 another user), so the drivers queue rather than launch; the H100's 0-3 are fully
held by another chain of this account, which is why nothing was queued there. No GPU outside 4-7 and
none belonging to another chain is touched.
