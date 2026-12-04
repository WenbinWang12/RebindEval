# Amendment: queue the 520M and 1.2B stages of the VT3H full grid behind 300M (2026-12-04)

Applies to `reports/RR_VT3H_20261203/` on the A100 (`alibaba-10`). No registered file of the
design, of the 300M campaigns, or of the chain script is modified. This amendment only adds two
waiting launchers and records why.

## Why

`DESIGN_VT3H_20261203.json` (sha256 `bb149bcb…`) registers the full grid after the pilot:
3 scales (300m, 520m, 1.2b) x 2 sources (A, M) x 2 optimizers x 4 regimes x 3 worlds = 144 runs,
at the same setting the pilot gate was read on — "compile and run the full grid at this setting,
unchanged". The 300M stage resumed on 2026-12-04 after the pilot-evaluation reuse amendment
(`AMENDMENT_VT3H_PILOT_EVAL_REUSE_20261204.md`). 520M and 1.2B are part of the registered grid and
were not yet queued. Leaving them unqueued is the only thing that would make them not run.

## Inputs verified on the A100 before arming (read-only, 2026-12-04)

| stage | source manifest | A model | M model | micro-batch |
|---|---|---|---|---|
| 520m | `reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_520m.json` | `models/adamw_520m_4` | `models/muon_520m_4` | 16 |
| 1.2b | `reports/RR_GSMS_1P2B_A100_20261030/EXPECTED_SOURCES_1.2b.json` | `models/adamw_1.2b_4` (6.0 GB) | `models/muon_1.2b_4` (6.0 GB) | 16 |

All four model directories and both manifests exist; the 1.2B manifest records
`status: pass` with per-file sha256 and the HF repo/revision it was frozen from. (An earlier claim
in this session that the 1.2B manifest was not on the A100 was wrong — it had been looked for under
`RR_VARTRACE_V1_20261024/`, while `run_vt3h_full.sh` reads it from `RR_GSMS_1P2B_A100_20261030/`.)

Learning rates come from the design unchanged: 520m A adamw 3e-5 / muon 1e-3, M adamw 3e-6 /
muon 1e-4; 1.2b A adamw 3e-5 / muon 3e-4, M adamw 3e-6 / muon 1e-4.

Each stage runs its own smoke first: `run_vt3h_full.sh` names the report dir
`smoke_520m_a100` / `smoke_1.2b_a100`, runs one source-A smoke cell on GPUs 4-7, requires
`SMOKE_SUMMARY.json` to say `pass`, and exits non-zero otherwise. The pilot gate is re-checked at
the top of every invocation.

## Mechanism

Two launchers, both `nohup setsid`, on the A100, logging under `reports/RR_VT3H_20261203/`:

* `_vt3h_wait_520m.sh` (armed 2026-12-04 15:08 UTC, pid 1256156): polls
  `main_300m_A/RUN_STATE_a100.json` and `main_300m_M/RUN_STATE_a100.json` every 300 s; when both
  read `complete`, runs `run_vt3h_full.sh --read mean --scales "520m"`. Log: `_wait_520m.log`.
* `_vt3h_wait_1p2b.sh` (armed the same day): identical, waiting on `main_520m_A/M`, then runs
  `--scales "1.2b"`. Log: `_wait_1p2b.log`.

Both refuse rather than proceed on a bad precondition: if either upstream driver reads `failed`
they exit 1 immediately and log it; if the upstream is still not `complete` when the poll budget
runs out (2000 x 300 s ≈ 166 h) they exit 1 without launching. A driver that stopped on a failed
cell writes `failed`, so a failure upstream cannot silently hand a half-run stage to the next one.

## Disk

The campaign writes per-cell checkpoints under `runs/rr_vt3h/<size>` and archives-then-deletes them
through `archive_vt3h_checkpoints.py --watch` and `_vt3h_prune_loop.sh`. Current free space:
`/mnt/data` 1.2 TB of 10 TB, `/` 434 GB of 2 TB. `run_vt2.py` refuses to start a cell when the
filesystem holding the campaign has less than 60 GiB free, so a disk squeeze stops the chain with a
visible non-zero status rather than truncating a run. 1.2B cells are the largest of the grid; the
prune loop is the only thing keeping that bounded and it must stay running for the whole chain.

## What this does not decide

Nothing about how the grid is read: the pre-registered reading (I_P primary, equivalence band
±0.29, unmodified `vt3_analyze.py`) applies to 520M and 1.2B exactly as to 300M. The pilot's own
numbers are not part of that reading — the gate used them only to fix the difficulty setting in
advance.
