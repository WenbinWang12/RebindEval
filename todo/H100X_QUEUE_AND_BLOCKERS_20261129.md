# H100X queue and recovery handoff — 2026-11-29

**Historical initial snapshot.** Current resolutions and remaining inputs are in
`H100X_SOURCE_RESOLUTION_APPLIED_20261129.md`; measured current queue state is in
`H100X_QUEUE_20261129.json`. Statements below about idle GPUs, missing schedules,
missing historical grid scores and unknown VarTrace ownership describe the
original handoff and have been superseded.

Requested: queue every outstanding experiment on this machine and publish blockers for source-side resolution.
Read together with `OUTSTANDING_20261129.md`; machine-readable queue: `H100X_QUEUE_20261129.json`.
This is a **candidate/dependency queue, not a running scheduler**. All 8 GPUs are currently idle.
Source baseline: `df4a2d4`. No frozen campaign or FAILED marker was modified.

## Corrections to the outstanding snapshot

- Local iGSM k0-o22 and k2-o22 are **72/72 complete**, with 720 evaluations and 72 spectra.
  `units_not_reproduced=0`, `scoring_conflicts=0`, 783360 item rows. Do not rerun these blocks.
- Local acceptance is still `LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE`: 40/72 checkpoint cells
  verified, 32 pending. Main and spectra packages have successful pinned remote readback receipts.
- Source says VarTrace component table is complete; local legacy task02 has 0/36 and a FAILED marker.
  A complete table does not prove this exact block was completed elsewhere. Reconcile campaign/block IDs first.
- The stated 108 remaining iGSM cells is stale and does not account for local completion or source's
  reported 29/36 in k2-o21. Exact global remainder needs a source remeasurement, not subtraction from a headline.
- E1X4 summary says 72 but its stated factors are not sufficient to reconstruct that count; send exact cell manifest.

## Queue

| ID | Work | Priority | State | Scope |
|---|---|---|---|---|
| Q00 | iGSM 1.2B checkpoint archive | P0 | RECOVERY_PENDING | 32 of 72 cells remain unarchived |
| Q01 | iGSM 1.2B components: k0-o22 and k2-o22 | P0 | COMPUTE_COMPLETE_ARCHIVE_PENDING | 72/72 complete, 720 evaluations, 72 spectra |
| Q02 | iGSM 1.2B components: k2-o21 | P1 | WAIT_SOURCE_RECONCILIATION | Source snapshot 29/36; current remainder unknown |
| Q03 | iGSM 130M missing 12 component arms, six blocks | P1 | WAIT_INPUT_IMPORT_AND_HOST_DESIGN | 144 candidate cells |
| Q04 | Historical iGSM 130M selector reproduction | P1_CPU | WAIT_INPUT_IMPORT | CPU known-answer validation |
| Q05 | iGSM 300M spectral | P2 | WAIT_Q04_AND_PREFLIGHT | 16 initial LR-grid cells plus extensions and six spectral cells per approved block |
| Q06 | Remaining VarTrace spectral 300M, 520M, 1.2B | P2 | WAIT_SOURCE_RECONCILIATION_AND_INPUTS | Summary: 300M grid 11/16, 520M grid done, 1.2B queued |
| Q07 | TwoHop 300M and 520M | P2 | WAIT_INPUTS_AND_HOST_AMENDMENT | 48 formal cells plus smoke per source design |
| Q08 | iGSM multi-pass 300M, 520M, 1.2B | P3 | WAIT_INPUTS_AND_COUNT_RECONCILIATION | Source summary says 72 new cells; exact manifest needed |
| Q09 | Role-wise iGSM all four scales | P3_CODE_THEN_GPU | WAIT_DESIGN_AND_COMPILER_INPUTS | 16 main cells plus LR grid |
| Q10 | 130M one-epoch dW spectra | P1_CPU | WAIT_WEIGHT_INVENTORY | 8 missing table entries; no training |
| Q11 | iGSM 520M and 1.2B spectral | P4 | WAIT_Q05_COST_REPORT | Exact grid/extensions/block counts from design |
| Q12 | Legacy local VarTrace 1.2B k2-o22 components | HOLD | FAILED_WAIT_SOURCE_DUPLICATE_CHECK | 0/36 local; source summary says table complete |

## Dependencies and execution rules

- **Q00**: Verify persistent checkpoint objects and remote receipts; resume upload and finalizer; do not retrain.
- **Q01**: Publish existing verified packages into source paper aggregation; checkpoint archive Q00 required for full acceptance.
- **Q02**: Source must remeasure and finish on original host class. Do not move remaining arms of a partially executed block to h100x.
- **Q03**: Import 130M relay and full hash-verified runtime closure, weights, decisions, block ownership; resolve cross-host comparison with reused E4S arms before registration.
- **Q04**: Fetch announced igsm130m_20261128 relay; verify actual LR grid and S-panel records exist, not only selected rates/audit. Reproduce A p05=1e-3 p1=3e-4 and M p05=3e-4 p1=1e-4.
- **Q05**: Q04 PASS; verify audit/STOP_EQUIV and closure; new-host amendment, registration at zero and smoke; preserve numbered checkpoints before pruning.
- **Q06**: Get current campaigns, decisions, completed IDs and host ownership. Existing partial blocks remain original host class; only zero-start blocks eligible for migration.
- **Q07**: Need DESIGN_BIOFACTS_TWOHOP_4SCALE.json, compiled data/audits, templates, full runtime closure, models and latest completed IDs. Re-register eligible whole blocks for h100x.
- **Q08**: Need DESIGN_E1X4_4SCALE.json and exact cell list. AdamW/Muon 2x/4x can run independently once prepared; spectral 4x waits for spectral decisions. Reuse 1x, never retrain it.
- **Q09**: Import DESIGN_ROLEWISE_4SCALE.json and original compiler; implement holdout rule separately; audit no heldout training pairs and only heldout G2 pairs before any GPU run.
- **Q10**: Need existing checkpoint inventory, source/base identities, metric script and table mapping. Run CPU analysis only if weights exist.
- **Q11**: Measure and report 130M/300M exact-SVD cost first; honor design decision gate before larger registrations.
- **Q12**: Keep FAILED marker; source must confirm whether already completed elsewhere. If still required, restore missing smoke schedule and full closure, verify hashes and restart under documented recovery.

All future GPU work takes idle devices under the existing locks. Reconcile source ownership first;
never transfer only the unfinished arms of a partially executed block to a different host class.
New host registrations require a dated amendment written before the run. Preserve frozen code/data,
all attempts and failure markers; retain weights before pruning, package and verify off-host results.
No third cell attempt without the project's explicit recovery procedure.

## Blockers for the source operator to resolve

**B01 — VarTrace smoke input missing (confirmed).** At 2026-11-28 22:56:46 Asia/Shanghai,
`prepare_e4f_campaign.py` failed during smoke registration with FileNotFoundError:
`/research/nfs_liu_1736/wang.21020/Muon_reasoning/data/rr_vartrace_v1_E1_osu/schedules/schedule_k0_s20261022.jsonl`.
The chain reports `CHAIN STOPPED: vartrace/1.2b: smoke registration failed`.
Provide the original file with authoritative SHA256 and the full smoke/runtime dependency closure,
including indirect builder inputs. Do not substitute the formal k2 schedule. First answer whether this
local 36-cell block is still needed, given the new summary's complete VarTrace table.

**B02 — source/global result reconciliation.** Please import the already packaged local iGSM results
into the paper aggregation, update the outstanding inventory, and report current k2-o21 completed IDs
and original host class. Provide current spectral campaign ownership and counts to avoid duplicate runs.

**B03 — additional experiment inputs.** This host currently has the OSU 1.2B bundle, runtime supplement,
and 300M iGSM supplement. The announced 130M supplement has not yet been downloaded here; its absence
locally is NOT a claim that source has not delivered it. On import, verify whether it contains actual
historical LR-grid/S-panel measurements sufficient to reproduce selection; selected LR values alone
are not a reproduction test. Source has also documented an unresolved
`rr_surface_v5_scale_20261024/TRAINER_CODE_SHA256.json`; provide original bytes/hash or an explicit
amended registration route. For TwoHop, E1X4, role-wise and dW analysis, provide the designs, cell
manifests, frozen runtime/data/audit closure, model revisions and existing-weight inventories listed
in the queue. These designs are not present in the imported frozen trees.

**B04 — checkpoint uploader interrupted.** Last persisted status 2026-11-28T16:53:26Z
(2026-11-29 00:53:26 Asia/Shanghai): 40 verified cells, 711275482720 unique archived bytes.
Active object: `e4f-igsm-1p2b-M-o-k2-o22`, 14400000000/18923809512 remote-verified bytes;
4123809512 bytes uploaded but not committed in that status. Resume from verified receipts, not from
an assumption these pending bytes survived remotely. Do not delete remaining local weights.
The public archive is `WUrbane/rebindeval-h100x-results-20261128`.

**B05 — runtime restart / hostname migration.** Current container started around 2026-11-29 02:46
Asia/Shanghai; hostname is `1fd31bf050ef4d858831bb4c09ae81a1-taskrole1-0`, different from the prior
launch handoff. All prior PIDs are stale. Revalidate absolute-path aliases, env HN checks, locks,
credentials availability and registered host identities before launch. Do not rewrite frozen campaigns
to bypass the hostname guard. Platform stop reason is not available in this container's startup logs;
please supply platform instance events/termination reason if diagnosing the shutdown.

**B06 — stale published live status.** `H100X_LIVE_STATUS.json` records 68/72 at
2026-11-28T13:14:25Z; publisher later logged three consecutive GitPublicationError events.
It is historical, not evidence that jobs are still running. Restore publishing with verified current
process identities after recovery, and supersede this snapshot with a new measured report.

## Evidence on permanent storage

- `RebindEval-results/igsm_20261128/ACCEPTANCE.json`
- `RebindEval-results/igsm_20261128/part_h100x_check.json`
- `RebindEval-results/igsm_20261128/OFFHOST_RECEIPT.json`
- `RebindEval-results/igsm_20261128/SPECTRA_OFFHOST_RECEIPT.json`
- `RebindEval-results/checkpoints_20261128/STATUS.json`
- `RebindEval-results/vartrace_20261128/FAILURE_REPORT.json`
- `RebindEval-frozen/project/reports/RR_E4F_20261121/chain_h100x_vartrace_1p2b_k2o22.log`

All paths above are relative to `/gemini/user/private`. Readback success is recorded by the prior
controller; this inventory did not re-download the remote archive.

## Source reply / next pull

Please answer B01–B06 in a new committed resolution file, with bundle locations, immutable revisions,
hashes, campaign ownership and any registration amendments. After the operator reports that solutions
are pushed, pull main, reconcile the reply against this queue, verify inputs and launch only eligible
jobs. Unblocked CPU preparation can proceed independently; a queued row is not a claim of a running job.
