# H100X verification of the source reply — 2026-11-29

Pulled `d3e8cad15c80bceb9129edb5567bc3c88a242460` with a clean working tree and
fast-forward only. This applies `SOURCE_RESOLUTION_20261129.md` to the local queue.
The companion JSON records measured snapshots and evidence hashes. The 144-cell
130M chain continues; no frozen campaign, runtime file or failure marker was changed.

## Resolved and verified here

**Q04 now passes the actual selector's decision core.** Downloaded the E4CLR
record at private transfer revision `8eababe418b9b7d7cdbedbd26dfb9d772f046469`.
The 1241-byte file matches source SHA256
`f149ba2f3bba71113ce0f0a7cf095f72c035970a7750b8c4249c87f35f1c38cb`.
All 20 measured points were passed to `e4f_select_spectral_lr.py:decide()`:

| Case | Expected | Reproduced | Status |
|---|---:|---:|---|
| A/spectral_p05 | 0.001 | 0.001 | PASS |
| A/spectral_p1 | 0.0003 | 0.0003 | PASS |
| M/spectral_p05 | 0.0003 | 0.0003 | PASS |
| M/spectral_p1 | 0.0001 | 0.0001 | PASS |

`verify_spectral_selector_130m.py` now checks the existing selector implementation
as well as the written rule. The delivered script had a false-positive path:
one valid case could print `ALL FOUR REPRODUCE` because it iterated only over
present cases. It now requires exactly four cases and 20 unique, finite, valid
points, checks the rounded score means, and fails on selector disagreement.
Seven focused CPU regression tests pass.

The derived 300M orchestrator also had an outdated private-only archive check.
It now recognizes the already-authorized public dataset
`WUrbane/rebindeval-h100x-results-20261128` only when receipts explicitly state
`private: false`, `visibility: public`, and `repo_type: dataset`. All coverage,
revision, readback, receipt-equality and package-identity checks remain. Its 12
tests pass, including unauthorized-public and damaged-evidence rejection.

The real record provides the tested grid, S/G1 aggregate scores and marked
decisions in one file; its three evidence roles point to those same original
bytes. No historical campaign or family-level result was constructed. The
receipt explicitly records E4CLR as the source grid and E4S as the experiment
reusing its rates. The orchestration's `historical_check()` accepts this receipt.
Campaign loading, family aggregation, original extension history and larger-scale
execution remain untested by this aggregate-level check.

**B01 / Q12 input and duplicate concerns are resolved.** The delivered 16,207,514-byte
VarTrace smoke schedule matches SHA256
`c55863573778453d1c0fa69323fb1cbf66442e38672d11255c0cb56704128285`.
It is byte-identical to the original file already restored locally. The old
VarTrace campaign's 34 code/data files all match their frozen hashes. Source
confirms k2-o22 is still required. The 36-cell block has zero claims, zero worker
statuses and no execution gate; the old smoke failed before campaign registration.

**B02 / Q01:** Source confirms the completed 72 iGSM 1.2B cells have been imported
into the paper with no overlapping keys. This is source-reported aggregation;
local full acceptance still waits for all 72 checkpoint archive receipts. The
existing uploader and finalizer continue. No rerun is required.

**E1X4 count is reconciled:** 72 = 48 AdamW/Muon cells at 2x/4x plus 24 spectral
cells at 4x, across three scales and two blocks. The 48 have no spectral-decision
dependency, but their runtime/data/model closure has not been delivered here.

## Execution order and remaining local work

1. Keep the authorized 144-cell 130M run first. Its smoke passed and its GPU
   workers continue. Checkpoint archiving runs concurrently.
2. Queue the confirmed 36-cell VarTrace block next. Before launching, write a
   dated amendment and register it at zero in independent report/run directories
   with the current hostname, preserving the old campaign and FAILED record.
   Hardware migration was already authorized. The old campaign names the
   previous container; both driver and worker check that campaign hostname, so
   changing a claim alone cannot fix this case. There are no claims to migrate.
   Source B05's advice about preserving completed claims remains relevant to
   nonzero campaigns, but does not apply to this empty registration.
3. Hand over the retention helpers safely before another project root starts:
   keep/work each hold a machine-wide lock but scan only one root. A second
   controller cannot run alongside the current pair just because a GPU is idle.
   This queue is a dependency plan; no automatic VarTrace launcher is claimed.
4. Run the new 300M spectral grid after its remaining input gates and higher
   priority tasks. Preserve the original k0-o22 selection rule and checkpoints.
   Larger spectral scales still require a measured 300M cost report.

## Inputs still needed from source

**300M spectral is not yet blocked only on compute on this host.** Its template
closure is 63/63 valid (48 code, 15 data), and the historical decision check has
passed, but the original A100 gate still requires these missing files:

- `reports/RR_SURFACE_V4_E1S_20261021/DATA_AUDIT.json`, bound to data manifest SHA256
  `9302212ba8b54a65413434de4a1e371b59a957f949b7f309eed54df1c62fef96`.
- The original passing `STOP_EQUIV_*.json` records in the same directory.

The existing OSU audit belongs to a different manifest and cannot be substituted.
Please relay the A100 originals with hashes. Model verification and the new
host's smoke must still pass at activation.

Please also relay the three offered design JSONs (`DESIGN_BIOFACTS_TWOHOP_4SCALE.json`,
`DESIGN_E1X4_4SCALE.json`, `DESIGN_ROLEWISE_4SCALE.json`) with hashes. Their presence
on the Mac resolves where they are, not their local absence. TwoHop/E1X4 still
need compiled data, audits, templates, pinned models and runtime closure;
role-wise needs the compiler inputs and holdout definition before its data audit.

OSU iGSM 1.2B k2-o21 remains source-owned. Its old 29/36 count is stale: the
corrected inventory's 36 denotes the block size, not a measured number of cells
remaining. Current VarTrace spectral ownership/campaign decisions and the
130M one-epoch weight inventory are also still needed. We do not take partially
completed remote blocks or infer their missing arms from headline counts.

## Evidence locations

All local paths below are under `/gemini/user/private`:

- `RebindEval-incoming/source_resolution_20261129/VERIFICATION.json`
- `RebindEval-results/source_resolution_20261129/INPUT_PREFLIGHT.json`
- `RebindEval-results/source_resolution_20261129/SPECTRAL_130M_RESULT.json`
- `RebindEval-results/source_resolution_20261129/SPECTRAL_130M_KNOWN_ANSWER.json`
- `RebindEval-results/source_resolution_20261129/SPECTRAL_130M_CONSUMER_CHECK.json`

Local command for the measured selector check:

```bash
python3 -I -B todo/runtime/verify_spectral_selector_130m.py \
  /gemini/user/private/RebindEval-incoming/source_resolution_20261129/q04_e4clr_decision_20261129/E4CLR_DECISION.md \
  --output /gemini/user/private/RebindEval-results/source_resolution_20261129/SPECTRAL_130M_RESULT.json
```
