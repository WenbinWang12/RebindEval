# H100X progress and new-task readiness — 2026-12-03 task date

Update 2026-12-03 05:54 UTC: the missing coverage runtime bundle has arrived and all 42 files pass hash/size verification. The A100 harder pilot has accepted and its 300M full grid is running. See [current H100X status](H100X_PROGRESS_20261203_0551.md); the dependency statements below are historical.

Pulled main through 72bf4bf, including the external-cluster runbook and parsed pilot
gate. Machine UTC currently reports 2026-12-02 18:xx; measured timestamps in the
JSON evidence are retained rather than changed to match the conversation date.

## Current spectral work

The four first-round LR extension cells completed without failure. All four cases
are resolved after one extension round: A/p05=3e-5, A/p1=3e-5, M/p05=1e-5,
M/p1=1e-5. FINAL written at 2026-12-02 16:04:23 UTC (00:04:23 CST Dec 3).
Full point scores and the exact decision are in `analysis/h100x_progress_20261203/`.

The continuation chain has started spectral k2-o22 (6 cells), with 4 training and
2 waiting at inspection. k0-o21 and k2-o21 follow, up to 12 more cells. All four
GPUs are occupied. Thus 18 remaining cells: 4 running, 14 waiting. The previous
54 VarTrace cells plus 4 extension cells are complete; the archive watcher now
reports 58 archived. The Dec 2 remote audit covers the prior 54; this update does
not claim a fresh independent remote audit or final result package for extensions.

## New work from the external-cluster runbook

Priority: 48 coverage cells at 130M, worlds 3–5, both sources. H100X has both 130M
base models. CPU preparation is now done in a separate persistent root:
`/gemini/user/private/RebindEval-frozen/coverage130m-h100x-20261203`.
Unmodified packaged generator/audit/analyzer plus frozen v1 dependencies were copied
with per-file provenance. World/rotation/seed: (3,3,20261022), (4,0,20261021),
(5,1,20261021). All 12 regime-worlds passed the original audit at final paths.
Full audit records are published with this update. No GPU experiment registered.

### Concrete missing runtime inputs

Neither this host's frozen project nor the GitHub package contains the complete
`scripts/rr_vartrace_v3_coverage_20261026/` runtime. Missing dependencies include
`vt2_generate.py`, `vt2_eval.py`, `worker_vt2.py`, `run_vt2.py`, `gate_vt2.py` and the
coverage-specific smoke/trainer hash closure. The packaged M-source registrar also
requires a derived worlds-3–5 registration; the A-source 4-scale registrar/runtime
is not present. Do not substitute the E4F trainer/evaluator or copy M-source LRs to A.
Checked the existing private HF transfer repo `WUrbane/rebindeval-transfer-20261127`:
16 files, no coverage/vt3/December bundle. This is an input dependency, not a GPU
launch queue: the 48 cells are prepared but **not automatically scheduled yet**.

To enable registration, transfer the full frozen coverage runtime and its provenance,
plus the 4-scale registrar/design that carries A-source settings, using the existing
private transfer channel. Preserve hashes. Then derive host/world/source registration,
run smoke/gate, and start after the active spectral queue frees GPUs. Correct LRs:
M: AdamW 3e-5 / Muon 3e-4; A: AdamW 1e-4 / Muon 1e-3. Analyze with original
`vt3_analyze.py`, including the fixed 0.29 equivalence margin and all six worlds.

Harder variant: the package reports the A100 pilot running and assigns its full
144-cell tranche to A100, conditional on the blind parsed pilot gate. H100X has no
pilot result or full derived runtime, and no 300M/520M base checkpoints. Do not
start a duplicate pilot or bypass the gate. Role-wise remains on OSU; partial-move
is explicitly deferred. The 144 cells are not counted as H100X-assigned work here.
