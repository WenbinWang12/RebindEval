# H100X revision 2 execution — 2026-12-05 05:35 CST

Read `0ec1268`; direct operator instruction additionally cancels all duplicate work.
This supersedes the older acceptance file's coverage let-finish and armed-fallback statements.

## Duplicate coverage cancelled

Stopped the controller, both drivers and their workers/descendants. **4/48 finished evaluation**;
8 had finished training. All 8 produced full checkpoints have verified public archive receipts;
the coverage archiver has now also stopped. All local outputs, incomplete attempts and frozen
registrations remain. No new independent blocks or completed replication tranche is claimed.
`analysis/h100x_revision2_20261205/COVERAGE_CANCELLATION.json` preserves process identities and
observed worker states; it overrides any stale `running` status left by cancelled workers.

## H1 and H2 executing

- **H1 300M spectral:** five original A100 gate artifacts installed after SHA and bound-manifest
  verification. Read-only preflight and prior-task full acceptance checks pass. Retention keep/work
  daemons and public full-checkpoint archiver alive. Runner PID8227 launched the original smoke;
  both smoke workers started (GPUs1,2). Smoke campaign SHA
  `1ca3ecd163bc6d47e5b929bdce37058d64f0d35c480bac9ce5de3152eb6d7d6d`.
  It automatically runs grid16, S lanes and up to three original extension rounds after smoke passes.
  Selected-rate other-block campaigns still require the resulting decision and subsequent registration.
- **H2 VT3H1.2B:** source-A smoke running (GPUs0,6), no pass claimed yet. Supervisor PID8632
  waits for successful original smoke summary, then registers MAIN A24/M24 with microbatch16,
  checks the four learning rates, runs original formal gates, and starts both drivers. A100 fallback
  is already stopped per revision2; H100X is sole owner. Registration receipt with both hashes is
  written to `todo/H100X_VT3H_MAIN_REGISTRATION_20261205.json` immediately when registered; it must
  then be committed/pushed. Public archiver PID8631 is ready. Finalizer requires 48 complete cells,
  480 passing evaluation records, all48 S records and verified full-checkpoint/public-package
  receipts. No optimizer gap is read early. Full checkpoints are retained locally.

H1's persistent GPU locks now alias the exact `/tmp` lock files used by H2. Exclusive checks were
made before replacing inactive persistent lock paths; active H2 lock inodes were unchanged. Both
registered stacks remain unchanged. Evidence: `GPU_LOCK_UNIFICATION.json`.

The initial H1 launch preparation found the old documented task02 acceptance path absent; before
any daemon/registration launch it was corrected to the actual verified
`vartrace1p2b_20261130/components_acceptance/ACCEPTANCE.json`. No gate bypass or failed-cell retry.

## Remaining ownership and preparation

| Task | Scope | State |
|---|---|---|
| H3 | iGSM spectral1.2B, 36–48 | wait H1 grid/S/first selection; then extend runner |
| H4 | E1X4 1.2B 2×/4×, **16** | delivered inputs verified (61 file/member checks); isolated root prepared; not registered; after H2 unless cards free |
| H5 | iGSM spectral520M, 36–48 | delivered delta/shared bytes verified previously; wait H1, then scale extension/model download/smoke |
| H6 | E1X4 spectral4× 1.2B, **8** | wait H3 final decision and H4 |

No E1X4 300M/520M campaigns are registered here; they belong to OSU. Publish the final H1/H5
spectral decisions promptly to unblock OSU's spectral4× work. H4's OSU audit/stop-equivalence
artifacts are isolated from H1's A100 artifacts; their different bytes are not interchanged.

Validation: VT3H archive discovery/identity tests 2/2 pass; H1 preflight/prior-task acceptance pass;
H1/H2 live process receipts and H4 verification under `analysis/h100x_revision2_20261205/`.
