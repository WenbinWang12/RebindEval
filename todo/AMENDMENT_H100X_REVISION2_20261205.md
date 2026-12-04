# H100X revision 2 execution amendment — 2026-12-05

Read assignment revision 2 at `0ec1268`; execute H1–H6 with exactly its ownership.
H4 is **1.2B only, 16 cells**; H6 is **1.2B only, 8 cells**. No E1X4 300M/520M
registration here. A100's H2 fallback is stopped; H100X solely owns VT3H1.2B.

## Direct operator correction: cancel duplicate coverage

The operator explicitly instructed: "重复的你直接取消就好了，重复的就不用跑了".
This supersedes the earlier instruction to finish coverage as replication.
Coverage controller and both drivers were stopped before terminating their workers/descendants.
At cancellation 4/48 cells had completed. All existing results and checkpoints remain; existing
archive process may finish uploading produced checkpoints. No more coverage training/evaluation,
no automatic retry, no claim of a completed replication tranche or additional independent blocks.
Cancellation receipt preserves process identities and each observed cell state; frozen campaign
and worker records were not rewritten. Cancellation receipt overrides their stale running fields.

## H1 unblocked, first production use of spectral runner

A100's original five gate evidence files verified against shipped SHA256SUMS and installed at the
original gate's expected paths, without overwriting existing frozen bytes. Audit manifest hash matches.
Prior H1 amendment's missing-input blocker is resolved. Other disclosures remain: 300M contrasts
cross host classes; new S-enabled H100X grid/selected cells authoritative, old A100 no-S grid only
replication, never averaged into selection. CPU historical known-answer receipt remains required.
Microbatch16, global batch64. Grid16, at most three extension rounds, original eligibility/selection.
Retain full checkpoints and final weights, compute dW spectra; public archive/readback required.

The H1 E4F workers and S lanes use persistent lock paths whereas VT3H uses `/tmp` paths. Before
starting H1, every unheld persistent GPU lock was exclusively acquired, preserved under a dated
backup name, and replaced with a symlink to its corresponding existing `/tmp` lock. No active
VT3H lock inode was replaced. Both stacks now acquire the same locks, including S evaluation;
trainer/driver/worker code is unchanged. Evidence: `GPU_LOCK_UNIFICATION.json`.

H3 and H5 runner extensions remain gated by H1's grid, S lanes and first selection. H4 inputs may
be verified/prepared now; schedule after H2 unless cards are free. Publish final iGSM decisions
promptly: OSU's 300M/520M spectral4x depend on H1/H5. Do not run their cells here.
