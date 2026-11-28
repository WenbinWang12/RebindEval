# Amendment: H100X off-host archive is public (2026-11-28)

## What changed

The off-host archive `WUrbane/rebindeval-h100x-results-20261128` (HF dataset,
uploaded through `hf-mirror.com`) was switched from **private to public** at
about 08:37 UTC on 2026-11-28, and all later uploads go to it publicly. This applies to
formal checkpoints and the result/spectra packages.

## Why

- At 08:22 UTC the checkpoint uploader stopped with HTTP 403. The server
  message was `Private storage limit reached for user WUrbane`
  (`x-error-code: StorageLimitReached`). The account is on the free plan,
  and the repository held 90.4 GB of committed private data at that point.
- Full formal checkpoints are about 19 GB per cell. All 72 iGSM cells plus
  72 VarTrace cells need about 2.7 TB, which is far over the private quota.
  The result packages for this same repository would also have been refused,
  so iGSM acceptance would fail and VarTrace would not start.
- The operator (repository owner) directed: upload publicly, and make the
  previously uploaded content public too.

The earlier HTTP 429 exits (21:40 UTC on 2026-11-27) happened as the account
neared this quota. Rate-limit handling was hardened separately; see the
uploader below.

## Pre-publication check

Before the visibility flip, this content was scanned for credentials. The scan
looked for HF, GitHub, AWS and WandB key patterns, private-key headers, and the
exact live HF and WandB credentials. Nothing was found.

- All 298 local copies of the non-weight files that had been uploaded,
  including every member of the smoke ZIPs.
- The pickle metadata of a formal checkpoint, `data.pkl`, read without loading
  any tensors. It contains only on-host paths under `/gemini/user/private/...`.

## Acceptance semantics

- Visibility is explicit. `archive_h100x_checkpoints.py --visibility public`
  and `h100x_pipeline.py --archive-visibility public` require the live
  repository to be public. Both default to `private`, and a mismatch in either
  direction fails before upload.
- New receipts record `"private": false, "visibility": "public"`.
- Evidence written while the repository was private keeps
  `"private": true` and stays valid. That applies to the receipts for cells
  `M-none`, `M-q`, `M-k` and `M-v` (k0-o22) and to the smoke archive. Evidence
  that says `private: false` without `visibility: public` is rejected.
- Restoration (`restore_h100x_checkpoints.py`) reads pinned revisions and
  works whether the source is private or public.
- All other guarantees are unchanged: the HF mirror endpoint, pinned-revision
  per-part LFS size/SHA256, manifest and recovery-receipt readback, formal
  checkpoints only, and no local deletion.

## Uploader changes made in the same session

- HTTP 429 handling. Retry-After is honoured, up to 30 minutes. Without it,
  backoff is exponential: 60 s doubling, capped at 15 minutes, 10 attempts.
  All upload workers share one cooldown. In watch mode, an exhausted transient
  retry triggers a 15-minute cell cooldown and a resume from saved part
  receipts, at most 8 times per cell. Refusals such as 403 still stop at once.
- Parts are preuploaded as LFS and committed 12 per HF commit
  (`--commit-parts`, default 12) instead of one commit per 400 MB part.

## Process changes (no experiment process touched)

The keep, work and iGSM chain processes and their GPU workers were not
signalled. Restarted:

- the checkpoint archiver, now in public mode
- the supervisor, adding `--archive-visibility public`
- the status publisher, reloaded with code that accepts public receipts

Scripts and history are in `RebindEval-assets/restart_public_archive_20261128.py`
and `H100X_LAUNCH_20261128.json` (`*_history`, `checkpoint_archive`).

## Caveat

HF public storage is best-effort. A multi-TB public dataset may still be
limited or flagged by HF, so watch the uploader for new refusals.

## Addendum (about 13:45 UTC): VarTrace starts before iGSM checkpoints finish

At 13:28 UTC iGSM training and evaluation stood at 68/72, while only 22/72
checkpoints were archived (about 16 min per cell). The old rule held VarTrace
until every iGSM checkpoint was off-host, which would have left the H100s idle
for about 12 hours. The operator authorized two changes:

1. Checkpoint upload concurrency was raised from 2 to 4 workers
   (`--upload-workers 4`). 429 handling (shared cooldown, resume from
   receipts) is unchanged.
2. Early task02 launch. The supervisor now runs with
   `h100x_pipeline.py --next-on-result-archive`. Once iGSM passes its full
   local verification and **both result packages are verified off-host**, it
   launches the VarTrace chain, without waiting for iGSM checkpoint coverage.
   - The launch also starts a detached finalizer,
     `--finalize-checkpoint-acceptance`, with a separate lock and log at
     `igsm_20261128/checkpoint_finalizer.log`. The finalizer keeps checking
     iGSM checkpoint coverage and sets `acceptance_complete: true` in
     `igsm_20261128/ACCEPTANCE.json` only when all 72 iGSM checkpoints have
     verified receipts.
   - Before that, `ACCEPTANCE.json` shows
     `status: LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE` and
     `task02_launched_before_checkpoint_archive: true`.
   - `TASK02_LAUNCH.json` records
     `task01_acceptance_complete_at_launch: false` and the finalizer PID.
   - Without the flag, behaviour is unchanged.
   - **iGSM is still only "accepted" once all 72 checkpoints are off-host.**
     The checkpoint requirement was not removed; only VarTrace's start was
     moved earlier.

A related fix: the VarTrace supervisor that the iGSM supervisor `exec`s now
inherits `--archive-visibility`. Before this fix it would have defaulted to
`private` and refused to upload VarTrace result packages to the public
repository.
