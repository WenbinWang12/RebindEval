# Full checkpoint preservation on H100X

The operator explicitly requested that trained checkpoints also be uploaded to
Hugging Face through the domestic mirror. Result and spectra ZIPs alone do not
meet that request. The destination is the existing private result dataset; the
uploader uses `https://hf-mirror.com`, with authentication supplied only through
the process environment.

This adds an archive requirement to task 01/02 acceptance. It does not alter a
campaign, trainer, evaluator, registered input, learning rate, or GPU schedule.
The uploader runs independently on CPU while the eight GPU workers continue.
All local files remain under `/gemini/user/private`; source checkpoints are not
deleted.

The original trainer writes a numbered full training-state checkpoint, a final
alias, and sometimes a best alias. Byte-identical aliases share one archived
payload while a manifest preserves every original name. Payloads are split into
bounded parts to recover from mirror interruptions. Per-part remote verification
is pinned to immutable HF revisions; the manifest records each part's SHA256,
size, and verification method. Restoration must check every part and the full
assembled checkpoint SHA256 before creating its aliases.

The operator subsequently clarified that only formal experiment checkpoints
should be uploaded. Smoke checkpoints are excluded from upload and remain local.
Formal acceptance additionally requires verified checkpoint coverage of all 72
iGSM cells or all 36 VarTrace cells, tied to the exact campaigns. Future formal
spectral runs are also eligible for archiving. The publisher must retain unknown
packager check values as `null` until measured.

Activated at measured **2026-11-27 20:41 UTC** (the instruction date is Nov 28).
The uploader is waiting for the first completed formal training checkpoint.
There are six local smoke checkpoint aliases and **zero eligible formal
checkpoints** at activation; none of the smoke files was uploaded.

The safe reload replaced only the acceptance controller and status publisher.
The original training chain and retention daemons remain alive, with matching
process identities; all eight GPUs remain occupied by formal attempt-1 training.
See `H100X_CHECKPOINT_ARCHIVE_ACTIVATION.json` and the persistent launch receipt
for identities and source hashes. Checkpoint/archive/restore tests pass 22/22,
pipeline tests 24/24, and publisher tests 12/12. These are code checks, not a
claim of successful checkpoint upload. Real remote verification is pending the
first formal checkpoint. The uploader was reloaded before any formal checkpoint
was available to require a remotely saved and independently verified recovery
receipt as well as the payload and manifest. Packager checks remain unmeasured.

At measured **2026-11-27 20:58 UTC**, the first formal checkpoint
(`e4f-igsm-1p2b-M-none-k0-o22`, 19,225,805,274 bytes) had **8 remote-verified
400 MB parts, 3.2 GB total**, through the mirror. All eight pinned remote LFS
SHA256/size checks passed. This is a partial transfer, not a complete checkpoint
archive or task acceptance. Seven formal cells had passed training and entered
evaluation; zero formal cells had completed all evaluation steps. Smoke uploads
remain zero. `H100X_CHECKPOINT_FIRST_TRANSFER.json` records the pinned evidence.

At measured **2026-11-27 21:16 UTC**, the first formal checkpoint completed its
archive: **49/49 parts, 19,225,805,274 bytes, one full state with three original
aliases**. All pinned LFS SHA256/size checks pass, and both manifest and recovery
receipt were independently downloaded and verified. The actual cell verifier and
pipeline coverage verifier accept **1/72 iGSM checkpoints**. The second formal
cell started uploading automatically. No smoke checkpoint was uploaded.
See `H100X_FIRST_FORMAL_CHECKPOINT_ARCHIVED.json` for immutable revision evidence.

Production exposed slow serial transport and an HF LFS request without a timeout.
Two concurrent parts improved observed throughput; the isolated uploader's
supported HTTP backend now sets 20-second connection and 120-second read
inactivity timeouts. One stalled 400 MB part was resumed using the other 48
verified parts. No scientific cell was retried. Relevant tests now pass 29
archive/restore, 24 pipeline, and 12 publisher checks. All source and staging
payloads remain on permanent storage. Experiment acceptance remains pending.
