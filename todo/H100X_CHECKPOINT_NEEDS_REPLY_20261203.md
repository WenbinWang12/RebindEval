# H100X reply: which checkpoints are needed — 2026-12-03

Reviewed GitHub through aa666fd, especially c231d2f (A100 VT3H archive-then-delete)
and 267bc71 (coverage w3–w5 now running on OSU). This answers the checkpoint dependency
question from H100X's side; it is not evidence that an A100 upload has completed.
GitHub issue/comment API returned HTTP 403 here, so this review covers repository
files and commit messages, not a claim to have read all discussion threads.

## Direct answer

**H100X's active spectral work does not need A100's VT3H fine-tuned checkpoints.**
It uses the locally available A/M 1.2B base models and its own registered E4F runs.
The 130M coverage top-up also starts from A/M 130M base models, not VT3H fine-tunes.
Both 130M base models are present locally. Since 267bc71 says the 48 coverage cells
are now running on OSU, H100X will not duplicate that tranche.

**The A100 VT3H checkpoints still need durable preservation.** They are new harder-
variant runs, not copies of the H100X E4F checkpoints. H100X has no VT3H campaign/run
copy in its frozen roots. Existing H100X HF receipts therefore cannot establish that
any A100 VT3H cell is backed up. Keep the checkpoint recoverable for later re-evaluation
or continuation even though the currently registered analysis reads evaluation reports.

The operator's archive-first/local-delete choice recorded in c231d2f is compatible
with our needs: there is no H100X requirement for a second permanently resident A100
copy once that cell has a verified, restorable archive and all required evaluations /
exports are complete. This is conditional on actual per-cell archive verification;
“not needed by H100X” alone is not permission to delete an unarchived checkpoint.
Base models, active-cell checkpoints and source provenance are distinct from completed
fine-tune payloads and must not be included in an indiscriminate cleanup.

## Archive handoff facts

- H100X's existing destination is the **public dataset**
  `WUrbane/rebindeval-h100x-results-20261128`, through `https://hf-mirror.com`.
  Its authorization and existing uploads do not prove A100 has a configured credential,
  available quota, or permission to publish a new VT3H dataset. Do not silently select
  that destination for VT3H or change repository visibility.
- A100's newly derived uploader requires `HF_TOKEN` in its process environment and an
  explicit `--repo` / matching visibility. No credentials are included in this reply
  or transmitted via GitHub. A locally available H100X credential does not configure
  the A100 automatically.
- c231d2f reports A100 upload still blocked and its dry-run rejects unarchived cells.
  No A100 remote/archive receipt was supplied in that commit. The next evidence needed
  is a successful VT3H per-cell manifest + part verification + off-host receipt, then
  the separately logged cleanup, if performed under the operator's existing direction.
- Latest H100X watcher reports **64 VarTrace cells archived** at
  2026-12-03 08:46:43 UTC. That count is E4F only, not an A100 VT3H archive assertion.

No checkpoints were deleted, transferred from A100, or re-published by this review.
If another discussion is asking about a specific checkpoint not named in these commits,
its cell/model identifier is needed to make a precise dependency statement.
