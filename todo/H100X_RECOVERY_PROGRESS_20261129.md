# Work executed on H100X, 2026-11-29

Operator asked us to start everything possible without waiting for source fixes, and not pull GitHub
again until notified. No pull/fetch was performed in this turn. Evidence: `H100X_RECOVERY_PROGRESS_20261129.json`.

## Running

- Checkpoint uploader resumed with 4 workers, using prior immutable remote receipts; actual remote
  verification and new part uploads observed. At restart 40/72 cells were fully archived; live progress has now reached **41/72**.
- Checkpoint acceptance finalizer restarted. It will mark iGSM accepted only at full verified 72/72 coverage.
- Both 130M base models finished downloading at the source-pinned HF revisions and SHA256 digests;
  all 2 source-manifest file hashes match.
  This stages inputs for missing component arms; it does not rerun existing 130M spectral experiments.

## Completed recovery

- Restored three documented absolute-root aliases lost across container restart.
- All 72 formal training manifests and checkpoint alias sets are present and consistent.
- Checked all registered code/data entries of the four imported E4F campaigns: zero mismatches.
- Downloaded and hash-verified `igsm130m_20261128/igsm-130m-inputs.tar.gz` (10,065,005 bytes).
- **Resolved source's missing trainer manifest locally:** the imported A100 copy has exactly SHA256
  `0735cd4633e84302d61aa0a340cf4fee0d9c4efc0952c69fdc8b58760e65c95a`, the 130M template's expected hash.
  Copied it into a separate verified overlay, not any existing frozen code tree. Template closure now **59/59**.
- **Resolved missing VarTrace schedules locally:** 9 files restored from the already imported original
  VarTrace data tree, each matching the original OSU manifest's SHA256, including the smoke k0-o22 schedule.
  No data regeneration, replacement of existing files, campaign edits or failure-marker clearing.
- Selector tests **8/8** and spectral orchestrator tests **10/10** pass (CPU synthetic tests).
- Updated stale live-status snapshot to report the actual failed GPU chain and active checkpoint uploader.

## Remaining source questions (updated; do not resend already recovered files)

1. Historical 130M reproduction is still blocked: the delivered archive contains `E4S_SPECTRAL_AUDIT.json`
   with selected LRs and result-presence booleans, but **no historical candidate-grid campaign,
   original selection decision or candidate S scores**. Send these inputs with hashes. A table of chosen
   rates is not a test of the selection algorithm. No known-answer PASS was manufactured.
2. Is local VarTrace 1.2B k2-o22 still required? The latest summary says all component columns are complete.
   Provide exact completed campaign/block IDs and host class, not just table coverage. Missing schedule
   bytes are now fixed; source need not resend them unless its authoritative manifest differs.
3. Confirm a valid continuation/host-identity procedure for campaigns registered before this container's
   hostname changed. The old FAILED marker is preserved. No GPU retries or campaign rewrites occurred.
4. Remaining designs and inputs for TwoHop, E1X4, role-wise and 130M dW analysis are still needed;
   see queue Q07–Q10. Partial OSU/A100 blocks cannot be moved arm-by-arm to H100X.
5. Source A100 DATA_AUDIT/STOP_EQUIV and historical S input coverage remain prerequisites for 300M spectral.

Local logs live under `/gemini/user/private/RebindEval-results/recovery_20261129/`;
model log: `/gemini/user/private/RebindEval-assets/hf-models/download_130m_20261129.log`.
GPU chains remain stopped pending the above evidence; archive work and model staging are real processes.
