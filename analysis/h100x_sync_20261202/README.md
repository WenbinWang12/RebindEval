# H100X result and checkpoint synchronization — 2026-12-02

All 270 completed formal experiments on this host have verified checkpoint archives:
iGSM 1.2B 72, iGSM 130M 144, VarTrace 1.2B components 36, and VarTrace 1.2B spectral 18
(16 LR-grid trials plus 2 p0 cells). Smoke runs are excluded by the archive contract.
No completed formal cell is pending checkpoint upload.

Hugging Face dataset: https://huggingface.co/datasets/WUrbane/rebindeval-h100x-results-20261128

`LOCAL_ARCHIVE_AUDIT.json` binds every per-cell archive manifest/receipt to the registered
campaign and current trainer manifest. `REMOTE_ARCHIVE_AUDIT.json` independently checks
7,188 existing remote paths at its pinned revision: size plus Git blob hash for JSON,
size plus LFS SHA256 for checkpoint parts and result ZIPs. Two newly uploaded spectral
ZIPs add 2 verified paths (7,190 total across the recorded revisions). Both new ZIPs
were also downloaded and SHA256 checked. This audit did not redownload all checkpoint
payloads. All local checkpoints and original campaign files remain intact.

The previous three experiment groups' six result/spectra ZIPs are remotely verified;
their immutable upload receipts are in the three compact ACCEPTANCE JSONs here.
The new spectral pair and their upload/readback proofs are in
`spectral/SYNC_VERIFICATION.json`. Checkpoint recovery manifests and per-cell COMPLETE
receipts are stored under `checkpoints/cells/<campaign-sha256>/<cell>/` in the dataset.
The full checkpoint archive includes numbered full states and final/best aliases;
weight-only evaluation snapshots are outside the existing archive contract.

## Results available directly in GitHub

- `components/`: 36 cells, 360 evaluations, valid-derivation final-step rescoring.
- `spectral/`: 18 cells, 180 evaluations, 285,696 scored item rows; zero reproduction
  disagreements and zero scoring conflicts. Final-step rescoring covers all 18 cells,
  keyed by stage/block/cell so separate LR trials cannot overwrite each other.
- Both groups include worker/configuration tables, unit/level tables, and checks.

**The legacy `part_h100x_units.csv` and `part_h100x_levels.csv` aggregate all evaluation
steps despite the historical naming. Use `vt_1p2b_final.json` (components) and
`FINAL_RESCORE.json` (spectral) for final-step claims.** The HF result ZIPs include
campaigns, worker status, all-step summaries and final M/G1/G2 item outputs; companion
spectra ZIPs preserve exact DW_SPECTRA.json and DW_SIGMA.npz bytes.

Synchronization is complete for these finished experiments. Scientific work is not:
`CHAIN_DONE_SPECTRAL_SELECTION_PENDING` was written at 2026-12-02 06:49 UTC. The final
LR decision and follow-up spectral campaigns have not run. The old allocation's
remaining 22-cell planning balance is not a verified concrete campaign count.
