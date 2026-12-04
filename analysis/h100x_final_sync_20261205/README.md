# H100X final spectral publication and archive audit

All 292 formal cells completed on H100X have verified checkpoint archive receipts:
iGSM 1.2B 72 + iGSM 130M 144 + VarTrace 1.2B 76. The full VarTrace spectral set is
40 cells (16 LR grid, 4 extension, 2 k0-o22 p0, 18 remaining-block cells); components
are the separately accepted 36 cells.

The previous spectral publication held only the first 18 cells. The FINAL_20261205
result and spectra ZIPs now cover all 40, including the missing 22. Both were uploaded
to https://huggingface.co/datasets/WUrbane/rebindeval-h100x-results-20261128 and downloaded
at their immutable revisions for size/SHA256 verification. See OFFHOST_RECEIPT and
SPECTRA_OFFHOST_RECEIPT. Earlier packages remain intact; the final package supersedes
the initial spectral subset rather than representing 40 additional experiments.

Validation: 40 cells, 400 evaluation steps, 634,880 item rows, zero units not
reproduced, zero scoring conflicts. Independent final-step rescoring retains all
40 unique stage/block/cell IDs and has zero conflicts. All 40 spectra pairs hash-match.
The two final ZIPs passed CRC checks and contain final M/G1/G2 item outputs, evaluation
summaries, campaign/worker provenance, and exact DW_SPECTRA/DW_SIGMA in the spectra ZIP.

A fresh remote audit at revision 7eafeba686e150fc3cf8c53b9aecd9226574794a checks all
8,028 expected paths: checkpoint chunks and result ZIPs by LFS SHA256 + size,
JSON manifests/receipts by Git blob hash + size. Zero errors. This includes 292 cells
and 10 ZIPs (three older experiment groups, initial spectral subset, final spectral).
This is remote metadata evidence, not a full redownload of every checkpoint chunk.
Both newly published ZIPs have independent full-byte download evidence.

Tables in this directory are available directly in GitHub. The historical unit/level
CSV tables aggregate ALL evaluation steps. Use FINAL_RESCORE.json for final-step
claims, not these accumulated tables. No checkpoint or prior evidence was deleted.
