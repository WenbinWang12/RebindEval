# H4 E1X4 1.2B activation — 2026-12-07

Continue assignment revision 2 after H7 completed and archived. New container hostname
1bce5d540d64a7a66c16700f7b4721d6-taskrole1-0 has eight idle H100s. Register fresh
H4 campaigns only: smoke per budget, then E1long eight cells on GPUs 0–3 and E1x4
eight cells on GPUs 4–7. Original LR table, microbatch 4, global batch64, source
manifests, data, trainer and evaluators unchanged. Scope remains 1.2B only.

Create separate derived runtime directories: registrar/gate root points to the
already verified H4 input root; registrar adds current h100x host, Python and GPU
partition. Worker omits only --delete-weights, preserving all evaluation weights for
later spectra/export. Trainer/hash closure unchanged. Preserve per-file provenance.
Original budget-specific smoke summary and execution gate must pass before MAIN.
Never edit a registered campaign, retry failed scientific cells, or delete weights.
A separate public archive watcher uses campaign-hash namespaces, original part
verification/readback, E1X4 extension/budget/rotation/seed identity fields. Retain
all local files. No duplicate coverage or OSU-owned 300M/520M work.
