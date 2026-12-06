# H1 remaining 300M spectral blocks — 2026-12-07

H1's grid16 and extension1 completed; frozen final decision resolves A/p05=1e-3,
M/p05=3e-5, M/p1=3e-4 and leaves A/p1 unresolved. Register only p0 on k0-o22,
then p0 plus resolved tuned arms on k0-o21, k2-o21, k2-o22: 2 + 3*5 = 17 cells.
Do not rerun grid or unresolved A/p1. Copy final decision to GitHub for OSU.

Fresh registrations use current hostname, same h100x class and original 300M runtime,
original registrar, unchanged template/design/decision, microbatch16. Existing
passing smoke is of the same trainer/size/host class and original gate verifies it.
The outer chain adapter differs only in the 300M runtime directory. H4 uses disjoint
budget GPU partitions; H1 shares the whole pool through existing /tmp GPU locks.
Restart keep/work daemons on the same root and public archive watcher. No frozen
campaign, worker or trainer file changes. A supervisor stops new chain launches
if retention fails; scientific failures are recorded, never retried automatically.
