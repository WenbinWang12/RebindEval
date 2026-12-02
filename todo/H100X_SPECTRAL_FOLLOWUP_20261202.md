# VarTrace 1.2B spectral continuation — started 2026-12-02

Round-zero decision is published in `analysis/h100x_spectral_followup_20261202/`.
All four cases pass the G1 eligibility gate, but their best S scores are at the
lowest tested learning rate. Under the frozen rule these are **extension decisions,
not final selected LRs**. Round 1 adds A/p05=1e-5, A/p1=1e-5, M/p05=3e-6, M/p1=3e-6.

Extension campaign registered with four cells, SHA256
`5a1bc76f05bb083d0637b31938731c689323be9baa5000a73a6e5e66b75d4aba`.
Original execution gate passed; driver started at 2026-12-02 08:42:42 UTC on H100X.
Supervisor monitors the original retention daemons. Existing checkpoint uploader
continues watching this root and will archive new completed cells.

The chain automatically selects again after each completed extension round (at most
three rounds). Once no further extension is required, it writes FINAL and starts
spectral blocks k2-o22, k0-o21, k2-o21 under the dated amendment. Up to 18 cells in
those blocks; unresolved tuned cases are excluded. No user confirmation is required
between successful stages. A gate, worker or retention failure stops continuation
and preserves the failure evidence; no automatic scientific retries.

Validation: shell syntax checks passed; existing selector suite 8/8 passed; original
campaign execution gate passed. Launch snapshot is stored alongside the round-zero
decision. Earlier synchronization audit covers only the previous 270 completed cells;
this new campaign is running, not yet claimed archived or scientifically accepted.
