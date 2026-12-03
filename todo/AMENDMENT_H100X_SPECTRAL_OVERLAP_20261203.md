# H100X spectral scheduling overlap — 2026-12-03

Operator requests full use of idle GPUs. k2-o22 has two active cells and GPUs 0/3
idle because the outer chain serializes six-cell blocks. LR decisions are final;
k0-o21 and k2-o21 have no scientific dependence on completion of k2-o22.

Before either remaining block is registered, authorize separate chain launchers for
k0-o21 and k2-o21, both on the same H100X host class and GPU pool 0–3. Original
registration/gate/driver/worker and all scientific settings remain unchanged. The
frozen worker holds a host-wide exclusive per-GPU lock for the whole cell and checks
GPU occupancy; competing launchers defer with code 75 without a training attempt.
Pair membership and host-class claims remain unchanged.

Suspend only the old outer shell while its current child driver/workers continue.
The overlap supervisor checks retention identities and failure markers, starts the
two new chains, and resumes that shell only after both finish successfully. The
old shell then observes the completed campaigns and skips them, avoiding duplicate
registration or drivers. Any failure preserves evidence and leaves the old shell
suspended for inspection. On retention failure stop new chain process groups.
Checkpoint preservation and the existing HF archive watcher remain enabled.
