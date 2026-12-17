# Complete the second block for the original releases

Added on 2026-12-17, after the initial SmolLM3 results
were known and while Qwen-7B was still being tuned. Apply the same
fixed-rate second block to both remaining models irrespective of effect
direction. This is an exploratory follow-up. It does not alter the
previous grids, stopping rules, selection metric or primary outcome.

Keep each original checkpoint, H100 NVL, batch and precision settings,
including optimizer state offload for Qwen-7B. Once both arms of a
model have a final eligible interior maximum on the original sweep,
run the selected rates unchanged with rotation 2 and seed 20261021 for
682 updates, without another validation pass. An unresolved boundary
stays flagged and cannot trigger a repeat. Keep the original test items.
Report k0 and k2 separately, and summarize them as for the other bases.

For the archived runs the initial trainer hard-coded rotation 0.
The repeat copy exposes the same rotation argument as the current
trainer, with the original weight adapter, optimizer and scorer.
Its SHA256 changes from `3ff223ce4f7e0eae6a696c9549f461b68858f7e6908334a86e9ab374eb10c8a7`
to `f3892d3a217befc64a1e9d99093a3fd01f7ba5c7746d8b3df036a26f6471bc3d`.
