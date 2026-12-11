# H4/H6 running on all eight H100X GPUs — 2026-12-11

Rev4 inventory was pushed before activation (ee4d013). Both new-host H4 smokes
passed their original execution gates, training, evaluations and retained-weight
summary checks. H6 formal work started at 13:46 UTC, and H4 joined at 13:47 UTC.

At the 13:51 UTC inspection all eight GPU slots hold formal workers, with no failed
worker or supervisor record. The active allocation is five H4 2x cells plus three
H6 4x spectral cells. The other 13 formal cells remain in the same shared-GPU queue:
three H4 2x, eight H4 4x and two H6. Every campaign is gated and has a live driver;
H4 4x is waiting for capacity, not a missing dependency. Original per-GPU locks
prevent concurrent workers from sharing a card. Cards are reused across campaigns.

H4 has 16 cells to complete (8 at 2x, 8 at 4x). H6 retains the three already-complete
k0-o22 cases, with all 42 evaluation-step artifacts and hashes checked. Only its
five remaining cells were registered. Both M/p1 targets use corrected LR 3e-5.
Original registered files and the wrong-LR run remain unchanged as evidence.
H3 rest belongs to OSU; no H3 rest, H1, H5 or H7 work is launched here.

The original per-budget trainer/evaluator/contract stacks and microbatch 4 remain
unchanged. H4 registration changes only replacement hostname, GPU list and new
report/run paths; its scientific fields were compared exactly against revision 3.
New H6 inputs bind the upstream amended decision SHA256
0dbd8fea3791156e9ee2994d3ebf63382d7707e964d86e249129f3ed908ae5a6.

Full checkpoints and all evaluation weight snapshots are retained. The independent
HF watcher is active, covering the new H4 and corrected H6 registrations while
reusing the prior archive work directory and existing completed-cell receipts.
Final result packaging/acceptance is still pending; running is not completion.

Early step timing, from a small sample excluding checkpoint-step intervals:
H4 roughly 5.6–6.1 s/step; the first H6 cells roughly 38.5–39.1 s/step (2–3 intervals).
The latter suggests about 29–30 h of training for 2728 steps if sustained, before
checkpoint/evaluation overhead. This is a preliminary estimate, not a measured
full-cell duration. GPU utilization is near 100% during training and dips at loading,
checkpoint I/O and evaluation; eight assigned workers is not an assertion of 100%
SM utilization in every sample.

Evidence and exact PIDs/campaign hashes: `analysis/h100x_rev4_20261211/`, including
both H4 smoke summaries, REGISTERED_CAMPAIGNS.json, ACTIVE_STATUS.json, and the
supervisor/archive launch receipts. No automatic scientific retry is configured.
