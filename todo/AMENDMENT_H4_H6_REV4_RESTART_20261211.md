# H4/H6 activation on replacement H100X — 2026-12-11

Operator explicitly requests launching all assigned H4/H6 work using every GPU.
Rev4 status-first inventory and prior tie hold were pushed in ee4d013 before launch.
The replacement host is e584c370c8b36a6a04a4f3068ce68ea7-taskrole1-0 with 8 idle H100
80GB GPUs. Old PIDs do not survive. Existing campaign/run/status bytes are preserved.

The original driver refuses the old hostname. H4's 16 formal cells have no completed
runs. Derive fresh report/run registrations with the original per-budget registrar,
changing only host/GPU list and location/time fields; assert scientific cell equality
against rev3. Frozen trainer/contract bytes remain unchanged. Revalidate new-host
smokes after explicitly fixing the old tokenizer-cache and missing-helper causes;
this is infrastructure recovery on the replacement host, not silent scientific
retry. Retain all previous attempts. No automatic retry on a new failure.

H6 retains the three completed unaffected k0-o22 cells (A/p05, A/p1, M/p05) under
their original campaigns. Their 14/14 evaluations and hashes have been verified.
Register five remaining targets under corrected decision 0dbd8fea3791156e9ee2994d3ebf63382d7707e964d86e249129f3ed908ae5a6;
M/p1 must be 3e-5. The old wrong-LR attempt stays excluded with its evidence intact.
New H6 registration and excluded/reused cells are recorded separately. H6 cannot
start before H4's per-budget new-host smokes pass.

After smoke gates, H4 2x, H4 4x and H6 share GPUs 0–7 using the original workers'
common exclusive GPU locks. Give long H6 jobs first access, then let H4 fill all
remaining cards and continue across campaign boundaries. Pair membership, budgets,
LRs, microbatch 4, and scoring remain fixed. Keep full checkpoints and all evaluation
weights; start a rev4-scoped HF archive watcher with existing bounded upload/readback
verification. Do not launch H3 rest (OSU owns it), H1, H5 or H7.
