# H100X accepts OSU pending-work handoff — 2026-12-05

The operator explicitly authorizes H100X to take queued OSU work and run it if
possible. H100X has eight idle H100 GPUs and persistent storage. Accept the
**not-yet-started remainder** of the OSU coverage tranche, subject to a current
cell-level handoff. This is not authorization to count duplicate runs as new blocks.

Latest upstream coverage record: source A complete and read; source M was 16/24,
then resumed, with its merge gated behind full completion. That record is stale.
SSH to OSU H100 from this container times out. Before formal registration, obtain
current CAMPAIGN/STATUS/RUN_STATE and confirmation the transferred units are removed
from the OSU queue. Preserve already-trained weights for evaluation-only retries;
do not retrain them. If all 48 cells finished, no transfer is needed.

H100X now holds the exact 42-file runtime bundle, verified against BUNDLE_MANIFEST;
both local 130M base models match the supplied source file manifests. A derived
source manifest changes paths only. The supplied make_vt3w_registrar.py derives the
world-selectable registrar unchanged. w3–w5 passed all 12 original audits previously.
A local w0/perm_cov smoke dataset is generated and audited solely for runtime
qualification. Run the original four-step/two-optimizer smoke on current hostname
29bb043932fe96560f47b578d24084ed-taskrole1-0, host class h100x, GPUs 0–7, microbatch 16.
No formal coverage campaign is registered until the handoff identifies its scope.

All frozen trainer/evaluator code remains byte-identical. Do not install into the
frozen venv. Preserve source-specific LRs and paired host-class units. Full
checkpoint preservation and result/remote verification are required for transferred
formal cells, with a coverage-specific archive discovery adapter before launch.

## Operator clarification before formal registration

The operator explicitly states “OSU尚未启动任何实验” in this session and directs
H100X to take the work. This current allocation instruction supersedes the stale
repository handoff premise for launch purposes. Register all 48 130M coverage cells,
worlds 3–5, sources A and M, on H100X. Historical GitHub claims of OSU completions
remain preserved and contradictory; H100X cannot independently verify them over SSH.
Do not merge any subsequently received duplicate OSU cells with these as extra
blocks: choose one authoritative execution per world/source/optimizer/regime and
record that choice. This discrepancy is disclosed, not erased.

Use two fresh source campaigns on the eight idle GPUs; both drivers share exclusive
GPU locks. Smoke must pass before formal gates. Full checkpoints are retained;
coverage-specific archive discovery and provenance binding are derived from the
existing H100X uploader. Archive to the existing authorized public H100X result
dataset with a new campaign-hash namespace, excluding smoke. No local deletion.
