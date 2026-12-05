# H100X H7 activation — 2026-12-06

Accept H7 at upstream ecd5972. The operator requests execution of the newly assigned
experiments. Eight H100 GPUs 0–7 are visible and idle; prior VT3H offset-16 MAIN is
48/48 complete and archived. No H1 worker is interrupted. The 300M H1 grid/extension
has a FINAL decision; its remaining block work and H3–H6 are not claimed complete.

H7 uses a new report root `reports/RR_VT3H32_H100X_20261206` in the existing verified
VT3H project, and final data path `data/rr_vartrace_v3_harder_d1013`. Original runtime
files remain unchanged; the new registrar is derived alongside the original and
must match d912abaab77e1bf47dab5db8d7f145c2cd75c25d8ca0006c9a93d1d8cadc3f7c.
New smoke, separate A/M pilot run roots, and fresh A/M MAIN roots prevent checkpoint
reuse. Microbatch 16, global batch 64, fixed design learning rates, all original
smoke/gate/training/evaluation checks. All 108 JSONL files must match upstream bytes;
JSON paths and auditor sibling-object key ordering are normalized only for comparison,
never by editing the compiled data. All 12 data audits must pass.

Pilot uses four GPUs 0–3, two source campaigns, exactly four formal cells. The
unmodified current pilot_calibrate.py is invoked with --read mean only. Publish its
entire stdout. Parse exactly one GATE line: accept/too_easy starts 48 MAIN cells at
offset 32 across GPUs 0–7; too_hard/split stops and records the required follow-up.
No fallback compilation, pilot result reuse or automatic scientific retry.

Checkpoint archiver is derived from the previously used H100X VT3H archiver by only
changing report root, study string and discovery to include PILOT plus MAIN. Smoke
is excluded. Upload to the existing public dataset in campaign-hash namespaces;
keep all local checkpoints/weights and per-item files, including world 0 exports.
Final package <30 MB includes campaigns, statuses, COMPLETE files, audit and runtime
provenance; acceptance requires all 52 formal checkpoint receipts and package readback.

Blinding disclosure: this turn has not computed or viewed per-optimizer numbers of
the 1.2B offset-16 grid. Available prior controller/acceptance records report no such
analysis and no VT3_RESULTS artifact was found in its result directory. That is an
audit of available evidence, not a claim about unseen sessions. No 1.2B optimizer
contrast will be computed before the offset-32 pilot verdict is persisted.
