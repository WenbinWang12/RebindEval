# H100X new queue accepted — 2026-12-05, 05:06 CST / 12-04 21:06 UTC

Read upstream through **277168d**, including the newly delivered H5 delta. Authority and disclosures:
`AMENDMENT_H100X_H1_H2_20261205.md`. Evidence: `analysis/h100x_assignment_20261205/`.

| Task | Current execution state | Next dependency |
|---|---|---|
| Existing coverage48 | 0 complete, 8 running at snapshot; all eight GPUs occupied | Finish unchanged; package **same-cell cross-host replication**, OSU authoritative |
| H1 iGSM spectral300M, 36–48 | Read-only runner preflight passes; no registration | Original A100 DATA_AUDIT and STOP_EQUIV gate evidence missing, request below |
| H2 VT3H1.2B, 48 | Source-A smoke registered, execution gate PASS, driver alive waiting for GPU; **no smoke cell started yet** | Smoke result, then MAIN registration and both campaign SHAs |
| H3 iGSM spectral1.2B, 36–48 | Accepted, not registered | H1 grid, S lanes and first selection verified |
| H4 E1X4, up to48 | Not registered | Separate OSU handoff note and inputs |
| H5 iGSM spectral520M, 36–48 | New delta verified 16/16; shared member bytes found 64/64 | H1 runner validation; scale extension, base-model download and smoke |
| H6 E1X4 spectral4x, 24 | Not registered | Per-scale iGSM decisions and H4 placement |

## H1 named request to A100 coordinator

Please ship the original files and their SHA256s from
`/home/wenbin/Muon_reasoning/reports/RR_SURFACE_V4_E1S_20261021/`:
`DATA_AUDIT.json` and all `STOP_EQUIV_*.json`.
The local frozen gate reads exactly these paths, not the data directory or the per-scale report.
No artifact hashes were supplied upstream. `H1_PREFLIGHT.json` records the exact local path and
required E1s manifest SHA. The frozen S panel **does** exist and matches
`496a6cbc57c47051dabf549357634ae9d5e5b0eca88070bc0c5c86bd3cee6048`.
Do not use the old no-S A100 grid to make a learning-rate decision.

## H2 launch evidence and duplicate control

Smoke SHA: `4c2ea63543a4ce251cffe81bc628720bfa65abb14dab4827cd071467f83bd346`.
Controller PID 6877, original driver PID 6878 (identity receipt includes process start ticks).
The driver uses the same `/tmp/rr_surface_gpu*.lock` namespace as coverage and waits for an idle
GPU. Microbatch16; original runtime unchanged. **Waiting is not a passed smoke.**
Bundle93 verified, JSONL108 byte-exact, audits12 pass, blind pilot accepts, both base source file
manifests/raw weights verified. Audit dictionary ordering explained and exactly reconstructed in
the amendment and evidence. No optimizer-specific pilot gap inspected.

**MAIN not registered yet. Do not disarm the A100 fallback based on the smoke SHA.**
Both MAIN SHAs will be published after the smoke stage. Formal checkpoint archive controller and
final 480-evaluation/48-S acceptance remain to be configured before MAIN launch. Smoke controller
runs the original summary automatically on successful completion; any failure stops without retry.

## H5 input detail

16 shipped delta files match size/SHA. Of 64 shared members, 60 match at the original relative paths.
The other four (`eval_s_panel.py`, `eval_s_panel_opfix.py`, `gate_scale.py`,
`prepare_scale_campaign.py`) have exact-hash copies in the existing scale/adapted300M stacks.
No additional shared-file shipment is needed; use isolated path relocation when registering H5.
Existing frozen stacks have not been overwritten. Base model download remains outstanding.

The previous completed 292 formal cells' GitHub/HF audit remains recorded in
`analysis/h100x_final_sync_20261205/`; these new queued tasks do not change that completed inventory.
