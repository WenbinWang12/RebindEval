# H100X VarTrace activation — 2026-11-30

Upstream synchronized before launch: `449e71e` (`OSU_PAUSED_20261129.md`). The OSU pause does not cancel H100X's assignment. This container exposes four H100 80GB GPUs, 0–3; the draft eight-GPU allocation was corrected before registration.

## Prior uploads checked

Both local provenance verification and fresh pinned Hub metadata verification passed:

- iGSM 1.2B: 72/72 full checkpoint archives; 720 evaluations and 72 spectra.
- iGSM 130M: 144/144 full checkpoint archives; 1,440 evaluations and 144 spectra.
- All four result/spectra ZIPs and all checkpoint manifests, recovery receipts and object parts: **4,816/4,816 files** present, sizes and Git-blob/LFS SHA256 values match.
- Remote dataset `WUrbane/rebindeval-h100x-results-20261128`, revision `3797d4cc377512aaf873001658068901362bbe14`.
- These are remote metadata/hash checks, not a fresh download of terabytes of payload. The original per-cell readback evidence also revalidated locally.
- Audit evidence: `/gemini/user/private/RebindEval-results/prelaunch_20261130/{LOCAL_ARCHIVE_AUDIT,REMOTE_ARCHIVE_AUDIT}.json`.

## Queue

Independent root: `/gemini/user/private/RebindEval-frozen/vartrace1p2b-h100x-20261130`.
Outputs: `/gemini/user/private/RebindEval-results/vartrace1p2b_20261130`.

1. Two original smoke cells, four steps each.
2. Components k2-o22: 36 cells, 682 steps, original ten evaluation steps.
3. Spectral LR grid k0-o22: 16 cells.
4. Spectral p0 k0-o22: two cells.

The last two items register only when reached. Subsequent tuned spectral blocks require the actual LR decision and a separate amendment; they are not silently registered with guessed rates.

Full-checkpoint archiver is active with four upload workers, public visibility as previously authorized, no smoke checkpoint uploads, and no local deletion. Component finalization is scheduled after smoke recovery: all 36 cells, spectra, final-step valid-derivation rescoring, packaging, result/spectra uploads and checkpoint coverage must pass before acceptance.

## Infrastructure failure and repair

Both smoke cells' first attempts exited before model training with `ValueError: Training rows differ from the registration`. All frozen SHA256 values matched. The manifest names `/root/work/R/data/rr_vartrace_v1_E1`, while this OSU template names `.../rr_vartrace_v1_E1_osu`; the two copies are byte-identical but resolve to different paths, violating the trainer's canonical-path contract.

Only the external `/root/work/R` compatibility alias was redirected through `/gemini/user/private/RebindEval-path-aliases/root-work-vartrace-20261130`. Its `data/rr_vartrace_v1_E1` now resolves to the OSU copy; all other entries preserve their prior targets. No frozen campaign, data, trainer or evaluator was modified. Both smoke and formal full-schedule contract probes now pass (43,648 events each).

`recover_vartrace_smoke_20261130.py` executes exactly attempt 2 of the same smoke campaign. A second failure stops recovery. Only after the original smoke summary passes does it preserve the old failure marker and launcher evidence in `resolved_path_failure/` and restart the controller. Attempt-1 worker logs and history remain in place. This is verified failure resolution, not a bypass of a failed smoke.

Current stage: both original smoke cells passed attempt 2, including training and both evaluation checkpoints. Formal execution gate passed and the 36-cell component driver started at 2026-11-30 09:39 UTC (17:39 Asia/Shanghai). Check `CONTROLLER_STATUS.json`, `components_acceptance/PROGRESS.json`, and `checkpoints/STATUS.json` for live state. The component finalizer is running.

## Latest measurement — 2026-11-30 15:54 UTC

Upstream refreshed to `8dc281f`. Components: 24/36 complete, four evaluating, eight queued;
250/360 evaluation checkpoints, 27/36 spectra, 25/36 verified full-checkpoint archives.
No formal failures or active failure markers. Chain, retention, uploader and finalizer identities
verified alive. Full acceptance remains pending. See [snapshot](H100X_VARTRACE_STATUS_20261130.json).
