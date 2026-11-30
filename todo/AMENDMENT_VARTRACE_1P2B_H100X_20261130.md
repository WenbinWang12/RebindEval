# Amendment: VarTrace 1.2B on H100X (components k2-o22, then spectral grid k0-o22)

Written 2026-11-30 00:10 Asia/Shanghai, before registration and before any cell of this root runs.
Basis: `ALLOCATION_20261129.md` (h100x items 2 and 3) and the operator's instruction of 2026-11-29 to
queue every experiment assigned to this host, with Hugging Face sync running automatically in the background.

1. **VarTrace 1.2B components, block k2-o22, 36 cells.** It is a zero start: the 2026-11-28 registration
   (`RebindEval-frozen/project/.../vartrace/1.2b/components/k2-o22/CAMPAIGN.json`, sha256 `bcc57631…`)
   names the previous container hostname `48054ad8…-taskrole1-0`, has zero claims, zero worker statuses,
   and no execution gate. It is **not edited or resumed**; it and `chain_h100x_vartrace_1p2b_k2o22.FAILED`
   stay where they are as the record of the failed smoke registration (missing schedule, since restored
   byte-identically, sha256 `c5586357…`).
2. **VarTrace 1.2B spectral, block k0-o22**: the learning-rate grid (`spectral_lr`, p = 0.5 and 1, both
   sources, Muon LR × {1/10, 1/3, 1, 3}, 16 cells), then `spectral_p0` on k0-o22 (2 cells). Moves the
   h200 plan of `AMENDMENT_E4F_1P2B_SPECTRAL_20261125.md` to h100x as the allocation directs; no spectral
   1.2B cell exists on any host. The remaining spectral blocks are registered only after the selector writes
   `E4F_SPECTRAL_LR_DECISION.FINAL` here, by a separate dated entry.

Registration is new and independent: report project `RebindEval-frozen/vartrace1p2b-h100x-20261130`
(scripts/data/models are links to the verified `project` tree, not copies), run root
`RebindEval-runs/vartrace1p2b_20261130`, host class `h100x`, current hostname at registration,
GPUs 0–7, microbatch 16, tf32, all values from the template `RR_VARTRACE_V1_20261024/1.2b/e1` and
`DESIGN_E4F.json` (sha256 `e069630b…`, unchanged). The frozen chain `e4f_chain_h100x.sh` registers,
runs the original E4F smoke (two cells, four steps) and the execution gate before any formal cell.

The 130M retention daemons (all 144 cells kept and spectra done, accepted 2026-11-29 22:09) are stopped
and restarted on this root, since they hold a host-wide lock. Checkpoints are archived per cell to
`WUrbane/rebindeval-h100x-results-20261128` by a second instance of `archive_h100x_checkpoints.py`
scoped to this root. Nothing is deleted. Fail closed on any smoke, gate, driver or retention error;
no automatic retries of scientific cells; no failure marker is cleared.

## Activation update 2026-11-30T09:22:16.781766+00:00

GitHub main checked at `449e71e`; OSU pause does not cancel this host allocation.
No campaign or scientific cell exists in this new root yet. Register on hostname
`84f9950f98b5d1ce0f1994ec69d6c592-taskrole1-0`, using the four currently visible idle H100 GPUs **0–3**
(supersedes the draft GPUs 0–7 above). Frozen training settings remain unchanged.
Prior iGSM 72/72 and 130M 144/144 archive receipts were revalidated before launch;
remote metadata audit is recorded under `RebindEval-results/prelaunch_20261130`.
Old campaign, failed marker, and archived attempts remain untouched.
