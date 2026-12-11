# Amendment: iGSM 1.2B spectral arms, rest blocks, on OSU H100 (2026-12-11)

**Why.** The 1.2B iGSM spectral learning-rate grid on block k0-o22 is complete on H100X and its decision is final
(`analysis/h100x_rev3_20261207/IGSM_1P2B_FINAL_DECISION.json`, sha256 `5bce1a35…`, commit `83e16c9`). The three rest
blocks were not run anywhere. The user asked on 2026-12-11 to run them on the idle cards of OSU H100 and the A100.

**Decision used, with one correction.** The registered file selects `M/spectral_p1 = 1e-4`. The two candidates
`3e-5` and `1e-4` have exactly equal scores (77.64756944444444 and 77.64756944444446 as floats; both equal 44725/576
in exact arithmetic, see `todo/H3_1P2B_P1_TIE_20261209.md`). `DESIGN_E4F.json` says ties go to the smaller rate, so
the rule selects `3e-5`. The registered decision bytes are not edited. The amended copy
`analysis/igsm_1p2b_spectral_run_20261211/E4F_SPECTRAL_LR_DECISION.json` (sha256 `0dbd8fea…`) differs from the
original only in `M/spectral_p1`: `best_lr = 3e-05`, `best_cell = e4f-igsm-1p2b-M-spectral_p1-lr3e-05-k0-o22`, which
is already run and evaluated on H100X. It records the original sha256 under `amends`.

Final cases after the correction: A/spectral_p05 1e-4, A/spectral_p1 1e-4, M/spectral_p05 3e-5, M/spectral_p1 3e-5.

**Cells.** Blocks k0-o21 (rotation 0, seed 20261021), k2-o21 (2, 20261021) and k2-o22 (2, 20261022). The registrar
(`prepare_e4f_campaign.py --stage spectral`) adds `spectral_p0` at the Muon rate to every block, in addition to the
two final arms per source. So each block is **6 cells** (p0, p05, p1 for each of M and A), and the three blocks are
**18 cells**, not the 12 quoted earlier. The six p0 cells are the design's exact-SVD arm at the Muon rate; leaving
them out would need a change to the registrar, which this amendment does not make. All cells are 1x (682 steps).

**Host and settings.** OSU H100 (`ece-cnc197130s`), GPUs 0,1,2,3, one host class for all three blocks. Microbatch 4
and tf32, as in the 1.2B iGSM components on this host (`h100_1p2b_igsm.env`). Run root `/dev/shm/wang.21020/rr_e4f`.
Chain: `scripts/rr_e4f_stage_tools_20261121/e4f_chain.sh` with the env file
`analysis/igsm_1p2b_spectral_run_20261211/h100_1p2b_igsm_spectral.env` (name `h100_1p2b_igsm_spectral_20261211`).
Log `reports/RR_E4F_20261121/chain_h100_1p2b_igsm_spectral_20261211.log`.

**Not used: the A100.** Its registrar tree has no 1.2B iGSM template or code directory, so a 1.2B run there would
need the template and code copied and a smoke first. Splitting one block across hosts would also break the
one-host-per-block rule. Not done in this run.

**Overlap with H100X.** H100X's allocation (rev3) lists H3, the rest of this same 1.2B spectral grid, as its own work.
H100X has not reported since 12-09 15:02. If it runs the same blocks, the duplicate cells are wasted compute, and this
record is the place to note it.

**Cost.** A 1.2B cell trained about 24,400 s on H100X (plus about 2,500 s evaluation and the spectra keep). Eighteen
cells on four cards is about five waves, roughly 35–40 hours.

**Record.** Amended decision and env file under `analysis/igsm_1p2b_spectral_run_20261211/`. Nothing in this
amendment is committed or pushed.
