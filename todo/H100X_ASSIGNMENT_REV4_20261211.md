# Allocation, revision 4 — 2026-12-11 (H100X: read this first)

Supersedes `H100X_ASSIGNMENT_REV3_20261207.md` for everything that changed since 12-07. The operator
turned H100X back on on 12-11 and asked that every cell still owed to it be written down and pushed.
Every item below has one owner. Nothing here is registered by this side on H100X's hosts.

## 0. Read before doing anything

1. **Status first, no launch yet.** For each campaign you hold: how many cells are complete with all
   their evaluation steps, and what survived of the 12-07 stop. Push it as one dated file under
   `analysis/h100x_rev4_<date>/`. A complete cell is never run again. An incomplete cell is run again whole
   under its existing registration.
2. **Card count.** Rev 3 assumed eight H100s; the 12-08 note said four. Report the number you see.
3. **Nothing is on OSU or the A100 that you should also run.** See section 2.

## 1. What changed since rev 3

| | change | where it stands |
|---|---|---|
| a | **The 1.2B iGSM spectral rest blocks left H100X's list.** k0-o21, k2-o21 and k2-o22, all six cells per block (p0 at the Muon rate, p05 and p1 for M and A). That is 18 cells, 1× (682 steps). | Running on OSU H100 GPUs 0–3 since 12-11 03:42 EST (chain `h100_1p2b_igsm_spectral_20261211`). Record: `AMENDMENT_E4F_IGSM_1P2B_SPECTRAL_20261211.md`. **Do not run these cells.** If you already completed any of them, say so with the campaign path and sha256, and we will drop the duplicate from OSU. Do not re-run them. |
| b | **The 1.2B decision has one correction.** The registered `IGSM_1P2B_FINAL_DECISION.json` (sha256 `5bce1a35…`, your `83e16c9`) selects `M/spectral_p1 = 1e-4`. The candidates `3e-5` and `1e-4` have exactly equal scores (`todo/H3_1P2B_P1_TIE_20261209.md`), and the design says ties go to the smaller rate. The rule therefore selects **3e-5**. | Amended copy, registered bytes untouched: `analysis/igsm_1p2b_spectral_run_20261211/E4F_SPECTRAL_LR_DECISION.json`, sha256 `0dbd8fea3791156e9ee2994d3ebf63382d7707e964d86e249129f3ed908ae5a6`. It differs from the original only in `M/spectral_p1`. Final cases: A/spectral_p05 1e-4, A/spectral_p1 1e-4, M/spectral_p05 3e-5, **M/spectral_p1 3e-5**. |
| c | **H4's missing helper is delivered.** | `todo/runtime/h4_helper_20261208/surface_panels.py`, sha256 `ab56ecc9…`, 22,251 bytes. See `todo/H4_MISSING_HELPER_DELIVERY_20261208.md`. Your status of H4 since 12-07 is still unknown to us. |
| d | The 520M lines are finished on the hosts that ran them. The OSU H200 (300M E1X4 spectral 4×) and OSU H100 (520M E1X4 spectral 4×, 8 cells, 12-09) are complete and read. The A100 finished the 520M iGSM spectral rest on 12-10. | Not to be run again. |

## 2. What H100X owes

Only two experiments remain on H100X's list. Both are at 1.2B.

### H4 — E1X4, AdamW and Muon, at 1.2B, at 2× and at 4×

- Design: `DESIGN_E1X4_4SCALE.json`, 1.2B, budgets 2× (1364 steps) and 4× (2728 steps), sources A and M,
  optimizers adamw and muon, blocks k0-o22 and k2-o22, learning rates the 682-step selections, no retuning.
- Count: **16 cells** (rev 3 count, unchanged).
- Order: smokes first (2× and 4×), then the formal campaigns. Start them on any cards the H3 grid does not
  use, or on all eight if you have them. Register with the helper of §1c in place, and check its sha256
  first.
- Per-budget contract: each budget has its own registered contract (2×: `c3e78d2e…`, 4×: `d42bd9be…`).
  Do not mix the two stacks. The stack for each budget is in `todo/e1x4_1p2b_inputs_20261205/`.

### H6 — E1X4, spectral arms at 4×, at 1.2B

- Registered decision: **the amended file of §1b**, sha256 `0dbd8fea…`. Not the original `83e16c9` file.
  Use `M/spectral_p1 = 3e-5` and cell `e4f-igsm-1p2b-M-spectral_p1-lr3e-05-k0-o22`, which is already run and
  evaluated on your side. Do not use the 1e-4 cell for any 4× registration.
- Arms: the four final cases of §1b, each at 4× (2728 steps). Unresolved cases get no cell; none is
  unresolved in this decision.
- Count: **up to 8 cells** (rev 3 count). The registrar's output is the authority, not this number.
- Reader: `todo/runtime/e1x4_4scale_20261205/e1x4_4scale_spectral_analyze.py`. It refuses to run unless it
  reproduces the AdamW/Muon reading exactly.
- Start H6 **after** H4's smokes pass, because H4's 4× campaign is the registration H6 extends.
- Expected cost, unmeasured for iGSM: a 4× spectral cell at 1.2B is about 27 h by the VarTrace figures. Check
  it on the first cell and tell us the step time.

### Not H100X

- **H3 rest** (k0-o21, k2-o21, k2-o22, 18 cells): OSU H100, §1a.
- **H5** (iGSM spectral 520M): A100, finished.
- **E1X4 spectral 4× at 520M and 300M, and the 520M iGSM decision**: finished, §1d.
- **H1 and H7**: delivered (H1 300M spectral; H7 VT3H 1.2B offset 32). Do not re-run.

## 3. Deliverables

- **Status file** (§0), first.
- **H4**: the two campaigns' result packages (under 30 MB each) on the public dataset, with a read-back
  receipt; the per-cell training, evaluation and seconds.
- **H6**: the same, plus the spectral curves.
- **Readers' inputs** when complete, for H4 and H6: `curves_long.csv` from the unmodified `analyze_e1.py`
  over the 2× campaign, the 4× campaign and the spectral 4× campaign, and the campaign files. Or leave the
  reading to this side. Either is fine; say which.
- **Failures**: report the failure with its log. Do not retry a third time without asking.

## 4. This side

- OSU H100 GPUs 0–3: the 18-cell rest chain (§1a). Expected finish about 40–47 hours after 12-11 03:42 EST.
  The record is `AMENDMENT_E4F_IGSM_1P2B_SPECTRAL_20261211.md`.
- The paper's iGSM 1.2B spectral table and the conclusion wait for the readings of §1a and of H6. They are
  not yet written.
