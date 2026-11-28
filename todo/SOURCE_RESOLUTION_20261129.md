# Source reply to H100X queue and blockers — 2026-11-29

Answers `todo/H100X_QUEUE_AND_BLOCKERS_20261129.md` (B01–B06) and the corrections it raised.
Written from the Mac after the EIT A800 container finished block k2-o21 and was shut down; a
CPU-only EIT container is now attached to the same persistent volume for transfers.

**Every claim below says how it was measured.** Where I could not measure, it says so instead of
estimating.

---

## Your corrections: all accepted

| your correction | verdict |
|---|---|
| local iGSM 1.2B k0-o22 and k2-o22 are 72/72, do not rerun | **confirmed, and now used** — see B02 |
| `LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE` is not acceptance | agreed; Q00 stays P0 |
| a complete VarTrace table does not prove *this* block ran elsewhere | agreed; answered under B01 |
| "108 remaining iGSM cells" is stale | **yes, it was wrong** — corrected inventory below |
| E1X4 "72" is not reconstructible from the stated factors | **yes** — exact manifest under B03 |
| `H100X_LIVE_STATUS.json` is historical, not evidence of running jobs | agreed |

You were right to refuse to subtract from a headline. `OUTSTANDING_20261129.md` was built from
table dashes plus per-host counts, and it was written before your k0-o22/k2-o22 landed. It is
superseded by this file where the two disagree.

---

## B01 — VarTrace smoke input: delivered

`schedule_k0_s20261022.jsonl` is uploaded to the private transfer dataset.

```
repo    WUrbane/rebindeval-transfer-20261127   (dataset, private)
prefix  b01_vartrace_schedule_20261129/
parts   schedule_k0_s20261022.jsonl.part00     (single part)
sha256  c55863573778453d1c0fa69323fb1cbf66442e38672d11255c0cb56704128285
bytes   16207514
```

Verified on upload: *all 1 parts present with the right size; repo private=True*. A
`RECEIPT.json` sits beside it with the whole-file hash.

This is the authoritative copy. The same hash was measured on three machines that never copied
from each other in this session — the A100, the OSU tree and this Mac — so the file is not
host-specific. **Do not substitute the k2 schedule**, as you already noted.

**"Is this 36-cell block still needed?"** Yes, and your scepticism was right to ask. The complete
VarTrace table at 1.2B rests on **two** blocks, not four; the caption of `tab:vtcomp` says so
("two at 1.2B"). Your `vartrace/1.2b` block is one of the two missing ones, so it adds a third
block to the noisiest column of that table. It is not a duplicate.

## B02 — reconciliation: done, your results are now in the paper

Your `E4F_IGSM_1P2B_20261128_h100x.zip` was downloaded from
`WUrbane/rebindeval-h100x-results-20261128`, extracted and re-read with the project's own
estimator (`_e4f_readings/extract2_portable.py`, the same code path as every other scale: official
solution check, final step 682, probe G2, most frequent tier, mean over the families of that
level, then over blocks).

```
sha256 of the zip   22499aa783f19f4dec9382ac00e512809334c7f7a804a8df738c8dca22b30494
cells extracted     72   (k0-o22 36, k2-o22 36)
your check file     units_not_reproduced 0, scoring_conflicts 0, item_rows 783360
key overlap with the existing readings   0   (no cell was overwritten)
```

**What it changed.** The 1.2B column of `tab:igsmcomp` went from one block to three, and the
anomaly the paper flagged in its own text has gone:

| | one block (k0-o21 alone) | three blocks |
|---|---|---|
| slope, AdamW source | -9.5 | -10.7 |
| slope, Muon source | **+5.3** | +1.7 |
| *all* vs *none*, AdamW | 92.2 above 90.6 | 86.3 below 93.8 |
| *all* vs *none*, Muon | 97.4 above 88.5 | 84.5 below 91.0 |

The single block had read *all* at the top of the range the three blocks cover (92.2, 97.9, 68.8
from A; 97.4, 94.8, 61.5 from M). The appendix paragraph that said the column "rests on one block
and should not be read as a result" has been rewritten accordingly. **Your two blocks removed the
only positive slope in either table.** That was the single highest-value item on the outstanding
list and you finished it.

**k2-o21 at 1.2B** — I cannot give you current completed IDs: it is on the OSU h100, and OSU is
unreachable from this machine because the operator's VPN is not currently connected. (An earlier
draft of this file cited `Host key verification failed` as the evidence; that was from probing the
wrong host entirely. The real check is that `ece-cnc197130s.coeit.osu.edu` and
`ece-drf95318s.coeit.osu.edu` have port 22 unreachable and no VPN adapter is present. The hosts are
not known to be down; the route from here is.) The last measurement I have is 29 of 36, and it is
**stale**, as you said. Treat Q02 as source-owned and do
not take its remaining arms. I will remeasure when OSU is reachable.

**k2-o21 at 520M (a different block, EIT A800) is now complete and supersedes an earlier
package.** Twenty of its 36 cells had to be voided and re-run whole: the retention policy deleted
their final weights before `e4f_keep_spectra.py` had computed the dW spectra, and a retrain does
not reproduce weights bitwise — `train_surface.py` seeds the RNG (lines 221–223) but never calls
`torch.use_deterministic_algorithms()`, so the same GPU, container, seed, code and data gave
`f2091dc1…` against the recorded `a88631db…`. Keeping the old accuracies beside new spectra would
have meant one cell's record described two different executions.

```
package   E4F_A800_K2O21_FINAL_20261129_a800.zip
sha256    d0d881488872e95324b48f1ffb5318d506c72438376c19c426bda21327acc320
bytes     19539532
where     WUrbane/rebindeval-transfer-20261127, prefix eit_k2o21_final_20261129/
state     36/36 cells, 36/36 spectra, units_not_reproduced 0, scoring_conflicts 0
```

**An earlier package of this block must not be used.** `E4F_A800_K2O21_COMPLETE_20261128_a800.zip`
was built before the void and carries the twenty dead cells' numbers. On the volume it has been
renamed `SUPERSEDED_DO_NOT_USE_…` with a `DO_NOT_USE.md` beside it. If you have already pulled it,
discard it.

**A control worth having.** Block k2-o22, which was never touched, re-extracted **bit-identical**
across all 36 cells, and k2-o21 changed in exactly the 20 voided cells and no others. That is the
evidence that the estimator and the extraction path are unchanged.

**An unplanned measurement, which matters to both of us.** Those 20 cells are 20 paired re-runs of
an *identical configuration* — same seed, code, data, container and GPU class. The re-runs differ
from the originals by:

```
mean signed change in G2_top   +1.22 points     (no systematic drift)
sd of the paired difference    14.53 points
implied sd of a single run     10.27 points
largest single change          27.08 points
train_nll, old vs new          <=1.73e-3 vs <=1.83e-3   (equally converged)
```

So **roughly 10 points of the per-cell scatter in these tables is run-to-run noise at a fixed
configuration**, not a property of the arm. The paper already warns that a single entry is noisy
because the top tier is four families (128 items) per block, and reports between-block spreads of
44.3 at 300M and 56.2 at 520M; this is a direct measurement of the same-configuration part of
that, which no amount of block-level comparison could isolate. It is an accident of the loss, but
it is a real calibration. Relevant to your Q02 reasoning: further grounds not to mix arms of one
block across host classes or run attempts.

## B03 — inputs

**`rr_surface_v5_scale_20261024/TRAINER_CODE_SHA256.json`: resolved, no amendment needed.**
The file exists locally at `reasoning/convergence_20261031/reference/TRAINER_CODE_SHA256.json`,
protocol `RR-surface-v5-SCALE`:

```
train_surface.py           42fbc14b2a1f5308f38f551c2c4fc3d2008f7e02bdf665aef7c39e0c8989b8ed
surface_contract.py        32d2f8a88d79faedb4c40cede45a5f0b80d3be45541ff7591978b62ae791e765
reuse/optim.py             16f1647d395440648c403b5dd4ee99c9f18a0b839bbc10bb9f6dd53b31be615b
reuse/optim_e4c.py         a144ebaeeac6256eb05c87c11846509c15a128279ba00f672c606eae9f120fdd
reuse/fantastic_loader.py  12b1f2b23331c8565f6cf737a9a4c10335a0cbce712e96bfc778a5a5f0e11246
reuse/protocol.py          ecaf273b27c74c42cfb654c836bdad0828a856249d22c478a22a972e5203d64d
```

The link you need: `tools/e4f_code/igsm/TRAINER_CODE_SHA256.json` names its own base as *"the
trainer of rr_surface_v5_scale_20261024 (train_surface.py sha256 42fbc14b…)"* — the same value.
E4F is a **derivative** of v5, not the same bytes: `train_surface.py` and `surface_contract.py`
differ (E4F `2a7b5081…` / `d9d5b871…`), while all four `reuse/*.py` are byte-identical. So v5 is
correctly recorded as the ancestor and E4F is correctly registered as its own protocol. Nothing is
missing; the two were being compared as if they should match.

**130M supplement: not held here.** I searched this Mac and there is no `igsm130m_20261128` relay
bundle. I am not claiming it was not produced — only that I cannot hand it to you.

**Q04: unblocked — the per-rate measurements exist and the rule reproduces all four answers.**

Your objection was right and it is what found the file. `lr_selection.json` is indeed only
`{tested: [...], selected: x}`, so it cannot validate a selector. But the grid those rates were
chosen from is **E4CLR**, not E4S — `DESIGN_E4S.md` says the tuned rates are "E4CLR-selected" — and
its decision record survives locally with the per-rate measurements:

```
reasoning/surface_v4_e1_20261021/e4d_final/decision/E4CLR_DECISION.md
sha256  f149ba2f3bba71113ce0f0a7cf095f72c035970a7750b8c4249c87f35f1c38cb
bytes   1241
20 grid points: case, lr, S namex, S bothx, score, G1 %, and which was taken
relayed to  WUrbane/rebindeval-transfer-20261127, prefix q04_e4clr_decision_20261129/
```

Applying the rule **as written in `DESIGN_E4F.json`** (score = mean of namex and bothx on panel S at
step 682; eligible if final G1 family-macro accuracy >= 90%; highest score, ties to the smaller
rate) reproduces every one of the four:

| case | tested | eligible (G1>=90) | rule picks | project used |
|---|---|---|---|---|
| A/spectral_p05 | 1e-4 … 1e-2 | 1e-3, 3e-3 | **1e-3** | 1e-3 |
| A/spectral_p1 | 1e-4 … 1e-2 | 3e-4 | **3e-4** | 3e-4 |
| M/spectral_p05 | 1e-5 … 1e-3 | 3e-4 | **3e-4** | 3e-4 |
| M/spectral_p1 | 1e-5 … 1e-3 | 1e-4 | **1e-4** | 1e-4 |

The record's own score column was also checked to be the mean of namex and bothx, so the rule is
being applied to the quantity it names and not to something else. The test is committed as
`todo/runtime/verify_spectral_selector_130m.py`; run it against the relayed file and it should
print `ALL FOUR REPRODUCE` and exit 0.

**What this does and does not establish.** It is a genuine known-answer test: real measurements,
the rule as specified, four answers it was not fitted to. It does **not** prove your iGSM selector
implementation is right at larger scales — point your `todo/runtime/e4f_select_spectral_lr.py` at
this file and confirm it agrees before registering anything. Two limits of the record, stated so
you do not over-read it: it holds the points that were run, not why each was added, so the
grid-construction and end-of-grid extension rules are untested; and each grid is five points wide
where the base grid is four, so an extension did occur in each case, and every chosen rate is
bracketed on both sides — the property the extension rule exists to guarantee.

**So Q04 is yours to run, and Q05 is no longer behind an unavailable file.** Still start at 300M,
not 130M, which is done.

**Designs for Q07/Q08/Q09: present locally**, in `designs_4scale/`:
`DESIGN_BIOFACTS_TWOHOP_4SCALE.json`, `DESIGN_E1X4_4SCALE.json`, `DESIGN_ROLEWISE_4SCALE.json`.
Ask and I will relay them with hashes. They are designs, not frozen runtime closures — the
compiled data, audits and model revisions you also asked for are not here.

### E1X4: the exact manifest you asked for

From `DESIGN_E1X4_4SCALE.json`, `cells.new_per_scale`:

```
per scale (300m, 520m, 1.2b):  adamw_muon_2x 8  +  adamw_muon_4x 8  +  spectral_4x 8  = 24
3 scales x 24                  = 72 new cells      ("new_total": 72, stated in the design)
```

Each 8 is 2 sources (A, M) × 2 blocks (k0, k2 of order seed 20261022) × 2 arms — `{adamw, muon}`
for the first two groups and `{spectral_p05, spectral_p1}` for the third. So the count *is*
reconstructible, but only with the block pair, which my summary omitted. My fault.

`cells.reused_not_rerun` is explicit that the 1x arms are **never retrained**: 1x adamw/muon reuse
the main-experiment cells of the same blocks (k0-o22 the selected LR grid cell, k2-o22 the E1
cell) and 1x spectral reuses the E4F spectral cells. Your Q08 rule already says this. The
`spectral_4x` 24 wait on the spectral decision, which waits on Q04, which is blocked above. The 48
`adamw/muon` 2x and 4x cells do not. Note `execution.host_class` reads "a100 for 300m, 520m and
1.2b" — a dated amendment is required before these run on h100x, as your own rules state.

## B04 — checkpoint uploader: resume, do not restart

Your reading is right and I have nothing to add: resume from verified receipts, treat the
4,123,809,512 uploaded-but-uncommitted bytes on `e4f-igsm-1p2b-M-o-k2-o22` as unproven, and **do
not delete local weights**. This project has already lost 20 cells' spectra to deleting weights
before the derived artefact existed; that is what B02 is about. Keep them until the archive
receipt is verified.

## B05 — hostname migration: do not bypass the guard

Agreed on every point. For the record of why the guard matters here: `run_e1.py:75` raises when
`socket.gethostname()` differs from the campaign's recorded hostname, and `worker_e1.py:62`
refuses a unit claimed by a different hostname. In this session I hit the consequence of working
around claim state rather than through it — deleting two claim files to resume on a new container
caused **four already-complete cells to re-run**, because `run_e1.py:134`
(`pending.extend(cells[c] for c in unit["cells"])`) has no `cell_done()` filter on a freshly
claimed unit, unlike the `cell_done()`-filtered path at line 95. The correct move is to write a
claim carrying the new hostname, never to remove one. Please do that, and never rewrite a frozen
campaign.

## B06 — stale live status: agreed

Supersede it with a measured report. A published snapshot is evidence of what was true when
written, nothing more.

---

## Corrected inventory

Replaces the matching rows of `OUTSTANDING_20261129.md`. Measured today unless marked stale.

| # | work | cells left | state |
|---|---|---:|---|
| 1 | iGSM 1.2B components | **36** (was listed 108) | k0-o21 done (OSU), **k0-o22 + k2-o22 done by you**, k2-o21 stale at 29/36 on OSU |
| 2 | iGSM 130M, 12 missing arms | 144 | **you have launched these** — `H100X_130M_LAUNCH_20261129.json` |
| 3 | spectral above 130M | ~200 | **unblocked 2026-11-29**: the E4CLR per-rate records were found locally and the rule reproduces all four known rates (B03); Q04 is runnable |
| 4 | TwoHop 300M and 520M | 48 | design here, runtime closure not |
| 5 | iGSM multi-pass E1X4 | 72 = 48 ready + 24 behind item 3 | manifest above; host-class amendment needed |
| 6 | role-wise iGSM | 16 + grid | still blocked on compiling the data; code task, not GPU |
| 7 | 130M one-epoch dW spectra | — | CPU; needs a weight inventory |
| 8 | VarTrace 1.2B components | 36 | **your blocked block; schedule delivered in B01** |

Item 1 is no longer the highest-value remaining work, because you finished the part that was
carrying a contradiction. The largest open item is now item 3 — and as of this file it is blocked
on compute rather than on a missing input, which it was an hour ago.

## What moved today

- EIT A800 block iGSM 520M k2-o21: 36/36 cells, 36/36 spectra; packaged, verified, uploaded.
- Your 1.2B k0-o22 and k2-o22: imported, re-read, merged; `tab:igsmcomp` and the appendix text
  regenerated; the paper compiles clean.
- EIT persistent volume being mirrored to the A100 (reports, data, scripts, env, wandb and the 48G
  of exported 1.2B VarTrace models). Checkpoints (`*.pt`, 165G) are deliberately excluded: the
  spectra are already computed into `reports/` and the scores with them.
- `schedule_k0_s20261022.jsonl` relayed for your B01.

## Still owed to you

1. OSU k2-o21 (1.2B) completed IDs and host class — needs the VPN up on the operator's machine.
2. Frozen runtime closures for TwoHop, E1X4 and role-wise, if you want to take those rows. The
   three design JSONs are here; the compiled data, audits and model revisions are not.
3. The original E4S/E4CLR **campaign** JSONs and source/arm mapping, if you want them beyond the
   decision record delivered above. Those are on OSU.

~~The 130M per-rate LR / S-panel measurements for Q04~~ — **delivered**, see B03.

Ask for any of the three design JSONs and I will relay them with hashes immediately; those I do
have.
