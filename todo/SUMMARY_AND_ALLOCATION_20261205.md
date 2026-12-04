# What is finished, what is owed, and who runs it — 2026-12-05

Built from: Claude session `6bf53978` (2026-12-04 17:57 to 12-05 04:23 CST, ended on an API error
before it could answer this request); `origin/main` through `72942ee`; the A100 read live at
04:29–04:45 CST on 12-05; the progress and design files in this repository.

**Not re-measured:** both OSU hosts. Port 22 has timed out since about 03:46 CST on 12-05, which on
past evidence is the operator-side VPN. Every OSU row below is the state at last contact and says so.
H100X is seen only through its commits and its public dataset.

Supersedes the host assignments in `ALLOCATION_20261129.md` and `OUTSTANDING_20261129.md`.

---

## 1. Finished

### Main-paper experiments (E4F and the 4-scale supplements)

| experiment | scales | state |
|---|---|---|
| VarTrace component arms, 18 arms × 2 sources | 130M–1.2B | complete, in the paper (`tab:vtcomp`, no dashes). 1.2B: at least three blocks; the fourth (OSU k0-o22) was not re-checked today |
| iGSM component arms | 130M–1.2B | complete. 130M six blocks (the 12 missing arms, 144 cells, ran on H100X); 300M and 520M four blocks each; **1.2B four blocks, of which the paper holds three** |
| VarTrace spectral arms (`p` = 0, 0.5, 1) | 130M–1.2B | **complete at every scale.** 300M on the A100 (grid 16, extension 3, 20 main cells, all with a final-step result, checked today); 520M on OSU (in the paper since 12-02); 1.2B on H100X (40 cells, final package 12-05, **not in the paper yet**) |
| iGSM spectral arms | 130M | complete (six blocks, E4S and E4C) |
| BioFacts, TwoHop, BioQA-tail, GSM-Symbolic, prefix rescue (E3B), VarTrace coverage VT3 | 4 scales | complete (A100 chain markers `.DONE` for all of them, seen today) |
| VarTrace multi-pass (1×, 2×, 4×, 8×) | 4 scales | complete, in the paper: 320 runs in `figs/data/vt_followups.json`, 8 + 24 + 24 + 24 at each scale (counted today) |
| E1X4 multi-pass iGSM | 130M | complete |

H100X in total: 292 formal cells (iGSM 1.2B 72, iGSM 130M 144, VarTrace 1.2B 76), every checkpoint
archive receipt verified, remote audit 8,028/8,028 paths (`analysis/h100x_final_sync_20261205/`).
VarTrace 1.2B spectral decision: A `p=0.5` and `p=1` at 3e-5, M `p=0.5` and `p=1` at 1e-5, one
extension round.

### The three follow-up experiments of 2026-12-02

| experiment | state | reading |
|---|---|---|
| Coverage variant, 130M, six worlds, source A | 24/24, read 12-03 (OSU) | I_P −0.08 [−0.17, +0.02], inside (−0.29, +0.29): no predictability effect. Muon leads AdamW in all four regimes |
| Coverage variant, 130M, six worlds, source M | 24/24, read 12-03 (OSU) | I_P −0.09 [−0.21, +0.02]: no predictability effect. Optimizer gap mixed; speed gap negative in all four regimes |
| Role-wise iGSM, 130M | 24/24, read 12-03 (OSU) | all four intervals cover zero, but held-out accuracy is exactly 0% for both optimizers in 8 of 10 (A) and 7 of 10 (M) families, so the estimand is not identified: "not measurable here", not "no effect" |
| Harder variant (VT3H), pilot gate | accepted 12-03 | Rebind 50.5% (A), 53.3% (M), band [30, 70]; family-offset 16, knob closed |
| Harder variant, 300M source A | **24/24 complete on the A100, 12-05; not read yet** | — |
| External benchmarks, panels 1 and 2 | complete (panel 2 36/36) | within a scale panel 2 is more redundant than panel 1 (mean \|r\| 0.55 against 0.42) |

---

## 2. Running or queued now

| where | what | state |
|---|---|---|
| A100, GPUs 4–7 | VT3H 300M source M, 24 cells | 4 running, 0 complete, 20 waiting at 04:45 CST; about 13 h |
| A100 | VT3H 520M (48) and 1.2B (48) wait chains | armed; 520M starts when 300M source M completes |
| A100 | checkpoint archiver | **dead since 12-04 23:40 CST**, HTTP 403 on a private-repository commit. 16 cells archived and pruned; the prune loop is alive and has nothing new it may delete |
| OSU H200, GPUs 4–7 | E1X4 4-scale: 300M-2× main driver, serial queue of ten more campaigns | at last contact: waiting for a free card, no main cell started |
| H100X, 8 GPUs | 48 coverage cells, 130M, worlds 3–5 | launched 04:26 CST. **A duplicate of the OSU tranche above** — see `H100X_ASSIGNMENT_20261205.md` §0 |

---

## 3. Owed

Cells are counts of formal runs. "Design" is the file that specifies them.

| # | experiment | cells | design | blocker |
|---|---|---:|---|---|
| 1 | VT3H 300M source M | 24 | `DESIGN_VT3H_20261203.json` | none, running |
| 2 | VT3H 520M | 48 | same | none, armed |
| 3 | VT3H 1.2B | 48 | same | none; too slow and too large for the A100 |
| 4 | iGSM spectral, 300M | 36–48 | `DESIGN_E4F.json` | the 12-01 grid scored no S panel and its weights are gone, so the grid is re-run with S |
| 5 | iGSM spectral, 520M | 36–48 | same | no grid yet |
| 6 | iGSM spectral, 1.2B | 36–48 | same | no grid yet |
| 7 | E1X4 AdamW/Muon at 2× and 4×, 300M/520M/1.2B | 48 | `DESIGN_E1X4_4SCALE.json` | registered on OSU, no free card |
| 8 | E1X4 spectral at 4× | 24 | same | needs 4–6 per scale |
| 9 | Role-wise iGSM above 130M | 48 | `DESIGN_ROLEWISE_4SCALE.json` | 16 cells at each of 300M, 520M and 1.2B, rates fixed by the design (no grid). The role-wise data is not compiled or audited at these scales; and the 130M reading hit a floor, so whether larger scales can identify the estimand is open |

Per scale, item 4–6 is 16 grid cells, up to 12 extension cells, and 20 main cells.

348 to 384 cells in all: 300 to 336 in items 1–8, which are assigned, and 48 in item 9, which is
not. The range is the spectral extension rounds. Items 1–8 are roughly 600 GPU-hours on H100-class
cards. (Corrected 12-05: an earlier version of this file gave item 9 as "12 + rate grid" and the
total as 370 to 400; the design file says 16 cells a scale with fixed rates.)

**Designed nowhere, so not owed under the standing rule:** VarTrace partial-move dose–response (no
generator), iGSM multi-pass at 8× above 130M (no design file).

**Analysis, no GPU:**

- merge iGSM 1.2B block k2-o21 (36/36 on OSU since 11-27) into `tab:igsmcomp` as the fourth block;
- bring H100X's 40 VarTrace 1.2B spectral cells into `tab:vtspec`;
- read VT3H 300M source A with the unmodified `vt3_analyze.py`;
- 130M one-epoch dW spectra for `tab:dwmetrics` (8 dashes), if the weights still exist.

---

## 4. Allocation

The operator's order of 2026-12-05: H100X first, then the A100 and OSU.

### H100X — 8 × H100. Full text in `H100X_ASSIGNMENT_20261205.md`.

| order | item | cells | inputs |
|---|---|---:|---|
| H1 | iGSM spectral 300M (item 4) | 36–48 | on the host |
| H2 | VT3H 1.2B (item 3) | 48 | `todo/vt3h/harder_runtime_bundle/` |
| H3 | iGSM spectral 1.2B (item 6) | 36–48 | on the host |
| H4 | E1X4 2× and 4× (item 7) | up to 48 | on OSU — not delivered |
| H5 | iGSM spectral 520M (item 5) | 36–48 | `todo/igsm520m_delta_20261205/`, delivered 12-05 |
| H6 | E1X4 spectral 4× (item 8) | 24 | after H4 and each decision |

H1 and H2 can start on the next pull. H3 follows H1's first pass through the runner. About 460
GPU-hours, a little under two and a half days of eight cards if no input is late.

### A100 — GPUs 4–7 only

1. VT3H 300M source M, then 520M (items 1 and 2). Already driving and armed; nothing to do but watch.
2. The 1.2B wait chain stays armed as the fallback and is killed when H100X publishes its two 1.2B
   campaign hashes.
3. Restart the archiver against a public repository. Until then every finished cell keeps its
   checkpoints. Measured at 04:45 CST: the run root holds 128 GB, the data disk has 1.1 TB free
   (89% used, shared with other projects), and a finished 300M cell keeps 5–6 GB (its three
   checkpoint names are hard links to one 4.8 GB file). Scaled by model size, 300M source M adds
   about 140 GB and 520M about 410 GB, so **both fit without the archiver**; 1.2B, at about 18 GB a
   cell and 860 GB in all, would not fit behind them. That is one of the two reasons 1.2B goes to
   H100X. The 520M and 1.2B figures are scaled, not measured. The driver refuses a cell below
   60 GiB free, so a squeeze stops the chain visibly rather than truncating a run.

GPUs 0–3 are not ours to use: 2 and 3 carry the account's other project today, and the standing
rule keeps the block as a whole off limits.

### OSU — H200 GPUs 4–7, H100 GPUs 0–3

Keeps the E1X4 queue as registered until it can be read. Then, at campaign granularity: a campaign
with any claimed unit stays on OSU, the rest goes to H100X with the expensive scales first, and the
OSU queue is rebuilt from what remains. OSU has had no free permitted card since the queue was
armed, which is why it is last.

### This side (CPU and coordination)

In order: export the E1X4 inputs from OSU and write the H4 handoff note (blocked on the VPN);
restart the A100 archiver to a public repository (needs a Hugging Face token, which neither this
machine nor the A100 holds); the four analysis items of §3. The iGSM 520M inputs for H5 were
exported from the A100 on 12-05 and are in `todo/igsm520m_delta_20261205/`.

---

## 5. Open points for the operator

1. **OSU is unreachable from this machine.** H4 cannot be handed over and the OSU queue cannot be
   checked until the VPN is back.
2. **"OSU尚未启动任何实验" was read by H100X as "the coverage cells never ran".** They did, and are
   read. H100X is now re-running all 48. The assignment tells it to finish them and file them as a
   cross-host replication, with OSU's execution authoritative. If the sentence meant something
   else, the assignment needs correcting.
3. **Role-wise above 130M** (item 9) is in a design file and therefore owed, but its 130M reading
   says the measurement may not be identifiable. It is not assigned to any host here.
