# What is finished, what is owed, and who runs it — 2026-12-05

Built from: Claude session `6bf53978` (2026-12-04 17:57 to 12-05 04:23 CST, ended on an API error
before it could answer this request); `origin/main` through `72942ee`; the A100 read live at
04:29–04:45 CST on 12-05; the progress and design files in this repository.

**Revision 2, 12-05 05:30 CST.** OSU came back and both hosts were read at 16:06–16:25 EST on
12-04 (05:06–05:25 CST on 12-05). §2 and §4 below are rewritten from that reading; §4 is now a
complete allocation in which every owed cell has one owner. H100X is seen only through its commits
and its public dataset; it had not committed since 04:30 CST.

**Revision 3, 12-05 06:45 CST.** Two operator rulings and one outage; the allocation of §4 is
unchanged. (a) Role-wise runs at 300M, 520M and 1.2B, and (b) the other chain on the OSU H100 is not
asked to give way, because that project ends soon; the queue stays where it is. The role-wise scale
tools are written and rehearsed (`AMENDMENT_ROLEWISE_4SCALE_20261205.md`) but are **not on the OSU
volume yet**: both OSU hosts stopped answering this side at about 06:20 CST, and the operator said
not to connect for now. The E1X4 queues already started there run detached and do not need this
connection; their state below is still the 05:25 CST reading. H100X committed `5c9e3e9` at 05:35
CST. The lines changed by this revision are marked "r3".

**Revision 4, 12-06 03:30 CST.** State only; the allocation of §4 is unchanged. All three sides were
read again (`PROGRESS_20261206.md`). Finished since revision 3: VT3H 1.2B on H100X (48), E1X4 300M
and 520M at 2× and 4× on OSU (32), and 14 of 24 cells of VT3H 300M source M. 254 to 290 cells remain.
The A100 grid had stopped for 19 hours on source M's pilot pair and was repaired and relaunched
(`AMENDMENT_VT3H_PILOT_EVAL_REUSE_M_20261206.md`). The role-wise queues are on the OSU volume and
waiting for cards. E1X4 at 300M and 520M is read; no VT3H optimizer contrast is read, because the
design's choice of primary reading is not on record (§5, point 5). Lines changed are marked "r4".

**Revision 5, 12-06 04:40 CST.** The operator ruled on both open VT3H points: the harder variant
is the primary reading, and 1.2B gets a harder setting. Recorded in
`AMENDMENT_VT3H_PRIMARY_AND_1P2B_D1013_20261206.md` before any optimizer contrast was read. The new
setting is family offset 32 (depth 10–13) at 1.2B: 4 pilot cells and 48 grid cells, assigned to
H100X as H7 (`H100X_ASSIGNMENT_H7_20261206.md`). One statement of revision 4 is corrected: 1.2B is
above the band by its grid-wide mean, but inside it by the statistic the gate was registered on
(§5, point 6). Lines changed are marked "r5".

**Revision 6, 12-06 04:15 CST.** The operator saw the correction and ruled again: offset 32 runs,
and neither 1.2B setting is primary in advance; both are measured and the choice is made at the
end by the paper's main line (`AMENDMENT_VT3H_1P2B_TWO_SETTINGS_20261206.md`). VT3H 300M source A
was read (§1). Lines changed are marked "r6".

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
| Harder variant, 300M source A | **24/24 complete on the A100, 12-05** | r4: Rebind 70.4%, mean over both optimizers and the whole grid (blinded). r5, read 12-06: **I_P −0.21 [−0.37, −0.05], registered verdict "predictability effect"**; the hierarchical interval [−0.50, +0.05] includes zero and world 1 carries most of it. No overall optimizer gap at the final step. `VT3H_300M_A_READING_20261206.md` |
| Harder variant, 1.2B, both sources | r4: **48/48 complete on H100X, 12-05** | Rebind 84.1% (A) and 82.8% (M) by the same blinded reading over the whole grid. r5: the statistic the gate was registered on (world 0, `anchor_unc`) reads 68.3 and 66.5, inside the band. No optimizer contrast read; it waits for the offset-32 pilot gate |
| E1X4 at 300M and 520M, 2× and 4× | r4: **32/32 complete on OSU, read 12-06** | Muon − AdamW on Rebind at 4×: 300M −3.5 [−24.1, +19.8] (A, "closed") and −5.5 [−25.0, +8.0] (M, inconclusive, still moving); 520M −9.0 [−29.5, +10.9] (A, inconclusive) and −23.8 [−35.4, −12.5] (M, gap persists, still moving). Two blocks each; `analysis/e1x4_4scale_reading_20261206/` |
| External benchmarks, panels 1 and 2 | complete (panel 2 36/36) | within a scale panel 2 is more redundant than panel 1 (mean \|r\| 0.55 against 0.42) |

---

## 2. Running or queued now

| where | what | state |
|---|---|---|
| A100, GPUs 4–7 | VT3H 300M source M, 24 cells | r4: stopped 12-05 08:26 CST at 12/24 on the pilot pair, relaunched 12-06 03:10 CST; 14 complete, 4 running, 6 waiting at 03:28 CST |
| A100 | VT3H 520M wait chain (48 cells) | r4: refused on 12-05 08:33 CST when source M read `failed`; armed again 12-06 03:11 CST. The 1.2B chain was stopped at 05:21 CST on 12-05: that stage was H100X's and is complete |
| A100 | checkpoint archiver | **dead since 12-04 23:40 CST**, HTTP 403 on a private-repository commit. 16 cells archived and pruned; the prune loop is alive and has nothing new it may delete |
| OSU H200, GPUs 4–7 | r4: role-wise 300M, 16 cells | E1X4 300M at 2× and 4× is complete (16/16, 12-05 14:38 CST). The role-wise queue was started 12-06 03:21 CST; its smoke is registered and gated and waits for a card. All four permitted cards are held by another chain of the same account |
| OSU H100, GPUs 0–3 | r4: role-wise 520M, then 1.2B, 32 cells | E1X4 520M at 2× and 4× is complete (16/16, 12-05 17:30 CST). The role-wise queue was started 12-06 03:24 CST; its 520M smoke is registered and gated and waits for a card, for the same reason |
| H100X, 8 GPUs | r4: H1 iGSM spectral 300M, then H3–H6 | H2 (VT3H 1.2B) is complete, 48/48, published 12-05 23:03 CST. No commit since 12-05 05:35 CST; 17 iGSM 300M cells are in its checkpoint archive, which is all this side knows of H1 |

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
| 7 | E1X4 AdamW/Muon at 2× and 4×, 300M/520M/1.2B | 48 | `DESIGN_E1X4_4SCALE.json` | 300M running on OSU (1 of 48 cells complete); 520M queued; 1.2B handed to H100X |
| 8 | E1X4 spectral at 4× | 24 | same | needs 4–6 per scale |
| 10 | r5: VT3H at 1.2B, family offset 32 (depth 10–13) | 52 | `DESIGN_VT3H_1P2B_D1013_20261206.json` | 4 pilot cells, then 48 grid cells at the setting the pilot gate returns. Ruled by the operator on 12-06; data compiled and audited on the A100; nothing registered on a host yet |
| 9 | Role-wise iGSM above 130M | 48 | `DESIGN_ROLEWISE_4SCALE.json` | 16 cells at each of 300M, 520M and 1.2B, rates fixed by the design (no grid). The 130M reading hit a floor, so whether larger scales can identify the estimand is open. r3: the operator ruled on 12-05 that all 48 run. The data is the 130M campaign's audited compilation (its rows do not depend on the model), not a new one as this line said before |

Per scale, item 4–6 is 16 grid cells, up to 12 extension cells, and 20 main cells.

348 to 384 cells in all (r5: 400 to 436 with item 10): 300 to 336 in items 1–8, which are assigned,
and 48 in item 9, which was not at the time (r3: assigned to OSU). The range is the spectral extension rounds. Items 1–8 are roughly 600 GPU-hours on H100-class
cards. (Corrected 12-05: an earlier version of this file gave item 9 as "12 + rate grid" and the
total as 370 to 400; the design file says 16 cells a scale with fixed rates.)

**Designed nowhere, so not owed under the standing rule:** VarTrace partial-move dose–response (no
generator), iGSM multi-pass at 8× above 130M (no design file).

**Analysis, no GPU:**

- merge iGSM 1.2B block k2-o21 (36/36 on OSU since 11-27) into `tab:igsmcomp` as the fourth block;
- bring H100X's 40 VarTrace 1.2B spectral cells into `tab:vtspec`;
- read VT3H 300M source A with the unmodified `vt3_analyze.py` (r5: done 12-06); source M when its 24 cells are complete;
- 130M one-epoch dW spectra for `tab:dwmetrics` (8 dashes), if the weights still exist.

---

## 4. Allocation (revision 2: complete, one owner per cell)

The operator's instructions of 2026-12-05: H100X first, then the A100 and OSU; and, once OSU was
reachable, one complete allocation by GPU count with nothing run twice. OSU's usable cards are the
H200's GPUs 4–7 and the H100.

| host | cards | work, in order | cells | rough GPU-h |
|---|---|---|---:|---:|
| H100X | 8 × H100, dedicated | H1 iGSM spectral 300M · H2 VT3H 1.2B · H3 iGSM spectral 1.2B · H4 E1X4 1.2B at 2× and 4× · H5 iGSM spectral 520M · H6 E1X4 spectral 4× at 1.2B · r5: H7 VT3H 1.2B at offset 32, pilot now and grid ahead of H3–H6 | 232–268 | 500–530 |
| A100 | GPUs 4–7 | VT3H 300M source M · VT3H 520M | 72 | 210 |
| OSU H200 | GPUs 4–7, three free | E1X4 300M at 2× and 4× · role-wise 300M · E1X4 spectral 4× at 300M | 40 | 50 |
| OSU H100 | GPUs 0–3 | E1X4 520M at 2× and 4× · role-wise 520M and 1.2B · E1X4 spectral 4× at 520M | 56 | 120 |
| | | | **400–436** | |

The GPU-hour column is scaled from three measurements (1.86 h a cell for a 1.2B E4F cell on H100X;
13 h for 24 VT3H 300M cells on four A100 cards; 66 min for a 300M E1X4 cell at 2× on an H200) and
is soft everywhere else.

How the split was chosen:

- **Inputs decide first.** VT3H runs where its runtime is (A100) except the scale that does not fit
  the A100's disk. iGSM spectral runs where the S-panel runner exists (H100X). E1X4 and role-wise
  data are on OSU.
- **One host class per scale** for E1X4, so every AdamW/Muon pair and every spectral contrast at 4×
  sits on one class: 300M `h200`, 520M `h100`, 1.2B `h100x`.
- **Disk decides 1.2B.** OSU's run roots share a volume with 835 GB free; sixteen 1.2B E1X4 cells
  keep about 320 GB and hold about 400 GB more in flight. H100X archives and prunes.
- **H100X carries the most**, as instructed: it is the only host with dedicated cards.

What was done to make it true, all on 12-05:

- OSU: the old serial E1X4 queue, which had launched nothing, was stopped; eight frozen `h200`
  campaigns for 520M and 1.2B were marked withdrawn before launch (no claim, no worker); two queues
  replaced it. `AMENDMENT_E1X4_4SCALE_HOSTSPLIT_20261205.md`.
- A100: the 1.2B wait chain was stopped before it registered anything.
- H100X: `H100X_ASSIGNMENT_20261205.md` revision 2, with the E1X4 1.2B inputs in
  `todo/e1x4_1p2b_inputs_20261205/` and the iGSM 520M inputs in `todo/igsm520m_delta_20261205/`.

### Not launchable yet, and why

| work | owner | waits on |
|---|---|---|
| E1X4 520M (16) | OSU H100 | an idle card: all four are held by another chain of the same account since 16:17 EST |
| Role-wise 300M, 520M, 1.2B (48) | OSU | r3: **a connection to OSU.** The registrar, gate, smoke check, checkpoint pruner, stack builder and queue are in `todo/runtime/rolewise_4scale_20261205/` and passed an off-host rehearsal with a stub driver (41 checks; no GPU, no real data). Still owed on OSU, in this order: put the amendment on the volume, build the stack, dry-run the registration in scratch against the real data, start `RUN_ROLEWISE_QUEUE.sh h200 "300m"` and `h100 "520m 1.2b"`. Each waits for its host's E1X4 queue to end, runs a smoke per size, and deletes a cell's checkpoints once it is scored |
| E1X4 spectral 4× at 300M and 520M (16) | OSU | the iGSM decisions from H1 and H5, and a registrar for the spectral arms, which `prepare_e1x4_4scale.py` does not have |
| H3, H6 | H100X | H1's grid having run through the runner once; H3's decision |

### A100 notes

The archiver is still dead. 300M source M and 520M fit without it: at 04:45 CST the run root held
128 GB, the data disk had 1.1 TB free (89% used, shared), and a finished 300M cell keeps 5–6 GB.
Scaled by model size, 300M source M adds about 140 GB and 520M about 410 GB. A restart needs a
public repository and a Hugging Face token, and neither this machine, the A100 nor OSU holds one.
GPUs 0 and 1 were idle at 05:21 CST but belong to the other project's block and are not used.

---

## 5. Open points for the operator

1. **The OSU H100 is not free.** The same account's other chain took all four cards one minute
   after the 520M queue was armed there. The queue waits and starts by itself when a card is idle;
   whether that other chain should give way is the operator's decision.
   **Ruled 12-05 (r3): it does not give way. That project ends soon and the queue stays.**
2. **Role-wise above 130M** has an owner but no registration, and its 130M reading hit a floor
   (held-out accuracy exactly 0% in most families), so it may not be measurable at any scale. It is
   the one item here whose value is in doubt; building its stack is a few hours of work.
   **Ruled 12-05 (r3): run it at all three scales.** `AMENDMENT_ROLEWISE_4SCALE_20261205.md` records
   this before any run, and registers a floor rule for the reading that the operator may strike.
3. **H100X is re-running the 48 coverage cells** that OSU finished on 12-03. The assignment tells
   it to finish them and file them as a cross-host replication, with OSU's execution authoritative.
   **Closed (r3): H100X cancelled them at 4 of 48 on the operator's direct instruction.**
4. **No Hugging Face token** is available on any host this side can reach, so the A100 archiver
   stays down and inputs travel through the repository.
5. **r4: which VT3H reading is primary.** `DESIGN_VT3H_20261203.json` leaves the choice between the
   harder variant and the matched-step reading "to be fixed when the pilot result is known, and
   before either is read for an optimizer difference", and no record of that choice was found. No
   optimizer contrast is read at any scale until it is on record.
   **Ruled 12-06 (r5): the harder variant is primary; the matched-step reading is secondary.**
6. **r4: the harder variant is above its band at 1.2B** (84.1% and 82.8%, blinded reading) and at
   the band's top edge at 300M (70.4%). Whether 1.2B needs a harder setting has to be decided
   before any optimizer gap is seen.
   **Ruled 12-06 (r5): 1.2B gets a harder setting**, registered as family offset 32.
   **Correction (r5):** 84.1 and 82.8 are grid-wide means. The band was registered on the pilot
   statistic (world 0, `anchor_unc`), which reads 68.3 and 66.5 at 1.2B: inside the band. The
   registered above-band rule did not fire; the new setting rests on the operator's decision and
   on the grid-wide reading (every regime 76–90%). The operator ruled before seeing this.
   **Confirmed 12-06 (r6), with the correction in view: offset 32 runs.**
8. **r5: two settings at 1.2B.** The registration keeps offset 16 as the primary 1.2B reading and
   adds offset 32 beside it. That choice is the registrant's and can be reversed before any 1.2B
   contrast is read.
   **Ruled 12-06 (r6): neither is primary in advance. Both are measured, and which one leads is
   decided at the end by the paper's main line.** Both are reported in full either way. The choice
   is then made after the results are known, and the amendment records that now.
7. **r4: the OSU volume has 609 GB free.** The role-wise queue checks free space before each size
   and stops before 1.2B if fewer than 350 GB are free.
