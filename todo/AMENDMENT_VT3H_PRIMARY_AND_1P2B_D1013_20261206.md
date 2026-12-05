# Amendment: the harder variant is primary; 1.2B gets an added setting at depth 10–13 — 2026-12-06

Written and pushed before this side read any Muon − AdamW contrast of the harder variant at any
scale, and before any model was trained on the new data.

Design file: `todo/vt3h/d1013_1p2b_20261206/DESIGN_VT3H_1P2B_D1013_20261206.json`
(sha256 `2f201460b4598579e4f5ddbbed427060d97c911dfa0685c23a6c8bcdb5e1edd9`).
Parent: `DESIGN_VT3H_20261203.json` (sha256 `bb149bcb…`), not edited.

## 1. The operator's rulings

`PROGRESS_20261206.md` put two open points to the operator: which reading of the harder variant
is primary, and whether 1.2B needs a harder setting. The answer, 2026-12-06:

> 更难变体为主，给1.2B加更难的设置

1. **The harder variant is the primary reading.** The parent left
   `relationship_to_the_matched_step_reading.which_is_primary` "to be fixed when the pilot result is
   known, and before either is read for an optimizer difference". It is now fixed. Primary: the
   harder variant, read at the final step by the unmodified `vt3_analyze.py`. Secondary: the
   matched-step reading of the registered v3 data.
2. **1.2B gets a harder setting.** Recorded as family offset 32 (query depth 10–13), the parent's
   own next setting above offset 16.

## 2. A correction to what the operator was told

`PROGRESS_20261206.md` said the harder variant was "above the band at 1.2B (84.1 and 82.8)". Those
two numbers are means over the whole grid. The 30–70 band was registered on the pilot statistic,
which is one regime of one world (world 0, `anchor_unc`), and that statistic had not been computed
for 1.2B. It has been now, with the same blinded tool (`pilot_calibrate.py --read mean`,
unmodified; Rebind, mean over both optimizers, step 682):

| campaign, offset 16 | pilot statistic (w0, anchor_unc) | whole grid | anchor_cov | anchor_unc | perm_cov | perm_unc |
|---|---:|---:|---:|---:|---:|---:|
| 300M source A | 50.5 | 70.4 | 64.9 | 61.1 | 78.8 | 76.6 |
| 1.2B source A | 68.3 | 84.1 | 77.8 | 78.6 | 90.0 | 90.0 |
| 1.2B source M | 66.5 | 82.8 | 78.3 | 75.6 | 88.2 | 89.1 |

**By the registered gate's own statistic, offset 16 at 1.2B is inside the band (68.3 and 66.5).**
The registered above-band rule did not fire at 1.2B. The new setting is therefore the operator's
decision on the grid-wide reading, not a consequence of the registered rule, and the design file
says so in those words.

The grid-wide reading does show little room at 1.2B: every regime is at 76–90% and the two perm
regimes at 88–90%. The table also shows that the pilot statistic reads 16 to 20 points below the
grid-wide mean in all three campaigns.

The operator ruled without this table. If it changes the ruling, the 1.2B work below can be
withdrawn: before its pilot starts nothing has been spent, and after the pilot four cells have.

Outputs of the tool: `todo/vt3h/d1013_1p2b_20261206/evidence/`.

## 3. What is registered

**Setting.** `vt3h_generate.py --family-offset 32`, unmodified generator: families `vt32`–`vt47`,
query depth 10–13, the same four shapes.

**Data.** Compiled on the A100 on 12-06 at 03:43–03:45 CST, worlds 0–2, world *w* on rotation *w*,
order seed 20261022. `vt3_audit.py`, unmodified: 12 of 12 regime-worlds pass, every bad count 0.
Rows, probe sizes and the 682-step budget are those of offset 16. No Rebind item contains a name
that training never saw. Role predictability is 0.779–0.781 under anchor and 0.099–0.101 under
perm (offset 16: 0.787–0.790 and 0.131–0.136), so the contrast the 2×2 measures is kept.
Hash list: `data_sha256/rr_vartrace_v3_harder_d1013.sha256`, 156 files.

**Offset 32 is the hardest setting the frozen evaluator can score.** `vt2_eval.py` generates at
most 256 new tokens per item. The longest gold derivation at offset 32 is 243 tokens (180 at
offset 16). At offset 48, 43–45% of the gold derivations of every probe are longer than 256 tokens
(344 of 768 Rebind items in world 0, `anchor_unc`), so they could never be scored correct. Offset
48 is not registered. Offset 24 (depth 8–11) fits, at 206 tokens.

**Pilot, as a floor guard.** 1.2B, world 0, `anchor_unc`, both sources, both optimizers: four
cells. Read by `pilot_calibrate.py --read mean`, unmodified, band 30–70. The rule, fixed now:

| the tool's `GATE:` line | action |
|---|---|
| `accept` | run the 48-cell grid at offset 32 |
| `too_hard` | fall back to offset 24: compile, audit, publish hashes, dated amendment, one more pilot of the same shape. `accept` or `too_easy` there runs the grid at 24; `too_hard` there stops |
| `too_easy` | no harder setting exists; run the grid at offset 32 and report the miss |
| `split` | stop; operator decision |

The setting this rule returns is not revisited once any optimizer contrast of the harder variant
at 1.2B has been read.

**Grid.** 1.2B × 2 sources × 2 optimizers × 4 regimes × 3 worlds = 48 cells. Learning rates are
the parent's 1.2B values (A: AdamW 3e-5, Muon 3e-4; M: AdamW 3e-6, Muon 1e-4). Training,
evaluation steps, probes and the analysis (`vt3_analyze.py` unmodified, margin 0.29) are the
parent's.

**The pilot's cells are not reused.** The grid trains all 48 of its cells in its own run root. At
300M the grid stopped twice because pilot and grid shared a run root.

**Identity.** The offset-32 campaigns are registered by `prepare_vt3h32_campaign.py`, derived from
the offset-16 registrar by `make_vt3h_offset_registrar.py` with two identity strings changed
(study `RR-vartrace-v3-harder-depth10_13`, cell prefix `rrvt3h32`). Without it the offset-32 cells
would carry the ids of the offset-16 cells of the same scale.

## 4. Choices in this registration that are the registrant's, not the operator's

The operator said two things (section 1). These were decided here to make them runnable:

1. **Two settings at 1.2B.** Offset 16 stays the primary harder-variant reading at 300M, 520M and
   1.2B; offset 32 is an added reading at 1.2B. Both are reported in full whatever they show.
   Reason: offset 16 is the registered design, its gate statistic is inside the band at 1.2B, and
   one setting at every scale keeps the comparison across scales clean.
2. **The gate at offset 32 keeps the parent's rule** although the pilot statistic reads 16–20
   points below the grid-wide mean. A pilot reading in the upper half of the band predicts a
   grid-wide mean above 70. Offset 32 is the hardest setting available, so the grid is run there
   either way; the pilot only guards against a floor.
3. **Fallback offset 24** and the stop rules of the table above.
4. **Four extra cells**, from not reusing the pilot's.
5. **Place in H100X's queue:** smoke and pilot as soon as four cards are free; the grid ahead of
   H3–H6 once the gate opens.

The operator may strike or reverse any of them before the pilot is read; point 1 before any 1.2B
contrast is read.

## 5. Blinding status at registration

This side has read, for the harder variant, only outputs of `pilot_calibrate.py --read mean`: the
numbers of section 2 and the two pilot readings of 12-03 (50.5, 53.3). No per-optimizer accuracy
and no Muon − AdamW difference at any scale.

H100X trained and scored the 1.2B offset-16 grid, and its package carries per-cell accuracies.
This side has not tabulated them by optimizer. H100X is asked to say in its next note whether it
has computed or looked at a per-optimizer comparison of that grid.

## 6. What may be read from here on, and where

| reading | when | where |
|---|---|---|
| 300M source A, offset 16 | after this file is pushed | A100 |
| 300M source M, offset 16 | when its 24 cells are complete | A100 |
| 520M, offset 16 | when each source is complete | A100 |
| 1.2B, offset 16 | after the offset-32 pilot gate has returned its setting | H100X, which holds the per-item files |
| 1.2B, offset 32 | when both sources are complete | H100X |

Each with the unmodified `vt3_analyze.py` (sha256 `caa92e51…`) and `vt_rescore.py`
(`7019dec4…`), one campaign per source.

## 7. Executed on 2026-12-06 for this registration

- A100, new directory `data/rr_vartrace_v3_harder_d1013` (634 MB): compile and audit, CPU only,
  by `compile_d1013.sh` (sha256 `3e5f7463…`, copy in `todo/vt3h/d1013_1p2b_20261206/compile/`).
  Nothing else on the A100 was changed; the registered stack directory has no new file.
- Token lengths measured with `tools/token_lengths.py`; offsets 24 and 48 were compiled for world
  0 into a memory-disk scratch directory only.
- Registration rehearsed in scratch with the derived registrar (sha256 `d912abaa…`) and this
  design file: SMOKE 2 cells (4 steps), PILOT 2 + 2 cells, MAIN 24 + 24 cells; cell ids
  `rrvt3h32-1p2b-…`; learning rates as above; data root `rr_vartrace_v3_harder_d1013`. No gate
  was written and nothing was run. No campaign of this design is registered on any host yet.
- The assignment to H100X is `todo/H100X_ASSIGNMENT_H7_20261206.md`.
