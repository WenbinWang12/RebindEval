# Table 1 per-unit data, the bootstrap method, and the iGSM tier question

Packaged 2026-12-02. Three things were asked for; all three are here, and answering the third
turned up two defects in the current iGSM log-odds numbers. Those are written up below rather than
quietly fixed, because one of them is in a script you would otherwise reuse.

---

## 1. Per-unit data behind the iGSM cells of Table 1

`data/igsm_table1_units.csv` — one row per **(scale, source, optimizer, set, tier, block, family, unit)**
`data/igsm_table1_family.csv` — the same collapsed over units, counts summed

Columns: `scale, source, optimizer, set, probe, tier, exposures, block, family, unit, correct, n,
official_acc, lr_set, main_lr, cell, step`.

- `set` / `probe`: **Train** = `M`, **Seen** = `G1`, **Rebind** = `G2`. All three are included, so
  the interaction can be recomputed from this one file.
- `tier` 0–3 with `exposures` 10240 / 512 / 128 / 32. **All four tiers are present.**
- `correct` is the official solution check; `n` is the item count. `correct = official_acc * n`,
  asserted to be a whole number rather than rounded.
- Block coverage is what Table 1 states: 130M **6** blocks from the AdamW source and **12** from the
  Muon source; 300M, 520M and 1.2B **4** each. 16 families throughout.
- `unit` granularity matters for Rebind: G2 carries **two report maps per family**, 8 items each, so
  `n` is 8 at unit level and 16 at family level. Table 1's estimator is unit-weighted, which is why
  both granularities are given.

### Provenance and the check that it is the right data

Counted from each run's final-step per-item outputs (`M/G1/G2.jsonl` at step 682) in
`MuonPaperData_20261125_igsm_main_rescore`, which was itself verified unit by unit against the
evaluator's own `COMPLETE.json` summaries — 0 mismatches over 108 cells and 117,504 item records.

`scripts/build_igsm_table1_units.py` reshapes it and then **re-derives all 48 published Table 1 iGSM
cells** from these counts, comparing against `data/igsm_tiers.json`:

```
published Table 1 iGSM cells reproduced: 48 of 48, mismatching 0
estimator checked: per block the mean over units of a tier, then the mean over blocks
```

So this file is not a parallel export that might disagree with the table — it reproduces it.

### One choice you must not make by accident

130M has **two** AdamW-source sets, at different fine-tuning learning rates:

| set | blocks | rates | used by Table 1 |
|---|---|---|---|
| `A_e1setting_lr_6blocks` | 6 | AdamW 3e-4, Muon 3e-3 | **yes** |
| `A_original_lr_12blocks` | 12 | AdamW 1e-4, Muon 1e-3 | no |

Table 1 uses the 6-block E1-setting set. This package keeps only that one (the `lr_set` column
records it); the other is in the source archive if you want it. Picking the wrong one silently
changes the 130M AdamW row.

---

## 2. The bootstrap scripts

`scripts/make_table1_intervals.py` is the script that writes `table1_intervals.json`. It runs as-is
on the inputs in `data/`:

```
python -I scripts/make_table1_intervals.py data out
```

**How it resamples.** Per block, items are pooled over a probe's tiers; the gap is Muon − AdamW in
points; the estimate is the **mean of the gap over blocks**. The interval is a two-way cluster
bootstrap that resamples **families and blocks independently** (families recur across blocks, so
resampling items alone understates the spread), 10,000 draws, 2.5/97.5 percentiles, seed 20261129.
Draws in which a cell has no unit are skipped.

**On weighting when tiers are merged**: this script pools *items*, so a tier contributes in
proportion to its item count — and since every tier has the same number of items per family, that is
an equal weighting of tiers. Table 1's iGSM "All" column is formed differently, by
`scripts/prep_igsm_tiers.py`: the four tier percentages are computed separately and then **averaged
with equal weight** (`all = sum(tiers)/4`). With equal items per tier the two agree; they would not
if a tier were ever short, so the distinction is worth keeping in mind.

Also included, because they define the estimator Table 1 actually uses:

- `scripts/make_table1.py` — Table 1's own VarTrace intervals (`table2_vt1p2b.json`): accuracy of a
  set is the **mean over (block, unit) records**, 2,000 draws, optimizers paired within
  (block, family), seed 20261118. Note this is unit-weighted and uses 2,000 draws, where
  `make_table1_intervals.py` is item-pooled with 10,000 — if you want to match Table 1 cell for
  cell, this is the one to follow.
- `scripts/prep_igsm_tiers.py` — how the iGSM tier numbers and the "All" column are formed.
- `scripts/make_logodds_interaction.py` — the VarTrace log-odds interaction.
- `scripts/make_igsm_logodds.py` — the iGSM log-odds interaction, **as currently published**; see
  the defects below before reusing it.

---

## 3. The iGSM log-odds interaction: yes, it is top-tier only

**Confirmed.** `igsm_logodds_interaction.json` and `igsm_logodds_300m_520m.json` are computed from
`igsm_toptier_final_units.csv` — the most frequent tier only. `make_igsm_logodds.py` says so in its
own docstring: *"The reading is the most frequent tier, official solution check, final step."*

So it is **not** on the same footing as Table 1's "All" column, which averages the four tiers. Your
diagnosis was right, and the recomputation you asked for is in
`out/igsm_interaction_top_vs_all.json`, produced by `scripts/recompute_igsm_interaction.py` from the
per-unit data of item 1, using the **same estimator** as `make_igsm_logodds.py` (counts pooled per
block, logit with 0.5 added, D(G2) − D(G1), mean over blocks, two-way cluster bootstrap over families
and blocks, 10,000 draws):

```
scale  src  tiers   interaction  95% interval          blocks families
130m   A    top          -0.527  [ -2.293,   0.241]       6        8
130m   A    all          -0.389  [ -1.110,   0.256]       6       16
130m   M    top          -0.560  [ -1.427,   0.045]      12       16
130m   M    all          -0.081  [ -0.515,   0.392]      12       16
300m   A    top          -0.214  [ -1.999,   0.834]       4        8
300m   A    all          -0.140  [ -1.057,   0.737]       4       16
300m   M    top          -0.602  [ -1.694,   0.311]       4        8
300m   M    all          -0.009  [ -1.114,   0.972]       4       16
520m   A    top           0.104  [ -1.234,   1.522]       4        8
520m   A    all          -0.099  [ -0.873,   0.522]       4       16
520m   M    top          -1.426  [ -3.469,   0.344]       4        8
520m   M    all          -0.465  [ -1.725,   0.529]       4       16
1.2b   A    top          -1.462  [ -3.032,   0.186]       4        8
1.2b   A    all          -1.129  [ -2.688,  -0.154]       4       16
1.2b   M    top          -0.118  [ -2.697,   3.012]       4        8
1.2b   M    all          -0.466  [ -1.894,   0.760]       4       16
```

**What changes.** Pooling the tiers moves most cells toward zero, sharply so where the top-tier
estimate was largest: 130M/M −0.56 → −0.08, 300M/M −0.60 → −0.01, 520M/M −1.43 → −0.47. Intervals
narrow, as they should with four times the items. The top tier is the easiest tier, where Seen is
near ceiling, so the Seen leg of the difference-in-differences has little room and the interaction
is carried almost entirely by Rebind; adding the sparser tiers puts spread back into both legs.

**One caution against reading too much into it.** 1.2B/A is the only interval that excludes zero
(−1.13, [−2.69, −0.15]), and it does so only in the all-tier reading. That is 1 of 8 cells, with no
correction for looking at eight, on 4 blocks. I would not report it as a positive result on this
evidence; the honest summary is that the all-tier interaction is consistently negative but
individually indistinguishable from zero, which is the same conclusion the top-tier reading reaches.

### Why the JSON says "8 families" — a consequence, not a choice

A family's tier shifts with the rotation, so each rotation places exactly **4 of the 16** families in
the top tier. A block set using rotations k0 and k2 therefore has 8 distinct families at the top tier;
the 130M Muon-source set, which covers all four rotations, has 16. Pooling the tiers always gives 16.
Nothing was subset by hand.

---

## Two defects found while answering item 3

Both are in the **currently published iGSM log-odds numbers**, not in Table 1 itself, and neither
changes a conclusion. They do need fixing before these numbers are reused.

### (a) `make_igsm_logodds.py` doubles the Rebind item count

`igsm_toptier_final_units.csv` has no `n` column, so the script reconstructs items-per-unit from the
accuracy denominators — taking one LCM **across the whole file** and applying it to every row. It
prints `items per unit reconstructed from the accuracies: 16`. That is right for Train and Seen
(16 items per unit) and wrong for Rebind, whose units hold **8**. Because G2 accuracies are multiples
of 1/8, the script's own integrality assertion passes and nothing complains.

The ratio `k/n` is unaffected, so the distortion enters only through the Haldane–Anscombe +0.5, whose
relative weight for G2 is halved. The effect is small but systematic. Proof — feeding the true counts
through the published estimator, and then deliberately doubling G2's counts, reproduces the published
figures to six decimals:

| scale/src | published | G2 counts doubled | true counts |
|---|---|---|---|
| 130m/A | −0.528318 | −0.528318 | −0.526525 |
| 130m/M | −0.566281 | −0.566281 | −0.559987 |
| 1.2b/A | −1.476235 | −1.476235 | −1.461699 |
| 1.2b/M | −0.121569 | −0.121569 | −0.117812 |

`scripts/recompute_igsm_interaction.py` reads the explicit `n` column and so does not have this
problem. The fix to the original is to carry `n` rather than infer it.

### (b) `igsm_logodds_300m_520m.json` uses 3 blocks where Table 1 uses 4

It reports `"blocks": 3`. Table 1 averages **4** blocks at 300M and 520M. The missing one is
**k0-o22**, and it is missing because it is not in the `e1` campaign directory: per the docstring of
`scale_e1_analyze.py`, which produced the published `SCALE_E1_RESULTS.json`,

> *Cells: the selected LR-grid points (k0-o22 block; from the LR and LR-extension campaigns) and
> every E1-phase cell*

i.e. at those scales the fourth block is the learning-rate-grid cell **at the selected rate**. The
export that fed the log-odds file (`export_igsm_units_300m_520m.py`) walks only `e1/evaluations`, so
it saw 3. The aggregate JSON confirms the intended set:
`blocks: ['k0-o21', 'k0-o22', 'k2-o21', 'k2-o22']`.

The data in this package has all 4 blocks at every scale, so recomputing from it fixes this. It is
most of why my 300M/520M top-tier numbers differ from the published ones (300M/A −0.214 vs −0.101,
520M/M −1.426 vs −2.053) — those two are 3-block-vs-4-block comparisons, not a disagreement about
method.

---

## Manifest

```
data/igsm_table1_units.csv        8,736 rows — per unit, all four tiers, Train/Seen/Rebind
data/igsm_table1_family.csv       4,032 rows — per family
data/igsm_tiers.json              the published Table 1 iGSM cells, for cross-checking
data/vt_130m_rescore_units.csv    VarTrace per-unit inputs, so the bootstrap scripts run as-is
data/vt_300m_rescore_units.csv
data/vt_520m_rescore_units.csv
data/vt1p2b_rescore_units.csv
data/vt_scale_scorings_summary.csv  input of make_logodds_interaction.py
scripts/make_table1_intervals.py  the script that writes table1_intervals.json  <-- asked for
scripts/make_table1.py            Table 1's own VarTrace estimator (unit-weighted, 2,000 draws)
scripts/prep_igsm_tiers.py        how the iGSM tiers and the "All" column are formed
scripts/make_logodds_interaction.py   VarTrace log-odds interaction
scripts/make_igsm_logodds.py      iGSM log-odds interaction, as published (see defect (a))
scripts/build_igsm_table1_units.py    builds data/igsm_table1_*.csv and re-derives Table 1
scripts/recompute_igsm_interaction.py top tier vs all tiers, same estimator
out/igsm_interaction_top_vs_all.json  the recomputation
out/published/                    the current published JSONs, for side-by-side comparison
```

Reproduce from scratch:

```
python -I scripts/build_igsm_table1_units.py <IGSM_RESCORE_UNITS_final.csv> data/igsm_tiers.json data
python -I scripts/recompute_igsm_interaction.py data/igsm_table1_family.csv out/igsm_interaction_top_vs_all.json
python -I scripts/make_table1_intervals.py data out
```
