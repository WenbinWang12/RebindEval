# Role-wise iGSM at 520M: the registered reading, and all four scales — 2026-12-07

Campaign `520m/main_h100` (`d8226d8d…`) under `reports/RR_ROLEWISE_4SCALE_20261205/` on the OSU
volume: **16 of 16 cells complete**, ten passing evaluation steps per cell, driver status `complete`.
Read on the OSU H100 at 01:43 EST on 12-07 (14:43 CST) with the files that read 300M and 1.2B
(`ROLEWISE_300M_1P2B_READING_20261207.md`), unmodified: `rolewise_primary.py` (`41962bdb…`),
`rolewise_dose_response.py` (`12833ee8…`), `rolewise_levels_floor.py` (`e7206448…`). stderr of every
run was empty. Output and input hashes: `analysis/rolewise_520m_reading_20261207/`; on the volume
`READING_520m_20261207/` beside the campaign.

`rolewise_first_eval_units.py` (`1f4fb791…`) reports `pass` for this campaign: 160 evaluations in 16
cells, 32 units of 16 rows each, so the held-out units were scored in every evaluation read here
(`READING_520m_20261207/FIRST_EVAL_UNITS_520m.json`, sha256 `fe3cf444…`). This closes the check that
was still owed for 520M. Checkpoints were deleted after scoring, as registered.

This is the last role-wise campaign. The OSU H100's cards 0–3 are idle.

## 1. The registered primary reading at 520M

D = `G2_trained_pairs` − `G2_heldout_pairs` in points, mean over (family, block); the reading is
D(Muon) − D(AdamW), two-way cluster bootstrap over families and blocks, 2000 draws, seed 20261121.

| source | subset | D(Muon) − D(AdamW) | 95% CI | D(Muon) | D(AdamW) | detectable at 80% power |
|---|---|---:|---|---:|---:|---:|
| A | full-contrast, 10 families (primary) | **+4.53** | [−15.48, +24.69] | +74.1 | +69.5 | 28.7 |
| A | original-rule, 7 families (secondary) | −3.35 | [−27.23, +14.96] | +78.1 | +81.5 | 30.2 |
| M | full-contrast (primary) | **+3.28** | [−18.60, +19.69] | +79.2 | +75.9 | 27.4 |
| M | original-rule (secondary) | −0.45 | [−25.67, +18.76] | +78.8 | +79.2 | 31.8 |

**All four intervals cover zero. That is the registered result.**

## 2. The floor rule of 12-05, applied as registered

| source | floored families | by the rule | tertiary: families off the floor | tertiary contrast |
|---|---:|---|---:|---|
| A | 6 of 10 (`q1_f1`, `q2_f0`, `q2_f1`, `q2_f2`, `q3_f0`, `q3_f3`) | **not identified** | 4 | +4.69 [−39.86, +54.30] |
| M | 7 of 10 (`q0_f1`, `q1_f1`, `q1_f2`, `q2_f0`, `q2_f1`, `q2_f2`, `q3_f3`) | **not identified** | 3 | +1.56 [−68.75, +45.83] |

## 3. Levels at 520M

Mean over (family, block) at step 682, ten primary families, %, AdamW / Muon:

| source | Train | Seen | Rebind, trained pairs | Rebind, withheld pairs |
|---|---|---|---|---|
| A | 97.7 / 97.2 | 92.3 / 90.9 | 86.4 / 80.0 | 16.9 / 5.9 |
| M | 97.3 / 97.7 | 92.8 / 93.3 | 86.4 / 85.8 | 10.5 / 6.6 |

## 4. All four scales

| scale | source | primary D(Muon) − D(AdamW) | secondary | floored | tertiary (families off the floor) | Muon − AdamW: Seen, trained pairs, withheld pairs |
|---|---|---|---|---:|---|---|
| 130M | A | −1.46 [−12.50, +10.42] | −6.55 [−19.05, +2.38] | 8 | not computed (read before the rule) | −0.7, −4.0, −2.5 |
| 130M | M | +1.15 [−13.75, +17.82] | −7.59 [−23.52, +5.65] | 7 | not computed | −0.2, −7.2, −8.3 |
| 300M | A | −4.69 [−23.45, +13.12] | −9.60 [−30.80, +8.48] | 6 | +0.00 [−28.12, +30.47] | +0.9, −5.8, −1.1 |
| 300M | M | +6.25 [−8.12, +23.29] | +8.48 [−8.93, +26.79] | 5 | +3.75 [−19.07, +28.75] | −2.3, +4.5, −1.7 |
| 520M | A | +4.53 [−15.48, +24.69] | −3.35 [−27.23, +14.96] | 6 | +4.69 [−39.86, +54.30] | −1.4, −6.4, −10.9 |
| 520M | M | +3.28 [−18.60, +19.69] | −0.45 [−25.67, +18.76] | 7 | +1.56 [−68.75, +45.83] | +0.5, −0.6, −3.9 |
| 1.2B | A | −0.16 [−15.32, +14.69] | +0.22 [−16.52, +18.53] | 7 | +8.33 [−25.05, +37.50] | −0.6, −3.8, −3.6 |
| 1.2B | M | −2.03 [−19.22, +16.25] | −6.70 [−26.79, +16.08] | 6 | +6.25 [−31.25, +41.43] | +0.5, −6.1, −4.1 |

What the registered readings say:

- **All sixteen intervals (primary and secondary, eight cases) cover zero.** The primary estimate is
  negative in four cases and positive in four; no sign, no trend with scale.
- **By the floor rule the estimand is not identified in five of the six cases above 130M** (and
  would not be at 130M); the one identified case, 300M from the Muon source, reads +6.25 [−8.12,
  +23.29]. **Scale did not lift the floor**: 7 and 8 floored families at 130M, 5 to 7 above.
- **Withheld pairs break both optimizers.** Both solve 75 to 92% of the problems with trained pairs
  and 2 to 17% of those with withheld pairs; the drop is 69 to 81 points for either optimizer at
  every scale. That is the large effect in this experiment and it is common to the two.

What else is in the table, with its limits:

- **The tertiary contrast is zero or positive in all six cases** (+0.0 to +8.3 points), the direction
  the role-name account predicts (Muon loses more when the pairs are new). Every interval is at
  least 48 points wide and covers zero, the six cases share the same few families, and one of the
  six is exactly zero. This is a direction, not a finding.
- **Muon is below AdamW on withheld pairs in all eight cases** (−1.1 to −10.9 points) **and on trained
  pairs in seven of eight** (−0.6 to −7.2; +4.5 at 300M from the Muon source), while on Seen the two
  are within 2.3 points. Each number is a mean of four blocks (six at 130M) of single runs, and a
  single iGSM reading scatters by about 10 points between repeated runs, so no single entry counts.
  The trained-pairs panel is the condition of the main iGSM benchmark (new joint assignment of
  trained pairs), and its sign agrees with the main result.
- **One family carries most of what is off the floor.** `q0_f2`, the only family at an unseen-pair
  share of 0.50, is the one where withheld-pair problems are solved at a high rate. Correct of 64,
  AdamW / Muon: 300M 20 / 23 and 49 / 59; 520M 62 / 20 and 49 / 27; 1.2B 36 / 29 and 63 / 38
  (sources A, M). AdamW is far ahead in three of the six and Muon slightly ahead in the two at 300M.
  The dose-response tool gives this family's contrast as +60.94 [+18.75, +96.88] and +34.38 [+6.25,
  +68.75] at 520M and +40.62 [+15.62, +62.50] at 1.2B from the Muon source; those intervals resample four blocks
  of one family and say nothing about families. The registration keeps the dose-response in the
  appendix, confounded with family identity as it is, and that is where this belongs.

## 5. What can be said

As at 300M and 1.2B: the first registered outcome ("D(Muon) − D(AdamW) > 0 with G2_trained_pairs
close to G1 for both optimizers") is not observed, the second ("both G2 panels fall below G1 for Muon
and D(Muon) − D(AdamW) is near 0") is what the point estimates look like, and the reading cannot
confirm either, because the withheld panel sits on the floor in most families. **Role-wise iGSM does
not separate the two accounts at any of the four scales.** A design that could would need the
withheld panel off the floor in most families; the one family that is (half of its pairs unseen
rather than all) is the only place where the two optimizers come apart on withheld pairs.

## 6. Dose-response at 520M (appendix only, as registered)

Slope of the contrast against the share of unseen pairs, points per unit share: source A −101.4
[−213.3, +61.4], source M −52.0 [−138.8, +51.0]. Both intervals cover zero; one family at 0.50, two
at 0.75, seven at 1.00.

## 7. Paper

`tab:rolewise` now has all eight rows and a column with the number of floored families; Appendix
C.4 and the role-wise paragraph of Section 3.2 are rewritten for four scales (PDF of 12-07, 56
pages). The paper source is not in this repository.
