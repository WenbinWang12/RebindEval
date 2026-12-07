# Role-wise iGSM at 300M and 1.2B: the registered readings — 2026-12-07

Campaigns `300m/main_h200` (`4d1cca62…`) and `1.2b/main_h200` (`789c6499…`) under
`reports/RR_ROLEWISE_4SCALE_20261205/` on the OSU volume, each **16 of 16 cells complete** with ten
passing evaluation steps per cell. Read on the OSU H200 at 00:51 EST on 12-07 (13:51 CST) with
`rolewise_primary.py` (`41962bdb…`) and `rolewise_dose_response.py` (`12833ee8…`), the files that read
130M on 12-03, unmodified. Both sources, both family subsets, nothing chosen after the fact. stderr
of every run was empty. Outputs and input hashes: `analysis/rolewise_300m_reading_20261207/`,
`analysis/rolewise_1p2b_reading_20261207/`; on the volume `READING_300m_20261207/` and
`READING_1p2b_20261207/` beside the campaigns.

520M (`520m/main_h100`) stood at 15 of 16 when this was written. It completed and was read the same
day: `ROLEWISE_520M_READING_20261207.md`, which also has the four scales side by side.

## 1. The registered primary reading

D = `G2_trained_pairs` − `G2_heldout_pairs` in points, mean over (family, block); the reading is
D(Muon) − D(AdamW) with a two-way cluster bootstrap over families and blocks, 2000 draws, seed
20261121. Four blocks per source at these scales (130M had six).

| scale | source | subset | D(Muon) − D(AdamW) | 95% CI | D(Muon) | D(AdamW) | detectable at 80% power |
|---|---|---|---:|---|---:|---:|---:|
| 300M | A | full-contrast, 10 families (primary) | **−4.69** | [−23.45, +13.12] | +70.6 | +75.3 | 26.1 |
| 300M | A | original-rule, 7 families (secondary) | −9.60 | [−30.80, +8.48] | +67.4 | +77.0 | 28.1 |
| 300M | M | full-contrast (primary) | **+6.25** | [−8.12, +23.29] | +75.5 | +69.2 | 22.4 |
| 300M | M | original-rule (secondary) | +8.48 | [−8.93, +26.79] | +82.4 | +73.9 | 25.5 |
| 1.2B | A | full-contrast (primary) | **−0.16** | [−15.32, +14.69] | +81.1 | +81.2 | 21.4 |
| 1.2B | A | original-rule (secondary) | +0.22 | [−16.52, +18.53] | +85.7 | +85.5 | 25.1 |
| 1.2B | M | full-contrast (primary) | **−2.03** | [−19.22, +16.25] | +73.3 | +75.3 | 25.4 |
| 1.2B | M | original-rule (secondary) | −6.70 | [−26.79, +16.08] | +75.0 | +81.7 | 30.6 |

**All eight intervals cover zero. That is the registered result.** Each optimizer's own D excludes
zero everywhere (+67 to +86 points). With 130M (−1.46 [−12.50, +10.42] and +1.15 [−13.75, +17.82])
the primary estimate is −1.5, −4.7, −0.2 from source A and +1.2, +6.3, −2.0 from source M at 130M,
300M and 1.2B: no sign and no trend with scale.

## 2. The floor rule registered on 12-05, applied as registered

`AMENDMENT_ROLEWISE_4SCALE_20261205.md`: a primary family is floored at a source if
`G2_heldout_pairs` has zero correct at step 682 in every block for both optimizers; if more than half
of the ten primary families are floored the estimand is not identified there; the same contrast over
the families off the floor is tertiary and computed only if at least three remain. (The rule was
the assistant's proposal, registered before any run; the operator may still strike it.) Computed by
`todo/runtime/rolewise_4scale_20261205/rolewise_levels_floor.py` (`e7206448…`, written 12-07), which
imports the registered reader's own loader, estimator and bootstrap rather than re-deriving them.

| scale | source | floored families | by the rule | tertiary: families off the floor | tertiary contrast |
|---|---|---:|---|---:|---|
| 130M | A | 8 of 10 | not identified | 2 | not computed (130M was read on 12-03, before the rule) |
| 130M | M | 7 of 10 | not identified | 3 | not computed (same) |
| 300M | A | 6 of 10 | **not identified** | 4 | +0.00 [−28.12, +30.47] |
| 300M | M | 5 of 10 | identified (exactly half) | 5 | +3.75 [−19.07, +28.75] |
| 1.2B | A | 7 of 10 | **not identified** | 3 | +8.33 [−25.05, +37.50] |
| 1.2B | M | 6 of 10 | **not identified** | 4 | +6.25 [−31.25, +41.43] |

The floored families are almost the same set everywhere: `q1_f1`, `q2_f0`, `q2_f1`, `q2_f2`, `q3_f3`
in all four cases, plus `q1_f2` in three and `q3_f0` in one. In a floored family the contrast is the
optimizer difference on trained pairs and nothing else. **Scale did not lift the floor**: seven and
eight floored families at 130M, five to seven at 300M and 1.2B. The one case the rule calls
identified, 300M from the Muon source, reads +6.25 [−8.12, +23.29].

## 3. Levels

Mean over (family, block) of the per-unit accuracy at step 682, ten primary families, %, AdamW / Muon:

| scale | source | Train | Seen | Rebind, trained pairs | Rebind, withheld pairs |
|---|---|---|---|---|---|
| 300M | A | 95.6 / 95.0 | 89.8 / 90.8 | 81.1 / 75.3 | 5.8 / 4.7 |
| 300M | M | 96.7 / 96.7 | 92.8 / 90.5 | 80.9 / 85.5 | 11.7 / 10.0 |
| 1.2B | A | 98.9 / 97.2 | 95.3 / 94.7 | 91.9 / 88.1 | 10.6 / 7.0 |
| 1.2B | M | 98.1 / 97.5 | 95.8 / 96.2 | 90.3 / 84.2 | 15.0 / 10.9 |

- **Both optimizers fail on withheld pairs, and about equally.** A problem whose role-name pairs were
  never trained is solved 5 to 15% of the time by either optimizer at either scale, against 75 to 92%
  when the pairs were trained. That drop of about 70 to 80 points is the large effect in this
  experiment, and it is common to the two optimizers.
- **On trained pairs in a new joint assignment Muon is behind in three of four cases**: −5.8, +4.6,
  −3.8 and −6.1 points (300M A, 300M M, 1.2B A, 1.2B M); on withheld pairs −1.1, −1.7, −3.6 and −4.1.
  Each number is a mean of four blocks, and a single iGSM reading scatters by about 10 points between
  repeated runs (measured on 2026-11-29 for the component arms), so none of these is a finding by
  itself.

## 4. What the design predicted, and what can be said

The design registered two outcomes: "If Muon ties the computation to the role-name pairs seen in
training, D(Muon) − D(AdamW) > 0 with G2_trained_pairs close to G1 for both optimizers. If the main
G2 gap comes from new joint assignments, both G2 panels fall below G1 for Muon and D(Muon) −
D(AdamW) is near 0."

- The first outcome is **not** observed: no interval is above zero, the estimates have both signs,
  and `G2_trained_pairs` is 3 to 16 points below Seen for both optimizers rather than close to it.
- The second outcome is what the point estimates look like (interaction near zero, both Rebind panels
  below Seen), but the reading cannot confirm it: the intervals are ±15 to ±18 points wide, the
  smallest detectable gap is 21 to 26 points, and in three of four cases most families are floored.
- So role-wise iGSM at 300M and 1.2B, like 130M, **does not separate the two accounts**. It shows
  that an untrained role-name pair is what breaks both optimizers on this task; it does not show that
  it breaks Muon more.

## 5. Dose-response (appendix only, as registered)

Slope of the contrast against the share of unseen pairs, points per unit share: 300M A −29.8
[−191.7, +59.3], 300M M +32.7 [−110.5, +97.5], 1.2B A −2.0 [−95.8, +102.7], 1.2B M −68.5 [−153.8,
+85.9]. The dose is confounded with family identity (one family at 0.50, two at 0.75, seven at
1.00); every interval covers zero. Nothing to report beyond that.

## 6. Checks

- `rolewise_first_eval_units.py`: `pass` at 300M (12-06) and at 1.2B (12-07, 160 evaluations in 16
  cells, 32 units of 16 rows each), so the held-out units were scored in every evaluation read here.
- The tertiary line of 300M source A reads exactly +0.00 with D = +63.28 for both optimizers. That is
  a coincidence of counts, not a defect: over its four families AdamW has 199 of 256 on trained and 37
  of 256 on withheld pairs, Muon 192 and 30, a difference of 162 in both.
- Checkpoints of both campaigns were deleted after scoring, as registered; neither can be scored on
  anything new.
