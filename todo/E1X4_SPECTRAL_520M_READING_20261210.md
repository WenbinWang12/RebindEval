# E1X4 spectral arms at 4x, 520M: the reading — 2026-12-10

The eight cells of `AMENDMENT_E1X4_4SCALE_SPECTRAL_520M_20261208.md` finished on the OSU H100 at
18:57 CST on 12-09: 8 of 8 complete, 14 of 14 evaluation steps each. Campaign
`65edb6b568f2ab811b39fdf7792cb8b698a0afd650ef92410bceca13db957413`.

Read with the registered reader `e1x4_4scale_spectral_analyze.py` (`a13b88ea…`), written and pushed
on 12-07 before any of these cells existed. Output and input hashes:
`analysis/e1x4_4scale_spectral_520m_reading_20261210/`. The reader reproduced the six registered
Muon − AdamW contrasts exactly before computing anything of its own.

**This is the scale where the registered reading can be evaluated.** The 520M decision resolved all
four cases (`IGSM_520M_FINAL_DECISION.json`, `f58455b6…`, zero extension rounds, `unresolved: []`),
so every (source, arm) has a cell at 1x and at 4x.

## 1. The registered contrast

Spectral − Muon on Rebind at the most frequent level, points, 95% family-cluster interval
(32 units, 8 families, two rotations pooled):

| source | arm | 1x (682 steps) | 4x (2,728 steps) |
|---|---|---|---|
| A | p = 1 | **+11.72** [−3.13, +24.70] | **+2.73** [−1.25, +7.59] |
| A | p = 0.5 | **+10.16** [+4.69, +16.07] | **+4.69** [−2.23, +9.82] |
| M | p = 1 | **+17.19** [+4.69, +33.48] | **+15.63** [−7.15, +28.82] |
| M | p = 0.5 | **+17.19** [+3.13, +35.42] | **+10.94** [+3.57, +19.20] |

**The registered reading of the spectral arms is "does not persist".** The rule asks the interval of
p = 1 − Muon to lie above zero in both sources at 4x; it covers zero in both (A: [−1.25, +7.59],
M: [−7.15, +28.82]). At 1x the same contrast excludes zero from source M but not from source A, so
even the one-epoch reading is not "persists" by that rule.

Every point estimate stays positive at 4x, and p = 0.5 from source M keeps an interval above zero
(+10.94 [+3.57, +19.20]), but Muon from that source is marked **unstable** (Rebind 68.4 → 62.5
between steps 2,000 and 2,728, |change| 5.9 > 5), so the reader labels both M contrasts "still
moving". The three spectral arms of that source move by at most 0.8 points over the same interval.

## 2. Against 300M

| | 300M 1x | 300M 4x | 520M 1x | 520M 4x |
|---|---|---|---|---|
| A p = 0.5 | +12.5 | +0.0 | +10.2 | +4.7 |
| A p = 1 | unresolved: no cell | unresolved | +11.7 | +2.7 |
| M p = 0.5 | +9.8 | +1.2 | +17.2 | +10.9 |
| M p = 1 | +3.1 | −10.6 | +17.2 | +15.6 |

At both scales the advantage shrinks from 1x to 4x. At 520M it shrinks less and stays positive in
all four cases; at 300M one of the three evaluable cases turned negative. Nothing here separates
"the advantage halves with the budget" from "one run scatters by ten points": every 4x interval but
one covers zero, and a single iGSM reading scatters by about 10 points between repeated runs.

## 3. Levels at 2,728 on Rebind (most frequent level, %)

source A — AdamW 87.9, Muon 78.9, p = 1 81.6, p = 0.5 83.6.
source M — AdamW 86.3, Muon 62.5, p = 1 78.1, p = 0.5 73.4.

**AdamW is above every spectral arm at 4x in both sources**, by 4.3 to 12.9 points. The log-step
area under the Rebind curve says the same (A: AdamW 50.7 against 46.6, 43.8, 43.7; M: AdamW 57.3
against 48.1, 45.8, 51.8). The spectral arms recover part of what Muon loses and do not reach AdamW
at this budget, which is the opposite of the one-epoch matched-loss picture at 520M on VarTrace,
where p = 1 is above AdamW.

## 4. Record

| | |
|---|---|
| reader | `e1x4_4scale_spectral_analyze.py` `a13b88ea489185a21a4b727096dd748b05c9ee22a73f6d9c1567b00200f54c02` |
| base reader (imported, unchanged) | `e1x4_4scale_analyze.py` `4597a6b5…` |
| 4x spectral campaign | `65edb6b568f2ab811b39fdf7792cb8b698a0afd650ef92410bceca13db957413` |
| 4x spectral curves | `6f4fcd9a5ac4385f511733199f0d4eeb97c3535433c75d6f2396569c513648f0` |
| 1x spectral curves (A100) | `0813f4a76807277e7ceaec7224fefbb0f9e07323356dcee7f865e5a4572a780b` |
| registered AdamW/Muon reading | `a494fc8b94294ec5a28f70c9f9fd8b92eadc9db75747cfd3c40e45c19461163e` |
| 520M decision | `f58455b66da9247fd2fc03dc554ef70daab68a44a8b159f2c7d706a822c6d94f` |

The 1x cells are the A100's own: the selected k0-o22 grid cell of each case (the `best_cell` of the
decision) and the k2-o22 E4F spectral cell of the same arm and source. The two campaigns
(`040912f7…` and `7c831f39…`) were read separately by the unmodified `analyze_e1.py` and their
`curves_long.csv` concatenated after checking that the headers agree. The reader checks arm, source
and rotation of every row against the cell map and stops on any disagreement.
