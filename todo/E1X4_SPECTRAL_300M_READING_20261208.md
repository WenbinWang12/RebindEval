# E1X4 spectral arms at 4×, 300M: the reading — 2026-12-08

The six cells of `AMENDMENT_E1X4_4SCALE_SPECTRAL_300M_20261207.md` finished on the OSU H200 at about
22:00 CST on 12-08: 6 of 6 complete, 14 of 14 evaluation steps each, 9.6 to 9.8 h of training and
0.4 to 0.6 h of evaluation per cell. Campaign `354188d4…`.

Read with `todo/runtime/e1x4_4scale_20261205/e1x4_4scale_spectral_analyze.py` (`a13b88ea…`), the
reader written and pushed on 12-07 before any of these cells had been scored. Output and input
hashes: `analysis/e1x4_4scale_spectral_300m_reading_20261208/`.

The reader reproduced the six Muon − AdamW contrasts of the registered 12-06 reading exactly before
computing anything of its own, as it is built to; the curves come from the unmodified `analyze_e1.py`
(`df61a2d3…`); the 1× spectral cells are H100X's delivery of 12-08
(`analysis/h100x_rev3_20261207/H1/`).

## 1. The registered contrast

Muon − AdamW is unchanged (it is the 12-06 reading): **−3.5 [−24.1, +19.8]** from source A,
**−5.5 [−25.0, +8.0]** from source M, both at 2,728 steps.

Spectral − Muon on Rebind at the most frequent level, points, 95% family-cluster interval
(32 units, 8 families, two rotations pooled):

| source | arm | 1× (682 steps) | 4× (2,728 steps) |
|---|---|---|---|
| A | p = 0.5 | **+12.50** [−0.52, +21.53] | **+0.00** [−24.31, +23.96] |
| A | p = 1 | unresolved: no rate was selected, so no cell exists | unresolved |
| M | p = 0.5 | **+9.77** [−6.25, +23.75] | **+1.17** [−9.03, +16.52] |
| M | p = 1 | **+3.12** [−17.41, +20.00] | **−10.55** [−34.69, +20.09] |

**Every interval covers zero.** The registered reading of the spectral arms ("advantage persists if
the interval of p = 1 − Muon excludes 0 above in both sources") is **not evaluable at 300M**,
because source A has no p = 1 cell. That was stated in the amendment before the runs, and the reader
prints it rather than a null.

## 2. What the point estimates do, said as weakly as they deserve

At one epoch both spectral arms sit above Muon on Rebind (+3 to +13 points); at four epochs that is
gone (+0.0, +1.2, −10.6). Muon itself gains most from the longer budget — from source M its Rebind
goes 64.8 → 79.7 between 2,000 and 2,728 steps, which is why the reader marks it **unstable** (the
design's rule is |G2(2728) − G2(2000)| ≤ 5 points) and labels both contrasts from that source "still
moving". The spectral arms are stable by the same rule (−4.7, +1.2, +2.0).

So the honest statement is: **at 300M the spectral advantage over Muon measured after one epoch does
not survive four epochs, and the intervals are far too wide to call the difference real.** Each cell
is one run and a single iGSM reading scatters by about 10 points between repeated runs, which is
most of what these intervals contain.

Levels at 2,728 on Rebind (most frequent level, %): source A — AdamW 68.4, Muon 64.8, p = 0.5 64.8;
source M — AdamW 85.2, Muon 79.7, p = 0.5 80.9, p = 1 69.1. The log-step area under the Rebind curve
over the 4× run favours AdamW in both sources (A: 40.9 against 32.4 for Muon and 33.1 for p = 0.5;
M: 46.5 against 39.4, 39.3 and 35.5).

## 3. What this does not say

- It does not say the spectral arms fail at scale. 520M is the scale where the registered reading
  **can** be evaluated: its decision resolved all four arms, so p = 1 exists in both sources there.
  That tranche started on the OSU H100 on 12-08 (`AMENDMENT_E1X4_4SCALE_SPECTRAL_520M_20261208.md`).
- It does not touch the one-epoch spectral result the paper reports. Those are the 1× cells, read
  here only as a comparison column; their own analysis is E4F's.
- Nothing here is a reason to change the 1.2B tranche (H6), which is registered on the 1.2B decision
  H100X is producing.

## 4. Record

| | |
|---|---|
| reader | `e1x4_4scale_spectral_analyze.py` `a13b88ea489185a21a4b727096dd748b05c9ee22a73f6d9c1567b00200f54c02` |
| base reader (imported, unchanged) | `e1x4_4scale_analyze.py` `4597a6b5…` |
| 4× spectral campaign | `354188d4933d819070f58103843cacc60444622c24b2ab68a3e9ed37a56bd68d` |
| 4× spectral curves | `ab8fed6b8bf318b5ab84d47b34de5ea6e276783d7bb656c237fd7e3e8e51f0bf` |
| 1× spectral curves (H100X) | `966e95ce5e45e54628e4470a1032c35a24252e68e94996165bd28ec9942942b0` |
| registered AdamW/Muon reading | `a494fc8b94294ec5a28f70c9f9fd8b92eadc9db75747cfd3c40e45c19461163e` |

H100X's `cells.json` lists the six 1× cells as records without a rotation field; it was turned into
the `{cell: {arm, source, rotation}}` map the reader takes, with the rotation read from the cell id.
The reader then checks arm, source and rotation of every curve row against that map and stops on any
disagreement, so the conversion cannot pass a wrong cell through. No accuracy was touched.
