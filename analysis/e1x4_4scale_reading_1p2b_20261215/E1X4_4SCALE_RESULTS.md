# E1X4 at scale: results (official full-solution accuracy, %)

# 1.2b

Cells read: 1x 8, 2x 8, 4x 8 (8 expected in each). Arms analysed (all cells at step 2728): ['adamw', 'muon']; pending: []

## Most frequent level: mean accuracy by budget (1x = 682-step cells, 2x = E1-long, 4x = E1x4 at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 2x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|---|
| A | M | adamw | - | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 |
| A | M | muon | - | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| A | G1 | adamw | 97.7 | 99.2 | 93.8 | 97.7 | 98.4 | 98.4 |
| A | G1 | muon | 96.9 | 98.4 | 96.9 | 95.3 | 98.4 | 99.2 |
| A | G2 | adamw | 91.8 | 90.6 | 79.3 | 82.8 | 85.5 | 86.3 |
| A | G2 | muon | 63.7 | 68.8 | 69.5 | 65.2 | 70.3 | 80.5 |
| M | M | adamw | - | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 |
| M | M | muon | - | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 98.4 | 99.2 | 96.1 | 97.7 | 98.4 | 99.2 |
| M | G1 | muon | 99.2 | 99.2 | 96.1 | 98.4 | 99.2 | 99.2 |
| M | G2 | adamw | 83.6 | 93.4 | 81.6 | 86.3 | 86.7 | 89.8 |
| M | G2 | muon | 94.1 | 87.1 | 83.6 | 90.2 | 85.9 | 89.8 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | adamw | +0.8 | yes |
| A | muon | +10.2 | no |
| M | adamw | +3.1 | yes |
| M | muon | +3.9 | yes |

## Primary: Muon - AdamW on G2, most frequent level (pp, family-cluster 95% CI)

| source | 1x (682) | 2x (1364) | 4x (2728) | reading |
|---|---|---|---|---|
| A | -28.1 [-48.4, -11.6] | -21.9 [-49.2, -1.7] | -5.9 [-20.5, +5.8] | inconclusive; still moving |
| M | +10.5 [-5.9, +32.1] | -6.2 [-15.6, +2.1] | +0.0 [-10.9, +10.2] | closed (within 5 pp; not an equivalence claim) |

## Secondary: Muon - AdamW at 2728 by level and probe (pp, family-cluster 95% CI)

| source | probe | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| A | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -3.1 [-7.8, +0.0] |
| A | G1 | +0.8 [+0.0, +2.3] | +0.0 [+0.0, +0.0] | -1.6 [-4.7, +0.0] | +0.0 [+0.0, +0.0] |
| A | G2 | -5.9 [-20.8, +6.2] | -19.7 [-39.7, -3.1] | -27.7 [-47.9, -10.1] | -27.5 [-48.3, -3.1] |
| M | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +1.6 [+0.0, +3.9] |
| M | G1 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| M | G2 | +0.0 [-10.4, +10.2] | +18.4 [+8.2, +27.6] | -7.0 [-28.1, +10.7] | +2.5 [-0.3, +5.6] |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 64.3 |
| A | muon | 48.9 |
| M | adamw | 64.8 |
| M | muon | 56.5 |

