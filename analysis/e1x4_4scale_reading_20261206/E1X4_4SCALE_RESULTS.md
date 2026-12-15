# E1X4 at scale: results (official full-solution accuracy, %)

# 300m

Cells read: 1x 8, 2x 8, 4x 8 (8 expected in each). Arms analysed (all cells at step 2728): ['adamw', 'muon']; pending: []

## Most frequent level: mean accuracy by budget (1x = 682-step cells, 2x = E1-long, 4x = E1x4 at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 2x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|---|
| A | M | adamw | 100.0 | 100.0 | 96.9 | 100.0 | 100.0 | 100.0 |
| A | M | muon | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| A | G1 | adamw | 94.5 | 98.4 | 87.5 | 94.5 | 98.4 | 98.4 |
| A | G1 | muon | 93.0 | 96.9 | 93.8 | 96.9 | 96.9 | 98.4 |
| A | G2 | adamw | 73.4 | 71.5 | 51.6 | 73.0 | 68.0 | 68.4 |
| A | G2 | muon | 49.6 | 63.7 | 65.6 | 54.3 | 62.9 | 64.8 |
| M | M | adamw | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| M | M | muon | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 95.3 | 98.4 | 93.8 | 97.7 | 98.4 | 98.4 |
| M | G1 | muon | 94.5 | 98.4 | 91.4 | 95.3 | 98.4 | 98.4 |
| M | G2 | adamw | 82.4 | 87.9 | 79.7 | 80.5 | 85.2 | 85.2 |
| M | G2 | muon | 64.8 | 78.1 | 66.0 | 70.3 | 64.8 | 79.7 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | adamw | +0.4 | yes |
| A | muon | +2.0 | yes |
| M | adamw | +0.0 | yes |
| M | muon | +14.8 | no |

## Primary: Muon - AdamW on G2, most frequent level (pp, family-cluster 95% CI)

| source | 1x (682) | 2x (1364) | 4x (2728) | reading |
|---|---|---|---|---|
| A | -23.8 [-41.0, -3.1] | -7.8 [-16.4, +3.8] | -3.5 [-24.1, +19.8] | closed (within 5 pp; not an equivalence claim) |
| M | -17.6 [-27.3, -7.3] | -9.8 [-21.0, -0.9] | -5.5 [-25.0, +8.0] | inconclusive; still moving |

## Secondary: Muon - AdamW at 2728 by level and probe (pp, family-cluster 95% CI)

| source | probe | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| A | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| A | G1 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.8 [-2.3, +0.0] | +2.3 [+0.0, +7.0] |
| A | G2 | -3.5 [-24.1, +19.8] | +13.8 [-2.1, +32.6] | +21.1 [+2.4, +43.8] | +8.4 [-0.8, +18.5] |
| M | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| M | G1 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.8 [+0.0, +2.3] |
| M | G2 | -5.5 [-23.2, +8.0] | +1.9 [-1.1, +4.9] | +3.1 [-8.3, +16.7] | -2.2 [-10.3, +3.1] |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 40.9 |
| A | muon | 32.4 |
| M | adamw | 46.5 |
| M | muon | 39.4 |

# 520m

Cells read: 1x 8, 2x 8, 4x 8 (8 expected in each). Arms analysed (all cells at step 2728): ['adamw', 'muon']; pending: []

## Most frequent level: mean accuracy by budget (1x = 682-step cells, 2x = E1-long, 4x = E1x4 at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 2x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|---|
| A | M | adamw | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| A | M | muon | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| A | G1 | adamw | 96.9 | 98.4 | 92.2 | 97.7 | 99.2 | 99.2 |
| A | G1 | muon | 94.5 | 98.4 | 94.5 | 97.7 | 96.1 | 99.2 |
| A | G2 | adamw | 74.2 | 92.2 | 77.3 | 82.0 | 85.9 | 87.9 |
| A | G2 | muon | 69.1 | 83.2 | 69.5 | 80.1 | 75.4 | 78.9 |
| M | M | adamw | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| M | M | muon | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 97.7 | 98.4 | 96.1 | 98.4 | 99.2 | 99.2 |
| M | G1 | muon | 97.7 | 98.4 | 92.2 | 97.7 | 96.9 | 99.2 |
| M | G2 | adamw | 86.3 | 91.4 | 78.9 | 93.0 | 90.6 | 86.3 |
| M | G2 | muon | 69.5 | 67.2 | 52.7 | 57.8 | 68.4 | 62.5 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | adamw | +2.0 | yes |
| A | muon | +3.5 | yes |
| M | adamw | -4.3 | yes |
| M | muon | -5.9 | no |

## Primary: Muon - AdamW on G2, most frequent level (pp, family-cluster 95% CI)

| source | 1x (682) | 2x (1364) | 4x (2728) | reading |
|---|---|---|---|---|
| A | -5.1 [-16.0, +7.8] | -9.0 [-18.0, +0.4] | -9.0 [-29.5, +10.9] | inconclusive |
| M | -16.8 [-37.5, +2.4] | -24.2 [-45.1, -7.4] | -23.8 [-35.4, -12.5] | gap persists at 4x; still moving |

## Secondary: Muon - AdamW at 2728 by level and probe (pp, family-cluster 95% CI)

| source | probe | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| A | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| A | G1 | +0.0 [-2.3, +2.3] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.8 [-2.3, +0.0] |
| A | G2 | -9.0 [-29.9, +10.9] | -14.7 [-26.6, -3.7] | -9.0 [-21.0, +2.4] | -5.3 [-23.0, +9.7] |
| M | M | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| M | G1 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [-2.3, +2.3] | -0.8 [-2.3, +0.0] |
| M | G2 | -23.8 [-35.5, -12.5] | -0.6 [-11.2, +5.9] | -15.2 [-38.8, +3.9] | -18.1 [-35.3, -3.1] |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 50.7 |
| A | muon | 46.6 |
| M | adamw | 57.3 |
| M | muon | 48.1 |

