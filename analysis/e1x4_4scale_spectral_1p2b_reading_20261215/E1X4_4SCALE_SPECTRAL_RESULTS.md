# E1X4 at scale, spectral arms: 1.2b (official full-solution accuracy, %)

4x spectral cells read: 8; read at 2,728: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []; unresolved in the E4F selection (no cell): []

1x spectral cells read: 8; read at 682: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []

The Muon - AdamW contrasts of the registered reading were reproduced exactly before anything below was computed.

## Most frequent level: mean accuracy (1x = 682-step cells; 4x at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|
| A | M | adamw | - | 100.0 | 99.2 | 100.0 | 100.0 |
| A | M | muon | - | 99.2 | 100.0 | 100.0 | 100.0 |
| A | M | spectral_p1 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| A | M | spectral_p05 | 100.0 | 100.0 | 99.2 | 99.2 | 100.0 |
| A | G1 | adamw | 97.7 | 93.8 | 97.7 | 98.4 | 98.4 |
| A | G1 | muon | 96.9 | 96.9 | 95.3 | 98.4 | 99.2 |
| A | G1 | spectral_p1 | 97.7 | 96.1 | 95.3 | 98.4 | 99.2 |
| A | G1 | spectral_p05 | 98.4 | 93.0 | 96.9 | 99.2 | 100.0 |
| A | G2 | adamw | 91.8 | 79.3 | 82.8 | 85.5 | 86.3 |
| A | G2 | muon | 63.7 | 69.5 | 65.2 | 70.3 | 80.5 |
| A | G2 | spectral_p1 | 87.9 | 67.6 | 75.4 | 77.3 | 79.7 |
| A | G2 | spectral_p05 | 95.3 | 77.0 | 78.5 | 81.2 | 91.4 |
| M | M | adamw | - | 100.0 | 99.2 | 100.0 | 100.0 |
| M | M | muon | - | 100.0 | 100.0 | 100.0 | 100.0 |
| M | M | spectral_p1 | 100.0 | 99.2 | 100.0 | 99.2 | 100.0 |
| M | M | spectral_p05 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 98.4 | 96.1 | 97.7 | 98.4 | 99.2 |
| M | G1 | muon | 99.2 | 96.1 | 98.4 | 99.2 | 99.2 |
| M | G1 | spectral_p1 | 98.4 | 95.3 | 98.4 | 97.7 | 99.2 |
| M | G1 | spectral_p05 | 97.7 | 97.7 | 97.7 | 98.4 | 99.2 |
| M | G2 | adamw | 83.6 | 81.6 | 86.3 | 86.7 | 89.8 |
| M | G2 | muon | 94.1 | 83.6 | 90.2 | 85.9 | 89.8 |
| M | G2 | spectral_p1 | 91.8 | 82.4 | 85.5 | 90.2 | 93.8 |
| M | G2 | spectral_p05 | 88.3 | 87.9 | 82.8 | 85.9 | 89.8 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | muon | +10.2 | no |
| A | spectral_p1 | +2.3 | yes |
| A | spectral_p05 | +10.2 | no |
| M | muon | +3.9 | yes |
| M | spectral_p1 | +3.5 | yes |
| M | spectral_p05 | +3.9 | yes |

## Primary: spectral - Muon on G2 at 2728, most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | -0.8 [-12.8, +15.1] (interval covers zero; still moving) | +10.9 [-4.3, +34.8] (interval covers zero; still moving) |
| M | +3.9 [-0.8, +10.0] (interval covers zero) | +0.0 [-11.1, +14.3] (interval covers zero) |

Spectral reading: does not persist

## Spectral - Muon on G2 at 1x (682 steps), most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | +24.2 [-6.7, +57.8] (interval covers zero) | +31.6 [+9.0, +62.5] (interval above zero) |
| M | -2.3 [-10.4, +6.2] (interval covers zero) | -5.9 [-12.1, -0.9] (interval below zero) |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 64.3 |
| A | muon | 48.9 |
| A | spectral_p1 | 49.7 |
| A | spectral_p05 | 56.1 |
| M | adamw | 64.8 |
| M | muon | 56.5 |
| M | spectral_p1 | 57.6 |
| M | spectral_p05 | 57.7 |

