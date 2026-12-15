# E1X4 at scale, spectral arms: 300m (official full-solution accuracy, %)

4x spectral cells read: 8; read at 2,728: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []; unresolved in the E4F selection (no cell): []

1x spectral cells read: 8; read at 682: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []

The Muon - AdamW contrasts of the registered reading were reproduced exactly before anything below was computed.

## Most frequent level: mean accuracy (1x = 682-step cells; 4x at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|
| A | M | adamw | 100.0 | 96.9 | 100.0 | 100.0 | 100.0 |
| A | M | muon | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| A | M | spectral_p1 | 100.0 | 100.0 | 99.2 | 100.0 | 100.0 |
| A | M | spectral_p05 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| A | G1 | adamw | 94.5 | 87.5 | 94.5 | 98.4 | 98.4 |
| A | G1 | muon | 93.0 | 93.8 | 96.9 | 96.9 | 98.4 |
| A | G1 | spectral_p1 | 92.2 | 89.1 | 96.1 | 98.4 | 97.7 |
| A | G1 | spectral_p05 | 93.8 | 86.7 | 93.8 | 97.7 | 98.4 |
| A | G2 | adamw | 73.4 | 51.6 | 73.0 | 68.0 | 68.4 |
| A | G2 | muon | 49.6 | 65.6 | 54.3 | 62.9 | 64.8 |
| A | G2 | spectral_p1 | 85.2 | 75.4 | 69.5 | 80.9 | 81.2 |
| A | G2 | spectral_p05 | 62.1 | 50.4 | 60.2 | 69.5 | 64.8 |
| M | M | adamw | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| M | M | muon | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| M | M | spectral_p1 | 100.0 | 96.9 | 99.2 | 100.0 | 100.0 |
| M | M | spectral_p05 | 100.0 | 98.4 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 95.3 | 93.8 | 97.7 | 98.4 | 98.4 |
| M | G1 | muon | 94.5 | 91.4 | 95.3 | 98.4 | 98.4 |
| M | G1 | spectral_p1 | 94.5 | 89.1 | 94.5 | 96.9 | 98.4 |
| M | G1 | spectral_p05 | 93.8 | 92.2 | 96.1 | 98.4 | 98.4 |
| M | G2 | adamw | 82.4 | 79.7 | 80.5 | 85.2 | 85.2 |
| M | G2 | muon | 64.8 | 66.0 | 70.3 | 64.8 | 79.7 |
| M | G2 | spectral_p1 | 68.0 | 53.9 | 64.1 | 68.0 | 69.1 |
| M | G2 | spectral_p05 | 74.6 | 65.6 | 68.0 | 78.9 | 80.9 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | muon | +2.0 | yes |
| A | spectral_p1 | +0.4 | yes |
| A | spectral_p05 | -4.7 | yes |
| M | muon | +14.8 | no |
| M | spectral_p1 | +1.2 | yes |
| M | spectral_p05 | +2.0 | yes |

## Primary: spectral - Muon on G2 at 2728, most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | +16.4 [+0.0, +36.6] (interval covers zero) | +0.0 [-24.0, +24.1] (interval covers zero) |
| M | -10.5 [-35.7, +21.9] (interval covers zero; still moving) | +1.2 [-8.8, +16.7] (interval covers zero; still moving) |

Spectral reading: does not persist

## Spectral - Muon on G2 at 1x (682 steps), most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | +35.5 [+21.0, +49.6] (interval above zero) | +12.5 [-0.4, +21.3] (interval covers zero) |
| M | +3.1 [-19.5, +21.1] (interval covers zero) | +9.8 [-6.2, +24.6] (interval covers zero) |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 40.9 |
| A | muon | 32.4 |
| A | spectral_p1 | 37.9 |
| A | spectral_p05 | 33.1 |
| M | adamw | 46.5 |
| M | muon | 39.4 |
| M | spectral_p1 | 35.5 |
| M | spectral_p05 | 39.3 |

