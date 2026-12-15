# E1X4 at scale, spectral arms: 520m (official full-solution accuracy, %)

4x spectral cells read: 8; read at 2,728: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []; unresolved in the E4F selection (no cell): []

1x spectral cells read: 8; read at 682: ['A/spectral_p05', 'A/spectral_p1', 'M/spectral_p05', 'M/spectral_p1']; pending: []

The Muon - AdamW contrasts of the registered reading were reproduced exactly before anything below was computed.

## Most frequent level: mean accuracy (1x = 682-step cells; 4x at 682 / 1364 / 2000 / 2728)

| source | probe | arm | 1x | 4x@682 | 4x@1364 | 4x@2000 | 4x@2728 |
|---|---|---|---|---|---|---|---|
| A | M | adamw | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| A | M | muon | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| A | M | spectral_p1 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| A | M | spectral_p05 | 100.0 | 99.2 | 99.2 | 100.0 | 100.0 |
| A | G1 | adamw | 96.9 | 92.2 | 97.7 | 99.2 | 99.2 |
| A | G1 | muon | 94.5 | 94.5 | 97.7 | 96.1 | 99.2 |
| A | G1 | spectral_p1 | 96.1 | 92.2 | 95.3 | 97.7 | 97.7 |
| A | G1 | spectral_p05 | 96.1 | 90.6 | 97.7 | 98.4 | 98.4 |
| A | G2 | adamw | 74.2 | 77.3 | 82.0 | 85.9 | 87.9 |
| A | G2 | muon | 69.1 | 69.5 | 80.1 | 75.4 | 78.9 |
| A | G2 | spectral_p1 | 80.9 | 74.2 | 77.7 | 80.1 | 81.6 |
| A | G2 | spectral_p05 | 79.3 | 64.1 | 72.7 | 82.4 | 83.6 |
| M | M | adamw | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| M | M | muon | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 |
| M | M | spectral_p1 | 100.0 | 97.7 | 100.0 | 100.0 | 100.0 |
| M | M | spectral_p05 | 100.0 | 98.4 | 100.0 | 100.0 | 100.0 |
| M | G1 | adamw | 97.7 | 96.1 | 98.4 | 99.2 | 99.2 |
| M | G1 | muon | 97.7 | 92.2 | 97.7 | 96.9 | 99.2 |
| M | G1 | spectral_p1 | 95.3 | 90.6 | 97.7 | 97.7 | 99.2 |
| M | G1 | spectral_p05 | 96.9 | 93.0 | 96.9 | 97.7 | 99.2 |
| M | G2 | adamw | 86.3 | 78.9 | 93.0 | 90.6 | 86.3 |
| M | G2 | muon | 69.5 | 52.7 | 57.8 | 68.4 | 62.5 |
| M | G2 | spectral_p1 | 86.7 | 70.7 | 68.4 | 78.1 | 78.1 |
| M | G2 | spectral_p05 | 86.7 | 68.4 | 76.2 | 72.7 | 73.4 |

## Stability (G2, most frequent level): G2(2728) - G2(2000), pp; stable if |.| <= 5

| source | arm | change | stable |
|---|---|---|---|
| A | muon | +3.5 | yes |
| A | spectral_p1 | +1.6 | yes |
| A | spectral_p05 | +1.2 | yes |
| M | muon | -5.9 | no |
| M | spectral_p1 | +0.0 | yes |
| M | spectral_p05 | +0.8 | yes |

## Primary: spectral - Muon on G2 at 2728, most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | +2.7 [-1.2, +7.6] (interval covers zero) | +4.7 [-2.2, +9.8] (interval covers zero) |
| M | +15.6 [-7.2, +28.8] (interval covers zero; still moving) | +10.9 [+3.6, +19.2] (interval above zero; still moving) |

Spectral reading: does not persist

## Spectral - Muon on G2 at 1x (682 steps), most frequent level (pp, family-cluster 95% CI)

| source | p=1 - Muon | p=0.5 - Muon |
|---|---|---|
| A | +11.7 [-3.1, +24.7] (interval covers zero) | +10.2 [+4.7, +16.1] (interval above zero) |
| M | +17.2 [+4.7, +33.5] (interval above zero) | +17.2 [+3.1, +35.4] (interval above zero) |

## Secondary: log-step AUC of G2 at the most frequent level, 4x runs (%)

| source | arm | AUC |
|---|---|---|
| A | adamw | 50.7 |
| A | muon | 46.6 |
| A | spectral_p1 | 43.8 |
| A | spectral_p05 | 43.7 |
| M | adamw | 57.3 |
| M | muon | 48.1 |
| M | spectral_p1 | 45.8 |
| M | spectral_p05 | 51.8 |

