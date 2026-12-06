# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 90.1 | 89.5 |
| perm_cov | 96.4 | 95.4 |
| anchor_unc | 89.1 | 87.0 |
| perm_unc | 94.1 | 95.3 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +0.11 [-0.15, +0.32] | [-0.41, +0.71] | w0 -0.33, w1 -0.04, w2 +0.68 |
| D perm_cov | -0.42 [-0.79, -0.02] | [-0.93, +0.03] | w0 -0.13, w1 -0.38, w2 -0.74 |
| D anchor_unc | -0.21 [-0.52, +0.06] | [-0.55, +0.10] | w0 -0.14, w1 -0.34, w2 -0.13 |
| D perm_unc | +0.03 [-0.31, +0.42] | [-0.59, +0.76] | w0 +0.79, w1 -0.26, w2 -0.43 |
| I_P (primary) | +0.14 [-0.31, +0.42] | [-0.63, +0.91] | w0 -0.57, w1 +0.13, w2 +0.86 |
| I_C | +0.07 [-0.25, +0.39] | [-0.46, +0.57] | w0 +0.55, w1 -0.09, w2 -0.25 |
| P x C | -0.76 [-1.39, -0.15] | [-1.50, -0.12] | w0 -0.73, w1 -0.43, w2 -1.13 |
| I_P cov | +0.52 [+0.02, +0.93] | [-0.32, +1.49] | w0 -0.20, w1 +0.34, w2 +1.42 |
| I_P unc | -0.24 [-0.77, +0.14] | [-1.04, +0.49] | w0 -0.93, w1 -0.08, w2 +0.29 |

**Pre-registered reading of I_P: inconclusive** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -0.7 [-2.3, +0.9] | [-4.4, +2.7] | w0 -4.2, w1 -0.4, w2 +2.6 |
| D perm_cov | -1.0 [-2.2, +0.3] | [-2.3, +0.3] | w0 -1.0, w1 -0.9, w2 -0.9 |
| D anchor_unc | -2.1 [-4.6, +0.2] | [-4.7, +0.6] | w0 -2.0, w1 -3.1, w2 -1.2 |
| D perm_unc | +1.2 [-0.6, +3.4] | [-2.0, +6.0] | w0 +6.0, w1 -1.0, w2 -1.3 |
| I_P (primary) | -1.5 [-3.5, +0.3] | [-5.7, +2.2] | w0 -5.5, w1 -0.8, w2 +1.8 |
| I_C | +0.4 [-1.7, +2.5] | [-3.0, +4.6] | w0 +4.6, w1 -1.4, w2 -2.1 |
| P x C | -3.6 [-7.4, -0.1] | [-7.7, +0.2] | w0 -4.8, w1 -2.6, w2 -3.4 |
| I_P cov | +0.3 [-1.6, +2.3] | [-3.4, +3.7] | w0 -3.1, w1 +0.5, w2 +3.5 |
| I_P unc | -3.3 [-6.5, -0.1] | [-8.4, +1.5] | w0 -7.9, w1 -2.1, w2 +0.1 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -6.1 [-7.2, -5.0] | [-8.0, -4.2] | w0 -4.7, w1 -5.6, w2 -8.0 |
| D perm_cov | -7.6 [-8.6, -6.4] | [-9.3, -5.1] | w0 -5.2, w1 -8.5, w2 -8.9 |
| D anchor_unc | -7.6 [-8.8, -6.4] | [-8.9, -6.1] | w0 -6.8, w1 -8.1, w2 -7.8 |
| D perm_unc | -8.3 [-9.5, -7.1] | [-11.5, -4.2] | w0 -4.1, w1 -11.4, w2 -9.4 |
| I_P (primary) | +1.1 [+0.3, +1.9] | [-1.1, +3.2] | w0 -1.1, w1 +3.1, w2 +1.3 |
| I_C | -1.1 [-2.0, -0.2] | [-2.7, +0.3] | w0 -0.5, w1 -2.7, w2 -0.1 |
| P x C | -0.7 [-2.4, +0.9] | [-3.7, +1.5] | w0 -3.2, w1 +0.4, w2 +0.7 |
| I_P cov | +1.5 [+0.5, +2.5] | [+0.0, +3.1] | w0 +0.5, w1 +2.9, w2 +0.9 |
| I_P unc | +0.7 [-0.5, +2.0] | [-2.8, +3.4] | w0 -2.7, w1 +3.3, w2 +1.6 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -7.7 [-10.7, -4.9] | [-13.0, -3.0] | w0 -4.0, w1 -13.0, w2 -6.2 |
| D perm_cov | -1.8 [-4.7, +1.1] | [-6.9, +2.8] | w0 -0.2, w1 +1.5, w2 -6.7 |
| D anchor_unc | -7.2 [-10.3, -4.3] | [-11.7, -3.5] | w0 -10.5, w1 -6.5, w2 -4.6 |
| D perm_unc | -2.4 [-5.0, +0.2] | [-5.3, +0.7] | w0 -0.4, w1 -3.1, w2 -3.6 |
| I_P (primary) | -5.4 [-7.9, -2.8] | [-10.1, -0.3] | w0 -6.9, w1 -9.0, w2 -0.3 |
| I_C | -0.0 [-3.3, +3.2] | [-4.6, +4.3] | w0 -3.4, w1 +0.9, w2 +2.3 |
| P x C | +1.1 [-3.4, +5.6] | [-7.6, +10.5] | w0 -6.3, w1 +11.1, w2 -1.4 |
| I_P cov | -6.0 [-9.3, -2.5] | [-14.3, +0.8] | w0 -3.8, w1 -14.5, w2 +0.4 |
| I_P unc | -4.8 [-8.3, -1.5] | [-11.1, -0.3] | w0 -10.1, w1 -3.5, w2 -1.0 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | -0.20 [-0.46, +0.07] | [-0.56, +0.14] | w0 -0.27, w1 +0.07, w2 -0.39 |
| SW | D perm_cov | -0.33 [-1.12, +0.16] | [-1.67, +0.53] | w0 +0.46, w1 -0.19, w2 -1.25 |
| SW | D anchor_unc | -0.27 [-0.61, -0.05] | [-0.68, +0.00] | w0 -0.24, w1 -0.47, w2 -0.11 |
| SW | D perm_unc | -0.32 [-0.96, +0.07] | [-1.25, +0.32] | w0 +0.31, w1 -0.68, w2 -0.59 |
| SW | I_P (primary) | +0.09 [-0.15, +0.51] | [-0.56, +0.89] | w0 -0.64, w1 +0.24, w2 +0.67 |
| SW | I_C | -0.03 [-0.61, +0.46] | [-0.91, +0.73] | w0 -0.06, w1 -0.51, w2 +0.47 |
| SW | P x C | -0.09 [-1.09, +0.78] | [-1.16, +0.99] | w0 +0.17, w1 -0.05, w2 -0.38 |
| SW | I_P cov | +0.13 [-0.38, +0.95] | [-0.74, +1.34] | w0 -0.72, w1 +0.26, w2 +0.86 |
| SW | I_P unc | +0.05 [-0.37, +0.63] | [-0.59, +0.81] | w0 -0.55, w1 +0.21, w2 +0.48 |
| G1 | D anchor_cov | -0.39 [-0.97, +0.17] | [-1.27, +0.37] | w0 -0.60, w1 +0.51, w2 -1.10 |
| G1 | D perm_cov | -0.20 [-1.34, +1.17] | [-1.60, +1.22] | w0 +0.38, w1 +0.00, w2 -0.97 |
| G1 | D anchor_unc | +0.54 [+0.00, +0.86] | [+0.00, +1.48] | w0 +1.62, w1 +0.00, w2 +0.00 |
| G1 | D perm_unc | +0.07 [-0.75, +1.00] | [-1.04, +1.57] | w0 -0.60, w1 +0.91, w2 -0.10 |
| G1 | I_P (primary) | +0.14 [-0.90, +0.72] | [-0.98, +0.85] | w0 +0.62, w1 -0.20, w2 -0.01 |
| G1 | I_C | +0.60 [-0.40, +1.41] | [-0.41, +1.41] | w0 +0.62, w1 +0.20, w2 +0.98 |
| G1 | P x C | +0.67 [-1.30, +2.29] | [-2.13, +3.30] | w0 +3.19, w1 -1.42, w2 +0.24 |
| G1 | I_P cov | -0.20 [-1.72, +1.01] | [-1.77, +1.33] | w0 -0.98, w1 +0.51, w2 -0.13 |
| G1 | I_P unc | +0.47 [-0.86, +1.11] | [-1.47, +2.03] | w0 +2.21, w1 -0.91, w2 +0.10 |
| M | D anchor_cov | +0.46 [-0.48, +1.29] | [-0.94, +1.87] | w0 -0.80, w1 +1.32, w2 +0.86 |
| M | D perm_cov | -0.89 [-1.53, +0.20] | [-1.96, +0.74] | w0 +0.38, w1 -1.10, w2 -1.96 |
| M | D anchor_unc | -0.77 [-1.93, +0.22] | [-2.19, +0.50] | w0 -1.47, w1 +0.00, w2 -0.86 |
| M | D perm_unc | +0.17 [-0.87, +1.19] | [-1.86, +2.13] | w0 +1.98, w1 +0.00, w2 -1.49 |
| M | I_P (primary) | +0.21 [-0.92, +1.01] | [-2.46, +2.21] | w0 -2.31, w1 +1.21, w2 +1.72 |
| M | I_C | -0.09 [-1.14, +0.70] | [-1.30, +0.80] | w0 +0.47, w1 -0.11, w2 -0.62 |
| M | P x C | -2.29 [-4.34, +0.12] | [-4.43, +0.08] | w0 -2.27, w1 -2.42, w2 -2.18 |
| M | I_P cov | +1.35 [-0.32, +2.52] | [-1.43, +3.43] | w0 -1.18, w1 +2.42, w2 +2.81 |
| M | I_P unc | -0.94 [-2.63, +0.56] | [-3.86, +1.80] | w0 -3.45, w1 +0.00, w2 +0.63 |
| CF | D anchor_cov | +0.29 [-0.68, +1.18] | [-1.08, +1.60] | w0 -0.97, w1 +0.97, w2 +0.86 |
| CF | D perm_cov | -0.67 [-1.28, +0.37] | [-1.45, +0.58] | w0 +0.20, w1 -1.10, w2 -1.10 |
| CF | D anchor_unc | -0.33 [-1.39, +0.56] | [-1.36, +0.62] | w0 -0.65, w1 +0.00, w2 -0.34 |
| CF | D perm_unc | -0.52 [-1.25, +0.51] | [-2.50, +1.44] | w0 +1.02, w1 +0.00, w2 -2.59 |
| CF | I_P (primary) | +0.57 [-0.49, +1.27] | [-1.66, +2.25] | w0 -1.43, w1 +1.04, w2 +2.10 |
| CF | I_C | -0.24 [-1.14, +0.52] | [-1.61, +0.92] | w0 +0.57, w1 +0.07, w2 -1.34 |
| CF | P x C | -0.76 [-2.67, +1.35] | [-3.04, +1.38] | w0 -0.50, w1 -2.07, w2 +0.29 |
| CF | I_P cov | +0.95 [-0.62, +1.99] | [-1.42, +2.71] | w0 -1.18, w1 +2.07, w2 +1.96 |
| CF | I_P unc | +0.19 [-1.30, +1.50] | [-2.29, +2.47] | w0 -1.67, w1 +0.00, w2 +2.25 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 90.7 | 89.1 |
| SW | perm_cov | 96.7 | 97.0 |
| SW | anchor_unc | 91.1 | 88.8 |
| SW | perm_unc | 96.2 | 96.0 |
| G1 | anchor_cov | 99.5 | 99.2 |
| G1 | perm_cov | 97.4 | 97.5 |
| G1 | anchor_unc | 99.7 | 100.0 |
| G1 | perm_unc | 96.1 | 95.3 |
| M | anchor_cov | 98.7 | 99.1 |
| M | perm_cov | 99.2 | 99.0 |
| M | anchor_unc | 99.3 | 98.0 |
| M | perm_unc | 98.4 | 99.0 |
| CF | anchor_cov | 98.6 | 98.8 |
| CF | perm_cov | 99.3 | 99.2 |
| CF | anchor_unc | 99.1 | 98.4 |
| CF | perm_unc | 98.7 | 98.7 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.3 | 3.0 | 0.1 | 0.5 | 2.7 | 0.0 | 1.0 | 2.3 | 0.0 |
| anchor_cov | muon | 0.0 | 4.0 | 0.1 | 0.2 | 3.7 | 0.0 | 0.5 | 2.0 | 0.0 |
| perm_cov | adamw | 0.3 | 1.6 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.6 | 0.0 |
| perm_cov | muon | 0.0 | 1.7 | 0.0 | 0.1 | 1.5 | 0.0 | 0.1 | 1.0 | 0.0 |
| anchor_unc | adamw | 0.2 | 3.3 | 0.2 | 0.4 | 3.2 | 0.0 | 0.8 | 2.9 | 0.0 |
| anchor_unc | muon | 0.4 | 2.8 | 0.4 | 0.2 | 4.4 | 0.1 | 1.0 | 3.4 | 0.3 |
| perm_unc | adamw | 0.1 | 1.8 | 0.1 | 0.3 | 1.9 | 0.0 | 0.3 | 1.3 | 0.1 |
| perm_unc | muon | 0.1 | 1.4 | 0.1 | 0.2 | 1.7 | 0.0 | 0.2 | 0.9 | 0.1 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.1 | 0.1 | 0.0 | 50.0 |
| anchor_cov | muon | 0.1 | 0.1 | 0.0 | 66.7 |
| perm_cov | adamw | 0.0 | 0.0 | - | - |
| perm_cov | muon | 0.0 | 0.0 | 0.0 | 100.0 |
| anchor_unc | adamw | 0.1 | 0.1 | 100.0 | 0.0 |
| anchor_unc | muon | 0.3 | 0.3 | 0.0 | 28.6 |
| perm_unc | adamw | 0.1 | 0.1 | 50.0 | 0.0 |
| perm_unc | muon | 0.2 | 0.2 | 25.0 | 25.0 |
