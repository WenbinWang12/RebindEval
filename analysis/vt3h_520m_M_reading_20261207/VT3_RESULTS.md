# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 77.6 | 81.2 |
| perm_cov | 87.2 | 91.1 |
| anchor_unc | 72.7 | 78.1 |
| perm_unc | 87.1 | 89.6 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +0.23 [+0.06, +0.43] | [+0.04, +0.47] | w0 +0.10, w1 +0.25, w2 +0.34 |
| D perm_cov | +0.42 [+0.25, +0.65] | [+0.11, +0.76] | w0 +0.14, w1 +0.68, w2 +0.44 |
| D anchor_unc | +0.30 [+0.17, +0.43] | [+0.12, +0.47] | w0 +0.16, w1 +0.36, w2 +0.38 |
| D perm_unc | +0.24 [+0.12, +0.41] | [+0.07, +0.44] | w0 +0.28, w1 +0.35, w2 +0.10 |
| I_P (primary) | -0.07 [-0.23, +0.07] | [-0.28, +0.13] | w0 -0.08, w1 -0.21, w2 +0.09 |
| I_C | -0.05 [-0.23, +0.09] | [-0.27, +0.12] | w0 +0.10, w1 -0.11, w2 -0.15 |
| P x C | +0.24 [-0.08, +0.55] | [-0.17, +0.62] | w0 -0.07, w1 +0.43, w2 +0.37 |
| I_P cov | -0.19 [-0.44, +0.05] | [-0.51, +0.12] | w0 -0.04, w1 -0.43, w2 -0.10 |
| I_P unc | +0.06 [-0.12, +0.21] | [-0.21, +0.30] | w0 -0.12, w1 +0.01, w2 +0.28 |

**Pre-registered reading of I_P: no predictability effect** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +3.7 [+0.9, +6.2] | [+0.7, +6.9] | w0 +1.7, w1 +4.3, w2 +5.1 |
| D perm_cov | +3.9 [+1.9, +5.9] | [+1.0, +6.9] | w0 +1.4, w1 +6.3, w2 +4.2 |
| D anchor_unc | +5.4 [+2.9, +8.0] | [+2.3, +8.5] | w0 +3.3, w1 +6.4, w2 +6.6 |
| D perm_unc | +2.5 [+1.2, +3.9] | [+0.7, +4.4] | w0 +3.0, w1 +3.5, w2 +1.0 |
| I_P (primary) | +1.3 [-0.8, +3.4] | [-1.3, +3.8] | w0 +0.3, w1 +0.5, w2 +3.3 |
| I_C | +0.2 [-1.8, +2.0] | [-2.1, +2.2] | w0 +1.6, w1 -0.3, w2 -0.8 |
| P x C | +3.2 [-1.0, +7.2] | [-1.7, +7.7] | w0 -0.0, w1 +4.8, w2 +4.7 |
| I_P cov | -0.3 [-3.7, +3.0] | [-3.9, +3.1] | w0 +0.3, w1 -2.0, w2 +0.9 |
| I_P unc | +2.9 [+0.4, +5.5] | [-0.7, +6.4] | w0 +0.3, w1 +2.9, w2 +5.6 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +1.2 [+0.1, +2.3] | [-0.3, +2.6] | w0 +2.1, w1 -0.1, w2 +1.5 |
| D perm_cov | +1.4 [+0.1, +2.6] | [-0.3, +3.4] | w0 +1.2, w1 -0.1, w2 +2.9 |
| D anchor_unc | +0.2 [-0.7, +1.2] | [-0.8, +1.2] | w0 +0.5, w1 +0.3, w2 -0.1 |
| D perm_unc | +1.0 [-0.2, +2.1] | [-0.3, +2.3] | w0 +0.6, w1 +0.7, w2 +1.6 |
| I_P (primary) | -0.5 [-1.3, +0.4] | [-1.7, +0.7] | w0 +0.4, w1 -0.2, w2 -1.6 |
| I_C | -0.7 [-1.4, +0.0] | [-1.8, +0.6] | w0 -1.1, w1 +0.6, w2 -1.4 |
| P x C | -0.6 [-1.7, +0.6] | [-1.8, +0.6] | w0 -1.1, w1 -0.4, w2 -0.3 |
| I_P cov | -0.2 [-1.2, +0.8] | [-1.7, +1.3] | w0 +0.9, w1 +0.0, w2 -1.4 |
| I_P unc | -0.7 [-1.7, +0.2] | [-2.1, +0.4] | w0 -0.2, w1 -0.4, w2 -1.7 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -2.5 [-5.6, +0.6] | [-16.1, +11.6] | w0 +12.6, w1 -3.5, w2 -16.4 |
| D perm_cov | +2.4 [-0.2, +4.9] | [-0.1, +4.8] | w0 +2.6, w1 +2.3, w2 +2.2 |
| D anchor_unc | -5.6 [-8.1, -3.0] | [-8.8, -2.7] | w0 -4.5, w1 -4.7, w2 -7.7 |
| D perm_unc | -1.6 [-4.5, +1.2] | [-6.6, +2.8] | w0 +2.4, w1 -1.1, w2 -5.9 |
| I_P (primary) | -4.5 [-7.1, -2.0] | [-10.6, +1.4] | w0 +1.5, w1 -4.7, w2 -10.2 |
| I_C | -3.6 [-6.1, -1.1] | [-8.8, +0.9] | w0 -8.6, w1 -2.3, w2 +0.3 |
| P x C | +0.8 [-4.3, +5.8] | [-15.7, +16.8] | w0 -16.9, w1 +2.4, w2 +16.8 |
| I_P cov | -4.8 [-8.4, -1.2] | [-18.3, +8.9] | w0 +9.9, w1 -5.9, w2 -18.6 |
| I_P unc | -4.1 [-7.4, -0.5] | [-8.0, +0.4] | w0 -6.9, w1 -3.5, w2 -1.8 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | +0.24 [+0.08, +0.46] | [+0.03, +0.50] | w0 +0.09, w1 +0.31, w2 +0.32 |
| SW | D perm_cov | +0.32 [+0.12, +0.67] | [-0.05, +0.75] | w0 +0.14, w1 +0.72, w2 +0.09 |
| SW | D anchor_unc | +0.11 [-0.04, +0.26] | [-0.06, +0.27] | w0 +0.05, w1 +0.13, w2 +0.14 |
| SW | D perm_unc | +0.36 [+0.14, +0.73] | [+0.10, +0.75] | w0 +0.46, w1 +0.32, w2 +0.29 |
| SW | I_P (primary) | -0.16 [-0.49, +0.05] | [-0.49, +0.10] | w0 -0.23, w1 -0.30, w2 +0.04 |
| SW | I_C | -0.05 [-0.20, +0.14] | [-0.30, +0.22] | w0 +0.14, w1 -0.29, w2 +0.01 |
| SW | P x C | -0.17 [-0.67, +0.22] | [-0.85, +0.28] | w0 -0.36, w1 +0.23, w2 -0.38 |
| SW | I_P cov | -0.08 [-0.44, +0.24] | [-0.52, +0.33] | w0 -0.05, w1 -0.41, w2 +0.23 |
| SW | I_P unc | -0.25 [-0.67, +0.00] | [-0.71, +0.05] | w0 -0.40, w1 -0.18, w2 -0.15 |
| G1 | D anchor_cov | -1.08 [-1.60, +0.00] | [-2.01, +0.00] | w0 -1.62, w1 -1.62, w2 +0.00 |
| G1 | D perm_cov | +0.37 [-0.07, +0.97] | [-0.30, +1.08] | w0 +0.25, w1 -0.06, w2 +0.93 |
| G1 | D anchor_unc | +0.18 [-0.29, +0.74] | [-0.29, +0.85] | w0 +0.20, w1 +0.00, w2 +0.34 |
| G1 | D perm_unc | +0.15 [-0.49, +0.79] | [-0.57, +0.94] | w0 +0.07, w1 -0.16, w2 +0.53 |
| G1 | I_P (primary) | -0.71 [-1.18, -0.06] | [-1.19, -0.06] | w0 -0.87, w1 -0.70, w2 -0.56 |
| G1 | I_C | +0.52 [-0.30, +0.97] | [-0.29, +1.07] | w0 +0.82, w1 +0.76, w2 -0.03 |
| G1 | P x C | +1.49 [-0.00, +2.40] | [-0.10, +2.55] | w0 +2.00, w1 +1.72, w2 +0.74 |
| G1 | I_P cov | -1.45 [-1.91, -0.39] | [-2.11, -0.39] | w0 -1.87, w1 -1.56, w2 -0.93 |
| G1 | I_P unc | +0.03 [-0.91, +0.84] | [-1.00, +0.82] | w0 +0.13, w1 +0.16, w2 -0.19 |
| M | D anchor_cov | +0.13 [-0.53, +0.80] | [-0.60, +0.86] | w0 +0.00, w1 +0.13, w2 +0.26 |
| M | D perm_cov | +0.42 [+0.05, +1.03] | [-0.11, +1.11] | w0 +0.20, w1 +0.76, w2 +0.31 |
| M | D anchor_unc | -0.19 [-0.91, +0.50] | [-0.94, +0.58] | w0 -0.56, w1 +0.00, w2 +0.00 |
| M | D perm_unc | +0.44 [-0.17, +1.08] | [-0.56, +1.53] | w0 +1.48, w1 -0.22, w2 +0.07 |
| M | I_P (primary) | -0.46 [-1.11, +0.02] | [-1.31, +0.21] | w0 -1.12, w1 -0.21, w2 -0.06 |
| M | I_C | -0.15 [-0.72, +0.38] | [-0.87, +0.63] | w0 +0.36, w1 -0.55, w2 -0.25 |
| M | P x C | -0.33 [-1.65, +1.18] | [-2.22, +1.71] | w0 -1.84, w1 +0.85, w2 -0.01 |
| M | I_P cov | -0.30 [-1.25, +0.39] | [-1.35, +0.43] | w0 -0.20, w1 -0.63, w2 -0.06 |
| M | I_P unc | -0.63 [-1.62, +0.31] | [-2.13, +0.77] | w0 -2.04, w1 +0.22, w2 -0.07 |
| CF | D anchor_cov | +0.38 [-0.33, +1.24] | [-0.50, +1.46] | w0 +0.00, w1 +0.24, w2 +0.91 |
| CF | D perm_cov | +0.43 [-0.06, +1.12] | [-0.29, +1.26] | w0 -0.08, w1 +0.83, w2 +0.53 |
| CF | D anchor_unc | -0.18 [-0.77, +0.33] | [-0.96, +0.48] | w0 -0.67, w1 +0.24, w2 -0.13 |
| CF | D perm_unc | +0.48 [-0.24, +1.22] | [-0.72, +1.73] | w0 +1.58, w1 -0.44, w2 +0.29 |
| CF | I_P (primary) | -0.35 [-1.02, +0.26] | [-1.26, +0.48] | w0 -1.08, w1 +0.05, w2 -0.02 |
| CF | I_C | -0.26 [-1.14, +0.52] | [-1.40, +0.78] | w0 +0.50, w1 -0.64, w2 -0.64 |
| CF | P x C | -0.62 [-1.73, +0.68] | [-2.72, +1.70] | w0 -2.33, w1 +1.28, w2 -0.80 |
| CF | I_P cov | -0.04 [-1.00, +0.85] | [-1.17, +0.97] | w0 +0.08, w1 -0.59, w2 +0.38 |
| CF | I_P unc | -0.66 [-1.55, +0.19] | [-2.38, +0.94] | w0 -2.25, w1 +0.69, w2 -0.42 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 78.4 | 82.1 |
| SW | perm_cov | 89.5 | 92.2 |
| SW | anchor_unc | 77.4 | 79.2 |
| SW | perm_unc | 89.1 | 92.2 |
| G1 | anchor_cov | 99.9 | 99.3 |
| G1 | perm_cov | 91.9 | 94.0 |
| G1 | anchor_unc | 99.0 | 99.2 |
| G1 | perm_unc | 90.9 | 91.8 |
| M | anchor_cov | 97.8 | 98.0 |
| M | perm_cov | 95.4 | 97.0 |
| M | anchor_unc | 97.8 | 97.3 |
| M | perm_unc | 94.1 | 96.2 |
| CF | anchor_cov | 97.1 | 98.0 |
| CF | perm_cov | 95.1 | 96.6 |
| CF | anchor_unc | 97.3 | 96.7 |
| CF | perm_unc | 94.4 | 96.5 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.2 | 1.7 | 0.0 | 0.2 | 4.6 | 0.0 | 3.6 | 12.1 | 0.1 |
| anchor_cov | muon | 0.1 | 2.8 | 0.2 | 0.1 | 7.5 | 0.0 | 2.7 | 4.9 | 0.3 |
| perm_cov | adamw | 0.0 | 1.0 | 0.0 | 0.1 | 4.1 | 0.0 | 1.7 | 5.8 | 0.1 |
| perm_cov | muon | 0.1 | 1.0 | 0.0 | 0.0 | 2.2 | 0.0 | 1.6 | 4.0 | 0.0 |
| anchor_unc | adamw | 0.5 | 2.3 | 0.4 | 0.1 | 5.5 | 0.1 | 4.2 | 14.1 | 0.3 |
| anchor_unc | muon | 0.2 | 2.6 | 0.7 | 0.1 | 6.8 | 0.3 | 2.7 | 8.2 | 0.3 |
| perm_unc | adamw | 0.0 | 1.3 | 0.4 | 0.0 | 3.3 | 0.0 | 2.2 | 5.6 | 0.0 |
| perm_unc | muon | 0.1 | 1.2 | 0.3 | 0.1 | 2.0 | 0.0 | 1.9 | 4.5 | 0.3 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.1 | 0.1 | 0.0 | 0.0 |
| anchor_cov | muon | 0.3 | 1.7 | 0.0 | 2.6 |
| perm_cov | adamw | 0.1 | 0.1 | 0.0 | 66.7 |
| perm_cov | muon | 0.1 | 0.1 | 0.0 | 0.0 |
| anchor_unc | adamw | 0.3 | 0.6 | 38.5 | 15.4 |
| anchor_unc | muon | 0.5 | 0.5 | 0.0 | 50.0 |
| perm_unc | adamw | 0.0 | 0.0 | 0.0 | 0.0 |
| perm_unc | muon | 0.3 | 0.3 | 0.0 | 28.6 |
