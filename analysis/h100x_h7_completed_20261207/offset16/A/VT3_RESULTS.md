# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 88.1 | 90.0 |
| perm_cov | 95.7 | 95.4 |
| anchor_unc | 90.7 | 90.4 |
| perm_unc | 96.4 | 97.0 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +0.15 [-0.10, +0.37] | [-0.23, +0.48] | w0 +0.43, w1 -0.14, w2 +0.16 |
| D perm_cov | -0.12 [-0.65, +0.24] | [-0.73, +0.29] | w0 +0.08, w1 -0.29, w2 -0.15 |
| D anchor_unc | -0.03 [-0.24, +0.23] | [-0.25, +0.24] | w0 -0.08, w1 +0.02, w2 -0.02 |
| D perm_unc | +0.20 [-0.15, +0.56] | [-0.25, +0.64] | w0 +0.19, w1 +0.51, w2 -0.09 |
| I_P (primary) | +0.02 [-0.26, +0.42] | [-0.29, +0.44] | w0 +0.04, w1 -0.17, w2 +0.19 |
| I_C | +0.07 [-0.19, +0.48] | [-0.34, +0.63] | w0 -0.20, w1 +0.48, w2 -0.06 |
| P x C | -0.50 [-1.20, +0.08] | [-1.24, +0.17] | w0 -0.62, w1 -0.65, w2 -0.24 |
| I_P cov | +0.27 [-0.17, +0.85] | [-0.18, +0.87] | w0 +0.35, w1 +0.16, w2 +0.31 |
| I_P unc | -0.23 [-0.60, +0.18] | [-0.69, +0.26] | w0 -0.27, w1 -0.50, w2 +0.07 |

**Pre-registered reading of I_P: inconclusive** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +1.9 [-0.0, +3.7] | [-1.5, +5.6] | w0 +5.6, w1 -1.2, w2 +1.2 |
| D perm_cov | -0.3 [-1.8, +1.5] | [-1.8, +1.9] | w0 +0.5, w1 -1.0, w2 -0.4 |
| D anchor_unc | -0.3 [-2.2, +1.5] | [-2.4, +1.5] | w0 -0.9, w1 +0.1, w2 -0.1 |
| D perm_unc | +0.6 [-0.6, +1.8] | [-0.8, +2.1] | w0 +0.8, w1 +1.3, w2 -0.3 |
| I_P (primary) | +0.6 [-1.0, +2.3] | [-1.4, +2.7] | w0 +1.7, w1 -0.7, w2 +0.8 |
| I_C | -0.6 [-2.4, +1.1] | [-3.5, +2.0] | w0 -3.1, w1 +1.8, w2 -0.6 |
| P x C | -3.1 [-6.5, +0.4] | [-8.1, +0.9] | w0 -6.8, w1 -1.0, w2 -1.4 |
| I_P cov | +2.2 [-0.5, +4.7] | [-1.1, +6.1] | w0 +5.1, w1 -0.1, w2 +1.6 |
| I_P unc | -0.9 [-3.1, +1.2] | [-3.5, +1.3] | w0 -1.7, w1 -1.2, w2 +0.1 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -9.7 [-11.5, -7.6] | [-12.8, -6.5] | w0 -7.5, w1 -8.6, w2 -12.8 |
| D perm_cov | -12.1 [-14.1, -10.0] | [-16.4, -7.2] | w0 -6.9, w1 -15.3, w2 -14.2 |
| D anchor_unc | -9.5 [-11.6, -7.5] | [-12.1, -6.6] | w0 -7.1, w1 -10.7, w2 -10.8 |
| D perm_unc | -12.3 [-14.1, -10.3] | [-16.2, -8.9] | w0 -10.1, w1 -16.3, w2 -10.5 |
| I_P (primary) | +2.6 [+1.3, +4.0] | [-0.1, +5.9] | w0 +1.1, w1 +6.1, w2 +0.6 |
| I_C | -0.0 [-1.2, +1.1] | [-2.3, +2.8] | w0 -1.4, w1 -1.5, w2 +2.9 |
| P x C | +0.3 [-1.6, +2.3] | [-2.7, +3.6] | w0 +3.6, w1 -1.0, w2 -1.7 |
| I_P cov | +2.5 [+1.0, +3.9] | [-0.9, +6.4] | w0 -0.7, w1 +6.6, w2 +1.4 |
| I_P unc | +2.8 [+1.0, +4.6] | [-0.4, +6.1] | w0 +2.9, w1 +5.6, w2 -0.3 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -8.1 [-12.0, -4.0] | [-15.2, -1.5] | w0 -7.8, w1 -14.1, w2 -2.2 |
| D perm_cov | -2.1 [-4.6, +0.5] | [-8.1, +3.8] | w0 +3.9, w1 -2.8, w2 -7.5 |
| D anchor_unc | -5.7 [-9.5, -2.0] | [-12.5, +1.4] | w0 +2.0, w1 -8.3, w2 -10.7 |
| D perm_unc | -1.1 [-3.8, +1.6] | [-4.1, +1.8] | w0 -0.2, w1 -2.2, w2 -1.0 |
| I_P (primary) | -5.3 [-8.6, -2.0] | [-9.9, -0.7] | w0 -4.8, w1 -8.8, w2 -2.2 |
| I_C | +1.7 [-1.3, +4.7] | [-2.0, +5.4] | w0 +2.9, w1 +3.2, w2 -1.0 |
| P x C | +1.4 [-3.6, +6.6] | [-14.7, +14.5] | w0 +13.9, w1 +5.3, w2 -15.0 |
| I_P cov | -5.9 [-10.0, -1.8] | [-14.6, +5.0] | w0 -11.8, w1 -11.4, w2 +5.3 |
| I_P unc | -4.6 [-8.9, -0.6] | [-11.3, +2.4] | w0 +2.1, w1 -6.1, w2 -9.7 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | -0.02 [-0.28, +0.20] | [-0.59, +0.50] | w0 +0.11, w1 -0.58, w2 +0.42 |
| SW | D perm_cov | +0.13 [-0.36, +0.74] | [-0.42, +0.77] | w0 +0.35, w1 +0.21, w2 -0.16 |
| SW | D anchor_unc | -0.07 [-0.25, +0.15] | [-0.32, +0.16] | w0 -0.22, w1 +0.04, w2 -0.02 |
| SW | D perm_unc | +0.09 [-0.41, +0.86] | [-0.41, +1.02] | w0 +0.00, w1 +0.40, w2 -0.14 |
| SW | I_P (primary) | -0.15 [-0.68, +0.26] | [-0.96, +0.41] | w0 -0.23, w1 -0.57, w2 +0.35 |
| SW | I_C | -0.05 [-0.40, +0.42] | [-0.53, +0.66] | w0 -0.34, w1 +0.40, w2 -0.21 |
| SW | P x C | -0.01 [-0.91, +0.67] | [-0.92, +0.84] | w0 +0.01, w1 +0.43, w2 -0.47 |
| SW | I_P cov | -0.15 [-0.80, +0.40] | [-1.03, +0.68] | w0 -0.24, w1 -0.79, w2 +0.58 |
| SW | I_P unc | -0.15 [-0.93, +0.38] | [-1.12, +0.38] | w0 -0.22, w1 -0.36, w2 +0.12 |
| G1 | D anchor_cov | +0.17 [-0.65, +0.74] | [-1.08, +1.48] | w0 +1.62, w1 +0.00, w2 -1.10 |
| G1 | D perm_cov | -0.55 [-1.83, +0.45] | [-2.13, +0.73] | w0 +0.31, w1 -0.34, w2 -1.63 |
| G1 | D anchor_unc | +0.54 [+0.00, +0.86] | [+0.00, +1.48] | w0 +0.00, w1 +1.62, w2 +0.00 |
| G1 | D perm_unc | -0.38 [-1.30, +0.91] | [-1.60, +1.15] | w0 -0.54, w1 +0.20, w2 -0.80 |
| G1 | I_P (primary) | +0.82 [-0.06, +1.46] | [-0.09, +1.50] | w0 +0.92, w1 +0.88, w2 +0.67 |
| G1 | I_C | +0.27 [-0.42, +1.19] | [-1.06, +1.50] | w0 -1.24, w1 +1.08, w2 +0.97 |
| G1 | P x C | +0.19 [-2.53, +2.11] | [-2.57, +2.25] | w0 -0.76, w1 +1.07, w2 +0.27 |
| G1 | I_P cov | +0.72 [-0.46, +2.12] | [-0.55, +2.15] | w0 +1.30, w1 +0.34, w2 +0.53 |
| G1 | I_P unc | +0.92 [-0.89, +2.01] | [-0.97, +2.11] | w0 +0.54, w1 +1.41, w2 +0.80 |
| M | D anchor_cov | +0.04 [-0.71, +0.71] | [-0.91, +0.90] | w0 +0.52, w1 -0.60, w2 +0.20 |
| M | D perm_cov | -0.24 [-0.78, +0.97] | [-1.10, +1.14] | w0 -0.13, w1 +0.52, w2 -1.10 |
| M | D anchor_unc | +0.13 [-0.86, +1.27] | [-0.95, +1.36] | w0 +0.38, w1 +0.00, w2 +0.00 |
| M | D perm_unc | +0.20 [-0.52, +1.12] | [-0.54, +1.14] | w0 -0.13, w1 +0.26, w2 +0.46 |
| M | I_P (primary) | +0.11 [-1.18, +1.03] | [-1.34, +1.16] | w0 +0.58, w1 -0.69, w2 +0.42 |
| M | I_C | +0.26 [-0.51, +0.88] | [-0.69, +0.95] | w0 -0.07, w1 +0.16, w2 +0.68 |
| M | P x C | -0.35 [-1.93, +1.61] | [-2.04, +2.12] | w0 -0.15, w1 +0.86, w2 -1.77 |
| M | I_P cov | +0.28 [-1.23, +1.14] | [-1.54, +1.74] | w0 +0.65, w1 -1.12, w2 +1.31 |
| M | I_P unc | -0.07 [-1.71, +1.40] | [-1.79, +1.61] | w0 +0.50, w1 -0.26, w2 -0.46 |
| CF | D anchor_cov | +0.08 [-0.65, +0.87] | [-0.88, +1.12] | w0 +0.63, w1 -0.60, w2 +0.20 |
| CF | D perm_cov | -0.52 [-1.06, +0.71] | [-1.86, +1.13] | w0 -0.24, w1 +0.65, w2 -1.96 |
| CF | D anchor_unc | -0.15 [-1.00, +0.73] | [-1.11, +0.92] | w0 +0.17, w1 +0.00, w2 -0.63 |
| CF | D perm_unc | +0.21 [-0.40, +1.11] | [-0.39, +1.17] | w0 +0.12, w1 +0.26, w2 +0.26 |
| CF | I_P (primary) | +0.12 [-1.05, +0.92] | [-1.27, +1.15] | w0 +0.47, w1 -0.75, w2 +0.64 |
| CF | I_C | +0.25 [-0.58, +0.77] | [-0.68, +0.85] | w0 -0.05, w1 +0.10, w2 +0.69 |
| CF | P x C | -0.96 [-2.31, +0.67] | [-3.18, +1.48] | w0 -0.82, w1 +0.99, w2 -3.05 |
| CF | I_P cov | +0.60 [-0.89, +1.52] | [-1.43, +2.38] | w0 +0.88, w1 -1.25, w2 +2.16 |
| CF | I_P unc | -0.36 [-1.77, +0.83] | [-1.82, +1.02] | w0 +0.06, w1 -0.26, w2 -0.89 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 87.7 | 87.3 |
| SW | perm_cov | 96.5 | 97.2 |
| SW | anchor_unc | 89.6 | 88.7 |
| SW | perm_unc | 97.2 | 97.3 |
| G1 | anchor_cov | 99.7 | 99.9 |
| G1 | perm_cov | 97.7 | 97.3 |
| G1 | anchor_unc | 99.7 | 100.0 |
| G1 | perm_unc | 97.8 | 96.6 |
| M | anchor_cov | 98.2 | 98.4 |
| M | perm_cov | 98.2 | 98.3 |
| M | anchor_unc | 98.4 | 98.7 |
| M | perm_unc | 97.9 | 98.2 |
| CF | anchor_cov | 98.3 | 98.6 |
| CF | perm_cov | 98.0 | 97.9 |
| CF | anchor_unc | 98.4 | 98.2 |
| CF | perm_unc | 97.8 | 98.2 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.7 | 2.2 | 0.2 | 0.4 | 5.1 | 0.1 | 1.0 | 1.7 | 0.4 |
| anchor_cov | muon | 0.3 | 2.1 | 0.1 | 0.1 | 4.2 | 0.1 | 1.1 | 2.0 | 0.1 |
| perm_cov | adamw | 0.2 | 0.9 | 0.0 | 0.1 | 1.1 | 0.0 | 0.3 | 1.6 | 0.0 |
| perm_cov | muon | 0.0 | 0.5 | 0.0 | 0.1 | 1.3 | 0.0 | 0.6 | 1.8 | 0.1 |
| anchor_unc | adamw | 0.2 | 1.8 | 0.3 | 0.3 | 3.7 | 0.1 | 0.7 | 2.0 | 0.3 |
| anchor_unc | muon | 0.4 | 1.3 | 0.3 | 0.0 | 2.8 | 0.2 | 0.8 | 3.4 | 0.2 |
| perm_unc | adamw | 0.2 | 0.5 | 0.1 | 0.0 | 1.3 | 0.0 | 0.3 | 1.1 | 0.0 |
| perm_unc | muon | 0.1 | 0.3 | 0.0 | 0.0 | 0.8 | 0.0 | 0.3 | 1.3 | 0.1 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.5 | 1.0 | 4.2 | 62.5 |
| anchor_cov | muon | 0.1 | 0.1 | 50.0 | 0.0 |
| perm_cov | adamw | 0.0 | 0.0 | - | - |
| perm_cov | muon | 0.1 | 0.1 | 0.0 | 33.3 |
| anchor_unc | adamw | 0.3 | 1.4 | 3.0 | 81.8 |
| anchor_unc | muon | 0.3 | 0.3 | 0.0 | 0.0 |
| perm_unc | adamw | 0.0 | 0.0 | - | - |
| perm_unc | muon | 0.1 | 0.1 | 0.0 | 33.3 |
