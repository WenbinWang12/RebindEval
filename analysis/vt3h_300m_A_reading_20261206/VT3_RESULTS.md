# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 78.3 | 75.1 |
| perm_cov | 86.9 | 87.1 |
| anchor_unc | 75.0 | 73.2 |
| perm_unc | 85.4 | 87.1 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -0.17 [-0.33, +0.01] | [-0.38, +0.05] | w0 -0.34, w1 -0.12, w2 -0.05 |
| D perm_cov | +0.03 [-0.19, +0.23] | [-0.31, +0.29] | w0 -0.17, w1 +0.19, w2 +0.06 |
| D anchor_unc | -0.11 [-0.25, +0.03] | [-0.37, +0.11] | w0 +0.09, w1 -0.12, w2 -0.30 |
| D perm_unc | +0.12 [-0.05, +0.29] | [-0.26, +0.52] | w0 +0.10, w1 +0.52, w2 -0.25 |
| I_P (primary) | -0.21 [-0.37, -0.05] | [-0.50, +0.05] | w0 -0.09, w1 -0.47, w2 -0.08 |
| I_C | +0.08 [-0.09, +0.24] | [-0.27, +0.39] | w0 +0.35, w1 +0.17, w2 -0.28 |
| P x C | -0.04 [-0.42, +0.33] | [-0.50, +0.41] | w0 +0.16, w1 -0.33, w2 +0.05 |
| I_P cov | -0.19 [-0.45, +0.09] | [-0.50, +0.15] | w0 -0.17, w1 -0.31, w2 -0.10 |
| I_P unc | -0.23 [-0.45, -0.01] | [-0.65, +0.13] | w0 -0.01, w1 -0.64, w2 -0.05 |

**Pre-registered reading of I_P: predictability effect** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -3.2 [-5.9, -0.3] | [-7.3, +0.8] | w0 -6.8, w1 -2.0, w2 -0.8 |
| D perm_cov | +0.2 [-2.1, +2.5] | [-3.3, +3.0] | w0 -2.1, w1 +2.0, w2 +0.7 |
| D anchor_unc | -1.8 [-4.3, +0.9] | [-6.1, +2.3] | w0 +2.0, w1 -2.2, w2 -5.1 |
| D perm_unc | +1.7 [-0.6, +4.1] | [-2.8, +6.8] | w0 +1.2, w1 +6.6, w2 -2.7 |
| I_P (primary) | -3.4 [-5.8, -1.1] | [-7.0, -0.1] | w0 -2.0, w1 -6.4, w2 -1.9 |
| I_C | +1.5 [-1.2, +4.1] | [-4.0, +6.4] | w0 +6.0, w1 +2.2, w2 -3.8 |
| P x C | -0.1 [-5.3, +5.1] | [-7.2, +7.1] | w0 +5.5, w1 -4.9, w2 -0.9 |
| I_P cov | -3.3 [-7.1, +0.4] | [-7.8, +0.9] | w0 -4.7, w1 -3.9, w2 -1.4 |
| I_P unc | -3.5 [-6.7, -0.1] | [-9.5, +2.0] | w0 +0.8, w1 -8.9, w2 -2.3 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -4.2 [-5.1, -3.4] | [-5.2, -3.2] | w0 -4.2, w1 -3.8, w2 -4.7 |
| D perm_cov | -4.6 [-5.7, -3.4] | [-6.6, -2.9] | w0 -3.5, w1 -4.0, w2 -6.4 |
| D anchor_unc | -3.9 [-4.8, -2.9] | [-5.6, -2.5] | w0 -2.8, w1 -3.4, w2 -5.4 |
| D perm_unc | -3.4 [-4.4, -2.5] | [-5.5, -1.4] | w0 -1.5, w1 -3.3, w2 -5.4 |
| I_P (primary) | -0.0 [-0.9, +0.7] | [-1.2, +1.2] | w0 -1.0, w1 +0.0, w2 +0.9 |
| I_C | +0.8 [+0.1, +1.5] | [-0.3, +1.8] | w0 +1.7, w1 +0.5, w2 +0.1 |
| P x C | -0.8 [-2.3, +0.8] | [-2.5, +1.0] | w0 -0.6, w1 -0.2, w2 -1.7 |
| I_P cov | +0.4 [-0.6, +1.4] | [-1.1, +1.9] | w0 -0.7, w1 +0.1, w2 +1.7 |
| I_P unc | -0.4 [-1.7, +0.7] | [-1.9, +0.9] | w0 -1.3, w1 -0.1, w2 +0.0 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -4.1 [-6.5, -1.8] | [-9.9, +2.9] | w0 -9.6, w1 +3.2, w2 -6.1 |
| D perm_cov | +0.6 [-1.9, +3.3] | [-2.3, +4.0] | w0 +2.4, w1 -0.7, w2 +0.0 |
| D anchor_unc | -4.7 [-8.3, -1.3] | [-10.4, +0.5] | w0 -4.8, w1 -9.2, w2 -0.2 |
| D perm_unc | -2.3 [-5.2, +0.6] | [-5.6, +1.5] | w0 -0.0, w1 -4.7, w2 -2.2 |
| I_P (primary) | -3.6 [-6.4, -0.8] | [-8.7, +0.6] | w0 -8.4, w1 -0.3, w2 -2.0 |
| I_C | -1.7 [-4.6, +1.1] | [-8.1, +3.4] | w0 +1.2, w1 -8.2, w2 +1.8 |
| P x C | +2.3 [-3.4, +8.1] | [-9.0, +11.8] | w0 +7.2, w1 -8.4, w2 +8.1 |
| I_P cov | -4.7 [-8.2, -1.6] | [-12.7, +3.4] | w0 -12.0, w1 +3.9, w2 -6.1 |
| I_P unc | -2.4 [-7.1, +2.1] | [-8.5, +3.2] | w0 -4.8, w1 -4.5, w2 +2.0 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | -0.11 [-0.30, +0.09] | [-0.31, +0.11] | w0 -0.04, w1 -0.21, w2 -0.09 |
| SW | D perm_cov | -0.07 [-0.30, +0.23] | [-0.35, +0.28] | w0 +0.04, w1 +0.02, w2 -0.26 |
| SW | D anchor_unc | -0.24 [-0.44, -0.04] | [-0.53, -0.02] | w0 -0.14, w1 -0.15, w2 -0.41 |
| SW | D perm_unc | +0.03 [-0.27, +0.37] | [-0.35, +0.48] | w0 +0.24, w1 -0.06, w2 -0.09 |
| SW | I_P (primary) | -0.15 [-0.40, +0.04] | [-0.39, +0.10] | w0 -0.23, w1 -0.16, w2 -0.08 |
| SW | I_C | -0.01 [-0.27, +0.21] | [-0.29, +0.22] | w0 +0.05, w1 -0.01, w2 -0.08 |
| SW | P x C | -0.22 [-0.78, +0.40] | [-0.89, +0.45] | w0 -0.31, w1 +0.13, w2 -0.48 |
| SW | I_P cov | -0.04 [-0.38, +0.25] | [-0.41, +0.35] | w0 -0.07, w1 -0.22, w2 +0.16 |
| SW | I_P unc | -0.27 [-0.69, +0.11] | [-0.76, +0.15] | w0 -0.38, w1 -0.10, w2 -0.32 |
| G1 | D anchor_cov | +0.17 [+0.00, +0.21] | [+0.00, +0.40] | w0 +0.51, w1 +0.00, w2 +0.00 |
| G1 | D perm_cov | +0.30 [-0.50, +0.77] | [-0.62, +0.81] | w0 +0.45, w1 +0.45, w2 +0.00 |
| G1 | D anchor_unc | +1.03 [-0.37, +1.88] | [-0.66, +2.46] | w0 +2.59, w1 +0.00, w2 +0.51 |
| G1 | D perm_unc | +0.15 [-0.52, +0.95] | [-0.67, +1.03] | w0 -0.12, w1 +0.67, w2 -0.10 |
| G1 | I_P (primary) | +0.38 [-0.38, +0.94] | [-0.77, +1.29] | w0 +1.39, w1 -0.56, w2 +0.30 |
| G1 | I_C | +0.36 [-0.50, +1.19] | [-0.54, +1.23] | w0 +0.75, w1 +0.11, w2 +0.21 |
| G1 | P x C | +1.01 [-0.62, +2.08] | [-0.93, +2.89] | w0 +2.65, w1 -0.22, w2 +0.61 |
| G1 | I_P cov | -0.13 [-0.69, +0.62] | [-0.74, +0.73] | w0 +0.06, w1 -0.45, w2 +0.00 |
| G1 | I_P unc | +0.88 [-0.59, +1.77] | [-1.14, +2.57] | w0 +2.71, w1 -0.67, w2 +0.61 |
| M | D anchor_cov | -0.05 [-0.61, +0.65] | [-0.70, +0.74] | w0 +0.10, w1 +0.17, w2 -0.40 |
| M | D perm_cov | +0.32 [-0.19, +0.89] | [-0.74, +1.35] | w0 +0.48, w1 +1.12, w2 -0.64 |
| M | D anchor_unc | +0.01 [-0.57, +0.72] | [-0.73, +0.87] | w0 +0.10, w1 +0.50, w2 -0.56 |
| M | D perm_unc | +0.20 [-0.24, +0.65] | [-0.24, +0.65] | w0 +0.13, w1 +0.48, w2 +0.00 |
| M | I_P (primary) | -0.28 [-0.76, +0.27] | [-0.73, +0.29] | w0 -0.21, w1 -0.47, w2 -0.16 |
| M | I_C | -0.03 [-0.58, +0.56] | [-0.63, +0.62] | w0 -0.17, w1 -0.16, w2 +0.24 |
| M | P x C | +0.17 [-0.98, +1.46] | [-1.31, +1.81] | w0 +0.36, w1 +0.96, w2 -0.80 |
| M | I_P cov | -0.36 [-1.07, +0.45] | [-1.30, +0.65] | w0 -0.39, w1 -0.95, w2 +0.24 |
| M | I_P unc | -0.19 [-0.93, +0.69] | [-1.01, +0.77] | w0 -0.03, w1 +0.01, w2 -0.56 |
| CF | D anchor_cov | +0.07 [-0.41, +0.78] | [-0.51, +0.80] | w0 +0.40, w1 +0.00, w2 -0.18 |
| CF | D perm_cov | +0.13 [-0.37, +0.60] | [-0.78, +0.92] | w0 +0.53, w1 +0.63, w2 -0.76 |
| CF | D anchor_unc | +0.14 [-0.37, +0.73] | [-0.43, +0.83] | w0 +0.22, w1 +0.50, w2 -0.29 |
| CF | D perm_unc | +0.34 [-0.16, +0.90] | [-0.22, +0.94] | w0 +0.12, w1 +0.69, w2 +0.20 |
| CF | I_P (primary) | -0.13 [-0.46, +0.29] | [-0.51, +0.30] | w0 -0.02, w1 -0.41, w2 +0.05 |
| CF | I_C | +0.14 [-0.51, +0.72] | [-0.51, +0.85] | w0 -0.30, w1 +0.28, w2 +0.43 |
| CF | P x C | -0.13 [-1.27, +1.07] | [-1.52, +1.26] | w0 +0.23, w1 +0.44, w2 -1.06 |
| CF | I_P cov | -0.06 [-0.74, +0.75] | [-0.95, +0.88] | w0 -0.13, w1 -0.63, w2 +0.58 |
| CF | I_P unc | -0.19 [-0.75, +0.49] | [-0.81, +0.52] | w0 +0.10, w1 -0.19, w2 -0.49 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 78.0 | 76.2 |
| SW | perm_cov | 90.7 | 90.2 |
| SW | anchor_unc | 78.6 | 74.6 |
| SW | perm_unc | 90.0 | 90.5 |
| G1 | anchor_cov | 99.6 | 99.7 |
| G1 | perm_cov | 90.6 | 93.2 |
| G1 | anchor_unc | 98.7 | 99.6 |
| G1 | perm_unc | 90.8 | 92.3 |
| M | anchor_cov | 96.7 | 96.5 |
| M | perm_cov | 96.2 | 96.5 |
| M | anchor_unc | 96.7 | 96.9 |
| M | perm_unc | 94.9 | 95.8 |
| CF | anchor_cov | 96.4 | 96.6 |
| CF | perm_cov | 96.7 | 96.7 |
| CF | anchor_unc | 96.2 | 96.6 |
| CF | perm_unc | 94.4 | 95.8 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.7 | 1.4 | 0.1 | 0.0 | 7.3 | 0.3 | 2.4 | 8.8 | 0.7 |
| anchor_cov | muon | 0.2 | 1.3 | 0.1 | 0.0 | 6.4 | 0.3 | 3.3 | 12.5 | 0.7 |
| perm_cov | adamw | 0.3 | 0.6 | 0.1 | 0.0 | 3.9 | 0.2 | 1.0 | 6.8 | 0.3 |
| perm_cov | muon | 0.3 | 0.6 | 0.0 | 0.1 | 2.6 | 0.3 | 2.0 | 6.9 | 0.2 |
| anchor_unc | adamw | 0.7 | 1.3 | 0.7 | 0.0 | 8.6 | 0.3 | 1.9 | 11.2 | 0.3 |
| anchor_unc | muon | 0.3 | 1.2 | 0.8 | 0.2 | 6.5 | 0.5 | 2.0 | 14.8 | 0.5 |
| perm_unc | adamw | 0.3 | 0.7 | 0.2 | 0.1 | 6.3 | 0.1 | 1.0 | 5.7 | 0.2 |
| perm_unc | muon | 0.0 | 0.3 | 0.2 | 0.0 | 3.1 | 0.1 | 1.3 | 7.6 | 0.1 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.8 | 0.9 | 9.5 | 9.5 |
| anchor_cov | muon | 0.8 | 1.6 | 2.6 | 52.6 |
| perm_cov | adamw | 0.3 | 0.7 | 6.2 | 0.0 |
| perm_cov | muon | 0.3 | 0.3 | 0.0 | 33.3 |
| anchor_unc | adamw | 0.4 | 0.4 | 11.1 | 22.2 |
| anchor_unc | muon | 0.7 | 1.2 | 0.0 | 21.4 |
| perm_unc | adamw | 0.3 | 2.0 | 0.0 | 0.0 |
| perm_unc | muon | 0.2 | 0.3 | 16.7 | 16.7 |
