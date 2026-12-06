# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 89.0 | 87.4 |
| perm_cov | 94.1 | 95.2 |
| anchor_unc | 89.7 | 88.3 |
| perm_unc | 94.4 | 94.9 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -0.23 [-0.57, -0.01] | [-0.73, +0.21] | w0 +0.21, w1 -0.58, w2 -0.31 |
| D perm_cov | +0.06 [-0.34, +0.61] | [-0.68, +0.87] | w0 +0.79, w1 -0.66, w2 +0.05 |
| D anchor_unc | -0.21 [-0.51, +0.05] | [-0.60, +0.16] | w0 +0.01, w1 -0.11, w2 -0.52 |
| D perm_unc | +0.13 [-0.20, +0.45] | [-0.22, +0.51] | w0 +0.06, w1 +0.03, w2 +0.30 |
| I_P (primary) | -0.31 [-0.76, -0.02] | [-0.85, +0.07] | w0 -0.32, w1 -0.03, w2 -0.59 |
| I_C | +0.05 [-0.30, +0.35] | [-0.55, +0.58] | w0 -0.46, w1 +0.58, w2 +0.02 |
| P x C | -0.05 [-0.66, +0.73] | [-0.87, +0.81] | w0 +0.53, w1 -0.22, w2 -0.46 |
| I_P cov | -0.29 [-0.99, +0.16] | [-1.02, +0.24] | w0 -0.58, w1 +0.07, w2 -0.36 |
| I_P unc | -0.34 [-0.81, +0.08] | [-0.95, +0.22] | w0 -0.05, w1 -0.14, w2 -0.82 |

**Pre-registered reading of I_P: predictability effect** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -1.6 [-4.3, +1.0] | [-6.2, +3.4] | w0 +3.0, w1 -6.0, w2 -1.8 |
| D perm_cov | +1.0 [-1.2, +3.5] | [-3.1, +6.0] | w0 +6.0, w1 -3.0, w2 +0.1 |
| D anchor_unc | -1.4 [-3.8, +1.1] | [-4.0, +1.9] | w0 +0.1, w1 -1.0, w2 -3.3 |
| D perm_unc | +0.4 [-1.0, +1.9] | [-1.1, +2.1] | w0 +0.5, w1 +0.1, w2 +0.7 |
| I_P (primary) | -2.2 [-4.3, -0.2] | [-4.2, +0.0] | w0 -1.7, w1 -2.1, w2 -2.9 |
| I_C | -0.2 [-2.6, +2.0] | [-4.9, +3.9] | w0 -4.2, w1 +4.0, w2 -0.5 |
| P x C | +0.8 [-3.5, +4.8] | [-3.3, +5.6] | w0 +2.6, w1 +1.8, w2 -2.0 |
| I_P cov | -2.6 [-5.5, +0.1] | [-5.7, +0.0] | w0 -3.0, w1 -3.0, w2 -2.0 |
| I_P unc | -1.8 [-4.8, +1.2] | [-4.8, +1.7] | w0 -0.4, w1 -1.2, w2 -3.9 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -9.0 [-10.8, -7.2] | [-11.4, -6.2] | w0 -7.0, w1 -10.9, w2 -9.2 |
| D perm_cov | -10.4 [-12.1, -8.7] | [-14.1, -6.0] | w0 -6.0, w1 -11.4, w2 -13.9 |
| D anchor_unc | -9.2 [-10.8, -7.5] | [-12.5, -6.1] | w0 -6.9, w1 -12.6, w2 -8.1 |
| D perm_unc | -10.4 [-11.9, -8.8] | [-13.1, -7.3] | w0 -7.6, w1 -12.9, w2 -10.6 |
| I_P (primary) | +1.3 [+0.2, +2.3] | [-0.7, +3.5] | w0 -0.1, w1 +0.4, w2 +3.6 |
| I_C | -0.0 [-1.0, +1.0] | [-1.9, +2.1] | w0 -0.7, w1 -1.6, w2 +2.2 |
| P x C | -0.2 [-2.4, +2.1] | [-2.8, +2.9] | w0 +1.8, w1 -0.1, w2 -2.2 |
| I_P cov | +1.4 [+0.0, +2.7] | [-1.5, +4.5] | w0 -1.0, w1 +0.5, w2 +4.7 |
| I_P unc | +1.2 [-0.4, +2.9] | [-0.8, +3.1] | w0 +0.7, w1 +0.4, w2 +2.5 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -12.2 [-16.4, -8.2] | [-19.0, -5.5] | w0 -5.5, w1 -17.0, w2 -14.3 |
| D perm_cov | -3.3 [-5.9, -0.8] | [-7.7, +0.5] | w0 -1.3, w1 -1.1, w2 -7.5 |
| D anchor_unc | -6.6 [-9.9, -3.5] | [-11.6, -1.7] | w0 -2.5, w1 -6.7, w2 -10.6 |
| D perm_unc | -2.8 [-6.1, +0.5] | [-8.0, +2.7] | w0 -6.5, w1 -4.2, w2 +2.3 |
| I_P (primary) | -6.4 [-10.0, -2.6] | [-12.0, +0.2] | w0 -0.1, w1 -9.2, w2 -9.8 |
| I_C | +3.1 [-0.1, +6.4] | [-1.8, +8.0] | w0 -1.1, w1 +3.6, w2 +6.8 |
| P x C | +5.1 [-0.3, +10.7] | [-6.6, +14.5] | w0 +8.1, w1 +13.4, w2 -6.1 |
| I_P cov | -8.9 [-13.2, -4.4] | [-16.3, -2.4] | w0 -4.2, w1 -15.9, w2 -6.8 |
| I_P unc | -3.8 [-8.8, +1.1] | [-13.2, +4.6] | w0 +4.0, w1 -2.5, w2 -12.9 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | +0.04 [-0.17, +0.26] | [-0.41, +0.42] | w0 +0.26, w1 -0.43, w2 +0.29 |
| SW | D perm_cov | +0.15 [-0.64, +0.66] | [-0.82, +0.86] | w0 +0.31, w1 -0.39, w2 +0.52 |
| SW | D anchor_unc | -0.16 [-0.46, +0.06] | [-0.50, +0.15] | w0 -0.30, w1 +0.11, w2 -0.30 |
| SW | D perm_unc | -0.25 [-0.81, +0.23] | [-1.37, +0.62] | w0 +0.49, w1 -1.38, w2 +0.12 |
| SW | I_P (primary) | -0.01 [-0.44, +0.52] | [-0.70, +0.82] | w0 -0.42, w1 +0.73, w2 -0.33 |
| SW | I_C | -0.30 [-0.63, +0.01] | [-0.70, +0.05] | w0 -0.19, w1 -0.22, w2 -0.49 |
| SW | P x C | +0.20 [-0.49, +0.62] | [-0.86, +1.36] | w0 -0.75, w1 +1.54, w2 -0.19 |
| SW | I_P cov | -0.11 [-0.59, +0.69] | [-0.65, +0.66] | w0 -0.04, w1 -0.04, w2 -0.23 |
| SW | I_P unc | +0.09 [-0.41, +0.58] | [-0.97, +1.36] | w0 -0.80, w1 +1.49, w2 -0.42 |
| G1 | D anchor_cov | -0.17 [-0.74, +0.54] | [-1.40, +1.02] | w0 +1.10, w1 -1.62, w2 +0.00 |
| G1 | D perm_cov | -0.82 [-1.74, +0.20] | [-2.01, +0.25] | w0 +0.00, w1 -1.49, w2 -0.97 |
| G1 | D anchor_unc | -0.65 [-1.54, +0.54] | [-1.95, +0.74] | w0 -1.96, w1 +0.00, w2 +0.00 |
| G1 | D perm_unc | -0.55 [-1.60, +0.60] | [-1.97, +0.64] | w0 +0.00, w1 -0.34, w2 -1.32 |
| G1 | I_P (primary) | +0.27 [-0.67, +1.36] | [-0.76, +1.73] | w0 -0.43, w1 +0.10, w2 +1.14 |
| G1 | I_C | -0.11 [-1.06, +0.85] | [-1.48, +1.31] | w0 -1.53, w1 +1.38, w2 -0.17 |
| G1 | P x C | -0.75 [-3.00, +1.49] | [-3.25, +2.41] | w0 -3.06, w1 +0.47, w2 +0.34 |
| G1 | I_P cov | +0.65 [-0.74, +2.12] | [-1.08, +2.10] | w0 +1.10, w1 -0.13, w2 +0.97 |
| G1 | I_P unc | -0.10 [-1.57, +1.52] | [-1.93, +2.34] | w0 -1.96, w1 +0.34, w2 +1.32 |
| M | D anchor_cov | +0.11 [-0.34, +0.75] | [-0.47, +0.85] | w0 +0.32, w1 -0.32, w2 +0.34 |
| M | D perm_cov | -0.07 [-1.18, +1.00] | [-1.40, +1.39] | w0 +0.17, w1 -0.86, w2 +0.46 |
| M | D anchor_unc | -0.14 [-0.91, +0.50] | [-0.95, +0.54] | w0 -0.26, w1 -0.17, w2 +0.00 |
| M | D perm_unc | -0.23 [-1.46, +0.52] | [-1.66, +0.62] | w0 +0.12, w1 -0.80, w2 +0.00 |
| M | I_P (primary) | +0.14 [-0.71, +1.31] | [-0.82, +1.26] | w0 -0.11, w1 +0.58, w2 -0.06 |
| M | I_C | -0.20 [-1.03, +0.38] | [-1.11, +0.51] | w0 -0.31, w1 +0.10, w2 -0.40 |
| M | P x C | -0.10 [-1.76, +1.75] | [-2.01, +1.87] | w0 -0.52, w1 +0.09, w2 +0.12 |
| M | I_P cov | +0.19 [-1.01, +1.56] | [-1.17, +1.62] | w0 +0.15, w1 +0.54, w2 -0.12 |
| M | I_P unc | +0.09 [-1.04, +1.65] | [-1.25, +1.69] | w0 -0.37, w1 +0.63, w2 +0.00 |
| CF | D anchor_cov | -0.26 [-0.75, +0.15] | [-0.79, +0.22] | w0 +0.00, w1 -0.52, w2 -0.26 |
| CF | D perm_cov | +0.25 [-0.66, +1.39] | [-0.77, +1.56] | w0 +0.28, w1 +0.00, w2 +0.46 |
| CF | D anchor_unc | -0.15 [-1.06, +0.72] | [-1.11, +0.70] | w0 -0.46, w1 +0.00, w2 +0.00 |
| CF | D perm_unc | -0.10 [-1.34, +0.89] | [-1.36, +0.98] | w0 -0.10, w1 +0.00, w2 -0.20 |
| CF | I_P (primary) | -0.28 [-1.17, +0.77] | [-1.15, +0.77] | w0 -0.32, w1 -0.26, w2 -0.26 |
| CF | I_C | -0.12 [-0.96, +0.59] | [-0.99, +0.80] | w0 -0.42, w1 +0.26, w2 -0.20 |
| CF | P x C | +0.45 [-1.36, +2.55] | [-1.72, +2.71] | w0 -0.08, w1 +0.52, w2 +0.92 |
| CF | I_P cov | -0.50 [-1.75, +0.53] | [-1.88, +0.66] | w0 -0.28, w1 -0.52, w2 -0.72 |
| CF | I_P unc | -0.05 [-1.44, +1.69] | [-1.54, +1.67] | w0 -0.36, w1 +0.00, w2 +0.20 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 86.7 | 87.1 |
| SW | perm_cov | 96.3 | 97.1 |
| SW | anchor_unc | 90.1 | 88.4 |
| SW | perm_unc | 95.4 | 95.6 |
| G1 | anchor_cov | 99.9 | 99.7 |
| G1 | perm_cov | 96.9 | 95.7 |
| G1 | anchor_unc | 99.7 | 99.3 |
| G1 | perm_unc | 96.7 | 96.1 |
| M | anchor_cov | 98.0 | 98.2 |
| M | perm_cov | 98.4 | 98.6 |
| M | anchor_unc | 98.7 | 98.4 |
| M | perm_unc | 98.0 | 97.8 |
| CF | anchor_cov | 98.2 | 97.7 |
| CF | perm_cov | 98.0 | 98.6 |
| CF | anchor_unc | 98.6 | 98.3 |
| CF | perm_unc | 98.0 | 97.8 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.4 | 3.6 | 0.3 | 0.1 | 3.3 | 0.0 | 1.1 | 2.0 | 0.1 |
| anchor_cov | muon | 0.4 | 2.1 | 0.1 | 0.3 | 5.0 | 0.1 | 1.0 | 3.1 | 0.4 |
| perm_cov | adamw | 0.1 | 1.3 | 0.0 | 0.1 | 3.1 | 0.0 | 0.3 | 0.9 | 0.1 |
| perm_cov | muon | 0.0 | 0.9 | 0.0 | 0.0 | 2.3 | 0.0 | 0.5 | 1.2 | 0.0 |
| anchor_unc | adamw | 0.4 | 3.3 | 0.1 | 0.2 | 3.3 | 0.3 | 0.6 | 2.0 | 0.1 |
| anchor_unc | muon | 0.2 | 2.1 | 0.3 | 0.2 | 4.3 | 0.3 | 0.8 | 3.4 | 0.2 |
| perm_unc | adamw | 0.0 | 0.8 | 0.0 | 0.2 | 2.4 | 0.0 | 0.5 | 1.4 | 0.1 |
| perm_unc | muon | 0.2 | 0.7 | 0.2 | 0.0 | 2.5 | 0.1 | 0.3 | 1.0 | 0.0 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.3 | 0.3 | 50.0 | 16.7 |
| anchor_cov | muon | 0.6 | 1.0 | 8.7 | 65.2 |
| perm_cov | adamw | 0.2 | 0.7 | 0.0 | 11.8 |
| perm_cov | muon | 0.0 | 0.0 | - | - |
| anchor_unc | adamw | 0.2 | 0.3 | 16.7 | 33.3 |
| anchor_unc | muon | 0.2 | 0.2 | 0.0 | 50.0 |
| perm_unc | adamw | 0.1 | 0.1 | 100.0 | 0.0 |
| perm_unc | muon | 0.0 | 0.0 | 0.0 | 0.0 |
