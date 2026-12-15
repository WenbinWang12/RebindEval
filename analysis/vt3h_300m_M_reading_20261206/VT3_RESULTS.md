# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 79.5 | 80.8 |
| perm_cov | 87.8 | 90.4 |
| anchor_unc | 78.7 | 79.9 |
| perm_unc | 87.8 | 89.9 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +0.09 [-0.10, +0.32] | [-0.11, +0.33] | w0 +0.05, w1 +0.05, w2 +0.17 |
| D perm_cov | +0.27 [+0.01, +0.58] | [+0.01, +0.58] | w0 +0.25, w1 +0.32, w2 +0.24 |
| D anchor_unc | +0.07 [-0.18, +0.30] | [-0.24, +0.36] | w0 +0.15, w1 -0.11, w2 +0.17 |
| D perm_unc | +0.19 [-0.03, +0.42] | [-0.04, +0.48] | w0 +0.33, w1 +0.15, w2 +0.10 |
| I_P (primary) | -0.15 [-0.37, +0.04] | [-0.42, +0.09] | w0 -0.18, w1 -0.26, w2 +0.00 |
| I_C | -0.05 [-0.32, +0.18] | [-0.34, +0.20] | w0 +0.09, w1 -0.16, w2 -0.07 |
| P x C | +0.06 [-0.29, +0.44] | [-0.32, +0.47] | w0 +0.02, w1 +0.01, w2 +0.14 |
| I_P cov | -0.18 [-0.48, +0.08] | [-0.50, +0.10] | w0 -0.19, w1 -0.27, w2 -0.07 |
| I_P unc | -0.12 [-0.42, +0.15] | [-0.46, +0.20] | w0 -0.17, w1 -0.26, w2 +0.07 |

**Pre-registered reading of I_P: inconclusive** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +1.3 [-1.5, +4.1] | [-1.7, +4.3] | w0 +1.0, w1 +0.8, w2 +2.0 |
| D perm_cov | +2.6 [+0.2, +4.7] | [+0.1, +4.9] | w0 +3.1, w1 +2.7, w2 +1.8 |
| D anchor_unc | +1.2 [-2.3, +4.6] | [-3.1, +5.5] | w0 +3.0, w1 -1.7, w2 +2.3 |
| D perm_unc | +2.0 [-0.2, +4.4] | [-0.3, +5.4] | w0 +3.9, w1 +1.4, w2 +0.8 |
| I_P (primary) | -1.1 [-3.6, +1.3] | [-4.1, +2.0] | w0 -1.5, w1 -2.5, w2 +0.8 |
| I_C | -0.3 [-3.0, +2.4] | [-3.3, +2.9] | w0 +1.4, w1 -1.9, w2 -0.3 |
| P x C | +0.5 [-4.0, +4.9] | [-4.0, +5.4] | w0 +1.2, w1 -1.2, w2 +1.4 |
| I_P cov | -1.3 [-4.2, +1.6] | [-4.7, +1.9] | w0 -2.1, w1 -2.0, w2 +0.1 |
| I_P unc | -0.8 [-4.6, +3.0] | [-5.0, +3.6] | w0 -0.9, w1 -3.1, w2 +1.6 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +2.2 [+1.0, +3.4] | [+0.6, +3.8] | w0 +1.2, w1 +2.0, w2 +3.4 |
| D perm_cov | +2.3 [+1.2, +3.3] | [+0.6, +3.8] | w0 +3.5, w1 +2.3, w2 +0.9 |
| D anchor_unc | +1.6 [+0.7, +2.5] | [-0.1, +3.3] | w0 +1.9, w1 -0.1, w2 +3.0 |
| D perm_unc | +2.4 [+1.2, +3.6] | [+0.7, +3.5] | w0 +2.5, w1 +3.1, w2 +1.6 |
| I_P (primary) | -0.4 [-1.4, +0.4] | [-2.2, +1.9] | w0 -1.5, w1 -1.7, w2 +2.0 |
| I_C | -0.2 [-1.1, +0.6] | [-1.2, +0.8] | w0 -0.2, w1 -0.7, w2 +0.2 |
| P x C | -0.7 [-2.2, +0.8] | [-3.3, +2.0] | w0 +1.7, w1 -2.9, w2 -1.0 |
| I_P cov | -0.1 [-1.2, +1.0] | [-2.6, +2.5] | w0 -2.4, w1 -0.3, w2 +2.5 |
| I_P unc | -0.8 [-2.0, +0.4] | [-3.1, +1.8] | w0 -0.7, w1 -3.2, w2 +1.5 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +1.0 [-1.9, +3.8] | [-3.0, +4.4] | w0 -1.8, w1 +2.4, w2 +2.4 |
| D perm_cov | -3.4 [-6.7, -0.2] | [-9.0, +1.7] | w0 -0.3, w1 -0.9, w2 -8.9 |
| D anchor_unc | -1.4 [-4.2, +1.5] | [-5.4, +2.8] | w0 +2.4, w1 -4.2, w2 -2.3 |
| D perm_unc | +0.0 [-2.4, +2.7] | [-3.7, +3.4] | w0 +2.7, w1 -0.7, w2 -1.9 |
| I_P (primary) | +1.5 [-1.7, +4.6] | [-2.8, +6.2] | w0 -0.9, w1 -0.1, w2 +5.5 |
| I_C | +0.5 [-1.9, +3.3] | [-3.4, +4.7] | w0 +3.6, w1 -3.2, w2 +1.2 |
| P x C | -5.8 [-11.2, -1.0] | [-13.5, +2.4] | w0 +1.2, w1 -6.8, w2 -11.8 |
| I_P cov | +4.4 [+0.1, +8.7] | [-3.0, +11.6] | w0 -1.5, w1 +3.3, w2 +11.4 |
| I_P unc | -1.4 [-5.4, +2.2] | [-5.5, +3.0] | w0 -0.3, w1 -3.5, w2 -0.4 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | +0.04 [-0.12, +0.23] | [-0.15, +0.26] | w0 -0.10, w1 +0.11, w2 +0.12 |
| SW | D perm_cov | +0.16 [-0.06, +0.40] | [-0.11, +0.41] | w0 +0.17, w1 +0.04, w2 +0.27 |
| SW | D anchor_unc | +0.09 [-0.12, +0.31] | [-0.22, +0.40] | w0 +0.09, w1 -0.15, w2 +0.33 |
| SW | D perm_unc | +0.09 [-0.18, +0.49] | [-0.32, +0.66] | w0 +0.42, w1 +0.02, w2 -0.16 |
| SW | I_P (primary) | -0.06 [-0.29, +0.14] | [-0.39, +0.27] | w0 -0.30, w1 -0.05, w2 +0.17 |
| SW | I_C | -0.01 [-0.26, +0.21] | [-0.30, +0.32] | w0 +0.22, w1 -0.15, w2 -0.11 |
| SW | P x C | +0.12 [-0.38, +0.46] | [-0.60, +0.75] | w0 -0.06, w1 -0.24, w2 +0.65 |
| SW | I_P cov | -0.12 [-0.33, +0.12] | [-0.38, +0.18] | w0 -0.27, w1 +0.07, w2 -0.16 |
| SW | I_P unc | -0.00 [-0.43, +0.32] | [-0.64, +0.57] | w0 -0.33, w1 -0.17, w2 +0.49 |
| G1 | D anchor_cov | +0.29 [-0.74, +1.19] | [-1.08, +1.56] | w0 +1.10, w1 -1.10, w2 +0.86 |
| G1 | D perm_cov | +0.24 [-0.50, +1.31] | [-0.65, +1.74] | w0 -0.03, w1 +0.00, w2 +0.76 |
| G1 | D anchor_unc | +0.52 [-0.37, +1.57] | [-0.58, +1.96] | w0 +1.56, w1 +0.00, w2 +0.00 |
| G1 | D perm_unc | +0.33 [-0.40, +0.87] | [-0.52, +1.00] | w0 +0.76, w1 +0.22, w2 +0.00 |
| G1 | I_P (primary) | +0.12 [-0.87, +1.11] | [-0.99, +1.32] | w0 +0.97, w1 -0.66, w2 +0.05 |
| G1 | I_C | +0.16 [-0.84, +0.98] | [-1.46, +1.04] | w0 +0.62, w1 +0.66, w2 -0.81 |
| G1 | P x C | +0.15 [-1.29, +2.38] | [-1.46, +2.54] | w0 -0.33, w1 +0.88, w2 -0.10 |
| G1 | I_P cov | +0.04 [-1.71, +1.38] | [-1.88, +1.53] | w0 +1.13, w1 -1.10, w2 +0.10 |
| G1 | I_P unc | +0.19 [-0.84, +1.43] | [-0.95, +1.51] | w0 +0.80, w1 -0.22, w2 +0.00 |
| M | D anchor_cov | -0.39 [-1.15, +0.15] | [-1.24, +0.25] | w0 -0.53, w1 -0.65, w2 +0.00 |
| M | D perm_cov | -0.19 [-1.08, +0.52] | [-1.31, +0.73] | w0 -0.53, w1 +0.40, w2 -0.45 |
| M | D anchor_unc | -0.43 [-1.39, +0.32] | [-1.63, +0.56] | w0 +0.35, w1 -0.52, w2 -1.12 |
| M | D perm_unc | +0.19 [-0.15, +0.66] | [-0.19, +0.67] | w0 +0.37, w1 +0.20, w2 +0.00 |
| M | I_P (primary) | -0.41 [-1.08, +0.06] | [-1.27, +0.23] | w0 -0.01, w1 -0.89, w2 -0.34 |
| M | I_C | +0.17 [-0.48, +0.90] | [-0.73, +1.09] | w0 +0.89, w1 -0.04, w2 -0.34 |
| M | P x C | -0.42 [-2.20, +1.06] | [-2.64, +1.39] | w0 -0.02, w1 +0.33, w2 -1.57 |
| M | I_P cov | -0.20 [-1.18, +0.83] | [-1.61, +1.14] | w0 +0.00, w1 -1.05, w2 +0.45 |
| M | I_P unc | -0.62 [-1.77, +0.28] | [-1.95, +0.40] | w0 -0.02, w1 -0.72, w2 -1.12 |
| CF | D anchor_cov | -0.28 [-1.09, +0.23] | [-1.28, +0.42] | w0 -0.20, w1 -0.78, w2 +0.15 |
| CF | D perm_cov | +0.06 [-0.43, +0.84] | [-0.76, +1.19] | w0 -0.18, w1 +0.85, w2 -0.50 |
| CF | D anchor_unc | -0.18 [-0.81, +0.42] | [-0.89, +0.45] | w0 -0.10, w1 -0.45, w2 +0.00 |
| CF | D perm_unc | +0.24 [-0.13, +0.67] | [-0.33, +0.84] | w0 +0.77, w1 +0.10, w2 -0.16 |
| CF | I_P (primary) | -0.38 [-1.14, +0.09] | [-1.55, +0.51] | w0 -0.44, w1 -1.08, w2 +0.40 |
| CF | I_C | +0.14 [-0.43, +0.72] | [-0.53, +0.79] | w0 +0.52, w1 -0.21, w2 +0.10 |
| CF | P x C | -0.09 [-1.19, +1.20] | [-1.68, +1.84] | w0 -0.86, w1 +1.08, w2 -0.49 |
| CF | I_P cov | -0.33 [-1.47, +0.44] | [-2.23, +0.96] | w0 -0.02, w1 -1.63, w2 +0.64 |
| CF | I_P unc | -0.42 [-1.19, +0.31] | [-1.33, +0.47] | w0 -0.87, w1 -0.54, w2 +0.16 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 80.3 | 80.7 |
| SW | perm_cov | 91.8 | 92.9 |
| SW | anchor_unc | 77.8 | 79.0 |
| SW | perm_unc | 91.4 | 92.4 |
| G1 | anchor_cov | 99.5 | 99.7 |
| G1 | perm_cov | 91.1 | 92.2 |
| G1 | anchor_unc | 98.3 | 99.5 |
| G1 | perm_unc | 91.1 | 94.0 |
| M | anchor_cov | 97.9 | 96.7 |
| M | perm_cov | 96.9 | 96.4 |
| M | anchor_unc | 97.9 | 97.3 |
| M | perm_unc | 94.8 | 95.8 |
| CF | anchor_cov | 97.5 | 96.9 |
| CF | perm_cov | 96.4 | 96.5 |
| CF | anchor_unc | 97.5 | 97.0 |
| CF | perm_unc | 93.8 | 95.3 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.3 | 2.0 | 0.3 | 0.3 | 7.9 | 0.0 | 2.3 | 6.6 | 0.6 |
| anchor_cov | muon | 0.2 | 2.6 | 0.1 | 0.1 | 9.5 | 0.1 | 2.9 | 2.9 | 1.0 |
| perm_cov | adamw | 0.2 | 1.0 | 0.0 | 0.0 | 5.9 | 0.0 | 1.0 | 3.8 | 0.1 |
| perm_cov | muon | 0.0 | 1.5 | 0.1 | 0.2 | 4.0 | 0.0 | 1.0 | 2.2 | 0.6 |
| anchor_unc | adamw | 0.3 | 1.6 | 0.7 | 0.1 | 8.1 | 0.0 | 2.5 | 7.6 | 0.3 |
| anchor_unc | muon | 0.0 | 2.6 | 0.8 | 0.2 | 8.4 | 0.4 | 2.3 | 3.6 | 1.7 |
| perm_unc | adamw | 0.0 | 1.1 | 0.6 | 0.1 | 5.3 | 0.0 | 1.6 | 3.3 | 0.2 |
| perm_unc | muon | 0.1 | 1.3 | 0.6 | 0.1 | 5.3 | 0.0 | 1.1 | 0.9 | 0.7 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.6 | 3.3 | 0.0 | 5.3 |
| anchor_cov | muon | 1.6 | 2.3 | 17.0 | 50.9 |
| perm_cov | adamw | 0.1 | 0.1 | 0.0 | 66.7 |
| perm_cov | muon | 0.8 | 0.8 | 0.0 | 27.8 |
| anchor_unc | adamw | 0.4 | 0.4 | 11.1 | 44.4 |
| anchor_unc | muon | 2.1 | 2.2 | 7.8 | 29.4 |
| perm_unc | adamw | 0.2 | 0.3 | 0.0 | 16.7 |
| perm_unc | muon | 0.7 | 0.9 | 14.3 | 23.8 |
