# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 89.9 | 88.3 |
| perm_cov | 94.1 | 94.6 |
| anchor_unc | 89.1 | 88.3 |
| perm_unc | 94.2 | 94.6 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -0.27 [-0.53, -0.06] | [-0.69, +0.13] | w0 +0.14, w1 -0.47, w2 -0.47 |
| D perm_cov | +0.03 [-0.26, +0.33] | [-0.31, +0.35] | w0 +0.25, w1 -0.10, w2 -0.07 |
| D anchor_unc | -0.17 [-0.41, +0.03] | [-0.69, +0.32] | w0 +0.29, w1 -0.17, w2 -0.64 |
| D perm_unc | -0.02 [-0.39, +0.44] | [-0.54, +0.53] | w0 +0.40, w1 -0.33, w2 -0.14 |
| I_P (primary) | -0.22 [-0.59, +0.09] | [-0.70, +0.08] | w0 -0.11, w1 -0.11, w2 -0.45 |
| I_C | +0.02 [-0.21, +0.35] | [-0.28, +0.32] | w0 +0.15, w1 +0.04, w2 -0.12 |
| P x C | +0.14 [-0.55, +0.68] | [-0.69, +0.76] | w0 +0.00, w1 +0.54, w2 -0.11 |
| I_P cov | -0.29 [-0.66, +0.06] | [-0.68, +0.09] | w0 -0.11, w1 -0.38, w2 -0.39 |
| I_P unc | -0.15 [-0.74, +0.30] | [-0.94, +0.35] | w0 -0.10, w1 +0.16, w2 -0.50 |

**Pre-registered reading of I_P: inconclusive** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -1.6 [-3.7, +0.3] | [-4.7, +2.2] | w0 +2.0, w1 -3.8, w2 -3.1 |
| D perm_cov | +0.5 [-0.9, +1.9] | [-1.1, +2.8] | w0 +2.1, w1 -0.4, w2 -0.3 |
| D anchor_unc | -0.7 [-2.4, +1.0] | [-4.5, +4.0] | w0 +3.9, w1 -1.6, w2 -4.6 |
| D perm_unc | +0.3 [-1.4, +2.1] | [-2.5, +3.5] | w0 +3.1, w1 -1.7, w2 -0.4 |
| I_P (primary) | -1.6 [-3.4, +0.2] | [-4.1, +1.0] | w0 +0.3, w1 -1.6, w2 -3.5 |
| I_C | +0.4 [-1.0, +1.8] | [-1.5, +2.2] | w0 +1.5, w1 +0.5, w2 -0.8 |
| P x C | +1.0 [-2.7, +4.8] | [-3.5, +5.6] | w0 +0.9, w1 +3.5, w2 -1.3 |
| I_P cov | -2.1 [-4.7, +0.6] | [-4.9, +1.4] | w0 -0.1, w1 -3.4, w2 -2.9 |
| I_P unc | -1.1 [-3.5, +1.4] | [-4.7, +2.4] | w0 +0.8, w1 +0.1, w2 -4.2 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -5.9 [-7.4, -4.6] | [-7.4, -4.2] | w0 -4.8, w1 -6.5, w2 -6.5 |
| D perm_cov | -5.9 [-7.1, -4.6] | [-8.8, -2.9] | w0 -2.9, w1 -8.8, w2 -6.0 |
| D anchor_unc | -5.1 [-6.5, -3.8] | [-6.8, -3.3] | w0 -6.3, w1 -4.7, w2 -4.3 |
| D perm_unc | -5.5 [-6.9, -4.0] | [-8.1, -2.9] | w0 -4.8, w1 -8.0, w2 -3.5 |
| I_P (primary) | +0.2 [-0.6, +0.9] | [-1.8, +2.7] | w0 -1.7, w1 +2.8, w2 -0.6 |
| I_C | +0.6 [-0.2, +1.4] | [-1.5, +2.5] | w0 -1.7, w1 +1.3, w2 +2.3 |
| P x C | +0.4 [-1.2, +2.0] | [-1.3, +2.2] | w0 +0.5, w1 +1.0, w2 -0.3 |
| I_P cov | -0.0 [-1.2, +1.1] | [-2.2, +2.4] | w0 -1.9, w1 +2.3, w2 -0.5 |
| I_P unc | +0.4 [-0.7, +1.5] | [-1.9, +3.2] | w0 -1.5, w1 +3.3, w2 -0.8 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | -1.1 [-5.2, +2.9] | [-9.4, +7.1] | w0 -0.9, w1 +6.6, w2 -9.1 |
| D perm_cov | -2.7 [-4.8, -0.5] | [-6.7, +2.3] | w0 +2.4, w1 -5.6, w2 -5.1 |
| D anchor_unc | -3.9 [-7.6, -0.0] | [-7.8, +0.7] | w0 -5.4, w1 -4.5, w2 -1.7 |
| D perm_unc | -0.2 [-2.8, +2.2] | [-3.7, +3.4] | w0 -0.8, w1 -2.6, w2 +2.7 |
| I_P (primary) | -1.0 [-4.5, +2.2] | [-6.3, +5.3] | w0 -3.9, w1 +5.1, w2 -4.3 |
| I_C | -0.1 [-3.2, +2.8] | [-6.1, +7.2] | w0 -3.9, w1 -4.0, w2 +7.6 |
| P x C | -5.2 [-10.5, -0.0] | [-14.7, +1.9] | w0 -1.3, w1 -14.0, w2 -0.3 |
| I_P cov | +1.6 [-3.1, +6.2] | [-6.5, +12.0] | w0 -3.3, w1 +12.1, w2 -4.1 |
| I_P unc | -3.6 [-7.6, +0.1] | [-7.6, +0.8] | w0 -4.6, w1 -1.9, w2 -4.4 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | -0.20 [-0.41, -0.02] | [-0.64, +0.28] | w0 +0.31, w1 -0.51, w2 -0.40 |
| SW | D perm_cov | +0.24 [-0.02, +0.58] | [-0.19, +0.78] | w0 -0.16, w1 +0.64, w2 +0.24 |
| SW | D anchor_unc | -0.09 [-0.38, +0.22] | [-0.54, +0.23] | w0 +0.03, w1 +0.09, w2 -0.40 |
| SW | D perm_unc | +0.04 [-0.38, +0.74] | [-0.42, +0.77] | w0 +0.22, w1 -0.16, w2 +0.06 |
| SW | I_P (primary) | -0.29 [-0.69, -0.00] | [-0.86, +0.13] | w0 +0.14, w1 -0.45, w2 -0.55 |
| SW | I_C | -0.05 [-0.34, +0.38] | [-0.33, +0.37] | w0 +0.05, w1 -0.10, w2 -0.09 |
| SW | P x C | +0.31 [-0.64, +0.99] | [-0.92, +1.61] | w0 -0.66, w1 +1.42, w2 +0.18 |
| SW | I_P cov | -0.44 [-0.92, -0.08] | [-1.34, +0.45] | w0 +0.47, w1 -1.16, w2 -0.64 |
| SW | I_P unc | -0.13 [-0.88, +0.37] | [-1.04, +0.47] | w0 -0.19, w1 +0.26, w2 -0.46 |
| G1 | D anchor_cov | +0.37 [+0.00, +0.65] | [+0.00, +1.08] | w0 +1.10, w1 +0.00, w2 +0.00 |
| G1 | D perm_cov | +1.32 [-0.10, +2.13] | [-0.45, +2.42] | w0 +0.43, w1 +1.63, w2 +1.88 |
| G1 | D anchor_unc | +1.31 [+0.37, +1.73] | [+0.00, +2.30] | w0 +0.00, w1 +1.96, w2 +1.96 |
| G1 | D perm_unc | -0.08 [-1.56, +0.99] | [-1.66, +0.99] | w0 +0.00, w1 -0.24, w2 +0.00 |
| G1 | I_P (primary) | +0.22 [-0.64, +1.21] | [-0.66, +1.24] | w0 +0.33, w1 +0.28, w2 +0.04 |
| G1 | I_C | -0.23 [-1.31, +0.89] | [-1.29, +1.07] | w0 -0.77, w1 +0.04, w2 +0.04 |
| G1 | P x C | +2.33 [-0.04, +4.25] | [-0.80, +5.23] | w0 -0.67, w1 +3.84, w2 +3.84 |
| G1 | I_P cov | -0.95 [-2.03, +0.45] | [-2.42, +1.05] | w0 +0.67, w1 -1.63, w2 -1.88 |
| G1 | I_P unc | +1.39 [-0.13, +2.85] | [-0.25, +3.44] | w0 +0.00, w1 +2.20, w2 +1.96 |
| M | D anchor_cov | -0.27 [-1.03, +0.32] | [-1.19, +0.37] | w0 -0.20, w1 -0.60, w2 +0.00 |
| M | D perm_cov | -0.58 [-1.43, +0.16] | [-1.71, +0.47] | w0 -0.16, w1 -1.32, w2 -0.26 |
| M | D anchor_unc | -0.90 [-1.97, -0.17] | [-2.08, -0.07] | w0 -1.25, w1 -0.34, w2 -1.11 |
| M | D perm_unc | -0.41 [-1.17, +0.35] | [-1.65, +0.81] | w0 +0.56, w1 -1.47, w2 -0.34 |
| M | I_P (primary) | -0.09 [-1.07, +0.59] | [-1.48, +0.97] | w0 -0.93, w1 +0.92, w2 -0.26 |
| M | I_C | -0.24 [-1.01, +0.55] | [-1.06, +0.60] | w0 -0.16, w1 +0.05, w2 -0.60 |
| M | P x C | -0.79 [-2.38, +0.46] | [-2.72, +0.86] | w0 -1.76, w1 +0.41, w2 -1.03 |
| M | I_P cov | +0.31 [-0.84, +1.38] | [-1.00, +1.42] | w0 -0.05, w1 +0.72, w2 +0.26 |
| M | I_P unc | -0.48 [-1.77, +0.38] | [-2.43, +1.07] | w0 -1.81, w1 +1.13, w2 -0.77 |
| CF | D anchor_cov | -0.12 [-0.93, +0.56] | [-1.15, +0.71] | w0 +0.17, w1 -0.80, w2 +0.26 |
| CF | D perm_cov | -0.15 [-0.91, +0.40] | [-1.12, +0.62] | w0 +0.08, w1 -0.80, w2 +0.26 |
| CF | D anchor_unc | -0.78 [-1.72, -0.27] | [-1.85, +0.05] | w0 -1.36, w1 +0.00, w2 -0.97 |
| CF | D perm_unc | -0.14 [-0.73, +0.72] | [-1.07, +1.03] | w0 +0.50, w1 -0.91, w2 +0.00 |
| CF | I_P (primary) | -0.31 [-1.30, +0.41] | [-1.57, +0.60] | w0 -0.88, w1 +0.45, w2 -0.49 |
| CF | I_C | -0.32 [-0.83, +0.26] | [-0.95, +0.49] | w0 -0.56, w1 +0.35, w2 -0.74 |
| CF | P x C | -0.67 [-2.29, +0.52] | [-2.75, +1.19] | w0 -1.95, w1 +0.91, w2 -0.97 |
| CF | I_P cov | +0.03 [-1.11, +1.27] | [-1.13, +1.25] | w0 +0.09, w1 +0.00, w2 +0.00 |
| CF | I_P unc | -0.64 [-1.93, +0.10] | [-2.46, +0.90] | w0 -1.86, w1 +0.91, w2 -0.97 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 89.8 | 89.1 |
| SW | perm_cov | 95.2 | 95.8 |
| SW | anchor_unc | 89.3 | 89.1 |
| SW | perm_unc | 96.0 | 96.3 |
| G1 | anchor_cov | 99.9 | 100.0 |
| G1 | perm_cov | 94.4 | 97.4 |
| G1 | anchor_unc | 99.2 | 100.0 |
| G1 | perm_unc | 96.2 | 96.0 |
| M | anchor_cov | 98.7 | 98.3 |
| M | perm_cov | 97.9 | 97.0 |
| M | anchor_unc | 99.3 | 98.0 |
| M | perm_unc | 98.3 | 97.7 |
| CF | anchor_cov | 98.4 | 98.3 |
| CF | perm_cov | 97.5 | 97.4 |
| CF | anchor_unc | 99.1 | 97.7 |
| CF | perm_unc | 98.0 | 97.9 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.1 | 3.1 | 0.0 | 0.3 | 3.7 | 0.1 | 0.9 | 1.7 | 0.1 |
| anchor_cov | muon | 0.0 | 2.3 | 0.1 | 0.2 | 3.8 | 0.1 | 2.3 | 2.6 | 0.1 |
| perm_cov | adamw | 0.0 | 1.8 | 0.0 | 0.2 | 1.7 | 0.0 | 0.3 | 1.6 | 0.1 |
| perm_cov | muon | 0.0 | 1.5 | 0.1 | 0.1 | 1.8 | 0.0 | 0.4 | 1.3 | 0.0 |
| anchor_unc | adamw | 0.0 | 3.4 | 0.3 | 0.4 | 3.4 | 0.1 | 0.9 | 2.3 | 0.1 |
| anchor_unc | muon | 0.0 | 2.4 | 0.4 | 0.2 | 4.8 | 0.2 | 0.8 | 2.6 | 0.3 |
| perm_unc | adamw | 0.0 | 1.6 | 0.3 | 0.1 | 1.5 | 0.1 | 0.6 | 1.5 | 0.1 |
| perm_unc | muon | 0.0 | 1.3 | 0.2 | 0.1 | 1.7 | 0.1 | 0.3 | 1.6 | 0.1 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.1 | 0.1 | 0.0 | 0.0 |
| anchor_cov | muon | 0.3 | 0.3 | 0.0 | 37.5 |
| perm_cov | adamw | 0.1 | 0.1 | 33.3 | 66.7 |
| perm_cov | muon | 0.0 | 0.0 | - | - |
| anchor_unc | adamw | 0.2 | 0.2 | 0.0 | 75.0 |
| anchor_unc | muon | 0.3 | 0.3 | 14.3 | 28.6 |
| perm_unc | adamw | 0.1 | 0.1 | 0.0 | 66.7 |
| perm_unc | muon | 0.1 | 0.1 | 50.0 | 0.0 |
