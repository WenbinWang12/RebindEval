# VarTrace v3 coverage-controlled name-role predictability (12 complete Muon/AdamW pairs; regimes anchor_cov, perm_cov, anchor_unc, perm_unc; worlds [0, 1, 2])

## Primary: G2 valid at the final step, Muon vs AdamW on the log-odds scale

| regime | AdamW % | Muon % |
|---|---|---|
| anchor_cov | 80.7 | 85.0 |
| perm_cov | 87.1 | 90.5 |
| anchor_unc | 78.8 | 80.6 |
| perm_unc | 87.3 | 92.1 |

| quantity | estimate [95% CI, families within worlds] | [95% CI, hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +0.30 [+0.10, +0.52] | [+0.11, +0.54] | w0 +0.29, w1 +0.28, w2 +0.34 |
| D perm_cov | +0.33 [+0.16, +0.62] | [-0.02, +0.76] | w0 +0.32, w1 -0.02, w2 +0.68 |
| D anchor_unc | +0.13 [-0.07, +0.32] | [-0.18, +0.43] | w0 -0.03, w1 +0.01, w2 +0.41 |
| D perm_unc | +0.52 [+0.32, +0.76] | [+0.30, +0.78] | w0 +0.60, w1 +0.52, w2 +0.44 |
| I_P (primary) | -0.21 [-0.46, -0.04] | [-0.48, +0.01] | w0 -0.33, w1 -0.11, w2 -0.19 |
| I_C | +0.01 [-0.26, +0.24] | [-0.25, +0.26] | w0 -0.02, w1 +0.13, w2 -0.08 |
| P x C | -0.37 [-0.76, +0.03] | [-1.04, +0.31] | w0 -0.60, w1 -0.81, w2 +0.31 |
| I_P cov | -0.02 [-0.39, +0.25] | [-0.51, +0.41] | w0 -0.03, w1 +0.30, w2 -0.34 |
| I_P unc | -0.39 [-0.67, -0.17] | [-0.80, -0.03] | w0 -0.63, w1 -0.51, w2 -0.04 |

**Pre-registered reading of I_P: predictability effect** (rule: predictability effect if I_P < 0, CI excludes 0 and every world < 0; no effect if the CI lies inside (-0.29, +0.29); otherwise inconclusive).


## G2 valid at the final step, pp (family macro)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +4.3 [+1.4, +7.2] | [+1.5, +7.5] | w0 +4.9, w1 +3.6, w2 +4.2 |
| D perm_cov | +3.4 [+1.6, +5.3] | [-0.2, +7.1] | w0 +3.8, w1 -0.1, w2 +6.6 |
| D anchor_unc | +1.8 [-1.3, +4.9] | [-2.6, +6.3] | w0 -0.5, w1 +0.1, w2 +5.9 |
| D perm_unc | +4.8 [+2.6, +7.0] | [+2.5, +7.4] | w0 +6.0, w1 +4.2, w2 +4.2 |
| I_P (primary) | -1.1 [-3.1, +0.9] | [-3.5, +1.4] | w0 -2.7, w1 -0.1, w2 -0.4 |
| I_C | -0.5 [-3.2, +2.4] | [-3.5, +2.4] | w0 -1.6, w1 +0.4, w2 -0.4 |
| P x C | -3.8 [-8.6, +1.2] | [-11.1, +4.3] | w0 -7.7, w1 -7.8, w2 +4.2 |
| I_P cov | +0.8 [-2.6, +4.2] | [-3.6, +5.2] | w0 +1.2, w1 +3.8, w2 -2.5 |
| I_P unc | -3.0 [-6.0, -0.0] | [-7.9, +1.8] | w0 -6.5, w1 -4.0, w2 +1.7 |

## G2 valid AUC over log-step, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +2.5 [+1.4, +3.6] | [+1.2, +3.8] | w0 +2.3, w1 +1.9, w2 +3.4 |
| D perm_cov | +1.8 [+0.7, +2.8] | [+0.3, +3.4] | w0 +3.0, w1 +0.5, w2 +1.8 |
| D anchor_unc | +3.7 [+2.7, +4.7] | [+2.1, +5.1] | w0 +2.3, w1 +4.0, w2 +4.7 |
| D perm_unc | +2.3 [+1.3, +3.5] | [+0.3, +4.4] | w0 +4.1, w1 +0.2, w2 +2.7 |
| I_P (primary) | +1.0 [+0.2, +1.8] | [-1.1, +2.8] | w0 -1.2, w1 +2.6, w2 +1.8 |
| I_C | +0.8 [-0.1, +1.7] | [-0.1, +1.8] | w0 +0.6, w1 +0.9, w2 +1.0 |
| P x C | +0.6 [-1.0, +2.2] | [-1.9, +2.8] | w0 -1.1, w1 +2.4, w2 +0.4 |
| I_P cov | +0.8 [-0.3, +1.8] | [-1.0, +2.3] | w0 -0.7, w1 +1.4, w2 +1.6 |
| I_P unc | +1.3 [+0.1, +2.5] | [-1.6, +3.9] | w0 -1.8, w1 +3.8, w2 +2.0 |

## G2 valid at matched M gold NLL 0.01, pp (speed)

| quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|
| D anchor_cov | +4.0 [+0.7, +7.3] | [-3.4, +12.4] | w0 +12.6, w1 -3.2, w2 +2.6 |
| D perm_cov | +3.4 [+0.3, +6.6] | [-1.8, +7.5] | w0 +6.3, w1 -0.8, w2 +4.5 |
| D anchor_unc | +6.7 [+3.1, +10.2] | [+2.6, +10.3] | w0 +6.1, w1 +8.3, w2 +5.6 |
| D perm_unc | +4.9 [+1.6, +8.3] | [+0.9, +8.8] | w0 +7.2, w1 +2.0, w2 +5.5 |
| I_P (primary) | +1.2 [-2.1, +4.5] | [-2.5, +5.1] | w0 +2.6, w1 +2.0, w2 -0.9 |
| I_C | +2.1 [-1.1, +5.2] | [-3.1, +7.7] | w0 -2.8, w1 +7.1, w2 +2.0 |
| P x C | +1.2 [-6.0, +8.4] | [-9.0, +11.6] | w0 -7.4, w1 +8.7, w2 +2.1 |
| I_P cov | +0.7 [-3.3, +4.8] | [-4.9, +7.2] | w0 +6.3, w1 -2.4, w2 -2.0 |
| I_P unc | +1.8 [-3.7, +7.2] | [-4.7, +8.2] | w0 -1.1, w1 +6.3, w2 +0.1 |

## Secondary probes, log-odds (SW is coverage-confounded: perm sees SW slot-name pairs ~20x more)

| probe | quantity | estimate [95% CI] | [hierarchical] | per world |
|---|---|---|---|---|
| SW | D anchor_cov | +0.21 [-0.00, +0.46] | [-0.07, +0.51] | w0 +0.35, w1 +0.01, w2 +0.28 |
| SW | D perm_cov | +0.53 [+0.25, +0.90] | [+0.03, +1.08] | w0 +0.49, w1 +0.14, w2 +0.96 |
| SW | D anchor_unc | +0.31 [+0.12, +0.54] | [+0.01, +0.67] | w0 +0.31, w1 +0.05, w2 +0.56 |
| SW | D perm_unc | +0.21 [-0.09, +0.59] | [-0.19, +0.67] | w0 +0.28, w1 -0.08, w2 +0.43 |
| SW | I_P (primary) | -0.11 [-0.36, +0.14] | [-0.44, +0.17] | w0 -0.06, w1 -0.00, w2 -0.27 |
| SW | I_C | -0.11 [-0.31, +0.08] | [-0.32, +0.10] | w0 -0.12, w1 -0.09, w2 -0.13 |
| SW | P x C | +0.41 [-0.08, +0.97] | [-0.13, +1.06] | w0 +0.17, w1 +0.25, w2 +0.81 |
| SW | I_P cov | -0.32 [-0.68, +0.05] | [-0.84, +0.09] | w0 -0.14, w1 -0.13, w2 -0.68 |
| SW | I_P unc | +0.09 [-0.26, +0.47] | [-0.30, +0.47] | w0 +0.03, w1 +0.13, w2 +0.13 |
| G1 | D anchor_cov | +0.54 [+0.00, +0.86] | [+0.00, +1.48] | w0 +0.00, w1 +1.62, w2 +0.00 |
| G1 | D perm_cov | +0.54 [-0.12, +1.71] | [-0.39, +2.07] | w0 +1.08, w1 -0.22, w2 +0.76 |
| G1 | D anchor_unc | -0.91 [-1.40, +0.00] | [-1.82, +0.00] | w0 -1.62, w1 +0.00, w2 -1.10 |
| G1 | D perm_unc | +0.35 [-0.32, +1.29] | [-0.52, +1.57] | w0 +0.69, w1 +0.63, w2 -0.28 |
| G1 | I_P (primary) | -0.63 [-1.51, +0.04] | [-1.97, +0.50] | w0 -1.69, w1 +0.61, w2 -0.79 |
| G1 | I_C | -0.82 [-1.60, +0.28] | [-1.67, +0.55] | w0 -1.00, w1 -0.38, w2 -1.07 |
| G1 | P x C | -1.26 [-2.02, +0.52] | [-2.50, +1.04] | w0 -1.23, w1 -2.47, w2 -0.07 |
| G1 | I_P cov | +0.00 [-1.37, +0.61] | [-2.03, +1.41] | w0 -1.08, w1 +1.84, w2 -0.76 |
| G1 | I_P unc | -1.26 [-2.14, -0.11] | [-2.43, -0.01] | w0 -2.31, w1 -0.63, w2 -0.83 |
| M | D anchor_cov | -0.20 [-0.95, +0.48] | [-0.94, +0.58] | w0 -0.40, w1 +0.00, w2 -0.20 |
| M | D perm_cov | -0.04 [-0.78, +0.37] | [-1.18, +0.68] | w0 +0.26, w1 -0.76, w2 +0.39 |
| M | D anchor_unc | -0.13 [-0.56, +0.43] | [-0.82, +0.66] | w0 -0.76, w1 +0.24, w2 +0.13 |
| M | D perm_unc | -0.23 [-0.83, +0.28] | [-0.95, +0.37] | w0 -0.56, w1 -0.28, w2 +0.16 |
| M | I_P (primary) | -0.03 [-0.63, +0.78] | [-0.76, +1.13] | w0 -0.43, w1 +0.64, w2 -0.31 |
| M | I_C | -0.06 [-0.64, +0.64] | [-0.78, +0.87] | w0 -0.59, w1 +0.36, w2 +0.05 |
| M | P x C | +0.26 [-0.68, +1.26] | [-0.98, +1.37] | w0 +0.46, w1 -0.24, w2 +0.57 |
| M | I_P cov | -0.17 [-1.05, +0.89] | [-1.21, +1.39] | w0 -0.67, w1 +0.76, w2 -0.60 |
| M | I_P unc | +0.10 [-0.55, +0.99] | [-0.71, +1.13] | w0 -0.20, w1 +0.52, w2 -0.03 |
| CF | D anchor_cov | -0.12 [-0.80, +0.67] | [-0.85, +0.65] | w0 -0.35, w1 -0.17, w2 +0.17 |
| CF | D perm_cov | +0.09 [-0.51, +0.52] | [-0.97, +0.96] | w0 +0.08, w1 -0.65, w2 +0.85 |
| CF | D anchor_unc | -0.39 [-1.11, +0.09] | [-1.22, +0.31] | w0 -0.93, w1 +0.13, w2 -0.38 |
| CF | D perm_unc | -0.10 [-0.75, +0.41] | [-0.92, +0.50] | w0 -0.48, w1 -0.28, w2 +0.44 |
| CF | I_P (primary) | -0.25 [-0.88, +0.52] | [-1.03, +0.81] | w0 -0.44, w1 +0.44, w2 -0.75 |
| CF | I_C | -0.24 [-0.98, +0.39] | [-1.04, +0.70] | w0 -0.57, w1 +0.34, w2 -0.48 |
| CF | P x C | -0.08 [-1.04, +0.68] | [-1.10, +0.77] | w0 -0.02, w1 -0.08, w2 -0.14 |
| CF | I_P cov | -0.21 [-0.95, +0.81] | [-1.00, +1.12] | w0 -0.43, w1 +0.48, w2 -0.68 |
| CF | I_P unc | -0.29 [-1.11, +0.47] | [-1.27, +0.69] | w0 -0.45, w1 +0.41, w2 -0.82 |

| probe | regime | AdamW % | Muon % |
|---|---|---|---|
| SW | anchor_cov | 79.8 | 83.2 |
| SW | perm_cov | 90.4 | 94.1 |
| SW | anchor_unc | 78.4 | 82.9 |
| SW | perm_unc | 91.8 | 93.2 |
| G1 | anchor_cov | 99.7 | 100.0 |
| G1 | perm_cov | 91.3 | 94.7 |
| G1 | anchor_unc | 100.0 | 99.6 |
| G1 | perm_unc | 91.9 | 94.4 |
| M | anchor_cov | 97.7 | 97.0 |
| M | perm_cov | 96.5 | 96.5 |
| M | anchor_unc | 97.0 | 96.5 |
| M | perm_unc | 96.4 | 95.6 |
| CF | anchor_cov | 97.7 | 97.3 |
| CF | perm_cov | 96.2 | 96.7 |
| CF | anchor_unc | 97.8 | 96.6 |
| CF | perm_unc | 95.7 | 95.4 |

## G2 first errors at the final step (% of items, worlds pooled)

| regime | optimizer | answer | definition/novel | definition/other_line | definition/stale_names | definition/stale_role | format | result | substitution | unknown_name |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor_cov | adamw | 0.1 | 0.8 | 0.0 | 0.0 | 5.9 | 0.4 | 1.9 | 9.9 | 0.2 |
| anchor_cov | muon | 0.0 | 1.3 | 0.1 | 0.1 | 7.7 | 0.1 | 0.8 | 4.5 | 0.3 |
| perm_cov | adamw | 0.0 | 0.3 | 0.0 | 0.1 | 3.7 | 0.1 | 1.2 | 7.3 | 0.2 |
| perm_cov | muon | 0.0 | 0.8 | 0.0 | 0.1 | 3.7 | 0.2 | 0.8 | 3.6 | 0.2 |
| anchor_unc | adamw | 0.1 | 1.6 | 0.3 | 0.0 | 4.6 | 0.3 | 1.6 | 12.3 | 0.3 |
| anchor_unc | muon | 0.0 | 2.2 | 0.8 | 0.0 | 8.1 | 0.0 | 1.9 | 5.9 | 0.4 |
| perm_unc | adamw | 0.0 | 0.5 | 0.2 | 0.0 | 2.7 | 0.1 | 1.6 | 7.6 | 0.0 |
| perm_unc | muon | 0.0 | 0.8 | 0.7 | 0.0 | 3.0 | 0.0 | 0.6 | 2.7 | 0.2 |

## G2 lines defining a name that is not a problem variable (worlds pooled)

map-0 names have identical training token exposures under anchor and perm.

| regime | optimizer | items with such a line % | lines / 100 items | map-0 names % | other family names % |
|---|---|---|---|---|---|
| anchor_cov | adamw | 0.2 | 0.3 | 0.0 | 28.6 |
| anchor_cov | muon | 0.4 | 0.5 | 0.0 | 27.3 |
| perm_cov | adamw | 0.2 | 0.3 | 0.0 | 0.0 |
| perm_cov | muon | 0.2 | 0.3 | 0.0 | 50.0 |
| anchor_unc | adamw | 0.5 | 2.6 | 0.0 | 0.0 |
| anchor_unc | muon | 0.7 | 0.7 | 5.9 | 64.7 |
| perm_unc | adamw | 0.0 | 0.0 | 0.0 | 100.0 |
| perm_unc | muon | 0.2 | 0.2 | 0.0 | 80.0 |
