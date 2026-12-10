# iGSM 130M component arms: the twelve arms delivered on 2026-11-29, read 2026-12-10

Rebind (probe G2) under the official solution check, most frequent tier (level 0), final step 682;
per block the mean over the four families of that level, then the mean over the six blocks
(k0-o21, k0-o22, k0-o23, k2-o21, k2-o22, k2-o23). This is the estimator of e4s_analyze.py, prep_igsm_tiers.py and
prep_e4f_components.py, so the column is on the footing of the 300M, 520M and 1.2B columns.

Read: 144 cells (12 arms x 2 sources x 6 blocks), all with status pass at step 682.
The six arms none, Q/K, V/O, MLP, V/O+MLP and all were already read by the pre-registered E4S
analysis of 2026-10-28 and keep its means; only its block means survive in the released file.

## Arms (Rebind in percent, mean over six blocks)

| Arm | Share | AdamW source | Muon source | ran on |
|---|---|---|---|---|
| none (AdamW) | 0 | 65.6 | 82.7 | OSU (E4S) |
| Q | 0.0625 | 67.6 | 72.3 | h100x (new) |
| K | 0.0625 | 59.0 | 72.9 | h100x (new) |
| V | 0.0625 | 62.5 | 73.1 | h100x (new) |
| O | 0.0625 | 62.2 | 72.6 | h100x (new) |
| Q/K | 0.125 | 71.0 | 80.7 | OSU (E4S) |
| V/O | 0.125 | 69.5 | 79.4 | OSU (E4S) |
| attention (Q/K/V/O) | 0.25 | 61.6 | 74.6 | h100x (new) |
| MLP gate | 0.25 | 59.4 | 75.5 | h100x (new) |
| MLP up | 0.25 | 63.1 | 73.4 | h100x (new) |
| MLP down | 0.25 | 58.8 | 72.4 | h100x (new) |
| MLP, every 3rd layer | 0.258 | 57.7 | 71.7 | h100x (new) |
| all, even layers | 0.5 | 57.6 | 74.8 | h100x (new) |
| attention + MLP down | 0.5 | 60.7 | 68.5 | h100x (new) |
| MLP gate + up | 0.5 | 51.8 | 71.0 | h100x (new) |
| MLP | 0.75 | 59.5 | 73.4 | OSU (E4S) |
| V/O + MLP | 0.875 | 55.9 | 67.8 | OSU (E4S) |
| all (Muon) | 1 | 58.6 | 67.4 | OSU (E4S) |

## Summary

| | AdamW source | Muon source |
|---|---|---|
| spread at 0.0625 (Q, K, V, O) | 8.6 | 0.8 |
| Q/K - V/O (0.125) | +1.4 | +1.3 |
| spread at 0.25 (attention, gate, up, down) | 4.3 | 3.1 |
| spread at 0.5 (even layers, attention+down, gate+up) | 8.9 | 6.3 |
| slope on share, six E4S arms (registered) | -12.7 | -14.7 |
| slope on share, all eighteen arms (two host classes) | -9.3 | -8.6 |
| largest between-block spread of a new arm | 32.3 | 39.6 |

## Reading

Rebind falls with the share of hidden parameters under Muon at 130M as at every other scale:
the eighteen-arm slope is -9.3 points per unit share from the AdamW source and -8.6 from the Muon
source, against the registered six-arm slopes of -12.7 and -14.7. Arms of equal share land close
together: 8.6, 4.3 and 8.9 points apart from the AdamW source and 0.8, 3.1 and 6.3 from the Muon
source at shares 0.0625, 0.25 and 0.5, which at this scale is within the scatter of a single
reading (about 10 points, Appendix app:arms of the paper).

Two cautions, both recorded in the paper's table caption:

1. The twelve new arms ran on another host class than the six E4S arms, so this is the only column
   of the table whose arms do not all come from one machine. The slope row of the table therefore
   keeps the registered six-arm value, which is single-host; the spreads are taken among arms of
   equal share, all of them new arms, and so are single-host as well.
2. From the Muon source the four single matrices read 72.3 to 73.1 percent, below Q/K at 80.7 and
   V/O at 79.4, which hold twice their share, and below none at 82.7. No other scale shows that
   inversion. The between-block spread of a new arm reaches 39.6 points here, so the column is
   read for its slope and for the spreads within a share, not for the ordering of the arms.

## Validation of the extractor

prep_e4f_pkg_readings.py was run first on E4F_IGSM_1P2B_20261128_h100x.zip, whose 72 cells are
already in the registered readings file figs/data/e4f_readings_20261206.json (blocks k0-o22 and
k2-o22). All 936 values (72 cells x 13 fields: G2/G1/M top, all, tiers and items, and train_nll)
agree exactly. Only then was it run on the 130M package.
