# iGSM 130M component arms: reading of 2026-12-10

**What was read.** `E4F_IGSM_130M_20261129_h100x.zip` on the public results dataset, delivered on
2026-11-29 and until now unread: 144 cells of `igsm/130m/components`, the twelve arms of the E4F
design that the pre-registered E4S analysis did not cover (Q, K, V, O, attention, MLP gate, MLP up,
MLP down, MLP every 3rd layer, all even layers, attention + MLP down, MLP gate + up), from both
sources, on all six blocks (k0/k2 x o21/o22/o23). All 144 carry `status: complete` and ten
evaluation steps; the final step 682 reads `pass` in all 144.

**Estimator.** The registered one: official solution check, final step, probe G2, most frequent
tier (level 0); per block the mean over the four families of that level, then the mean over the six
blocks. Same as `e4s_analyze.py`, `prep_igsm_tiers.py` and `figs/prep_e4f_components.py`, so the
130M column now stands on the footing of the 300M, 520M and 1.2B columns.

**Validation before use.** The extractor was run first on `E4F_IGSM_1P2B_20261128_h100x.zip`, whose
72 cells are already in the registered readings file `figs/data/e4f_readings_20261206.json`. All
936 values (72 cells x 13 fields) agree exactly. Only then was it run on the 130M package.

**Result.** Rebind falls with the share of hidden parameters under Muon at 130M as at every other
scale. Over all eighteen arms the slope is -9.3 points per unit share from the AdamW source and
-8.6 from the Muon source; the registered six-arm slopes are -12.7 and -14.7. Arms of equal share
land close together: 8.6, 4.3 and 8.9 points apart from the AdamW source and 0.8, 3.1 and 6.3 from
the Muon source at shares 0.0625, 0.25 and 0.5, inside the scatter of a single iGSM reading (about
10 points).

**Two cautions, both now in the paper.**

1. The twelve new arms ran on a different host class from the six arms of the pre-registered
   analysis, so the 130M column is the only one of the eight whose arms do not all come from one
   machine. The slope row of the table therefore keeps the registered six-arm value, which is
   single-host; the three spreads are taken among arms of equal share, all of them new arms, and so
   are single-host as well.
2. From the Muon source the four single matrices read 72.3 to 73.1 percent, below Q/K at 80.7 and
   V/O at 79.4, which hold twice their share, and below `none` at 82.7. No other scale shows that
   inversion, and the largest between-block spread of a new arm here is 39.6 points. The column is
   read for its slope and for the spreads within a share, not for the ordering of the arms.

**Where it lands.** `analysis/e4f_igsm_130m_components_20261210/` holds the per-cell readings
(`E4F_IGSM_130M_READINGS.json`, 144 entries), the per-arm result
(`E4F_IGSM_130M_COMPONENTS.json`, `.md`), the two scripts and `INPUTS.json` with the package
sha256. In the draft it fills the 30 cells of the 130M column of the component table that were
dashes, and rewrites that caption and the prose of the update-level appendix.

**Not done by this reading.** The iGSM rows of the spectral table above 130M. Those arms have run
at 300M, 520M and 1.2B and are reported at the final step and over one and four epochs, but the
matched-loss estimator needs the per-step curves of every cell of a block, which have not been
extracted for those campaigns; the table caption now says so instead of calling them "not yet
available". At 300M the arm with p = 1 from the AdamW source has no selected rate at all, so that
cell does not exist at any budget.
