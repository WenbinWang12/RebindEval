# Amendment: both 1.2B settings are measured; which one leads is decided at the end — 2026-12-06

Follows `AMENDMENT_VT3H_PRIMARY_AND_1P2B_D1013_20261206.md` (commit `75f92b3`). Written before
this side has read any 1.2B optimizer contrast and before any offset-32 cell is registered on a
host.

## 1. The operator's answer

Two things were put to the operator after that amendment: the correction of its section 2 (by the
gate's own statistic, 1.2B at offset 16 is inside the band, so the registered above-band rule did
not fire), and the registrant's choice to keep offset 16 as the primary 1.2B reading. The answer,
2026-12-06 04:09 CST:

> offset32跑，哪个为主就两个都测一下，然后最后根据论文主线定吧

1. **Offset 32 runs.** Confirmed with the correction in view. H7 stands as assigned.
2. **Which 1.2B setting is primary is not fixed in advance.** Both settings are measured, and the
   choice is made at the end, by the paper's main line.

## 2. What this replaces

Section 4, point 1 of the earlier amendment, and `two_settings_at_1.2b.rule` in
`DESIGN_VT3H_1P2B_D1013_20261206.json` ("offset 16 remains the primary harder-variant reading at
300M, 520M and 1.2B"). That was the registrant's proposal and was marked as the operator's to
reverse. It is withdrawn.

The design file is not edited (sha256 `2f201460…`), so every campaign registered against it keeps
its hash chain. This amendment is the record of the change.

## 3. What it means for the 1.2B result

- **The choice between the two 1.2B readings will be made after both are known.** It is not a
  pre-registered choice, and whichever reading leads cannot be presented as one. This is written
  down now, before the data exist.
- **Fixed now, unchanged from the design file:** both settings are run to completion; both are
  read by the same unmodified `vt3_analyze.py` with the same 0.29 margin; both are reported in
  full, each with its grid-wide blinded Rebind level; neither is dropped.
- **The registrant's recommendation, not the operator's words:** where the paper leads with one
  of the two, it says that both were run and that the lead was chosen afterwards, and it gives the
  other in the same table or in the appendix.

At 300M and 520M there is one setting, offset 16, so the question does not arise there.

## 4. Unchanged

- No optimizer contrast of the 1.2B offset-16 grid is read until the offset-32 pilot gate has
  returned its setting. That rule protects the choice of the offset itself (32, or the fallback
  24), which stays open until the gate is read.
- The pilot, its gate rule, the fallback, the 48-cell grid, the learning rates and the analysis.
