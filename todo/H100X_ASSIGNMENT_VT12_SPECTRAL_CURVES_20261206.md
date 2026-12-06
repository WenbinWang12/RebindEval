# For H100X: per-step curves of the VarTrace 1.2B spectral cells (2026-12-06)

Analysis only, no training, no GPU. It is the last thing needed to fill the 1.2B column of
`tab:vtspec` in the paper. The operator asked that this be done on the H100X side, because the
per-item evaluation files of those cells are there and nowhere else.

## Why

`tab:vtspec` reads the spectral arms **at matched training loss**: per cell, Rebind (G2) where the
gold negative log-likelihood on Train (M) first falls through $1\times10^{-2}$, interpolated in the
logarithm of that loss between the two evaluation steps that bracket it, then the mean over blocks.
That needs every evaluation step of every cell, not only the final one.

What exists here is `FINAL_RESCORE.json` from your final sync of 2026-12-05: the **final step** of
all 40 cells, which is enough to report the final step (now in the appendix) but not the matched-loss
reading the other scales use. The other three scales are read at matched loss, so the 1.2B column
stays empty until this arrives.

## Scoring: please do not read `valid` from `COMPLETE.json`

A VarTrace `COMPLETE.json` carries the official (exact-match) check and no valid-derivation figure.
Valid-derivation accuracy exists only through `vt_rescore.score` over the per-item `*.jsonl` files.
Two exporters written on this side read `COMPLETE.json`, fell back to the official check and wrote
it under a column named `G2_valid`; the 300M and 520M columns of `tab:vtspec` were wrong for six
days because of it (`CORRECTION_VT_SPECTRAL_CURVES_20261206.md`). That is why the script below
re-scores from the per-item files and reports both scorings side by side.

## What is wanted

`todo/runtime/vt_curves_rescore.py` in this repo does it. Read-only; it writes nothing under the
project root; one process, no GPU; about four minutes per 36 cells on a shared CPU here.

```
python -I vt_curves_rescore.py <project root> 1.2b --stages spectral,spectral_lr,spectral_lr_x1,components
```

It assumes the OSU/A100 layout `reports/RR_E4F_20261121/vartrace/<size>/<stage>/<block>/` with
`CAMPAIGN.json` and `evaluations/<cell>/step*/`. **If your layout differs, the script is a
reference, not a requirement** — what matters is a CSV with these columns, one row per cell and
evaluation step:

```
size, stage, block, cell, source, arm, main_lr, step, M_nll,
M_n, M_exact, M_valid, G1_n, G1_exact, G1_valid, G2_n, G2_exact, G2_valid, G2_answer
```

`M_nll` is the mean gold NLL over the families of the M probe (from `COMPLETE.json`); the
accuracies are percentages pooled over all items of the probe (all tiers); `*_valid` is
`vt_rescore.score(...) == "valid"`. Please also report the number of scoring conflicts, as
`vt_final_rescore.py` does (an item the official check accepts that `vt_rescore` does not call
valid, or an `answer_correct` flag that disagrees). **A non-zero count means the numbers are not
usable**, and the run should be reported rather than the CSV.

### Cells

1. **All 40 VarTrace 1.2B spectral cells** — the ones in your `FINAL_RESCORE.json`: stages
   `spectral` (blocks k0-o21, k2-o21, k2-o22, and p = 0 of k0-o22), `spectral_lr` and
   `spectral_lr_x1` (block k0-o22). The table uses the three blocks that carry every arm; the grid
   cells are wanted too, so the selection can be checked at every step.
2. **The component endpoints `none` and `all` of block k2-o22 at 1.2B**, both sources — four cells,
   from the `components` campaign of that block, which is on your side. They are the AdamW and Muon
   references of the table. Blocks k0-o21 and k2-o21 are on OSU and have already been read here.

## Delivery

A single CSV in the repo under `analysis/h100x_vt12_spectral_curves_<date>/`, with the usual
receipt beside it (sha256, cell count, step count, scoring conflicts, and which campaign file each
cell came from). It is 440 rows of numbers, so it does not need to go through the dataset. No
checkpoint, weight or per-item file is wanted here — only the CSV.

`.gitignore` excludes `*.csv` repo-wide (it exists to keep run data out), so the delivery needs
`git add -f <path>`, as the `analysis/h100x_sync_*` parts did. The receipt is a `.json` and stages
normally.

## What will be done with it

`figs/make_vt12_spectral.py` on this side, matching `make_vt300_spectral.py` and
`make_vt520_spectral.py`: Rebind interpolated in log Train-NLL at $1\times10^{-2}$, mean over
blocks, into the 1.2B column of `tab:vtspec`. The final-step paragraph now in `app:arms` will then
say the matched-loss figures instead.

## Not part of this

The 1.2B offset-16 VT3H contrast still waits for the H7 offset-32 pilot gate, as ruled on 12-06.
Nothing here touches it.
