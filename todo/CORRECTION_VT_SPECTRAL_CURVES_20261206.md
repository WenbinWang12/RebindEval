# Correction: the VarTrace spectral curves at 300M and 520M carried exact-match accuracy (2026-12-06)

Affects Table `tab:vtspec` of the paper at 300M and 520M and the paragraph that reports those columns.
Found and corrected on 2026-12-06. Nothing was re-run; the error was in a reading, not in a run.

## What was wrong

`tab:vtspec` reads the spectral arms at matched training loss, pooled over tiers, with
**valid-derivation** scoring. Its 300M and 520M columns were built from
`figs/data/vt300_spectral_curves.csv` and `vt520_spectral_curves.csv`, written on 2026-11-30 and
2026-12-01 by `export_vt300_spectral_curves.py` and `export_vt520_spectral_curves.py`. Those
scripts read each step's `COMPLETE.json` with

```
key = "valid" if "valid" in vals[0] else "official"
```

A VarTrace `COMPLETE.json` has no `valid` field — valid-derivation scoring is computed by
`vt_rescore.score` over the per-item outputs, which is why `vt_final_rescore.py` exists for the
final step. So the fallback fired for every row and the column named `G2_valid` held the
**official (exact-match) accuracy**. The 130M column is not affected: it comes from
`prep_vt_spectral.py`, which reads a package table that has a real `valid_acc` column.

The mistake was the assistant's, in both exporters.

## How it was found

Comparing the final step of the reference arms in those CSVs with `e4f_vt_final_20261201.json`,
the final-step rescoring used by `tab:vtcomp`: all 16 reference cells per scale matched that
file's `exact` field and none matched its `valid` field.

## The correction

`todo/runtime/vt_curves_rescore.py` (new) re-scores every evaluation step of every cell with
`vt_rescore.score` over the per-item files, exactly as `vt_final_rescore.py` does for the final
step, and writes the two scorings side by side so they cannot be confused again. Run read-only on
the A100 (300M) and from the OSU H200 host (520M), `nice -n 19`, no GPU:

| size | cells | steps | steps without per-item files | scoring conflicts |
|---|---:|---:|---:|---:|
| 300M | 36 | 360 | 0 | 0 |
| 520M | 36 | 360 | 0 | 0 |

Checks: the final step of all 16 reference cells per scale reproduces `e4f_vt_final_20261201.json`
in both `valid` and `exact`; all 360 rows per scale reproduce the old file's `G2_valid` in the new
`G2_exact` column with identical `M_nll`. Output in `analysis/vt_spectral_curves_valid_20261206/`.
The mislabelled files are kept in the paper's data directory as
`vt{300,520}_spectral_curves_EXACT_mislabelled_20261201.csv`.

## What changed in the table

Rebind at matched Train loss ($1\times10^{-2}$), percent:

| | 300M A | 300M M | 520M A | 520M M |
|---|---|---|---|---|
| Muon | 10.0 → **18.5** | 15.9 → **22.4** | 13.1 → **20.1** | 17.2 → **26.3** |
| p = 0 | 9.8 → **16.5** | 10.3 → **15.7** | 11.6 → **18.2** | 17.5 → **25.4** |
| p = 0.5 | 14.4 → **20.3** | 20.8 → **27.2** | 16.3 → **28.4** | 23.4 → **35.7** |
| p = 1 | 12.6 → **24.2** | 24.6 → **31.2** | 20.7 → **34.3** | 28.2 → **41.6** |
| AdamW | 14.6 → **22.5** | 21.7 → **31.9** | 18.6 → **29.0** | 26.5 → **37.2** |

Every value rises, because exact match is the stricter check. **The direction of the result is
unchanged and its size grows**: Rebind still rises with $p$ at both scales and from both sources,
and $p=1$ now exceeds Muon by 5.7 and 8.8 points at 300M and by 14.2 and 15.4 at 520M (it was 2.6
to 8.7 on the wrong scoring). Against AdamW, $p=1$ is $+1.7$ and $-0.8$ points at 300M and $+5.3$
and $+4.5$ at 520M; on the wrong scoring it was $-2.0$ to $+2.9$.

Text changed: the paragraph in `app:arms` that reports 300M and 520M, and one sentence added to
Section~6. The 130M values in both are untouched.

## What to check elsewhere

- `tab:vtcomp` and `tab:igsmcomp` are not affected: they come from `vt_final_rescore.py` and the
  iGSM extraction, which do not take this path.
- `fig:trajall`, `tab:order` and `fig:loss` use `mech_analysis1_rescored_level.csv`, which has a
  real `valid_acc` column and is asserted against the official column in `make_dynamics.py`.
- **Any future exporter that reads `COMPLETE.json` and writes a column called `valid` is wrong.**
  VarTrace valid-derivation scoring exists only through `vt_rescore.score` over the per-item files.
