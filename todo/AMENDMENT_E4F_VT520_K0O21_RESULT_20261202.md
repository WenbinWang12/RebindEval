# Result: VarTrace 520M spectral block k0-o21 re-run, and k2-o21 (2026-12-02)

Follow-up to `AMENDMENT_E4F_VT520_K0O21_RESTART_20261201.md`, which recorded why the block was
restarted and what was archived. This records the outcome.

## Both blocks completed

```
k0-o21   6/6 cells, 6/6 with a step-682 COMPLETE.json, 6/6 dW spectra, 60 evaluations
k2-o21   6/6 cells, complete in 30964 s, finished 2026-12-01 23:57 EST
chain    "all items done or skipped", no .FAILED marker
```

The re-run of k0-o21 was whole, as the non-reproducibility rule requires: weights, spectra and
scores all come from one execution. The archived ghost run stays in `stalled_20261201/`.

## The 520M spectral column now rests on three or four blocks

All four blocks of the stage exist at this scale. `p=0.5` and `p=1` are on **three** (k0-o21,
k2-o21, k2-o22; block k0-o22 of those two arms is the learning-rate grid, not a main cell), and
Muon, AdamW and `p=0` on **four**.

Read at matched training loss (Train gold NLL through 1e-2), the rule used at 130M and 300M:

| arm | AdamW source | Muon source | blocks |
|---|---:|---:|---|
| Muon on all hidden matrices | 13.1 | 17.2 | 4 |
| `p=0` | 11.6 | 17.5 | 4 |
| `p=0.5` | 16.3 | 23.4 | 3 |
| **`p=1`** | **20.7** | **28.2** | 3 |
| AdamW | 18.6 | 26.5 | 4 |

`p=1` beats Muon-on-all by **+7.6 and +11.0 points** and now exceeds AdamW from **both** sources
(20.7 against 18.6; 28.2 against 26.5). Per block, `p=1` reads 25.5 / 19.0 / 17.5 from the AdamW
source and 23.2 / 27.8 / 33.7 from the Muon source, spreads of 8.0 and 10.5 points — the same
order as the component arms at this scale, so the arm is resolved rather than resting on one draw.

### What changed against the single-block reading of 2026-12-01

The earlier column came from k2-o22 alone for these two arms. With three blocks:

```
p=0.5  A 14.2 -> 16.3   M 21.0 -> 23.4
p=1    A 17.5 -> 20.7   M 33.7 -> 28.2
p=0    A 12.4 -> 11.6   M 18.1 -> 17.5   (two blocks -> four)
```

The Muon-source `p=1` fell by 5.5 points once two more blocks joined it, which is exactly why the
single-block entry carried a caveat. The ordering of the arms did not change.

## Paper updated

`tab:vtspec`, its caption (block counts per arm) and the appendix paragraph now carry the
three-block numbers and the per-block values. Build: 54 pages, exit 0, no undefined citations, the
same single overfull box. Curves exported with `export_vt520_spectral_curves.py` (360 rows) and
read by `make_vt520_spectral.py`.
