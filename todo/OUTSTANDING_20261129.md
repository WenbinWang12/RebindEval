# What the designs still owe, 2026-11-29

An inventory of every experiment the project's design files specify and has not produced, so that
whoever has compute can pick work up without reconstructing the state first.

**How this was built.** Every row was checked against two independent things: the design file that
specifies the runs, and the dashes left in the paper's generated tables. A table cell is a dash only
when `prep_*` found no complete block for it, so the dashes are a mechanical record of what is
missing rather than someone's recollection. Counts of completed cells come from the campaign report
trees on each host.

**Re-measure before acting on this.** It is a snapshot. The commands that produced each number are
given so you can repeat them.

---

## The short version

| # | what | cells left | blocker | where it would run |
|---|---|---:|---|---|
| 1 | [iGSM 1.2B component arms](#1-igsm-12b-component-arms-3-blocks) | 108 | none — ready | h100x or OSU |
| 2 | [iGSM 130M, the 12 single-matrix arms](#2-igsm-130m-the-twelve-arms-e4s-never-ran) | 144 | none — ready | any |
| 3 | [spectral arms above 130M](#3-spectral-arms-above-130m) | ~200 | iGSM selector now exists, untested | a100 / OSU |
| 4 | [TwoHop 300M and 520M](#4-twohop-300m-and-520m) | 48 | none — ready | a100 |
| 5 | [iGSM multi-pass above 130M (E1X4)](#5-igsm-multi-pass-above-130m-e1x4) | 72 | partly waits on 3 | a100 |
| 6 | [Role-wise iGSM](#6-role-wise-igsm-nothing-has-run) | 16+ | **data not compiled** | a100 |
| 7 | [130M one-epoch dW spectra](#7-130m-one-epoch-dw-spectra) | — | analysis, not training | CPU |

Nothing here blocks the paper's main claims. Every scale column of `tab:vtcomp` is complete, and
`tab:igsmcomp` is complete at 300M and 520M.

---

## 1. iGSM 1.2B component arms, 3 blocks

**108 cells.** `DESIGN_E4F.json`, component arms.

| block | state |
|---|---|
| `k0-o21` | 36/36 complete (OSU h100) |
| `k2-o21` | was 29/36 on OSU at the last check |
| `k0-o22`, `k2-o22` | **0** — these are the blocks `todo/01_igsm_1p2b.md` assigns to h100x |

The 1.2B column of `tab:igsmcomp` currently prints numbers from **one block**, and the appendix says
in as many words that it "rests on one block and should not be read as a result": its slope is
$+5.3$ from the Muon source, the only positive value in either table, against $-26.2$ for VarTrace
at the same scale. Three more blocks decide whether that is a real reversal or the sampling noise
every other scale shows at this size.

**This is the highest-value remaining work**: it completes the last column of a table and settles a
number that currently contradicts the paper's own account.

```bash
find <block>/evaluations -name COMPLETE.json -path '*step0682*' | wc -l
```

## 2. iGSM 130M, the twelve arms E4S never ran

**144 cells** (12 arms × 2 sources × 6 blocks).

The 130M column of `tab:igsmcomp` has **30 dashes**, and all of them are here. E4S
(`RR_SURFACE_V4_E4S_20261027`) ran only six of the table's eighteen arms:

```
ran      none (adamw), qk, vo, ffn, vo_ffn, all
missing  q, k, v, o, attn, gate, up, down, ffn_every3, even_layers, attn_down, gate_up
```

So the table's three "Spread at <share>" rows are empty at 130M, and the one scale with six blocks —
the least noisy column in the table — cannot be compared arm by arm with the others.

VarTrace has all eighteen arms at every scale, which is why `tab:vtcomp` has no dashes at all. This
is the single change that would make the two tables symmetric.

130M is also the cheapest scale in the project.

## 3. Spectral arms above 130M

`tab:vtspec` has **60 dashes of 90 cells**. 130M is done for both tasks — iGSM over six blocks
(E4S four, E4C two), VarTrace over four. Above that:

| | state |
|---|---|
| VarTrace 300M | LR grid 11/16 on the A100 |
| VarTrace 520M | grid complete; the decision was unblocked on 2026-11-27 when the failed evaluation was re-run and passed |
| VarTrace 1.2B | queued on OSU h200, not started |
| **iGSM, every scale** | **nothing** |

iGSM was impossible until 2026-11-28: `e4f_select_spectral_lr.py` accepted `--task vartrace` only.
H100X has since derived an iGSM selector from the scale study's own `select_lr_scale.py` rather than
inventing a rule (`todo/runtime/e4f_select_spectral_lr.py`, with tests).

**Before registering any iGSM grid, run that selector against the existing E4S 130M grid.** Those
runs already have their rates chosen, so it is a free check against a known answer:

| source | `spectral_p0` | `spectral_p05_tuned` | `spectral_p1_tuned` |
|---|---|---|---|
| A | 3e-3 | 1e-3 | 3e-4 |
| M | 3e-4 | 3e-4 | 1e-4 |

`spectral_p0` takes the source's Muon rate by rule, so the two tuned columns are the real test. If
the selector disagrees, it is wrong and nothing should be registered. See
`todo/03_igsm_spectral_selector.md` — **start at 300M, not 130M**, which is already done.

## 4. TwoHop 300M and 520M

**48 cells** of the 96 in `DESIGN_BIOFACTS_TWOHOP_4SCALE.json` (per task and scale: 12 GRID + 12
MAIN, plus a 2-cell smoke).

BioFacts is finished — `tab:biofacts` has no dashes. TwoHop has **32 dashes of 53** and has not run
at either new scale. Nothing blocks it: same host class, same protocol, data already compiled.

## 5. iGSM multi-pass above 130M (E1X4)

**72 new cells**, `DESIGN_E1X4_4SCALE.json`: 3 scales × (adamw/muon 2x, adamw/muon 4x, spectral 4x),
8 cells each. `tab:passes` has 30 dashes of 112.

130M is done and carries a result the paper uses — the deficit closes from two epochs on. Whether
that survives scale is open at 300M, 520M and 1.2B.

The 1x arms are **not** re-run: the design reuses the main-experiment cells of the same blocks. The
spectral 4x arms wait on item 3, since they need the E4F spectral decision; the adamw/muon 2x and 4x
arms do not and could start now.

## 6. Role-wise iGSM: nothing has run

**16 main cells** (4 scales × 2 sources × 2 optimizers) plus its learning-rate grid.
`DESIGN_ROLEWISE_4SCALE.json`. `tab:rolewise` is **24 dashes of 32** — the table is empty.

This is the only item blocked by something other than compute. The design requires, before any run:

1. compile the role-wise data with the iGSM surface compiler extended by the hold-out rule;
2. audit it — no training row may contain a held-out pair, and the `G2_heldout_pairs` rows must
   contain only held-out pairs.

Neither has been done, so there is no data to train on. The compiler extension is a code task.

Three places in the paper wait on it: §7, and two in the appendix.

## 7. 130M one-epoch dW spectra

`tab:dwmetrics` has 8 dashes: the one-epoch spectra at 130M for both sources. This is **analysis of
existing weights**, not new training, and runs on CPU — if the weights still exist. Appendix TBD at
line 1964.

---

## Finished, for contrast

| design | table | state |
|---|---|---|
| VarTrace component arms | `tab:vtcomp` | **no dashes** — 4 scales, 18 arms, both sources |
| iGSM component arms, 300M and 520M | `tab:igsmcomp` | four complete blocks each |
| GSM-Symbolic | `tab:gsmsall` | no dashes |
| Prefix rescue (E3B) | `tab:prefixall` | no dashes |
| VarTrace coverage variant (VT3) | `tab:covall` | no dashes |
| BioFacts | `tab:biofacts` | no dashes |
| BioQA-tail calibration | — | complete |

## Not experiments

These TBDs need a decision or a document, not a GPU: GPU-hours and software versions
(appendix 777), the §6 narrative, the §9 conclusion, and the code and data release URL and licence.
