# Allocation, revision 3 — 2026-12-07 23:20 CST (H100X: read this first)

Follows `H100X_ASSIGNMENT_20261205.md` (revision 2) and `PROGRESS_20261207.md`. Written because the
operator said late on 12-07:

> H100X已经停了，现在8张H100全空闲。现在还有多少实验要跑，你可以重新分配一下

It counts every cell still owed, gives each one owner, and puts H100X's eight cards on the work that
decides when the whole programme ends. **One cell changes owner against revision 2: H5, which went
to the A100 on 12-07 and is running there. Nothing else moves.**

## 0. What this side can see of H100X, and what it cannot

H100X's last commit is `dc40a17` (12-07 01:07 CST). From the public dataset's file listing at 23:10
CST on 12-07 (folder names only; a folder is not proof that a cell is complete):

| task | seen | not seen |
|---|---|---|
| H1, iGSM spectral 300M | checkpoint folders for the grid (16), the extension cell (1) and **all 17 continuation cells**: p = 0 on k0-o22 (2) and five cells on each of k0-o21, k2-o21, k2-o22 | a result package, readings, the spectra receipts |
| H4, E1X4 at 1.2B | nothing: no checkpoint folder of any E1X4 cell | whether the two smokes passed, whether any of the 16 formal cells ran |
| H3, H6 | not started, by H100X's own note of 12-07 | |

So H4 is counted below as 16 cells owed. If some of them finished, say so and the count drops.

## 1. Everything still owed, by cell

| # | experiment | cells still to run | owner | state at 22:18 CST on 12-07 |
|---|---|---:|---|---|
| a | E1X4 spectral at 4×, 300M | 6 | OSU H200 | four training at step 2,220 of 2,728, two waiting for a card; complete about 11:00 CST on 12-08 |
| b | iGSM spectral, 520M (H5) | 32 to 44 | A100 | grid: 4 of 16 complete with panel S scored, 4 training, 8 waiting; then up to 12 extension cells and up to 20 cells on the other blocks |
| c | E1X4 spectral at 4×, 520M | up to 8 | OSU H100 | waits for the 520M decision of (b); every input is on the volume |
| d | iGSM spectral, 1.2B (H3) | 36 to 48 | **H100X** | not started |
| e | E1X4 AdamW/Muon at 2× and 4×, 1.2B (H4) | 16 | **H100X** | launched 12-07 00:45 CST, state unknown (section 0) |
| f | E1X4 spectral at 4×, 1.2B (H6) | up to 8 | **H100X** | waits for the 1.2B decision of (d) and H4's 4× registration |

**106 to 130 cells.** The ranges are the extension rounds of the learning-rate selection (at most
three rounds, one cell per edge case per round) and arms that stay unresolved (300M lost three cells
that way). In card-hours this is roughly 1,000 to 1,150, of which **(d), (e) and (f), the 1.2B work,
are about 600 to 680**: by the 40 VarTrace 1.2B spectral cells measured on H100X (median 6.6 h
training and 0.6 h evaluation at 682 steps), an iGSM 1.2B spectral cell is about 7 to 8 h and a 4×
one about 27 h. Neither is measured for iGSM; replace these figures with yours.

Finished since revision 2 and not to be run again: the harder variant (all eight cases, both 1.2B
depths), role-wise iGSM at 300M, 520M and 1.2B, E1X4 AdamW/Muon at 300M and 520M, iGSM spectral 300M
(H1, pending its package).

## 2. Allocation

| host | cards | work, in order | cells | ends, if nothing fails |
|---|---|---|---:|---|
| **H100X** | 8 × H100 | H3 grid · H4 · H3 decision · H6 and the rest of H3 | 60 to 72 | about three days of eight cards after it starts |
| A100 | 4 (GPUs 4–7) | H5: grid, selection, other blocks | 32 to 44 | grid about 15:00 CST on 12-08; other blocks about 31 h after the decision |
| OSU H200 | 4 (GPUs 4–7) | (a) | 6 | about 11:00 CST on 12-08; **idle after that** |
| OSU H100 | 4 (GPUs 0–3) | (c) | up to 8 | idle until the 520M decision, then about a day and a half |

Why the eight idle cards get the 1.2B work and nothing from the other hosts:

- **1.2B is the longest line.** The 300M and 520M lines end around 12-10 on the hosts where they are
  already running. The 1.2B line is three days of eight cards from the moment it starts. Anything
  moved onto H100X from another host would make the last result later, not earlier.
- **The 520M grid is frozen and half-way through on the A100.** Its remaining cells belong to the
  same registered campaign; moving them would mean a second registration of cells that already have
  one, and a grid whose rates were tried on two host classes.
- **1.2B work cannot go to the OSU cards** that fall idle: their run directories are on the shared
  volume, which had 399 GB free at 22:18 CST. The eight finished 520M cells at 4× keep about 215 GB
  there (one cell measured: 26.9 GiB) and tranche (c) will add about as much.

So the OSU H200 is idle from 12-08 and the OSU H100 until the 520M decision. Nothing that is designed
and unassigned fits on them. That is stated here so that nobody fills them with a duplicate.

## 3. H100X: the queue

**First, a status file** (before any launch): for H1 and for H4, per campaign, how many cells are
complete with all their evaluation steps, and what of H4 survived the stop. A complete cell is never
run again. A cell that did not complete is run again whole, under its registration, as your
controllers already do.

Then, in this order:

1. **H3, the 1.2B grid, on all eight cards** (16 cells, two waves): `DESIGN_E4F.json`
   `spectral_arms`, the rule and the disclosures of H1 and H3 in `H100X_ASSIGNMENT_20261205.md`,
   unchanged. Block k0-o22 only, panel S scored, two sources × (p = 0.5, p = 1) × the source's Muon
   rate × {1/10, 1/3, 1, 3}. Extending `igsm_spectral_h100x.py` to 1.2B was authorised once H1's
   grid had run through it; it has (grid, one extension round, decision published). The grid goes
   first because its decision gates the 28 or so cells behind it, and an extension round or an
   unresolved arm shows itself a day earlier than if H4 went first.
2. **H4** (`H100X_ASSIGNMENT_20261205.md`, H4, unchanged: 8 cells at 2×, 8 at 4×). Register it now,
   smokes and formal campaigns, so that H6 can be registered the moment the decision exists. Its
   cells take the cards the grid and its extension rounds leave free, and run beside what follows.
3. **Publish the 1.2B decision the hour it is final**, as `analysis/<dated folder>/IGSM_1P2B_FINAL_DECISION.json`
   with its sha256, final or with its unresolved cases, as you did for 300M.
4. **H6** (up to 8 cells at 2,728 steps; start these first after the decision, they are the longest
   cells in the programme) and **the rest of H3**: p = 0 on k0-o22 (2 cells), then p = 0, 0.5 and 1
   on k2-o22, k0-o21 and k2-o21 (up to 18). An unresolved (source, arm) gets no cell in either.
5. **Not H5.** It is the A100's (`AMENDMENT_H5_IGSM_520M_SPECTRAL_A100_20261207.md`).

Deliveries that need no card, whenever a controller is waiting:

- **H1**: the result package under 30 MB on the public dataset with its read-back receipt, and the
  per-cell training, evaluation and S-scoring seconds. The paper's iGSM spectral row at 300M waits
  for it.
- **The 1× spectral curves at 300M** asked for in `PROGRESS_20261207.md` section 3c: `curves_long.csv`
  from the unmodified `analyze_e1.py` over the campaigns that hold the six cells (A p = 0.5 at 1e-3,
  M p = 0.5 at 3e-5, M p = 1 at 3e-4, each on k0-o22 and on k2-o22), and a `cells.json` naming them.
- **For H4 and H6, when complete**: `curves_long.csv` from the unmodified `analyze_e1.py` for the 2×
  campaign, the 4× campaign, the spectral 4× campaign and the eight 1× cells the design names
  (k0-o22: the selected learning-rate grid cells; k2-o22: the E1 cells), with the campaign files.
  The readers are `todo/runtime/e1x4_4scale_20261205/e1x4_4scale_analyze.py` (AdamW/Muon) and
  `e1x4_4scale_spectral_analyze.py` (spectral; it refuses to run unless it reproduces the AdamW/Muon
  reading exactly). Run them unmodified or leave the reading to this side; either is fine.

Reporting as before: one dated status file per change of state, evidence under `analysis/`, packages
under 30 MB on the public dataset, a failure reported with its log rather than retried a third time.

## 4. This side

- A100: the chain continues by itself from the grid to the selection (up to three extension rounds)
  and to the other blocks. The 520M decision is published under `analysis/` when final.
- OSU H100: tranche (c) is started with the two tools of the 300M tranche the hour the 520M decision
  exists, under its own dated note.
- OSU H200: tranche (a) is read with the spectral reader when its six cells are complete.
