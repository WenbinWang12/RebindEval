# Division of labour across hosts — 2026-11-29

Who runs what, and why that split and not another. Supersedes the host assignments in
`OUTSTANDING_20261129.md` and answers the "execution order" section of
`H100X_SOURCE_RESOLUTION_APPLIED_20261129.md`.

**The numbers below are measured, not estimated.** Per-cell cost comes from the packaged worker
records of runs that actually happened: `E4F_WORKERS.csv` of the h100x 1.2B package (72 cells,
median train 1.19 h + evaluate 0.67 h = **1.86 h/cell**) and of the a800 520M package (72 cells,
1.09 + 0.83 = **1.92 h/cell**). 130M and 300M are scaled from those by parameter count and are the
only soft figures here.

---

## What is left

| work | cells | GPU-h | state |
|---|---:|---:|---|
| iGSM 130M, 12 arms × 6 blocks | 144 | 65 | **running on h100x** |
| VarTrace 1.2B components k2-o22 | 36 | 67 | ready — schedule delivered 2026-11-29 |
| VarTrace 1.2B components k0-o22, rest | 33 | 61 | 3/36 done; its chain was stalled, now unblocked |
| VarTrace spectral 520M, rest | 24 | 46 | unblocks when the re-run cell finishes today |
| VarTrace spectral 1.2B, grid + rest | 40 | 74 | behind the 520M decision |
| iGSM spectral 300M, grid | 16 | 16 | **ready** — Q04 passed 2026-11-29 |
| iGSM spectral 300M, rest | 24 | 24 | behind its own grid |
| TwoHop 300M + 520M | 48 | 92 | ready; needs runtime closure shipped |
| E1X4 adamw/muon 2× and 4× | 48 | 92 | ready; needs a host amendment |
| E1X4 spectral 4× | 24 | 46 | behind the spectral decisions |
| Role-wise iGSM | 16 | 31 | **blocked on compiling the data**, not on compute |
| **total** | **453** | **615** | |

iGSM 1.2B k0-o22 and k2-o22 are **done** — h100x finished them and they are in the paper.

## Capacity

| host | GPUs we may use | if it took all 615 GPU-h alone |
|---|---:|---|
| h100x | 8 | 3.2 days |
| OSU h200 | 4 (GPUs 4–7) | 6.4 days |
| OSU h100 | 4 | 6.4 days |
| A100 | 4 (GPUs 4–7) | 6.4 days — **currently all four busy** |

20 GPUs between them, of which **4 (the A100's) are already working** and the OSU h200 has one
cell running. The whole remainder is about **1.6 days of wall clock** if everything could run at
once, so the schedule is set by dependencies and by who holds which inputs, not by capacity.

---

## The split

The rule that decides most of it: **a block runs where its campaign is registered**, and a block
that has already started never moves. That is not bureaucracy — `run_e1.py:75` and
`worker_e1.py:62` both refuse a host whose name is not the registered one, and the guard exists so
that no table column mixes hardware within a block.

### h100x (8× H100) — the deepest queue, because it has the most GPUs and the fewest ties

1. **iGSM 130M, 144 cells** — already running. Finish first.
2. **VarTrace 1.2B k2-o22, 36 cells.** B01 is answered: `schedule_k0_s20261022.jsonl` is delivered
   and verified (`c55863573778453d…`, 16,207,514 bytes). This block has zero claims and zero worker
   statuses, so it is a clean zero start and may be registered on a new host — the one case where
   migration is allowed. Write the dated amendment first, as your own rules say.
3. **VarTrace spectral 1.2B, grid + rest, 40 cells** — once the 520M decision exists (below). The
   1.2B spectral work is the single largest remaining item and h100x is the only host that can
   absorb it without displacing something else.
4. **E1X4 adamw/muon 2× and 4×, 48 cells** — no spectral dependency. Needs the runtime closure,
   which is the next thing I owe you.

Why h100x gets the 1.2B work: it has 8 GPUs against everyone else's 4, and its measured 1.86 h/cell
at 1.2B is the best rate anyone has recorded on that scale.

### OSU h200 (4 GPUs) — the spectral critical path

1. **The VarTrace 520M spectral extension cell** — running now, started 2026-11-29 06:34.
   Everything in the spectral tree waits on it; see "What was fixed today".
2. **VarTrace spectral 520M, rest, 24 cells** — the chain picks this up by itself once the decision
   file appears. Three `e4f_wait_then_chain.sh` processes are already parked on it.
3. **VarTrace 1.2B k0-o22, remaining 33 cells** — this block is *already started* on OSU (3/36), so
   it stays on OSU. Do not move it.

OSU keeps the spectral path because the 520M grid, its extension and the selector all live there,
and because the three waiting chains are already wired to continue automatically.

### A100 (4 GPUs) — busy; do not add to it yet

**Measured 2026-11-29 19:40, not assumed: GPUs 4–7 are all in use**, three drivers and six workers,
and its VarTrace 300M spectral decision was written today at 16:38. It is working through
`vartrace/300m/spectral/k2-o22` (0/6) with the rest-chain queued behind it. An earlier draft of this
file called the A100 free and gave it the iGSM spectral grid; that was wrong.

Queue it only after the 300M spectral rest-chain finishes:

1. **iGSM spectral 300M grid, 16 cells.** Q04 passed on 2026-11-29: the E4CLR per-rate record
   reproduces all four known 130M rates, and h100x has confirmed it against the selector
   implementation as well as the written rule. Start at 300M, not 130M, which is done. The A100 is
   the right host because the VarTrace 300M spectral tooling and decision already live there.
2. **iGSM spectral 300M rest, 24 cells** — behind its own grid.
3. **TwoHop 300M + 520M, 48 cells** — the A100 already holds the BioFacts/TwoHop analysis tooling
   (`supp_analyze.py`) and the compiled data.

If the iGSM spectral grid should start sooner than that, it goes to OSU h100, which is idle.

### OSU h100 (4 GPUs) — currently the reserve

Its three chained jobs were all parked behind the same missing decision file. Once that clears they
resume on their own. Beyond them it is the natural place for **E1X4** if h100x is still on 1.2B, or
for whatever slips.

### Nobody — until a person does something

**Role-wise iGSM** needs the surface compiler extended with the hold-out rule and the compiled data
audited (no training row may contain a held-out pair; the `G2_heldout_pairs` rows must contain only
held-out pairs). That is a code task. No GPU should be reserved for it yet.

---

## What was fixed today, and what it unblocks

Three jobs on the OSU h100 had been waiting since **2026-11-24** for
`vartrace/520m/E4F_SPECTRAL_LR_DECISION.FINAL`, a file that could not be written. 12 GPUs across
two hosts sat idle for five days.

The cause was one cell of the spectral extension round,
`e4f-vt-520m-A-spectral_p05-lr3e-05-k0-o22`. It trained all 682 steps on 2026-11-25 but its
evaluation died in the evaluator's determinism guard —
`ValueError: Greedy generation changes with evaluation batch size` — leaving it with only
`step0030/COMPLETE.json` and no `S/<cell>/COMPLETE.json`, which is the file the selector reads.

**The 2026-11-28 "fix" made it worse, and that was mine.** The evaluation was re-run and the
`.FAILED` marker cleared, but the re-run was at **step 30**, not step 682 — the cell's own
`fix_note` says so in as many words — and its STATUS was set to `complete` regardless. After that
`cell_done()` saw a finished cell whose step-682 result did not exist, so no driver would ever pick
it up, and I reported the problem as solved. The marker should not have been cleared on a step-30
pass.

The cell has now been voided into `voided_20261129/` with a `WHY.md` and re-run whole on the h200.
It could not be fixed by repeating the evaluation alone: the retention policy had already deleted
`checkpoint-0682.pt`, `-best` and `-final`, and no weights for it survive anywhere on the host.

When it finishes, `e4f_select_spectral_lr.py` can write the decision, and **three chains resume by
themselves** — VarTrace spectral 520M rest, then 1.2B spectral rest, then the iGSM 130M chain
behind it.

## Also landed in the paper today

- **iGSM 1.2B now rests on three blocks** (k0-o21 + h100x's k0-o22 and k2-o22). The $+5.3$
  Muon-source slope that the appendix flagged as "the only positive value in either table" is gone:
  with three blocks it is $+1.7$ and *all* lies below *none* from both sources.
- **OSU's iGSM 1.2B k2-o21 is 36/36, not 29/36.** The 29 was stale. This answers the open half of
  B02.
- **VarTrace 300M is now four blocks, not three** — k2-o21 completed on the A100 and was rescored;
  135 previously present cells came back bit-identical and 9 were added. Slope $-6.9 \to -6.8$ from
  the AdamW source, $-14.4 \to -16.0$ from the Muon source.
- **BioFacts 300M and 520M entered the main text.** The analyses were already on the A100 with full
  bootstrap intervals; the table generator had `for size in ("130m", "1.2b")` hard-coded. The
  AdamW-source tail effect is now significant at **three** consecutive scales and grows with scale,
  where before only 1.2B was significant.

`tab:vtcomp` and `tab:igsmcomp` have no dashes above 130M. The paper compiles clean.

## Open, in priority order

1. **Runtime closure for TwoHop, E1X4 and role-wise** — the three design JSONs are in
   `designs_4scale/`; the compiled data, audits and model revisions are not here. This is now the
   largest thing blocking new work, ahead of any compute.
2. **E4S/E4CLR campaign JSONs** beyond the decision record, if h100x wants them.
3. **Role-wise data compilation** — a code task, unassigned.
