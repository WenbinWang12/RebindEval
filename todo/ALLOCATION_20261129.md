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
4. ~~E1X4~~ — **reassigned to the OSU h100** on 2026-11-29, which already holds the E1X4 tooling
   and compiled data. See that section.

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

### OSU h100 (4 GPUs) — **E1X4, 48 cells**

Assigned by the operator on 2026-11-29, and it is the right host for a reason beyond having free
GPUs: **E1X4 already ran here.** `RR_SURFACE_V4_E1X4_20261027` is on this machine, with
`scripts/rr_surface_v4_e1x4_20261027/` (`prepare_e1x4_campaign.py`, `compile_e1x4.py`,
`audit_e1x4.py`, `gate_e1x4.py`, `run_e1x4_chain.sh`) and the compiled data
`data/rr_surface_v4_E1x4` and `data/rr_surface_v4_E1long`. Nothing has to be ported.

**Scope: the 48 adamw/muon cells at 2× and 4×.** Per scale, 8 at 2× and 8 at 4×, over 300M, 520M
and 1.2B — 2 sources × 2 blocks (k0, k2 of order seed 20261022) × 2 arms. The 24 spectral 4× cells
are *not* in scope: they wait on the spectral decisions, which are the thing currently stuck.
About 92 GPU-hours, so roughly a day on four GPUs.

**The 1× arms are never retrained.** `DESIGN_E1X4_4SCALE.json` `cells.reused_not_rerun` reuses the
main-experiment cells of the same blocks: k0-o22 the selected-LR grid cell, k2-o22 the E1 cell.
Learning rates are the one-pass selected values, not retuned for the longer horizon.

**What was missing and has been fixed.** `prepare_e1x4_campaign.py` does not hard-code a scale — it
copies the frozen 682-step cell of the same (source, arm) and changes only the schedule, steps,
evaluation steps, rotation, id, unit and run directory. So it needs the 1× template campaign at
each scale. OSU had only 1.2B (`RR_SURFACE_V5_SCALE_20261024/1.2b/e1`, a site copy from 11-25);
300M and 520M lived on the A100. Both have now been copied over and verified — 12 cells each in
`e1`, 16 in `lr`, protocol `RR-surface-v5-SCALE`, sizes `300m` and `520m` — and sit at
`reports/RR_SURFACE_V5_SCALE_20261024/{300m,520m}_{e1,lr}_CAMPAIGN.json`.

**Before the first run, two things.**

1. `DESIGN_E1X4_4SCALE.json` records `execution.host_class: "a100 for 300m, 520m and 1.2b"`. Moving
   it to the OSU h100 is a host change, so it needs a **dated amendment written before the run**,
   the project's standing rule. These are zero-start blocks with no claims, which is the case where
   migration is allowed.
2. **Disk.** The NFS root is at **97% (353 GB free)** and `/local/scratch` at **97% (50 GB free)**.
   A 1.2B cell writes three ~7.4 GB checkpoints, so 48 cells cannot be held at once. Use
   `/dev/shm` for run directories, which has **586 GB free**, exactly as the E4F campaigns on this
   host already do (`RUNS=/dev/shm/wang.21020/rr_e4f`), and keep the retention daemon running so
   checkpoints are removed once the spectra exist. `run_e1_lowdisk.py` is in the e1x4 tool
   directory for this.

Its three parked chains resume by themselves once the spectral decision is written, and they will
compete for the same four GPUs. Start E1X4 at 300M, the cheapest scale, so that the first cells
finish before that happens.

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

**The re-run failed the same way — and the diagnosis that followed was wrong, twice over.** It
trained all 682 steps again and its evaluation again raised
`ValueError: Greedy generation changes with evaluation batch size` (`vt_eval.py:257`). That guard
generates the first four S-panel items at batch size 1 and again inside the production batch and
refuses the result if the greedy token ids differ.

I concluded it was a property of the model, reproducible, and that retrying could not help. **That
was wrong, and the operator's question is what caught it.** I never checked what else was on the
card during either failure. Both times there was other work: on 2026-11-25 the campaign ran two
cells at once, and on 2026-11-29 the H200 was carrying four processes from another project
(`rlvr`: `e2e_decode2.py`, `train_step_ce.py`) with **GPU 4 — the card this cell used — holding
33 GB**. Contention was never ruled out. The one datum that looked like evidence against it, the
2026-11-28 pass on an idle GPU, was at **step 30**, a different model state, so it said nothing
about step 682.

**The decisive test: re-evaluate alone on a card with nothing on it.** No retraining was needed —
`checkpoint-0682.pt` from the 2026-11-25 run was still on `/dev/shm`. Result:

```
{"status": "pass", "step": 682, "seconds": 167}
step0682 COMPLETE.json : yes
S panel result         : yes
```

It passed first time. **It was GPU contention.**

The selector then converged with no extension needed:

```
{"extend": {}, "unresolved": [], "complete": true, "extension_rounds_used": 1}
  A/spectral_p05  best_lr = 1e-4      A/spectral_p1  best_lr = 1e-4
  M/spectral_p05  best_lr = 3e-5      M/spectral_p1  best_lr = 3e-5
```

**One more obstacle, and it was the same mistake in miniature.** `e4f_spectral_followup.sh`, run
to write the marker, does not look at artefacts — it re-runs any cell whose STATUS is not
`complete`. The cell's STATUS still said `failed` from the contended attempt, so the followup
re-ran it on a busy card and failed a fourth time, while the passing step-682 and S-panel results
sat on disk untouched.

The fix was to make STATUS agree with the artefacts, not to re-run anything: both files exist and
both say `pass`, the evaluation is for step 682, and the training is the original 2026-11-25 run.
STATUS was set to `complete` with the failed attempts kept in `previous_attempts` and a note
recording exactly this. **That is not what happened on 2026-11-28** — then, a step-30 pass was used
to mark the cell complete while no step-682 artefact existed at all. Here the artefact is the one
the selector reads.

The followup then ran clean:

```
selection final after 1 extension round(s): A/spectral_p05 final 1e-4; A/spectral_p1 final 1e-4;
                                            M/spectral_p05 final 3e-5; M/spectral_p1 final 3e-5
E4F_SPECTRAL_LR_DECISION.FINAL  written
chain_h200_520m_vartrace_spectral_select.DONE  written
```

**The three parked chains have resumed.** The h200 is running `e4f_chain.sh` on the 520M spectral
rest, and the h100 still holds its waiting jobs for the 1.2B spectral rest and the iGSM 130M chain
behind it. The three options an earlier draft of this file offered are moot: nothing needed to be
declared unresolved, retrained at another rate, or changed in the evaluator. It needed a clean
card and a STATUS that matched the evidence.

**Operating rule, from the operator, 2026-11-29: on the OSU h200 use only GPUs 4–7. If they are
busy, queue and wait — do not use 0–3.** They belong to another project. `run_e1.py` already works
this way: it reads `memory.used`, claims only cards that are free and only when
`min_free_to_claim` is met. (The one-off evaluation above used GPU 0 before this rule was given;
it was a 167-second read-only job and the card was released immediately.)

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
