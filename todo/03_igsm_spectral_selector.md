# 03 — Teach the spectral learning-rate selector about iGSM

**A code task. No GPU until the grid runs; then 16 cells per scale.**
Do this only when tasks 1 and 2 have the GPUs they need. It is written up now because it is the
single reason a whole family of experiments is empty, and because it is the kind of work that suits
an agent with the repo in front of it.

## The gap, exactly

> **Corrected 2026-11-28, after H100X challenged it.** This file originally said the iGSM half of
> Table `tab:vtspec` was "all dashes at every scale". **That was wrong**, and the correction changes
> where the work should start. `DESIGN_E4F.json` records
> `spectral_arms.reused = "igsm/130m (E4S, six blocks)"`, and the results are in the paper already:
> the iGSM 130M column reads Muon 38.8, p=0 38.7, p=0.5 41.5, p=1 51.8, AdamW 47.8 from the AdamW
> source, and 45.5 / 42.9 / 51.6 / 58.5 / 52.6 from the Muon source, computed over **six** E4S
> blocks (o21, o22, o23 × k0, k2) in `figs/data/e4s_E4S_RESULTS.json`. H100X was right to refuse the
> premise rather than act on it.
>
> What is actually empty is iGSM **300M, 520M and 1.2B**. Start at 300M, not 130M — 130M is done.

The iGSM half of Table `tab:vtspec` is empty **above 130M**. Not because the runs are
expensive or queued behind something — because two gates in the tooling make them impossible to
register:

```
e4f_select_spectral_lr.py:79   ap.add_argument("--task", choices=("vartrace",), required=True)
prepare_e4f_campaign.py:139    assert (rotation, seed) == (0, 20261022), "the learning-rate grid runs on block k0-o22"
prepare_e4f_campaign.py:157    decision = read(args.decision)["decision"] if (rotation, seed) != (0, 20261022) else None
```

So: the LR grid may only run on block k0-o22, and `--stage spectral` on any other block demands a
decision file. No iGSM spectral LR grid has ever been registered, so no
`E4F_SPECTRAL_LR_DECISION.json` exists for iGSM, so no iGSM spectral arm except `p=0` can be
registered anywhere. And `p=0` alone would split a block's spectral stage across host classes, which
the design forbids.

`DESIGN_E4F.json` wants these runs: `spectral_arms` specifies p = 0, 0.5, 1 on all hidden matrices,
and `predictions.c_spectral` states "G2 at matched fit rises with p (p1 >= p05 >= p0, and
p1 − Muon > 0)" — a prediction the paper currently tests on VarTrace only.

## What has to be written

`e4f_select_spectral_lr.py` implements, for VarTrace, the rule registered in the design:

> per source and arm, compare the grid points of block k0-o22 on panel S. Score = mean of the namex
> and bothx unit-macro accuracy at the final step, read from `<campaign>/S/<cell>/COMPLETE.json`; a
> point is eligible only if the final G1 family-macro accuracy over the families of the two most
> frequent levels is at least 90%; ties go to the smaller learning rate; if the best eligible point
> is at an end of the tested grid, one more half-decade is added on that side and the rule is applied
> again, at most three extensions. If no point is eligible the case is unresolved and its arm is not
> run on the other blocks.

It does this by importing `read()`, `neighbour()` and `g1_macro()` **unchanged** from
`select_lr_vt.py` in the VarTrace E4F code directory, keying cases `source/arm`.

The iGSM version needs the same rule expressed over iGSM's own selection panel. **That panel is the
part to get right, and it is not something to guess at.** Before writing a line:

1. Read `selection_panel` in the iGSM template campaign
   (`reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json`, and the 130M and 300M ones) and see
   what panel the iGSM scale study actually scored on, and under what key it lands in
   `COMPLETE.json`. VarTrace's `S` panel with its `namex`/`bothx` units may have no iGSM counterpart.
2. Read the iGSM scale study's own learning-rate selection — the `decision/` directory beside each
   template — and see what rule it used. **The right iGSM rule is almost certainly the one that study
   already used**, not a translation of the VarTrace rule. Reuse beats invention here, and it keeps
   the E4F selection consistent with the main experiment's.
3. Only then extend `--task` to accept `igsm`, with the iGSM branch importing its rule from the iGSM
   code directory the way the VarTrace branch imports `select_lr_vt.py`.

Keep the output schema identical: `decision[<source>/<arm>]` with `final` and `best_lr`, because
`prepare_e4f_campaign.py` reads exactly those two fields and nothing else needs to change there.

## Do not change the block assertion

`prepare_e4f_campaign.py:139` pinning the grid to k0-o22 is not a bug. The design says the grid runs
on one block and the selected rates are then used on the others. Leave it.

## Then the grid

Once the selector accepts `--task igsm`, the sequence per scale is the same as VarTrace's, driven by
`e4f_spectral_followup.sh`: register `spectral_lr` on k0-o22 (2 arms × 2 sources × 4 rates = 16
cells), run the selection, run any extension rounds it asks for, write
`E4F_SPECTRAL_LR_DECISION.FINAL`, then run `--stage spectral` on the remaining blocks (6 cells a
block: p0, p05, p1 × 2 sources).

**Start at 300M**, the smallest scale that is actually empty. Its component arms are finished on the
A100, so the grid has somewhere to sit, and the result there tells you whether the rule behaves
before 1.2B hours go into it.

**Before registering anything, reproduce the 130M decision as a test of the selector.** The E4S
130M runs exist with their learning rates already chosen, so running the new selector against that
grid and checking it returns the rates E4S used is a free correctness check on a known answer.
If it disagrees, the selector is wrong and nothing further should be registered.

The design's own note still applies: it left open "whether the exact-SVD spectral arms are
affordable at 520M and 1.2B: the cost per run is measured in the 130M and 300M runs and reported to
the user before the larger scales are registered." Measure and report before going large.

## Acceptance

- `e4f_select_spectral_lr.py --task igsm` runs on a registered iGSM grid campaign and writes a
  decision file with the same schema the VarTrace path produces;
- its self-tests still pass for VarTrace — the file has assertions at lines 59–71 covering final,
  extend-low, unresolved-edge, unresolved-no-eligible-point, tie-goes-to-smaller, and
  ineligible-best-is-skipped. **Add the iGSM equivalents.** A selection rule with no tests is how a
  wrong learning rate gets into forty runs;
- **the selector reproduces the E4S 130M decision** when run against that existing grid — the
  cheapest possible check, against an answer that is already known;
- the 300M iGSM grid completes and its decision is `final` for at least some cases, with the
  per-case status reported;
- the cost per run at 130M and 300M is measured and reported to the user **before** 520M or 1.2B
  spectral arms are registered.

## If the panel question has no clean answer

Say so and stop. An iGSM selection rule invented here, differing from the one the iGSM scale study
used, would make the iGSM spectral arms incomparable with everything else in the paper — which is
worse than leaving the table empty. Report what you found in the template and the decision
directories, and let the user choose.
