# 04 — The 520M spectral failure that stalls five chains

**Not work for the new host.** Listed here so it is not forgotten, and so whoever reads this folder
understands why several OSU chains look stuck.

> **Corrected 2026-11-27.** Earlier versions of this file recommended "declare the grid point
> unscorable and fall back to lr 1e-4". That recommendation was wrong, and the reason it was wrong
> is instructive — see "Why falling back to 1e-4 is not the answer" below. The right move is to
> re-run the cell, and it is cheap.

## What happened

On 2026-11-25 at 21:13 EST the chain `h200_520m_vartrace_spectral_select` stopped:

```
vartrace/520m/spectral_lr_x1/k0-o22  FAILED
  e4f-vt-520m-A-spectral_p1-lr3e-05-k0-o22    complete
  e4f-vt-520m-A-spectral_p05-lr3e-05-k0-o22   training complete, evaluation failed at step 30
```

The error was the evaluator's own determinism guard:

```
ValueError: Greedy generation changes with evaluation batch size
```

`vt_eval.py` generates the first four probe rows at batch size 1, generates the whole panel at the
production batch size of 64, and refuses to score the step if the two disagree. It exists so that a
reported number can never depend on the evaluation batch size. **It did its job.**

## What is actually wrong

Not the cell, and not its configuration. Measured on 2026-11-26:

- Re-running the same evaluator on the same weights into a scratch directory **passes, 4 times out
  of 4**.
- Across the whole E4F tree there are **1539 passing batch checks and this one failure** — about one
  evaluation in 1540.
- The evaluator runs fp32 with tf32 explicitly disabled, so the likely source is kernel selection:
  cuBLAS can pick a different algorithm under memory pressure or concurrent load, changing the
  reduction order by roughly one part in 1e7. On a near-tie between the top two logits that is
  enough to flip the argmax. **The GPU the failing worker used was heavily shared at the time.**
- A separate fp32 check with left padding found all four rows identical, with a smallest top-two
  logit gap of **3.75e-3** — a borderline token, not a broken cell.

So the failure is a rare, load-dependent tie-break flip. It is not deterministic (the first reading,
which was wrong) and not simply transient either (the second reading, also wrong): it is
**environment-dependent**, and two worker attempts hit it while four scratch runs did not.

## Where this cell sits in the selection rule — the part that matters

This is what makes the fallback wrong, so it is worth being exact.

For VarTrace 520M, A source, the selected Muon learning rate is **1e-3** (`DESIGN_E4F.json`). The
grid is that rate × {1/10, 1/3, 1, 3}, snapped to the {1,3}×10^k grid:

```
1e-4    3e-4    1e-3    3e-3        <- the original grid; 1e-4 is the LOW EDGE
3e-5                                 <- the failing cell: the low-side extension of 1e-4
```

`neighbour(1e-4, "low")` returns `3e-5` (`select_lr_vt.py:21`), which confirms it: the extension
round `spectral_lr_x1` exists **because the best eligible point of the original grid was 1e-4, at
the edge**.

## Why falling back to 1e-4 is not the answer

The extension exists precisely because the rule **does not trust a best-at-edge**. If 1e-4 wins
among {1e-4, 3e-4, 1e-3, 3e-3}, the optimum has not been bracketed: 3e-5 might be better, and 1e-5
better still. The rule wants to see the score turn around before it accepts a point.

"Fall back to 1e-4" therefore means taking the value the rule itself flagged as unverified and
declaring it final. It overrides the rule's judgment with an assumption.

The rule already has a designed answer for "this could not be resolved":

```python
status = "unresolved_edge_after_last_extension"   # final: False
```

and its documented consequence is that the arm **is not run on the other blocks**. That is the
in-system outcome, and it needs no invention.

## What to do instead

**Re-run the failed evaluation on an uncontended GPU.** It passes about 1539 times in 1540, and it
passed 4 of 4 in scratch. One evaluation of one cell at one step is minutes of GPU time. Then the
selector runs on real numbers and the *rule* decides — which is the whole point of having written
the rule down before the data existed.

Concretely:

1. Wait until our GPUs on h200 are not contended (the amendment notes GPU 6 was heavily shared when
   it failed), or run it on a quiet host of the same class.
2. Re-run the evaluation for `e4f-vt-520m-A-spectral_p05-lr3e-05-k0-o22` at step 30, into the
   registered location this time.
3. If it passes, remove the `.FAILED` marker **because the condition that produced it is gone**, and
   let `e4f_spectral_followup.sh` continue: selection → any further extension → `…DECISION.FINAL`.
4. If it fails again on a quiet GPU, that is new information and changes the diagnosis — report it
   rather than working around it.

Only if the cell cannot be scored after that does a decision arise, and then the honest options are
the rule's own `unresolved` outcome, or a deliberate, amended departure from the rule — not a quiet
fallback.

## What not to do

**Do not clear the `.FAILED` marker to get the queue moving.** The marker records that a registered
cell produced no result. Removing it without a result lets the chain behind it run as though the
grid were complete, and the decision file would then be written from a grid with a hole in it.

Clearing it *after* a successful re-run is a different act, and is the normal path.

## What it is blocking

```
chain_h200_520m_vartrace_spectral_rest    waiting for E4F_SPECTRAL_LR_DECISION.FINAL
chain_h100_520m_vartrace_spectral_rest    waiting for the same decision
chain_h100_1p2b_vartrace_spectral_rest    waiting for the same decision
chain_h200_130m_igsm                      waiting for 1p2b_vartrace_spectral_rest.DONE
chain_h100_130m_igsm                      waiting for 1p2b_vartrace_spectral_rest.DONE
```

Five chains, including both iGSM 130M chains, which have nothing to do with VarTrace 520M spectral
arms and sit behind it only through a chain-ordering accident that is already documented and
partly repaired (`AMENDMENT_E4F_QUEUE_20261126.md`).

This does not block tasks 01 and 02 of this folder.
