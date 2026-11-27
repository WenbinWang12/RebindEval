# 04 — The 520M spectral failure that stalls five chains

**Not work for the new host. A decision for the user.** Listed here so it is not forgotten, and so
whoever reads this folder understands why several OSU chains look stuck.

## What happened

On 2026-11-25 at 21:13 EST the chain `h200_520m_vartrace_spectral_select` stopped:

```
vartrace/520m/spectral_lr_x1/k0-o22  FAILED
  e4f-vt-520m-A-spectral_p1-lr3e-05-k0-o22    complete
  e4f-vt-520m-A-spectral_p05-lr3e-05-k0-o22   training complete, evaluation failed at step 30
```

That is one extension round of the spectral learning-rate grid. The marker
`chain_h200_520m_vartrace_spectral_select.FAILED` is still on the storage as of 2026-11-27, and a
`.FAILED` stops everything waiting behind it:

```
chain_h200_520m_vartrace_spectral_rest    waiting for E4F_SPECTRAL_LR_DECISION.FINAL
chain_h100_520m_vartrace_spectral_rest    waiting for the same decision
chain_h100_1p2b_vartrace_spectral_rest    waiting for the same decision
chain_h200_130m_igsm                      waiting for 1p2b_vartrace_spectral_rest.DONE
chain_h100_130m_igsm                      waiting for 1p2b_vartrace_spectral_rest.DONE
```

Five chains, including both iGSM 130M chains, which have nothing to do with VarTrace 520M spectral
arms and are behind it only through a chain-ordering accident.

## What was established about the failure

The failing cell was rerun and the result was **environment-dependent, not deterministic and not
transient**: four scratch reruns passed, two worker attempts failed. That was established on
2026-11-26 after two wrong diagnoses — it was first called deterministic, then transient, and both
were corrected from the evidence. Whatever is wrong is in the worker's environment at that grid
point, not in the cell's configuration.

## The three options put to the user, and the recommendation

1. **Declare the grid point unscorable and fall back to lr 1e-4** — the recommendation. The grid
   exists to choose a rate; one point that cannot be scored does not have to be scored if the
   remaining points decide the case. Costs nothing, loses one grid point from the record, and must be
   written into an amendment saying exactly that.
2. **Score only the final step** for that cell. Cheaper than a rerun but changes the estimator for
   one point of one grid, which is the kind of silent inconsistency that is hard to explain later.
3. **Revisit the guard's strictness.** The evaluation failed a guard; if the guard is too strict the
   right fix is upstream. The most principled option and the slowest.

**This has been waiting since 2026-11-25.** It costs no GPU time to decide and it is currently the
largest blocked-work item in the campaign. It does not block tasks 1 and 2 of this folder.

## What not to do

Do not clear the `.FAILED` marker to get the queue moving. The marker is the record that a registered
cell did not produce a result; removing it without a decision loses that fact and lets the chain
behind it run as though the grid were complete.
