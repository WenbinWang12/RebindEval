# Amendment: role-wise iGSM hold-out rule, re-registered (2026-12-02)

Amends `designs_4scale/DESIGN_ROLEWISE_4SCALE.json`. **Registered before any row is compiled and
before any model is trained**, as the design requires of this choice.

## Why the original rule is replaced

Feasibility, and only feasibility. The registered rule cannot be applied to four of the sixteen
families; see `ROLEWISE_BLOCKER_20261202.md` for the full derivation. In short: the design counts
admissible assignments as derangements of $n!$, which is correct as combinatorics, but many
permutations render identical text, so the compiler deduplicates assignments by effective mapping
signature and a layer can carry far fewer than $n!$ usable permutations. Where a layer carries only
one, every assignment uses it, so nothing can differ from $h$ there and the rule is impossible
however $h$ is chosen.

No model result played any part in this. Nothing has been trained.

## The replacement rule

> Per family, hold out role-name pairs in the subset $S$ of layers that **maximizes the number of
> names held out**, subject to at least one admissible training assignment existing. Ties are
> broken in hash order. The held-out assignment $h$ is the first effective assignment, in hash
> order, that admits training; among those, one supporting the full contrast is preferred.

Everything else is unchanged from the design: $H$ is the pairs of $h$ in the layers of $S$; no
training assignment may contain a pair of $H$; up to 8 training assignments are drawn hash-balanced,
leaving one admissible assignment out where the family allows it; `G2_heldout_pairs` is $h$;
`G2_trained_pairs` is an admissible non-training assignment all of whose pairs occur in training.
$h$, $S$ and the draw are fixed by hashes of the family identity and the salt `rolewise-v1` alone.

### This preserves the original rule wherever the original rule works

The rule is stated once, not as a special case, and it subsumes the original: when holding out
*every* layer is feasible, that subset holds out the most names, so $S$ is all layers and the family
is compiled exactly as originally registered. **Twelve of the sixteen families are in this case**,
and the audit checks it explicitly — `no original-rule family was relaxed` is a hard failure.

Only the four infeasible families relax, and they relax no further than their structure forces.

## What this yields

```
trainable            : 16 of 16      (was 12 under the original rule, 4 impossible)
full contrast        : 10 of 16      <- primary reading; the design assumed 10
relaxed families     :  4            q0_f1, q0_f2, q2_f2, q3_f2
original-rule subset :  7            registered below as a secondary analysis
```

Per family, with the share of role-name pairs that a Rebind problem actually moves:

| family | layers | held out | train | moved | full contrast | |
|---|---|---|---:|---:|---|---|
| q0_f0 | [2,3] | [0,1] | 1 | 100% | no | original rule |
| q0_f1 | [3,3,3,3] | [1,2,3] | 8 | 75% | yes | **relaxed** |
| q0_f2 | [4,4] | [1] | 8 | 50% | yes | **relaxed** |
| q0_f3 | [4,4,4] | [0,1,2] | 8 | 100% | yes | original rule |
| q1_f0 | [2,2] | [0,1] | 1 | 100% | no | original rule |
| q1_f1 | [3,3,3] | [0,1,2] | 7 | 100% | yes | original rule |
| q1_f2 | [3,4] | [0,1] | 8 | 100% | yes | original rule |
| q1_f3 | [2,2,2,2] | [0,1,2,3] | 1 | 100% | no | original rule |
| q2_f0 | [2,4] | [0,1] | 8 | 100% | yes | original rule |
| q2_f1 | [3,3,3] | [0,1,2] | 7 | 100% | yes | original rule |
| q2_f2 | [2,2,4] | [1,2] | 8 | 75% | yes | **relaxed** |
| q2_f3 | [2,2] | [0,1] | 1 | 100% | no | original rule |
| q3_f0 | [4,4] | [0,1] | 8 | 100% | yes | original rule |
| q3_f1 | [2,2,2] | [0,1,2] | 1 | 100% | no | original rule |
| q3_f2 | [2,2,2,2] | [1,2,3] | 1 | 75% | no | **relaxed** |
| q3_f3 | [3,3,3] | [0,1,2] | 7 | 100% | yes | original rule |

Plan `rolewise_name_plan.json`, sha256 `7f00619ca3bb759890b76b5c146e6c674a5f909628aba65dcb138c74c3271b13`.
Built and audited by `todo/runtime/rolewise_build_plan.py`; the audit passed with no problems.

## Registered analyses

**Primary.** The contrast $D = \text{G2\_trained\_pairs} - \text{G2\_heldout\_pairs}$ per optimizer,
and $D(\text{Muon}) - D(\text{AdamW})$, over the 10 families that support the full contrast. 95%
two-way cluster bootstrap over families and blocks, 2000 draws, seed 20261121, as the design states.

**Secondary, registered here in advance.** The same quantities over the 7 families that are feasible
under the *original* rule with the full contrast: q0_f3, q1_f1, q1_f2, q2_f0, q2_f1, q3_f0, q3_f3.
These are compiled identically either way, so this subset is exactly the result the unrelaxed rule
would have produced. Both readings are reported; neither is chosen after the fact.

**Dilution.** The compiler carries `moved_fraction` on every Rebind row — the share of that
problem's role-name pairs that are unseen. It is 1.0 in the twelve unrelaxed families and 0.50 to
0.75 in the four relaxed ones, so a relaxed family's effect is diluted in proportion. The paper
reports the distribution alongside the contrast, and tests whether the deficit grows with the
fraction, which is a stronger statement than a single mean.

## The power question is open, and stated in advance

iGSM readings scatter by about 10 points between repeated runs (`muon-training-not-reproducible`),
so a contrast over 10 families may still have an interval covering zero. Two things work in its
favour and are worth recording before the fact: the contrast $D$ is **paired within a checkpoint**
— both panels are scored on the same model, so the run-to-run scatter that dominates a single
absolute reading largely cancels — and the 130M tranche has 6 blocks rather than 4.

Against it: $D(\text{Muon}) - D(\text{AdamW})$ does cross checkpoints and reintroduces that scatter.
If the 130M intervals cover zero, that is the result, and it will be reported as such rather than
pursued at larger scale.

## The runtime is derived, not modified

The frozen E1s contract binds the protocol string `RR-surface-v4-E1` to the audited RR-surface-v3 SC
training rows. The role-wise rows are compiled afresh — that is the whole point of the arm — so they
cannot honestly carry that string, and the frozen runtime refuses them. Rather than mislabel the
data, the runtime is **derived**:

```
scripts/rr_rolewise_20261202/   <- from scripts/rr_surface_v4_e1s_20261021
  surface_contract.py       PROTOCOL "RR-surface-v4-E1" -> "RR-rolewise-v1"
  surface_eval_e1.py        the same identity, hard-coded a second time, in step
  test_surface_trainer_v4.py  the regex asserting that message, in step
  train_surface.py, run_e1.py, worker_e1.py, surface_symbols.py, reuse/*  byte-identical
```

Nothing but the protocol identity string differs. The trainer, the launcher, the worker and every
scoring path in the evaluator are the code that ran the main experiment.

This is the same move by which `rr_surface_v4_e1s_20261021` was itself derived from
`rr_surface_v4_e1_20261021` by changing its level set, and it is recorded the same way, in
`RUNTIME_PROVENANCE.json` with source and derived sha256 for every file the trainer self-verifies.
Every check the contract performs still runs unchanged: level set 10240/512/128/32, global batch 64,
train and dev sha binding, schedule registration and sha, horizon equal to steps x 64, the 1/2/4-step
smoke allowance, per-family exposure quotas, nested tail subsets, and each parent's variant rotation.
The evaluator is not touched, so the role-wise panels are scored by exactly the code that scored the
main experiment.

## Execution

Unchanged from the design: 130M on OSU h100/h200, the other scales on A100, idle GPUs only, the
iGSM one-pass learning rates of each scale and source, not re-selected. 130M is 24 cells over 6
blocks; the A100 is currently occupied by the external-benchmark panel 2.

---

## Addendum, 2026-12-03: the sensitivity of the registered bootstrap

Added before the campaign was read. It changes no registered choice; it records what the
registered estimator can and cannot detect, so that the agreed wording for "the interval covers
zero" is applied with the right strength.

The registered bootstrap resamples families and blocks independently and averages over the cross
product, so cell (family, block) carries weight `w_f * w_b`. Where a quantity's family and block
effects cancel, that double-counts the cell noise that remains. **The primary reading is exactly
such a quantity**: `D` is differenced inside one checkpoint, so family and block levels cancel out
of `D(Muon) - D(AdamW)`.

Measured over 500 synthetic campaigns at this campaign's shape — 10 families, 6 blocks, a true gap
of zero, 8-point per-panel scatter:

| | |
|---|---|
| true sampling SE | 1.44 pts (true 95% half-width 2.82) |
| mean bootstrap 95% half-width | 4.53 pts — **1.61× too wide** |
| coverage of the true value | 99.2% (nominal 95%) |
| false-positive rate | **0.8%** (nominal 5%) |

Simulated power at that shape: ~18% at a 3-point gap, 56% at 5, 98% at 8.

**What follows from it.**

1. The estimator is **not** changed. It is the one registered in advance, it is the one
   `rolewise_dose_response.py` already uses, and replacing it after seeing data is precisely what
   registration exists to prevent. The error is in the safe direction: this interval will not
   manufacture an effect.
2. A covered interval therefore means *no effect of the detectable size was found*. It is not
   evidence that a smaller effect is absent, and the agreed "null" wording for Section 3.2 should
   not be strengthened beyond that.
3. So `rolewise_primary.py` prints the sensitivity next to the interval — the SE and the gap
   detectable at 80% power, both derived from the bootstrap width actually obtained, which absorbs
   whatever conservatism the real variance structure turns out to have.
4. The conservatism is weaker for each optimizer's own `D`, where family and block effects are
   genuine and resampling them is appropriate. It bites hardest on the interaction.

If the primary interval covers zero and the detectable gap proves large relative to any effect
worth claiming, the honest report is that **this design could not resolve the question at 130M**,
and the fix is more blocks rather than a different estimator.

---

## Result, 2026-12-03: read as registered, and a floor that makes the null uninformative

The campaign completed 24/24 and was read with `rolewise_primary.py` and
`rolewise_dose_response.py` exactly as registered. All four intervals cover zero (source A
-1.46 and -6.55; source M +1.15 and -7.59 points). Each optimizer's own D is large and excludes
zero.

That null should not be read as "no optimizer difference in rebinding", because
`G2_heldout_pairs` is at **exactly 0.0% for both optimizers in 8 of 10 families (source A) and 7
of 10 (source M)**. Where heldout is zero for both, the interaction reduces algebraically to
`trained_M - trained_A`, the general-ability gap the difference-in-differences exists to remove;
across the floored families the mean interaction and the mean trained-pair gap are identical to
machine precision.

So the registered estimand is **not identified** in most of this campaign. The null means "not
measurable here", not "no effect". This registration did not fix a floor criterion in advance,
which is the oversight; the full reading, including the per-family breakdown and the extra
floor confound in the dose-response, is in `ROLEWISE_READING_20261203.md`.

No family subset is being swapped in after the fact. Any restricted analysis needs its floor
criterion registered first, independently of the optimizer comparison.
