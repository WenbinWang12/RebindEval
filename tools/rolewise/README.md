# Role-wise iGSM: the hold-out rule, the compiler extension and the audit

`DESIGN_ROLEWISE_4SCALE.json` requires two things before any GPU runs:

```
execution.steps_before_any_run
  1. compile the role-wise data with the iGSM surface compiler extended by the hold-out rule
  2. audit: no training row contains a pair of H; G2_trained_pairs rows contain only trained
     pairs and are no training assignment where the family allows it; G2_heldout_pairs rows
     contain only pairs of H; every gold solution passes the official check
```

This directory is step 1's rule and selection logic, and step 2 in full. Written 2026-11-30;
nothing has been compiled or trained with it yet.

## Why it is three files and not one

An error here would not show up during training. The data would compile, the runs would converge,
and the experiment would simply measure the wrong thing — so the only protection is a check that
cannot fail in the same way as the thing it checks.

| file | what it is |
|---|---|
| `rolewise_rule.py` | the rule alone: what the held-out pairs are, which assignments may be trained. No dependency on the compiler or the audit. |
| `compile_rolewise.py` | applies the rule to the assignments the surface construction offers, and splits them into train / `G2_trained_pairs` / `G2_heldout_pairs`. |
| `audit_rolewise.py` | reads the compiled rows and **re-derives the rule itself**, then checks the data against it. It never asks the compiler what it meant to do. |
| `test_rolewise.py` | 24 checks, most of which build deliberately wrong data and require the audit to reject it. |

The one thing the two sides share is `rolewise_rule.py`. If that is wrong they are wrong together,
which is why it is short, has no imports from the rest, and is checked independently against the
family counts the design states (see below).

## The rule

A role-name pair is a triple `(layer, role, name)`. An assignment is `layer_permutations`, where
`perm[layer][role] = name`, so an assignment is just the set of its triples.

* **H**, the held-out pairs, is the set of pairs of one permutation per layer, fixed by a hash of
  `(family, layer, "rolewise-v1")` — **and nothing else**. Not by any model result, not by
  anything measured. That is what makes the contrast meaningful: the held-out pairs cannot have
  been chosen after seeing which ones a model finds hard.
* **Training** uses assignments that share no pair with H.
* **`G2_heldout_pairs`** is the assignment h itself: every pair held out, every name still trained.
* **`G2_trained_pairs`** is an assignment that is *not* trained but whose every pair *is*.

## The condition that is easy to get wrong

"Where the family allows it" is **not** "the family has more than one admissible assignment".

The design states that the `[2,3]` family has *two admissible assignments that share no pair*.
Hold either one out and the other cannot cover it, so there is no new joint assignment of trained
pairs and the panel must reuse a training assignment. The real condition is:

> some admissible assignment's pairs are all covered by the others

The compiler and the audit disagreed on exactly this when first written — the audit used the
count, the compiler used the covering condition. The compiler was right. `test_rolewise.py` now
pins it (`test_two_assignments_sharing_no_pair`, `test_compiler_and_audit_agree`).

## The rule reproduces the design's own family counts

The design says six of the sixteen families cannot support the full contrast: the five whose
layers all have two names, plus `[2,3]`. Deriving this from the rule alone:

```
layers        admissible  supports full contrast
[2, 2]                 1  no
[2, 2, 2]              1  no
[2, 2, 2, 2]           1  no
[2, 3]                 2  no   (the two share no pair)
[3, 3]                 4  yes
[2, 4]                 9  yes
[4, 4]                81  yes
```

This was not fitted to the design — the rule was implemented from the stated hash construction and
the counts came out. It is the main evidence that the implementation matches what was registered.

## Running it

```bash
python3 test_rolewise.py                 # 24 checks, including the deliberately broken data
python3 compile_rolewise.py --self-test  # assignment selection on synthetic families
python3 audit_rolewise.py <data dir>     # exit 0 only if the compiled data is sound
```

`compile_rolewise.py` with `--plan` needs the frozen v1 tree on a host that has it; `--self-test`
exercises the selection logic anywhere.

## The three remaining steps are done

Run on a host with the frozen v1 tree, 2026-11-30. Products are in `out/`.

**1. Real candidates.** `extract_candidates.py` replays `name_candidates(problem, known)` for all
16 families, copying two things from `make_family_plan` rather than reinventing them: the hash
ordering, and the **effective-mapping de-duplication** — different permutations can render the
same surface, and a candidate set that ignored this would offer assignments that are not actually
distinct. It refuses if any frozen-plan entry is absent from the replay.

```
q0_f0 [2,3]          12      q1_f0 [2,2]            4      q2_f2 [2,2,4]       48
q0_f1 [3,3,3,3]     432      q1_f1 [3,3,3]        216      q2_f3 [2,2]          4
q0_f2 [4,4]         144      q1_f2 [3,4]          144      q3_f0 [4,4]        576
q0_f3 [4,4,4]    13,824      q1_f3 [2,2,2,2]       16      q3_f1 [2,2,2]        8
q2_f0 [2,4]          48      q2_f1 [3,3,3]        216      q3_f2 [2,2,2,2]      8
                                                           q3_f3 [3,3,3]      216
```

**2 and 3. The plan and the golds.** `build_rolewise_plan.py` writes a v3-shaped family plan whose
name entries are the chosen assignments, so the frozen renderer compiles the rows unchanged — every
template, parent, number, premise order, frequency level, schedule, rotation and order seed stays
as in the main iGSM data. `--verify` renders each assignment and records the gold verdict per
entry, which is what the audit requires before it will pass.

```
16 families, 115 assignments: 115 rendered ok, 0 failed
AUDIT PASSED: no training row contains a held-out pair; the held-out panel uses only
              held-out pairs; the trained-pairs panel uses only trained pairs
```

It is a v3-shaped plan because v1 hard-codes `name_index not in range(4)` — four entries per
family — while role-wise needs up to nine. v3 already widened that to `range(len(fp["names"]))`
for its own "wide" arm, so no compiler was edited.

### On the real candidates, the rule reproduces the design exactly

**10 of 16 families support the full contrast, 6 reuse a training assignment** — and the six are
precisely the five with all-2-name layers plus `q0_f0`, whose layers are `[2,3]`. That is what
`DESIGN_ROLEWISE_4SCALE.json` states, derived here from the hash construction and the real
candidate sets, with nothing fitted to it.

### Why this experiment is needed at all, measured

The frozen v1 plan already has a hold-out, but it is a hold-out of **whole mappings**: its
`heldout_rule` reads "Full effective mapping and full absolute parameter sequence absent from all
family training rows". Measured on that plan, the role-name **pairs** of a v1 held-out mapping
mostly do occur in training:

```
q0_f0  3 of 5 pairs also trained        q0_f3  10 of 12
q0_f1  8 of 12                          q1_f0   4 of 4   (all of them)
q0_f2  4 of 8                           q1_f1   6 of 9
```

So the main experiment's Rebind mixes two things: pairs never seen, and a new joint assignment of
pairs that were seen. Role-wise separates them. This is the measurement behind the design's claim,
and it is the reason the v1 hold-out cannot be reused here.

## What remains

Compiling the actual rows — running the frozen `make_row` path over this plan to produce the
training and panel files — and then registering the campaigns. The plan, the assignments and the
audit report are in `out/`; `rolewise_candidates.json` (2 MB) is regenerated by
`extract_candidates.py` and is not kept here.

## Scale of the experiment, once the data exists

16 main cells (4 scales × 2 sources × 2 optimizers) plus a learning-rate grid, about 31 GPU-hours.
Learning rates are the iGSM one-pass values of each scale and source, not re-selected. Host classes
per the design: 130M on the OSU hosts, the larger scales on the A100.

Every quantity is reported twice — over all 16 families, and over the 10 that support the full
contrast — because in the other six `G2_trained_pairs` is a seen surface.
