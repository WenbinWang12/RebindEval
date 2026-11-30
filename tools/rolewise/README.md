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

## What is still missing before this can produce data

The selection logic is done and tested. What is not yet wired up:

1. **The candidate assignments must come from the real surface construction**, not from the full
   permutation product the self-test uses. `surface_compile.name_candidates(p, known)` yields
   them; it permutes only familiar names and respects each layer's unique/non-unique grouping, so
   the admissible set is a subset of what the self-test enumerates.
2. **Row rendering**: templates, parents, numbers, premise orders, frequency levels, schedules,
   rotations and order seeds are all unchanged from the main iGSM data, so this is the existing
   `make_row` path with the chosen assignment substituted.
3. **The official validator** must run over every gold solution and the verdict recorded in each
   row; the audit reports "cannot confirm the golds" rather than passing silently when it is
   absent.

Steps 1–3 need the frozen v1 tree and should be done on a host that has it.

## Scale of the experiment, once the data exists

16 main cells (4 scales × 2 sources × 2 optimizers) plus a learning-rate grid, about 31 GPU-hours.
Learning rates are the iGSM one-pass values of each scale and source, not re-selected. Host classes
per the design: 130M on the OSU hosts, the larger scales on the A100.

Every quantity is reported twice — over all 16 families, and over the 10 that support the full
contrast — because in the other six `G2_trained_pairs` is a seen surface.
