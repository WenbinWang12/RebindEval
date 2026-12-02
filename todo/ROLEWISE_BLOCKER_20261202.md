# Role-wise iGSM: the registered hold-out rule is not realizable on this data (2026-12-02)

`DESIGN_ROLEWISE_4SCALE.json` was registered before the data were compiled. Compiling it now shows
the rule cannot be applied to four of the sixteen families, and that the design's family arithmetic
is optimistic for the rest. **No GPU time was spent**; the audit the design demands ran first and
failed, which is what it is for. Scripts: `todo/runtime/rolewise_{plan,feasible,best_case}.py`.

## What the design assumes, and what the data actually allows

The design counts admissible assignments as pure permutation combinatorics -- "Per layer there are
1 such permutation for 2 names, 2 for 3 names and 9 for 4 names", i.e. derangements of $n!$. That
arithmetic is right as combinatorics, and a pure-permutation check reproduces its numbers exactly
(5 families with one admissible assignment, 1 with two, 10 supporting the contrast).

The real families carry a second constraint the design does not mention. Many permutations render
**identical text**, because a name need not appear in the rendered surface, so the compiler
deduplicates assignments by effective mapping signature. The usable permutations per layer are
therefore often far fewer than $n!$:

```
family    layers         effective perms/layer     n!/layer
q0_f1     [3,3,3,3]      [ 2, 6, 6, 6]             [6,6,6,6]
q0_f2     [4,4]          [ 6,24]                   [24,24]
q2_f2     [2,2,4]        [ 1, 2,24]                [2,2,24]
q3_f2     [2,2,2,2]      [ 1, 2, 2, 2]             [2,2,2,2]
```

When a layer has **one** effective permutation, every assignment uses it, so no assignment can
differ from $h$ in that layer and the hold-out rule is impossible however $h$ is chosen.

## Best case over ANY blind choice of h, all 16 families

$h$ searched in hash order over effective assignments, so the choice stays blind to model results:

```
families that can be trained under the rule : 12 of 16
families supporting the FULL contrast       :  7 of 16   <- the design's primary reading assumes 10
families where the rule is impossible       :  4 of 16   q0_f1, q0_f2, q2_f2, q3_f2
```

The seven that work: q0_f3, q1_f1, q1_f2, q2_f0, q2_f1, q3_f0, q3_f3.
Five more train but their `G2_trained_pairs` is a training assignment, i.e. a seen surface:
q0_f0, q1_f0, q1_f3, q2_f3, q3_f1.

## Why this matters beyond the headcount

The four impossible families would have to be dropped from training altogether. That changes the
training distribution relative to the main iGSM experiment, and the whole point of the role-wise
arm is to be read **against** the main G2 -- which measures "new joint assignment" on the same
families. Dropping four families makes the two no longer directly comparable.

## This needs a new registration either way

The design states the handling of the under-powered families is "the design choice with the largest
effect on the result" and that "a change would be a new registration". The registered choice is now
known to be infeasible, so a new registration is required whichever way it goes. The options the
design itself lists, re-costed against the effectiveness constraint:

| option | effect |
|---|---|
| (b) hold out pairs only in layers with >= 3 **effective** permutations | rescues q0_f1, q0_f2, q2_f2; q3_f2 still impossible (no layer qualifies). Changes the meaning: a rebind moves only some names. |
| (a) exclude the impossible families from training as well | keeps the rule exact, but breaks comparability with the main iGSM G2 |
| accept 7 families | the primary reading rests on 7 of 16; report the limitation |

Not decided here. No data compiled, no campaign registered, no GPU claimed.
