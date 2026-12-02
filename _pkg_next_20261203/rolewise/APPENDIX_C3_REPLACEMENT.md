# Appendix C.3 — replacement design description (role-wise iGSM)

Drop-in replacement for the design paragraph of Appendix C.3, so that it describes the rule the data
was actually compiled under. The rule was re-registered on 2026-12-02, **before any row was compiled
and before any model was trained**, for feasibility alone.

---

## The rule, as registered

> Per family, hold out role–name pairs in the subset $S$ of layers that **maximizes the number of
> names held out**, subject to at least one admissible training assignment existing. Ties are broken
> in hash order. The held-out assignment $h$ is the first effective assignment, in hash order, that
> admits training; among those, one supporting the full contrast is preferred.

Everything else is unchanged from the original registration: $H$ is the pairs of $h$ in the layers of
$S$; no training assignment may contain a pair of $H$; up to 8 training assignments are drawn
hash-balanced, leaving one admissible assignment out where the family allows it; `G2_heldout_pairs`
is $h$; `G2_trained_pairs` is an admissible non-training assignment all of whose pairs occur in
training. $h$, $S$ and the draw are fixed by hashes of the family identity and the salt `rolewise-v1`
alone, and consult no model result.

## Why the original rule was replaced

Feasibility, and only feasibility. The registered rule cannot be applied to four of the sixteen
families. The design counts admissible assignments as derangements of $n!$, which is correct as
combinatorics, but **many permutations render identical text**: the compiler deduplicates assignments
by effective mapping signature, so a layer can carry far fewer than $n!$ usable permutations. Where a
layer carries only one, every assignment uses it, nothing can differ from $h$ there, and the rule is
impossible however $h$ is chosen. Sweeping all blind choices of $h$ confirmed this is structural and
not a bad draw.

No model result played any part. Nothing had been trained when the rule was changed.

## The rule subsumes the original rather than special-casing it

The rule is stated once. When holding out *every* layer is feasible, that subset holds out the most
names, so $S$ is all layers and the family is compiled exactly as originally registered. **Twelve of
the sixteen families are in this case**, and the audit checks it as a hard failure condition
(`no original-rule family was relaxed`). Only the four infeasible families relax, and no further than
their structure forces.

## What the rule yields

```
trainable            : 16 of 16      (12 under the original rule, 4 impossible)
full contrast        : 10 of 16      <- primary reading; the design assumed 10
relaxed families     :  4            q0_f1, q0_f2, q2_f2, q3_f2
original-rule subset :  7            registered as a secondary analysis
```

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

Name plan `rolewise_name_plan.json`, sha256
`7f00619ca3bb759890b76b5c146e6c674a5f909628aba65dcb138c74c3271b13`.

## Registered analyses

**Primary.** $D = \text{G2\_trained\_pairs} - \text{G2\_heldout\_pairs}$ per optimizer, and
$D(\text{Muon}) - D(\text{AdamW})$, over the 10 families that support the full contrast. 95% two-way
cluster bootstrap over families and blocks, 2000 draws, seed 20261121.

**Secondary, registered in advance.** The same quantities over the 7 families feasible under the
*original* rule with the full contrast: q0_f3, q1_f1, q1_f2, q2_f0, q2_f1, q3_f0, q3_f3. These are
compiled identically either way, so this subset is exactly the result the unrelaxed rule would have
produced. Both readings are reported; neither is chosen after the fact.

**Dilution.** Every Rebind row carries `moved_fraction`, the share of that problem's role–name pairs
that are unseen: 1.00 in the twelve unrelaxed families, 0.50 to 0.75 in the four relaxed ones. The
distribution is reported alongside the contrast.

## The runtime is derived, not modified

The frozen E1s contract binds the protocol string `RR-surface-v4-E1` to the audited SC training rows.
The role-wise rows are compiled afresh, so they cannot carry that string. Rather than mislabel the
data, `scripts/rr_rolewise_20261202` is derived from `rr_surface_v4_e1s_20261021` with **only the
protocol identity changed** — the same derivation by which e1s came from e1 by changing its level
set. `train_surface.py`, `run_e1.py`, `worker_e1.py`, `surface_symbols.py` and `reuse/*` are
byte-identical, so the role-wise panels are scored by exactly the code that scored the main
experiment. Recorded in `RUNTIME_PROVENANCE.json` with source and derived sha256 per file.
