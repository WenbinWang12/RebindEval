# iGSM archived dependency-order check

This CPU analysis uses 91,392 existing generations at step 682. It covers all eight scale × pretraining settings in the paper's iGSM accuracy table, with 42 paired training blocks and 84 model endpoints. The official solution checker determined the accuracy of each archived response. No model was retrained or decoded for this analysis.

## What changes on Rebind

Percentages below give the equally weighted mean of the eight settings. Differences are Muon minus AdamW in percentage points. The macro intervals resample the same problem families across all settings and keep the archived blocks fixed.

| Panel and metric | AdamW | Muon | Difference [95% interval] |
|---|---:|---:|---:|
| Train, official | 96.29 | 96.29 | −0.004 [−0.52, +0.45] |
| Seen, official | 94.03 | 94.05 | +0.02 [−0.70, +0.80] |
| Rebind, official | 78.54 | 72.90 | −5.65 [−8.66, −2.70] |
| Seen, complete topological order | 98.21 | 98.72 | +0.50 [−0.14, +1.33] |
| Rebind, complete topological order | 83.88 | 79.29 | −4.60 [−7.79, −1.53] |

For both official accuracy and complete topological order the Rebind difference was negative in seven of eight settings. The 1.2B Muon-pretrained checkpoint had a positive difference on both measures.

The next table attributes each **official failure** to the first observed departure from a legal derivation. Rates use all Rebind responses in the denominator. A positive difference therefore means more failures of this type for Muon.

| First departure on failed Rebind responses | AdamW | Muon | Difference [95% interval] |
|---|---:|---:|---:|
| Quantity outside the reference solution graph | 6.86 | 9.94 | +3.08 [+0.90, +4.93] |
| Repeated quantity | 1.16 | 2.29 | +1.13 [+0.43, +2.46] |
| Quantity whose dependency was missing | 7.31 | 7.71 | +0.40 [−0.75, +2.00] |
| Legal quantity with a content discrepancy | 6.13 | 7.10 | +0.97 [+0.21, +1.75] |
| Unparsed definition | 0.00 | 0.06 | +0.06 [0.00, +0.17] |

The largest average excess was choosing a quantity outside the reference derivation. Its difference splits into +0.87 points for quantities explicitly defined elsewhere in the prompt and +2.21 for other quantities. The latter can include implicit aggregate quantities. Neither category by itself establishes hallucination. The size and direction varied across settings. For example, the 300M AdamW-pretrained model had +6.20 points for premature choices and −3.48 for outside quantities. There is limited evidence for a general excess of premature choices. These are descriptive first departures, and an earlier choice may be mathematically harmless.

## Definitions

The full name of an entity pair, such as `Team's Books`, identifies a quantity. The parser reads symbolic equations in each reference `Define` step and resolves aliases to quantity names. It follows operands through temporary assignments within a step. Defining any still-needed quantity whose dependencies have already appeared is legal. Addition and multiplication can commute, and local symbols can be renamed. The content check also verifies the numeric substitution and the result modulo 23.

- `topological` requires complete, one-time coverage of the reference quantities in any dependency-respecting order, independent of equation accuracy. `gold` requires the exact reference entity sequence. iGSM's complete-coverage condition is stricter than the VarTrace per-written-line readiness indicator.
- `official` uses the archived `official_solution_correct` flag. `accepted_non_gold` and `accepted_flagged` measure the shares of all outputs accepted by the official scorer despite a different sequence or any diagnostic flag. `early_any_outcome` denotes a premature first departure regardless of official outcome.
- `fail_early` requires a quantity on the reference graph chosen with an unmet dependency. A wrong entity outside that graph is recorded separately in `fail_outside`, which equals `fail_outside_premise` plus `fail_outside_other`. The premise split tests exact membership among explicit left-hand sides of the problem. `fail_repeat` denotes another definition of a previously written quantity.
- `fail_content` covers an incorrect equation, value, alias or within-step syntax for an otherwise legal choice. `fail_unparsed` covers a sentence without a recognizable definition. `fail_incomplete` covers a clean but truncated sequence. `fail_other` captures remaining official failures. These last two categories were zero in this archive. The decomposition is exhaustive when the outside group is counted once.

## Weighting and checks

For 130M use the six AdamW-source rerun blocks and twelve Muon-source original blocks. For each larger size and source use four selected blocks. Per endpoint, M and G1 contain 256 responses each, and G2 contains 576. The 16 families contribute 16 or 48 Rebind responses each, in eight-response units. Match the paper by averaging units within each frequency tier, then equally weighting tiers and blocks. The tier reassignment by rotation permutes the four equally weighted strata. All 48 accuracy means and 192 tier accuracies matched the archived paper file `igsm_scorings.json` to within 1e-9.

Use 10,000 paired percentile bootstrap draws (seed 20261227) with four families sampled with replacement from each of the four original tier strata. Recompute denominators in every draw. The same family counts are used for both optimizers, all panels and all settings. Per-setting intervals in `paired.csv` additionally resample paired blocks within that setting. The macro intervals in `macro.csv` condition on the complete block set. `G2_minus_G1` is a difference of percentages on the two panels. It is distinct from the paper's log-odds interaction. These are exploratory intervals without multiplicity adjustment.

## Reproduction

Run from the repository root with Python 3.10+ and NumPy. The included family counts suffice to reproduce all means, contrasts and intervals without raw generations.

```bash
python -m unittest tools.order_followup.test_igsm
python -m tools.order_followup.igsm_archive
```

For a complete reparse, add `--raw DIRECTORY` pointing to both ZIPs named in `results/order_followup_20261227/igsm/inputs.json`. Optionally add `--reference PATH/igsm_scorings.json` to validate the original table. Raw parsing checks panel IDs, prompt hashes, gold answers, family and order metadata, unit sizes, matching probes between archives, and every gold solution against its own dependency graph.

The [results directory](../../results/order_followup_20261227/igsm/) contains `counts.csv` for block × family sufficient statistics, `rates.csv` for arm means, `gaps.csv` for per-setting gaps, `paired.csv` for the corresponding intervals, `macro.csv` for across-setting summaries and `inputs.json` for provenance.
