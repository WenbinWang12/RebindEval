# VarTrace at matched loss across the four original scales

The corrected rebinding interaction is negative for all eight settings. Six 95% intervals lie entirely below zero. These corrections affect the equal-fit column of Table 1 only. The one-epoch Train, Seen and Rebind accuracies and their gaps are unchanged.

The interaction measures how much the difference between Muon and AdamW changes from Seen to Rebind, in natural log odds. The **corrected** column uses the selected runs' training losses and the actual number of problems. Bold estimates have 95% intervals that exclude zero. The last column retains fractional counts as a sensitivity check.

| Pretraining | Scale | Earlier calculation | Corrected [95% CI] | Fractional counts |
|:--|--:|--:|--:|--:|
| AdamW | 130M | −0.26 | **−0.363** [−0.657, −0.053] | −0.368 |
| AdamW | 300M | −0.38 | **−0.418** [−0.796, −0.017] | −0.419 |
| AdamW | 520M | −0.34 | −0.444 [−0.875, +0.052] | −0.443 |
| AdamW | 1.2B | −0.42 | −0.201 [−0.544, +0.084] | −0.202 |
| Muon | 130M | −0.51 | **−0.731** [−1.179, −0.349] | −0.723 |
| Muon | 300M | −0.70 | **−0.645** [−0.999, −0.278] | −0.648 |
| Muon | 520M | −0.44 | **−0.365** [−0.733, −0.072] | −0.369 |
| Muon | 1.2B | −0.45 | **−0.381** [−0.669, −0.103] | −0.378 |

## What changed

1. The earlier calculation divided proportions by 100 a second time. It also assigned 16 problems to each Rebind unit. Each of the 16 families has 16 Seen problems and six Rebind units of eight problems each. The totals are 256 Seen and 768 Rebind. For example, a Seen rate of 37.15% corresponds to 95 successes out of 256 after rounding. The earlier calculation counted one.
2. Seven of the 64 trajectories used loss measurements from a different learning rate in block `k0-o22`. We now take Train negative log likelihood (NLL) from the selected run at every step. [The summary](equal_fit.csv) separates the effect of changing the counts alone (`counts_fixed_only`) from the full correction (`corrected`).
3. The paired bootstrap now resamples 16 families and four blocks. Earlier intervals resampled four exposure tiers and four blocks.

## Estimator

For each arm in each training block, locate the first downward crossing of 0.01 mean reference NLL on the most frequent Train tier. Interpolate the Seen and Rebind valid counts between the adjacent evaluation steps, linearly in log NLL. Pool families before rounding counts to the nearest integer with ties to even. For a panel with `k` successes among `n` problems, use `log((k + 0.5) / (n − k + 0.5))`. Compute Muon minus AdamW separately for each panel, subtract the Seen contrast from the Rebind contrast, then average the four block interactions.

The [shared estimator](../../tools/open_adamw_vt/equalfit/analyze.py) uses 10,000 paired draws with seed 20261130. Within a draw, each sampled family contributes to both arms, both panels and both endpoints in all sampled blocks. The intervals hold learning rates and crossing locations fixed and have no adjustment for multiple comparisons.

## Reproduction

From the repository root with Python 3.10 or later and NumPy, run

```sh
bash analysis/vartrace_equal_fit_reading_20261217/run.sh
```

The [reader](recompute.py) checks the [input hash](INPUTS.json) and writes [eight estimates](equal_fit.csv), [32 block comparisons](blocks.csv) and [64 crossing records](crossings.csv) to `rerun/` or a directory given as the first argument. It compares all entries to the released tables, allowing an absolute tolerance of 10⁻¹² for floating-point results.

[curves.csv](curves.csv) supplies all inputs for an offline run. Each row is one evaluation step for one trajectory. The `G1_vt*` and `G2_vt*` columns contain valid counts per family for Seen and Rebind. The two loss columns give the selected and earlier Train NLLs. We checked the counts against 40 archived unit files and the selected learning rates against the run inventory. We use the recorded NLLs throughout.

The [twelve public base checkpoints](../open_weight_vartrace_12_reading_20261217/) use a separate two-block experiment.
