# VarTrace on twelve public base checkpoints

Muon fine-tuning gives lower mean Rebind accuracy than AdamW on all twelve checkpoints, both after one epoch and at matched training loss. How much of that gap is specific to rebinding? At matched loss, the interaction that accounts for Seen performance is negative for all twelve checkpoints. Only **SmolLM2-360M and TinyLlama-1.1B** have 95% interaction intervals entirely below zero.

This exploratory comparison extends the [ten-checkpoint study](../open_weight_vartrace_reading_20261217/) with OLMo 3 7B and LittleLearner-5B. We measured the matched-loss results in separate replays after seeing the one-epoch results. The [original four scales](../vartrace_equal_fit_reading_20261217/) use a different set of checkpoints and four training blocks.

Each accuracy pair gives **AdamW / Muon** valid-derivation accuracy in percent, averaged over the same two training blocks. The **Rebind gap** is Muon minus AdamW in percentage points. The **interaction** is the Muon minus AdamW contrast in natural log odds on Rebind, minus the corresponding contrast on Seen. Bold estimates have paired 95% intervals that exclude zero. Gaps use the unrounded scores.

## After one epoch

Train and Seen each differ by at most three points in 22 of the 24 paired blocks. Muon scores lower on Rebind in 22 blocks. Both conditions hold in 20 blocks, including both blocks of eight checkpoints. The two positive Rebind gaps are on the second block of Qwen-1.8B (+0.13 points) and OLMo 3 7B (+0.26). Nine mean Rebind intervals lie below zero. Eight mean interactions are negative and only the interval for LittleLearner-1.3B lies below zero.

| Base checkpoint | Pretraining | Train | Seen | Rebind | Rebind gap [95% CI] | Interaction [95% CI] |
|:--|:--|--:|--:|--:|--:|--:|
| SmolLM2-135M | AdamW | 95.12 / 96.88 | 92.38 / 91.80 | 32.10 / 22.98 | **−9.11** [−16.21, −2.47] | −0.310 [−0.907, 0.494] |
| SmolLM2-360M | AdamW | 99.02 / 97.85 | 95.31 / 96.48 | 67.64 / 59.77 | **−7.88** [−14.71, −1.69] | −0.563 [−1.545, 0.313] |
| SmolLM2-1.7B | AdamW | 98.83 / 97.66 | 98.24 / 98.05 | 91.99 / 85.42 | **−6.58** [−12.50, −2.21] | −0.623 [−2.369, 0.770] |
| SmolLM3-3B | AdamW | 99.80 / 99.61 | 99.61 / 99.02 | 97.59 / 96.29 | −1.30 [−3.26, 0.78] | 0.363 [−1.456, 2.415] |
| OLMo-2-0425-1B | AdamW | 99.61 / 99.61 | 99.02 / 98.63 | 88.87 / 79.82 | **−9.05** [−14.58, −3.58] | 0.106 [−1.034, 1.481] |
| TinyLlama-1.1B | AdamW | 99.41 / 99.41 | 97.85 / 96.09 | 60.16 / 43.88 | **−16.28** [−29.82, −5.47] | −0.209 [−1.809, 1.225] |
| Qwen-1.8B | AdamW | 99.61 / 99.41 | 97.85 / 97.46 | 77.41 / 70.38 | −7.03 [−20.31, 5.21] | −0.483 [−2.629, 1.273] |
| Qwen-7B | AdamW | 99.80 / 100.00 | 99.22 / 99.02 | 95.38 / 89.65 | **−5.73** [−11.46, −0.52] | −0.694 [−1.805, 0.391] |
| OLMo 3 7B | SkipStepAdamW | 99.61 / 99.41 | 100.00 / 100.00 | 98.83 / 98.57 | −0.26 [−1.30, 1.56] | −0.550 [−1.902, 0.639] |
| OSP-1.4B (100B) | Muon | 97.85 / 98.44 | 97.85 / 95.12 | 57.03 / 40.04 | **−16.99** [−29.10, −7.55] | 0.826 [−0.775, 2.515] |
| LittleLearner-1.3B | Muon | 98.44 / 98.83 | 95.90 / 97.46 | 55.47 / 39.00 | **−16.47** [−25.26, −8.07] | **−1.225** [−2.775, −0.335] |
| LittleLearner-5B | Muon | 99.80 / 99.02 | 99.22 / 97.27 | 74.02 / 59.11 | **−14.91** [−27.73, −1.69] | 0.443 [−0.835, 2.286] |

## At matched training loss

All 48 replays crossed the loss threshold. Rebind accuracy is lower under Muon in all 24 paired blocks, with eleven of twelve mean intervals below zero. The interaction is negative in 22 of 24 blocks. On Qwen-7B the mean Rebind gap is −31.75 points and the mean Seen gap is also large (−27.28 points). The interaction for this checkpoint has a wide interval spanning zero.

| Base checkpoint | Seen | Rebind | Rebind gap [95% CI] | Interaction [95% CI] |
|:--|--:|--:|--:|--:|
| SmolLM2-135M | 49.01 / 40.33 | 17.60 / 11.04 | **−6.56** [−11.19, −2.52] | −0.205 [−0.579, 0.138] |
| SmolLM2-360M | 42.29 / 39.87 | 30.72 / 21.78 | −8.94 [−18.52, 0.60] | **−0.368** [−0.686, −0.071] |
| SmolLM2-1.7B | 51.73 / 44.47 | 45.47 / 37.75 | **−7.72** [−14.02, −1.12] | −0.031 [−0.231, 0.183] |
| SmolLM3-3B | 68.45 / 54.05 | 65.95 / 47.20 | **−18.75** [−26.50, −11.45] | −0.164 [−0.382, 0.032] |
| OLMo-2-0425-1B | 56.54 / 49.42 | 43.02 / 34.70 | **−8.32** [−12.59, −3.96] | −0.070 [−0.364, 0.252] |
| TinyLlama-1.1B | 47.64 / 38.30 | 29.89 / 17.58 | **−12.30** [−19.27, −5.75] | **−0.313** [−0.609, −0.025] |
| Qwen-1.8B | 49.20 / 39.19 | 38.66 / 27.71 | **−10.95** [−15.45, −7.00] | −0.093 [−0.364, 0.176] |
| Qwen-7B | 73.15 / 45.87 | 67.86 / 36.12 | **−31.75** [−44.15, −20.57] | −0.172 [−0.539, 0.211] |
| OLMo 3 7B | 71.78 / 60.84 | 70.64 / 56.16 | **−14.47** [−20.21, −8.45] | −0.146 [−0.327, 0.053] |
| OSP-1.4B (100B) | 44.96 / 33.43 | 27.29 / 15.27 | **−12.02** [−21.36, −2.28] | −0.239 [−0.525, 0.070] |
| LittleLearner-1.3B | 42.44 / 32.28 | 23.70 / 13.29 | **−10.41** [−16.45, −5.15] | −0.284 [−0.745, 0.255] |
| LittleLearner-5B | 43.70 / 38.33 | 33.11 / 25.34 | **−7.77** [−13.73, −2.37] | −0.164 [−0.366, 0.056] |

![Matched-loss Rebind gaps in percentage points and rebinding interactions in log odds, with 95% intervals for all twelve checkpoints.](equal_fit.png)

[Vector figure](equal_fit.pdf) · [Full comparison table](table1_open.csv) · [Per-block matched-loss results](summary.csv) · [Crossing steps](trajectories.csv)

## Protocol

- **Base models.** Eight used AdamW in pretraining, one used SkipStepAdamW and three used Muon. See the [release evidence for the first ten](../open_weight_vartrace_reading_20261217/SOURCES.md) and [the two additions](SOURCES.md). The optimizers are compared within each checkpoint. Architecture, training budget and corpus vary across releases.
- **Data and scoring.** We use [VarTrace v1](https://huggingface.co/datasets/WUrbane/vartrace-v1), with 256 Train, 256 Seen, 768 Rebind and 512 validation problems. A valid output gives the correct final answer and correct written assignments. The scorer permits omitted lines. Among the 32 valid [base-model outputs](baselines.csv), 23 have no parsed assignment lines. The [one-epoch results](scan.json) include exact-match and final-answer scores, and the breakdown by exposure tier.
- **Selection.** Each optimizer gets a separate learning-rate search on rotation 0, seed 20261022 (k0). Eligibility requires at least 90% mean exact match on the two most frequent Seen tiers. Among eligible rates the best mean validation score wins, with ties going to the lower rate. The grid expands for edge winners. All 24 selected rates lie inside their final grids. [All 124 candidates](learning_rates.csv) are included. Rebind scores play no part in selection. Rotation 2, seed 20261021 (k2) uses the selected rates unchanged. Both blocks use the same test problems.
- **Training.** Each arm fine-tunes all parameters for 682 updates of 64 examples. The seven projection matrices per layer use the optimizer under test. Both arms use auxiliary AdamW for the remaining parameters. Training and greedy decoding use BF16 autocast. The [training code](../../tools/open_adamw_vt/) includes the [additional checkpoints](../../tools/open_adamw_vt/AMENDMENT_RECENT_20261217.md) and [microbatch settings](../../tools/open_adamw_vt/MEMORY_20261217.md).
- **Matching.** Each replay keeps the selected rate and the 682-step schedule. We measure mean reference token negative log likelihood (NLL) in FP32 on 64 Train problems from the four most frequent families in the block. The reference includes EOS and excludes the prompt. Each problem has equal weight. At the first downward crossing of 0.01 NLL, we interpolate the valid counts between the adjacent measurements, linearly in log NLL. This matches fit on a single tier within a checkpoint. Different tokenizers can assign different NLLs to the same solution.
- **Interaction and uncertainty.** In each block we round interpolated counts to integers with ties to even for the interaction only. We add 0.5 to successes and failures before taking log odds. The [full results](summary.json) also give estimates with fractional counts. We average block contrasts and resample two blocks and 16 families with replacement, keeping the draws paired across optimizers and probes. The 10,000 draws use seed 20261129 for the one-epoch means and 20261130 for the replays. Intervals condition on rates and crossing locations. With only two blocks, training variability is poorly estimated. Model counts are descriptive and intervals have no multiplicity adjustment.
- **Replay checks.** The [audit](audit.json) covers 98,304 generated outputs at the bracketing steps and 4,995 batch-loss values. Rescoring found zero conflicts, and all 4,995 losses match the one-epoch logs exactly. Of 48 replays, 46 used H200 and two used H100 GPUs. Both arms used the same GPU type within each replay block. A replay can differ from the original run in hardware and decoding.

## Reproduction

From the repository root with Python 3.10 or later, NumPy and curl, run

```sh
bash analysis/open_weight_vartrace_12_reading_20261217/run.sh
```

The [script](run.sh) downloads [the evaluation records](https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/OPEN_WEIGHT_VARTRACE_12_20261217.zip), verifies the [SHA256](INPUTS.json), runs the offline checks, and compares the eight released tables and JSON files with the verified archive. Pass an output directory to reuse a local copy of the ZIP. The original fine-tuning runs saved evaluation records without final model weights. These checks need no GPU or model download.
