# Public base checkpoints on VarTrace

This exploratory extension asks whether the Rebind gap of the paper also appears when fine-tuning starts from public base models instead of the paper's own AdamW- and Muon-pretrained checkpoints. Ten public base checkpoints, from 135M to 7B parameters, are each fine-tuned in full with AdamW and with Muon on VarTrace, and the two optimizers are compared within each checkpoint. These runs are not part of the paper's tables.

<p align="center">
  <img src="open_weight_vartrace.png" width="100%" alt="Muon minus AdamW for ten public base checkpoints. Panel (a): the Rebind gap in points is negative for all ten two-block means. Panel (b): the rebinding interaction on the log-odds scale; only the LittleLearner-1.3B interval lies below zero.">
</p>

*(a) Rebind valid-derivation accuracy of Muon minus AdamW, in points. (b) The rebinding interaction Δ<sub>Rebind</sub> − Δ<sub>Seen</sub> on the log-odds scale. Circles and triangles are the training blocks k0 and k2; diamonds are their mean with a 95% bootstrap interval over blocks and families. Vector version: [`open_weight_vartrace.pdf`](open_weight_vartrace.pdf).*

## Base checkpoints

A release was used only when its team documents the pretraining optimizer of that exact checkpoint in a paper, a training configuration or the model card. Eight checkpoints were pretrained with AdamW and two with Muon. [`SOURCES.md`](SOURCES.md) gives the pinned revision and the evidence for each, and [`references.bib`](references.bib) the citations. Qwen3 was not used because its pretraining optimizer is not stated in the technical report or the model cards. Both Qwen checkpoints are from the original Qwen release. LittleLearner-1.3B is an independently trained model with the Qwen3 architecture and tells nothing about the optimizer of Alibaba's Qwen3 weights.

## Protocol

- **Data.** VarTrace v1 as in the paper: the training set, the schedules and the test sets Train (`M`, 256 problems), Seen (`G1`, 256), Rebind (`G2`, 768) and Val (`S`, 512). The four test files are byte-identical to `probes/{M,G1,G2,S}.jsonl` of [`WUrbane/vartrace-v1`](https://huggingface.co/datasets/WUrbane/vartrace-v1).
- **Training.** Full fine-tuning for one epoch: 682 updates of 64 examples (43,648 training events). The seven projection matrices of every layer use the optimizer under test: AdamW with β = (0.9, 0.95) and ε = 10<sup>−8</sup>, or Muon with Nesterov momentum 0.95 and five Newton–Schulz steps. Embeddings, the output head, norms and biases use AdamW at a peak rate of 3×10<sup>−5</sup> in both arms. No weight decay, gradient clipping at 1, 48 warm-up steps and cosine decay to 10% of the peak. Weights and optimizer states are kept in FP32, with BF16 autocast for training and for greedy decoding of up to 256 new tokens; the paper decodes in FP32. Each checkpoint stays on one GPU type (NVIDIA H100 NVL or H200 NVL).
- **Learning rates.** Chosen separately for each checkpoint and optimizer on block k0 (rotation 0, order seed 20261022) with the rule of the paper. A rate is eligible if the exact-match accuracy on Seen, averaged over the families of the two most frequent tiers, is at least 90%. Among eligible rates the one with the highest Val score (mean of the `namex` and `bothx` conditions) is chosen, and ties go to the lower rate. A winner at the edge of the grid adds the next half-decade on that side, at most twice. The initial grids have three rates per optimizer for SmolLM3-3B and Qwen-7B and five for the other checkpoints. That makes 100 candidate runs in total. Every chosen rate lies inside its grid. Train and Rebind scores are not used for selection.
- **Second block.** The two chosen rates are rerun unchanged on block k2 (rotation 2, order seed 20261021). This block moves every family between the frequent and the rare tiers. The test problems are the same in both blocks.
- **Before fine-tuning.** Every base is scored on the same raw prompts, without demonstrations or chat template. Valid derivation is at most 1.7% on every test set, mostly because the outputs lack the required format.
- **Scoring.** Valid derivation is the primary score, as in the paper: the final answer is correct and every written assignment line is correct, and lines may be omitted. Exact match and final-answer accuracy are reported as well.

The protocol was fixed in steps and written down before the runs it governs: [the first pilot](../../tools/open_adamw_vt/AMENDMENT_20261216.md), [the learning-rate search](../../tools/open_adamw_vt/AMENDMENT_LR_20261216.md), [the six added AdamW checkpoints](../../tools/open_adamw_vt/AMENDMENT_EXPAND_20261216.md), [the two Muon checkpoints](../../tools/open_adamw_vt/AMENDMENT_MUON_20261216.md) and [the second block for the first two checkpoints](../../tools/open_adamw_vt/AMENDMENT_REPEAT_20261217.md). Each later note says which results were already known when it was written.

## Results

Means over the two blocks. Accuracies are in % as AdamW / Muon, and the learning rates are the chosen peak rates. *Gap* is the Rebind accuracy of Muon minus that of AdamW, in points. *Int.* is the rebinding interaction on the log-odds scale. Intervals are 95% bootstrap intervals over blocks and families (10,000 paired draws, seed 20261129). **Bold** intervals exclude zero.

| Base checkpoint | Pretrained with | LR AdamW / Muon | Train | Seen | Rebind | Gap [95% CI] | Int. [95% CI] |
|:--|:--|:-:|:-:|:-:|:-:|--:|--:|
| SmolLM2-135M | AdamW | 1e−4 / 1e−3 | 95.1 / 96.9 | 92.4 / 91.8 | 32.1 / 23.0 | **−9.1** [−16.2, −2.5] | −0.31 [−0.91, 0.49] |
| SmolLM2-360M | AdamW | 1e−4 / 1e−3 | 99.0 / 97.9 | 95.3 / 96.5 | 67.6 / 59.8 | **−7.9** [−14.7, −1.7] | −0.56 [−1.54, 0.31] |
| SmolLM2-1.7B | AdamW | 3e−5 / 1e−3 | 98.8 / 97.7 | 98.2 / 98.0 | 92.0 / 85.4 | **−6.6** [−12.5, −2.2] | −0.62 [−2.37, 0.77] |
| SmolLM3-3B | AdamW | 1e−5 / 3e−4 | 99.8 / 99.6 | 99.6 / 99.0 | 97.6 / 96.3 | −1.3 [−3.3, 0.8] | 0.36 [−1.46, 2.41] |
| OLMo-2-0425-1B | AdamW | 1e−5 / 1e−4 | 99.6 / 99.6 | 99.0 / 98.6 | 88.9 / 79.8 | **−9.0** [−14.6, −3.6] | 0.11 [−1.03, 1.48] |
| TinyLlama-1.1B | AdamW | 1e−5 / 1e−4 | 99.4 / 99.4 | 97.9 / 96.1 | 60.2 / 43.9 | **−16.3** [−29.8, −5.5] | −0.21 [−1.81, 1.22] |
| Qwen-1.8B | AdamW | 1e−5 / 1e−4 | 99.6 / 99.4 | 97.9 / 97.5 | 77.4 / 70.4 | −7.0 [−20.3, 5.2] | −0.48 [−2.63, 1.27] |
| Qwen-7B | AdamW | 3e−6 / 1e−4 | 99.8 / 100.0 | 99.2 / 99.0 | 95.4 / 89.6 | **−5.7** [−11.5, −0.5] | −0.69 [−1.80, 0.39] |
| OSP-1.4B-100B-Muon | Muon | 3e−4 / 3e−3 | 97.9 / 98.4 | 97.9 / 95.1 | 57.0 / 40.0 | **−17.0** [−29.1, −7.6] | 0.83 [−0.78, 2.52] |
| LittleLearner-1.3B (unfiltered) | Muon | 3e−4 / 3e−3 | 98.4 / 98.8 | 95.9 / 97.5 | 55.5 / 39.0 | **−16.5** [−25.3, −8.1] | **−1.22** [−2.78, −0.33] |

- **Fit.** Train and Seen stay within 3 points in 18 of the 20 blocks. The exceptions are Seen in OSP-1.4B k0 and in TinyLlama-1.1B k2, both −3.5.
- **Rebind.** Muon is below AdamW in 19 of the 20 blocks. The exception is Qwen-1.8B k2, with +0.1. The two-block mean is negative for all ten checkpoints, and its interval excludes zero for eight; it does not for SmolLM3-3B and Qwen-1.8B. Seven checkpoints meet the descriptive pattern of the paper (fit within 3 points and a lower Rebind score for Muon) in both blocks.
- **Other scorings.** Exact match and final-answer accuracy also give a negative Rebind gap in 18 of the 20 blocks each. For SmolLM3-3B the exact-match gap is positive in both blocks.
- **Interaction.** The rebinding interaction is negative for seven of the ten checkpoints, and its interval excludes zero only for LittleLearner-1.3B. For most checkpoints Seen accuracy is close to 100%, where one problem moves the log-odds a lot. On this scale the evidence is weaker than the evidence from the gap in points.

Per-block values are in [`tables/pairs.csv`](tables/pairs.csv), and accuracy by frequency tier is in [`tables/rebind_exposure.csv`](tables/rebind_exposure.csv).

## Caveats

- Each checkpoint has two training blocks, and both use the same test problems. The intervals are conditional on the chosen learning rates, and they are not corrected for testing ten checkpoints. Training uses non-deterministic GPU kernels, so a rerun of one configuration can move a single score by several points; Qwen-1.8B moves from −14.2 to +0.1 between its blocks.
- The checkpoints differ in architecture, tokenizer, data and pretraining budget. Each comparison is between fine-tuning optimizers from the same checkpoint. A difference between the AdamW- and the Muon-pretrained checkpoints therefore does not identify an effect of the pretraining optimizer.
- The comparison is at a fixed budget of one epoch, not at equal training loss.
- Before the learning-rate search, a SmolLM3-3B pilot used the rates of the paper's 1.2B AdamW-source runs without tuning (AdamW 3e−5, Muon 3e−4). In that pilot Muon was 12.9 points *above* AdamW on Rebind. With the rates chosen on Val, the gap on the same block is −1.0. The pilot is recorded in [`SmolLM3_pilot_only.json`](SmolLM3_pilot_only.json) and is not one of the 100 candidates.
- The original Qwen checkpoints are loaded into the Transformers Qwen2 graph. Their fused QKV tensor is split by rows, so Q, K and V are three separate matrices for the optimizer, as in the paper ([`qwen7.py`](../../tools/open_adamw_vt/qwen7.py)). Qwen-7B keeps its optimizer state in host memory between updates.

## Files

| file | content |
|:--|:--|
| [`scan.json`](scan.json) | machine-readable summary: for each checkpoint the step-zero scores, every learning-rate candidate, the selection, both blocks and the two-block means |
| [`tables/means.csv`](tables/means.csv) | the table above, with full precision, the repository and the revision |
| [`tables/pairs.csv`](tables/pairs.csv) | one row per checkpoint and block: Train, Seen and Rebind for both optimizers, the gap and the interaction with intervals, the mean training loss of the last ten updates |
| [`tables/metrics.csv`](tables/metrics.csv) | the same for all three scorings, with paired counts (both correct, only AdamW, only Muon, both wrong) |
| [`tables/rebind_exposure.csv`](tables/rebind_exposure.csv) | Rebind accuracy by frequency tier |
| [`tables/learning_rates.csv`](tables/learning_rates.csv) | all 100 candidates with the Seen gate, the Val score and the choice |
| [`tables/baselines.csv`](tables/baselines.csv) | scores of the untouched checkpoints, with parse and format counts |
| [`tables/runs.csv`](tables/runs.csv) | every run with its GPU type, seed, microbatch, rates and software versions |
| [`SOURCES.md`](SOURCES.md), [`references.bib`](references.bib) | evidence for the pretraining optimizer of each checkpoint |
| [`SmolLM3_pilot_only.json`](SmolLM3_pilot_only.json) | the fixed-rate pilot described above |
| [`INPUTS.json`](INPUTS.json), [`run.sh`](run.sh) | the Hugging Face package with the per-problem outputs of all 130 runs, and a script that recomputes this reading from it |

The code is in [`tools/open_adamw_vt/`](../../tools/open_adamw_vt/). The per-problem outputs, run configurations and training traces are in `OPEN_WEIGHT_VARTRACE_20261217.zip` of [`WUrbane/rebindeval-results`](https://huggingface.co/datasets/WUrbane/rebindeval-results). The package contains no model weights, because the runs were trained without saving them. `bash analysis/open_weight_vartrace_reading_20261217/run.sh` downloads the package and checks its SHA256. It then recomputes the selection, the scores and the intervals from the saved outputs, and compares the result with [`scan.json`](scan.json). It needs Python 3.10 or later, NumPy and `curl`; no GPU.
