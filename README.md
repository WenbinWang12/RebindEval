<div align="center">

# Same Fit, Different Bindings

### Muon and AdamW Diverge on Variable Rebinding

**RebindEval** tests whether a fine-tuned model applies a learned computation to trained names in roles they never held.

[![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://wenbinwang12.github.io/RebindEval/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-23%20repositories-ffcc4d)](https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a)
[![VarTrace](https://img.shields.io/badge/%F0%9F%A4%97%20Data-vartrace--v1-ff9d00)](https://huggingface.co/datasets/WUrbane/vartrace-v1)
[![iGSM](https://img.shields.io/badge/%F0%9F%A4%97%20Data-rebindeval--igsm--v1-ff9d00)](https://huggingface.co/datasets/WUrbane/rebindeval-igsm-v1)
[![Evaluation records](https://img.shields.io/badge/%F0%9F%A4%97%20Data-evaluation%20records-ff9d00)](https://huggingface.co/datasets/WUrbane/rebindeval-results)
[![Code licence](https://img.shields.io/badge/Code-MIT-blue)](LICENSE)
[![Data licence](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

</div>

<p align="center">
  <img src="docs/assets/overview.png" width="100%" alt="Overview of RebindEval on a VarTrace family: a training problem, a Seen problem with new numbers and its Rebind partner with names moved to new roles, and the outputs of an AdamW- and a Muon-fine-tuned 1.2B model on the Rebind problem.">
</p>
<p align="center"><sub><b>RebindEval on one VarTrace family</b> (arithmetic modulo 23). A <b>Seen</b> problem keeps a trained name assignment and changes the numbers. Its <b>Rebind</b> partner keeps the numbers, the premise order and the answer, and moves every name to a role it never held in training. Right: the Muon-fine-tuned 1.2B model reads the value of a distractor and answers wrongly.</sub></p>

## TL;DR

On VarTrace, Muon and AdamW fine-tuning solve similar numbers of training problems and problems with new numbers. **When trained names move to new roles, Muon solves fewer problems in all eight original settings and on all twelve public base models.** The gap persists when we keep only problems whose original version both models solve.

- **Four scales, two pretraining sources.** From 130M to 1.2B parameters, the optimizers differ by at most 1.1 points on Train and 2.7 on Seen. On Rebind, Muon trails by 3.1 to 32.6 points. At 1.2B from the Muon source, AdamW solves 79.6% and Muon solves 47.0%.
- **Twelve public base models.** From 135M to 7B, Muon trails by 0.3 to 17.0 points on Rebind. Nine of the twelve 95% intervals lie below zero.
- **Training roles matter.** When names fill more roles during training, both optimizers improve on Rebind. The observed gap narrows, with uncertainty across the two training blocks.
- **Why this might happen.** In a model of one reasoning step, equalizing singular values strengthens the association between a name and its training role. Keeping more of the momentum spectrum improves rebinding in the VarTrace experiments. The fine-tuning controls show no consistent memorization advantage for Muon.

## Main results

[Interactive comparisons](https://wenbinwang12.github.io/RebindEval/#results) · [Table 1 with all frequency tiers and scoring rules](docs/data/vartrace.csv) · [Paired accuracies and intervals](docs/data/paired.csv)

Train, Seen and Rebind report **AdamW / Muon** accuracy (%) after one epoch. **Gap** is Muon minus AdamW on Rebind in percentage points, computed before rounding. **Paired** measures the same gap on the three Rebind partners of each Seen problem that both optimizers solve within a block. We average blocks equally. **Int.** subtracts the Seen difference from the Rebind difference in log odds. **Equal fit** measures that interaction when reference loss on the most frequent Train tier first reaches 0.01. Bold estimates have 95% bootstrap intervals that exclude zero.

### VarTrace on the original checkpoints

| Pretraining | Scale | Train | Seen | Rebind | Gap | Paired | Int. | Equal fit (Table 1) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| AdamW | 130M | 94.6 / 95.5 | 90.1 / 92.8 | 17.2 / 14.1 | −3.1 | −3.3 | −0.55 | −0.26 |
| AdamW | 300M | 97.3 / 97.1 | 92.8 / 94.1 | 29.7 / 21.0 | **−8.7** | **−9.3** | **−0.69** | −0.38 |
| AdamW | 520M | 97.9 / 98.0 | 94.3 / 95.9 | 35.8 / 22.3 | **−13.5** | **−14.2** | **−1.04** | −0.34 |
| AdamW | 1.2B | 99.1 / 98.6 | 97.3 / 96.6 | 62.3 / 49.5 | **−12.9** | **−13.1** | −0.34 | −0.42 |
| Muon | 130M | 97.0 / 97.0 | 92.4 / 91.5 | 27.7 / 12.6 | **−15.1** | **−16.2** | **−0.88** | −0.51 |
| Muon | 300M | 97.9 / 97.6 | 93.4 / 95.4 | 39.8 / 25.7 | **−14.1** | **−15.2** | **−1.12** | −0.70 |
| Muon | 520M | 99.0 / 97.9 | 94.6 / 95.8 | 49.3 / 34.3 | **−15.0** | **−15.6** | **−0.84** | **−0.44** |
| Muon | 1.2B | 98.8 / 98.9 | 97.6 / 97.0 | 79.6 / 47.0 | **−32.6** | **−33.1** | −1.07 | −0.45 |

**Equal-fit correction.** The last column reproduces the earlier calculation printed in Table 1. The [recomputation](analysis/vartrace_equal_fit_reading_20261217/) corrects the accuracy units, problem counts, choice of loss curves and bootstrap sampling. Both calculations give eight negative estimates. Six corrected intervals lie below zero, compared with one in Table 1. The one-epoch results, including Paired, are unchanged.

<details>
<summary>Compare the eight equal-fit estimates with the corrected 95% intervals</summary>

| Pretraining | Scale | Table 1 | Corrected [95% CI] |
|:--|:--|--:|--:|
| AdamW | 130M | −0.26 | **−0.363** [−0.657, −0.053] |
| AdamW | 300M | −0.38 | **−0.418** [−0.796, −0.017] |
| AdamW | 520M | −0.34 | −0.444 [−0.875, +0.052] |
| AdamW | 1.2B | −0.42 | −0.201 [−0.544, +0.084] |
| Muon | 130M | −0.51 | **−0.731** [−1.179, −0.349] |
| Muon | 300M | −0.70 | **−0.645** [−0.999, −0.278] |
| Muon | 520M | **−0.44** | **−0.365** [−0.733, −0.072] |
| Muon | 1.2B | −0.45 | **−0.381** [−0.669, −0.103] |

</details>

The paired comparison retains 7,474 of 8,192 Seen parent observations across four blocks per setting. Seven of eight intervals lie below zero for both Gap and Paired. All 48 gaps across four frequency tiers and two alternative scoring rules are negative.

### VarTrace on public base models

We selected a learning rate for each optimizer on the first block and reused it on a second block. Averaged over blocks, the optimizers differ by at most 1.8 points on Train and 2.7 on Seen. The AdamW group includes OLMo-3-7B, pretrained with SkipStepAdamW.

| Pretraining | Model | Train | Seen | Rebind | Gap | Paired | Int. | Equal fit |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| AdamW | SmolLM2-135M | 95.1 / 96.9 | 92.4 / 91.8 | 32.1 / 23.0 | **−9.1** | **−10.0** | −0.31 | −0.21 |
| AdamW | SmolLM2-360M | 99.0 / 97.9 | 95.3 / 96.5 | 67.6 / 59.8 | **−7.9** | **−8.1** | −0.56 | **−0.37** |
| AdamW | OLMo-2-1B | 99.6 / 99.6 | 99.0 / 98.6 | 88.9 / 79.8 | **−9.0** | **−9.0** | +0.11 | −0.07 |
| AdamW | TinyLlama-1.1B | 99.4 / 99.4 | 97.9 / 96.1 | 60.2 / 43.9 | **−16.3** | **−16.5** | −0.21 | **−0.31** |
| AdamW | SmolLM2-1.7B | 98.8 / 97.7 | 98.2 / 98.0 | 92.0 / 85.4 | **−6.6** | **−6.7** | −0.62 | −0.03 |
| AdamW | Qwen-1.8B | 99.6 / 99.4 | 97.9 / 97.5 | 77.4 / 70.4 | −7.0 | −6.7 | −0.48 | −0.09 |
| AdamW | SmolLM3-3B | 99.8 / 99.6 | 99.6 / 99.0 | 97.6 / 96.3 | −1.3 | −1.3 | +0.36 | −0.16 |
| AdamW | Qwen-7B | 99.8 / 100.0 | 99.2 / 99.0 | 95.4 / 89.6 | **−5.7** | **−5.4** | −0.69 | −0.17 |
| SkipStepAdamW | OLMo-3-7B | 99.6 / 99.4 | 100.0 / 100.0 | 98.8 / 98.6 | −0.3 | −0.3 | −0.55 | −0.15 |
| Muon | LittleLearner-1.3B | 98.4 / 98.8 | 95.9 / 97.5 | 55.5 / 39.0 | **−16.5** | **−16.8** | **−1.22** | −0.28 |
| Muon | OSP-1.4B | 97.9 / 98.4 | 97.9 / 95.1 | 57.0 / 40.0 | **−17.0** | **−16.7** | +0.83 | −0.24 |
| Muon | LittleLearner-5B | 99.8 / 99.0 | 99.2 / 97.3 | 74.0 / 59.1 | **−14.9** | **−15.1** | +0.44 | −0.16 |

The paired comparison retains 5,879 of 6,144 Seen parent observations. All twelve paired gaps are negative, with nine intervals below zero. The one-epoch interaction is negative for eight models, with an interval below zero only for LittleLearner-1.3B. At equal fit all twelve interactions are negative, with intervals below zero for SmolLM2-360M and TinyLlama-1.1B. Near 100% Seen accuracy, small differences can move the log odds substantially.

### iGSM

On these math word problems, 93.0% of Rebind name–role pairs already occur in training. Muon trails AdamW in seven of eight settings by 3.0 to 16.8 points and leads by 3.4 points at 1.2B from the Muon source. Three gap intervals exclude zero. All eight interactions are negative, with an interval below zero only at 1.2B from the AdamW source. [See Table 2 and the interactive chart](https://wenbinwang12.github.io/RebindEval/#rebind-chart).

## Two controls at 300M

Both controls use the AdamW-pretrained checkpoint on VarTrace. [Table 3 data](docs/data/controls.csv) · [Project page](https://wenbinwang12.github.io/RebindEval/#controls)

### Giving training names more roles

We reassigned names in a fraction of training events while keeping the test problems, schedule and learning rates fixed across two blocks. Every tested Rebind name–role pair stayed out of training. *One-role* is the percentage of names that filled only one training role.

<img src="docs/assets/reassignment.png" width="100%" alt="Rebind accuracy improves for both optimizers with more reassigned training events. The mean gap narrows most at one quarter.">

| Reassigned | One-role (%) | Seen | Rebind | Gap | Int. |
|:--|--:|--:|--:|--:|--:|
| 0 | 77.6 | 92.4 / 95.9 | 32.0 / 20.4 | **−11.6** | **−1.25** |
| 1/8 | 13.6 | 92.0 / 91.4 | 76.2 / 68.7 | −7.6 | −0.33 |
| 1/4 | 7.2 | 90.8 / 91.6 | 83.9 / 81.8 | −2.1 | −0.23 |
| 1/2 | 3.4 | 91.2 / 92.2 | 88.1 / 84.4 | **−3.6** | −0.49 |

The prespecified change in the gap from 0 to 1/2 was **+7.9 points** (95% CI −0.2 to +18.0). The interval includes zero. The smallest observed gap occurred at 1/4, a comparison identified after the runs.

### Comparing changes in the weights

On one block, we fixed the AdamW learning rate at 10⁻⁴ and varied the Muon rate. *Update* is the parameter-weighted mean relative Frobenius displacement from pretraining across 224 hidden matrices. Intervals for this control resample families only.

| Muon rate | Update (%) | Seen | Rebind | Gap |
|:--|--:|--:|--:|--:|
| 3 × 10⁻⁴ | 1.59 / 1.08 | 91.8 / 80.5 | 29.7 / 18.1 | **−11.6** |
| 5 × 10⁻⁴ | 1.59 / 1.66 | 91.8 / 89.8 | 29.7 / 21.0 | **−8.7** |
| 7 × 10⁻⁴ | 1.59 / 2.28 | 91.8 / 90.2 | 29.7 / 24.6 | −5.1 |
| 1 × 10⁻³ | 1.59 / 3.18 | 91.8 / 96.5 | 29.7 / 22.0 | **−7.7** |

At the closest observed displacements (1.59% and 1.66%), Muon trails by 8.7 points on Rebind and by 9.0 points on the partners of the 222 shared Seen parents. Muon also trails by 2.3 points on Train and 2.0 on Seen. One block cannot separate displacement from fit or the training path.

## How the update rule affects rebinding

<p align="center">
  <img src="docs/assets/mechanism.png" width="100%" alt="VarTrace module subsets and spectral updates. Rebind accuracy falls as Muon updates a larger share of the hidden parameters. Retaining singular values improves accuracy at matched training loss.">
</p>

- **Module subsets.** Across 18 subsets, Rebind accuracy falls as Muon updates a larger share of the hidden parameters. Subsets of similar size yield similar results.
- **Spectral updates.** At matched training loss, *U*Σ<sup>*p*</sup>*V*<sup>⊤</sup> with *p* = 0.5 or 1 scores above Muon in all six VarTrace comparisons from 130M to 520M. The plot uses the VarTrace values in Table 31. The spectral updates share a Frobenius normalization but use different learning rates. On iGSM the advantage weakens after four epochs.
- **Training duration and memory.** The VarTrace gap between Muon and AdamW remains negative after 1, 2, 4 and 8 epochs at every scale and from both sources. The BioFacts and TwoHop controls show no consistent memory advantage for Muon.
- **Dense features in the model of one reasoning step.** Across 16 width pairs and 64 random bases per pair, Adam's ratio of Rebind margin to training margin falls between Muon (−0.016) and the gradient direction (0.470) in **1,008 of 1,024** bases. It exceeds Muon in 1,011. All 13 exceptions occur at the smallest premise width, 7. [Results by width](https://wenbinwang12.github.io/RebindEval/#dense)
- **First errors.** At 1.2B, most excess errors flagged for Muon begin when the model reads an operand. The share is 69% from the AdamW source and 80% from the Muon source. In all eight settings, Muon reads a variable in the operand's old role more often than the pooled chance rate when it makes a value error. [Error analysis](https://wenbinwang12.github.io/RebindEval/#failures)

## Reproducing the comparisons

[Public-model tables and protocol](analysis/open_weight_vartrace_12_reading_20261217/) · [Training code](tools/open_adamw_vt/) · [Evaluation records](https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/OPEN_WEIGHT_VARTRACE_12_20261217.zip)

The runs on twelve public models saved evaluations and training traces without fine-tuned weights. The [selected-rate commands](tools/open_adamw_vt/#rerun-the-selected-configurations) can save final weights on a fresh run. To recompute the corrected equal-fit statistics for the eight original settings and the public-model comparisons on CPU, use Python 3.10+, NumPy and curl.

```sh
bash analysis/vartrace_equal_fit_reading_20261217/run.sh
bash analysis/open_weight_vartrace_12_reading_20261217/run.sh
```

## Models and data

On Hugging Face, the fine-tuned models are in the collection [RebindEval: models](https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a) and the datasets in [RebindEval: data](https://huggingface.co/collections/WUrbane/rebindeval-data-6b214e32a5a05d2729dc6220). Each card states its licence.

### Models

The original experiments have 23 model repositories, one per experiment and model size, with one subfolder per setting. Every subfolder is a complete model directory with a model card and an `EXPORT.json` that records hyperparameters, hashes and the base model. Only final models are published, without optimizer states or intermediate checkpoints.

| repositories | content |
|---|---|
| [`vartrace-multipass-{130m,300m,520m,1.2b}`](https://huggingface.co/WUrbane/vartrace-multipass-1.2b) | VarTrace, 1 to 8 passes over the training set |
| [`vartrace-optimizer-arms-{130m,300m,520m,1.2b}`](https://huggingface.co/WUrbane/vartrace-optimizer-arms-1.2b) | VarTrace, component arms (which hidden matrices Muon updates) and spectral arms |
| [`vartrace-coverage-{130m,300m,520m,1.2b}`](https://huggingface.co/WUrbane/vartrace-coverage-1.2b) | VarTrace coverage variant |
| [`igsm-finetune-{300m,520m,1.2b}`](https://huggingface.co/WUrbane/igsm-finetune-1.2b) | iGSM fine-tuning |
| [`igsm-optimizer-arms-{130m,300m,520m,1.2b}`](https://huggingface.co/WUrbane/igsm-optimizer-arms-1.2b) | iGSM, component and spectral arms |
| [`biofacts-{300m,520m}`](https://huggingface.co/WUrbane/biofacts-520m), [`twohop-{300m,520m}`](https://huggingface.co/WUrbane/twohop-520m) | BioFacts and TwoHop control tasks |

### Data

Three datasets, all released under CC BY 4.0.

| repository | content |
|---|---|
| [`vartrace-v1`](https://huggingface.co/datasets/WUrbane/vartrace-v1) | VarTrace: training set, test sets (Train, Seen, Rebind, Val) and the 12 training schedules |
| [`rebindeval-igsm-v1`](https://huggingface.co/datasets/WUrbane/rebindeval-igsm-v1) | iGSM: training set, test sets (Train, Seen, Rebind, Val) and the 12 training schedules; problems from the iGSM generator of Ye et al. |
| [`rebindeval-results`](https://huggingface.co/datasets/WUrbane/rebindeval-results) | Evaluation records and weight-update spectra of part of the runs, plus the one-epoch and matched-loss records for 12 public base checkpoints, with checksums |

## Quick start

Load the data. The Seen and Rebind test sets are the `G1` and `G2` splits of the `probes` configuration.

```python
from datasets import load_dataset

train = load_dataset("WUrbane/vartrace-v1", split="train")                      # 16,384 training rows
seen = load_dataset("WUrbane/vartrace-v1", "probes", split="G1")                # Seen
rebind = load_dataset("WUrbane/vartrace-v1", "probes", split="G2")              # Rebind
order = load_dataset("WUrbane/vartrace-v1", "schedules", split="k0_s20261021")  # one training block
```

The iGSM data load the same way from `WUrbane/rebindeval-igsm-v1` (the same configurations, without `counterfactual`).

Run a fine-tuned model the way it was trained and evaluated, with no beginning-of-sequence token and greedy decoding:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "WUrbane/vartrace-multipass-1.2b"
subfolder = "pretrain-adamw_finetune-adamw_passes-1"  # one subfolder per setting, listed on the model card
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(repo, subfolder=subfolder, torch_dtype=torch.float32)

prompt = (
    "Variables (arithmetic modulo 23):\n"
    "ril = pem + 13.\n"
    "kut = 22.\n"
    "pem = rem - kut.\n"
    "rem = 2.\n"
    "lof = ril + 7.\n"
    "zun = pem + 4.\n"
    "kan = kut + kut.\n"
    "Question: What is the value of zun?\n"
    "Solution:"
)

# As in training and evaluation: no beginning-of-sequence token, greedy decoding.
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
output = model.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Training uses non-deterministic GPU kernels, so retraining one configuration can move the accuracy of a single model by several points. The paper compares paired blocks and reports bootstrap intervals over families and blocks.

## Repository layout

| path | content |
|:--|:--|
| [`docs/`](docs/) | the project page, served by GitHub Pages |
| [`designs_4scale/`](designs_4scale/) | specifications of the four-scale experiments, each written before its runs |
| [`designs_mechanism/`](designs_mechanism/) | specification of the component and spectral arms (`DESIGN_E4F.json`, SHA256 `46075219dd09f221dffcea8285296a097e84eb25ed7bcf5afdc17f17bdc45edb`) |
| [`tools/e4f_code/`](tools/e4f_code/) | trainer, evaluator, data generator and campaign scripts for iGSM and VarTrace |
| [`tools/analysis/`](tools/analysis/) | the readers that turn evaluation curves into the numbers of the paper |
| [`tools/rolewise/`](tools/rolewise/), [`tools/paper_figs/`](tools/paper_figs/), [`tools/stage/`](tools/stage/) | role-wise iGSM construction, figure and table scripts, campaign helpers |
| [`tools/open_adamw_vt/`](tools/open_adamw_vt/) | fine-tuning of public base checkpoints on VarTrace with AdamW and Muon, with its protocol notes |
| [`analysis/`](analysis/) | the readings behind the appendix tables, the corrected equal-fit estimates and the public-model results, with their inputs and a run script for each |
| [`hf_dataset_cards/`](hf_dataset_cards/) | sources of the VarTrace, iGSM and evaluation dataset cards |

Model weights, optimizer states and raw run directories are not stored here. The original final models and all released evaluation packages are on Hugging Face (above).

## Citation

If you use RebindEval, please cite:

```bibtex
@misc{rebindeval2026,
  title  = {Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding},
  author = {Wang, Wenbin and Mi, Lu},
  year   = {2026},
  url    = {https://wenbinwang12.github.io/RebindEval/}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets [`vartrace-v1`](https://huggingface.co/datasets/WUrbane/vartrace-v1), [`rebindeval-igsm-v1`](https://huggingface.co/datasets/WUrbane/rebindeval-igsm-v1) and [`rebindeval-results`](https://huggingface.co/datasets/WUrbane/rebindeval-results) are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the iGSM problems are produced with the [iGSM generator](https://github.com/facebookresearch/iGSM) of Ye et al. (MIT License). The model weights are fine-tuned from the AdamW- and Muon-pretrained base checkpoints and are subject to the terms of those base models; see each model card.
