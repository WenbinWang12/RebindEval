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

Muon learns rare associations faster than AdamW on heavy-tailed data. We ask whether this advantage carries over to fine-tuning for reasoning. It does not.

- **Same fit.** On VarTrace, models fine-tuned with Muon and with AdamW stay within 3 points of each other on the training problems and on new numbers (Seen), at every scale from 130M to 1.2B and from both an AdamW- and a Muon-pretrained checkpoint.
- **Different bindings.** Once trained names move to new roles (Rebind), Muon is worse in all eight settings, by 3.1 to 32.6 points. At 1.2B from the Muon-pretrained checkpoint, AdamW solves 79.6% of the Rebind problems and Muon 47.0%.
- **Robust.** The gap holds in every frequency tier, under all three scoring rules, and when the two optimizers are compared at equal training loss. On iGSM, where most names keep roles they held in training, the gap points the same way but is smaller.
- **Cause.** More epochs do not close the gap, and fact memorization does not follow it. The gap grows with the share of parameters that Muon updates, and it shrinks when the update keeps the singular values of the momentum. A closed-form model of one reasoning step explains why: equal singular values strengthen the link between each name and its training role.

## Main result

The first three scores give VarTrace accuracy (%) after one epoch as AdamW / Muon. *Gap* is Muon minus AdamW on Rebind, in percentage points. The last column measures the **interaction at equal fit**. It subtracts the Seen log-odds gap from the Rebind log-odds gap when each optimizer first reaches 0.01 reference loss on the most frequent Train tier. **Bold** estimates have a 95% bootstrap interval over families and training blocks that excludes zero.

| Pretrained with | Scale | Train | Seen | Rebind | Gap | Equal fit [95% CI] |
|:--|:--|:-:|:-:|:-:|--:|--:|
| AdamW | 130M | 94.6 / 95.5 | 90.1 / 92.8 | 17.2 / 14.1 | −3.1 | **−0.363** [−0.657, −0.053] |
| AdamW | 300M | 97.3 / 97.1 | 92.8 / 94.1 | 29.7 / 21.0 | **−8.7** | **−0.418** [−0.796, −0.017] |
| AdamW | 520M | 97.9 / 98.0 | 94.3 / 95.9 | 35.8 / 22.3 | **−13.5** | −0.444 [−0.875, 0.052] |
| AdamW | 1.2B | 99.1 / 98.6 | 97.3 / 96.6 | 62.3 / 49.5 | **−12.9** | −0.201 [−0.544, 0.084] |
| Muon | 130M | 97.0 / 97.0 | 92.4 / 91.5 | 27.7 / 12.6 | **−15.1** | **−0.731** [−1.179, −0.349] |
| Muon | 300M | 97.9 / 97.6 | 93.4 / 95.4 | 39.8 / 25.7 | **−14.1** | **−0.645** [−0.999, −0.278] |
| Muon | 520M | 99.0 / 97.9 | 94.6 / 95.8 | 49.3 / 34.3 | **−15.0** | **−0.365** [−0.733, −0.072] |
| Muon | 1.2B | 98.8 / 98.9 | 97.6 / 97.0 | 79.6 / 47.0 | **−32.6** | **−0.381** [−0.669, −0.103] |

The [corrected equal-fit calculation](analysis/vartrace_equal_fit_reading_20261217/) uses the selected runs’ loss curves, 256 Seen and 768 Rebind problems, and accuracies on a 0–1 scale. All eight interaction estimates are negative and six intervals lie below zero. The one-epoch scores are unchanged.

On iGSM, Muon is below AdamW on Rebind in seven of the eight settings, by 3.0 to 16.8 points, and the interval excludes zero in three of them. The [project page](https://wenbinwang12.github.io/RebindEval/#results) has an interactive version of both tasks.

## Why the gap arises

<p align="center">
  <img src="docs/assets/mechanism.png" width="100%" alt="Three panels on VarTrace: (a) the Rebind gap stays negative over 1 to 8 epochs; (b) Rebind accuracy falls with the share of hidden parameters updated by Muon; (c) spectral updates that keep the singular values lie above Muon.">
</p>

- **(a) More epochs do not close it.** After 1, 2, 4 and 8 epochs the gap stays negative at every scale and from both sources. At 1.2B from the Muon source it grows from −28.3 to −48.4 points.
- **(b) It follows the share of parameters under Muon, not a module.** When Muon updates a subset of the hidden matrices and AdamW the rest, Rebind accuracy falls with the share under Muon. Muon on Q/K and on V/O differ by at most 4.0 points.
- **(c) Keeping the singular values raises rebinding.** Updates *U*Σ<sup>*p*</sup>*V*<sup>⊤</sup> with *p* = 0.5 and *p* = 1 lie above Muon in all six VarTrace lines from 130M to 520M. These arms also differ in learning rate. On iGSM from 300M to 1.2B, the arms with *p* = 0.5 and *p* = 1 lie above Muon in ten of twelve cases, but only *p* = 1 from the AdamW source has an interval above zero (at 300M and 1.2B), and after four epochs the advantage no longer holds.
- **Memory does not explain it.** On the BioFacts and TwoHop controls, the sign of the memorization difference changes across scales and sources, while the rebinding interaction is negative in every setting.

Most additional errors of Muon begin when a step reads an operand: the wrong name, or the right name with the value of another variable. More often than chance, that other variable sits in a role the operand held in training.

## Public base checkpoints (exploratory)

We fine-tuned **12 public base models** from 135M to 7B on VarTrace. Eight used AdamW in pretraining, OLMo 3 7B used SkipStepAdamW, and three used Muon. We selected a learning rate for each optimizer on the first training block and repeated the comparison on a second block at the same rates.

| Measurement | Mean Rebind gap below zero | Rebind 95% interval below zero | Mean interaction below zero | Interaction 95% interval below zero |
|:--|--:|--:|--:|--:|
| After one epoch | 12/12 | 9/12 | 8/12 | 1/12 |
| At equal fit | 12/12 | 11/12 | 12/12 | 2/12 |

After one epoch, Train and Seen were each within three points in 22 of 24 paired blocks. Muon scored lower on Rebind in 22 blocks. Both conditions held in 20. At equal fit, only SmolLM2-360M and TinyLlama-1.1B had interaction intervals entirely below zero. With two blocks per model, the intervals capture limited training variation. The models share test items, and the intervals have no multiple-comparison adjustment.

[Interactive results](https://wenbinwang12.github.io/RebindEval/#public-models) · [Tables and protocol](analysis/open_weight_vartrace_12_reading_20261217/) · [Reproduction code](tools/open_adamw_vt/) · [Evaluation records](https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/OPEN_WEIGHT_VARTRACE_12_20261217.zip)

These exploratory runs saved the evaluations and training traces without fine-tuned weights. The [selected-rate commands](tools/open_adamw_vt/#rerun-the-selected-configurations) can save final weights on a fresh run. The following commands reproduce the published statistics on CPU with Python 3.10+, NumPy and curl.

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
| [`tools/open_adamw_vt/`](tools/open_adamw_vt/) | fine-tuning of public base checkpoints on VarTrace with AdamW and Muon (exploratory), with its protocol notes |
| [`analysis/`](analysis/) | the readings behind the appendix tables, the corrected equal-fit estimates and the public-checkpoint extension, with their inputs and a run script for each |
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
