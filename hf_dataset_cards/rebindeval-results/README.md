---
license: cc-by-4.0
pretty_name: RebindEval evaluation records
language:
- en
tags:
- rebindeval
- muon
- adamw
- evaluation
- singular-values
size_categories:
- n<1K
viewer: false
---

# RebindEval · Evaluation records and update spectra

<p align="left">
  <a href="https://wenbinwang12.github.io/RebindEval/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-1f6feb"></a>
  <a href="https://github.com/WenbinWang12/RebindEval"><img alt="Code" src="https://img.shields.io/badge/GitHub-code-181717?logo=github"></a>
  <a href="https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a"><img alt="Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-23%20repositories-ffcc4d"></a>
  <a href="https://huggingface.co/collections/WUrbane/rebindeval-data-6b214e32a5a05d2729dc6220"><img alt="Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-3%20datasets-ffcc4d"></a>
  <a href="https://huggingface.co/datasets/WUrbane/vartrace-v1"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-vartrace--v1-ff9d00"></a>
  <a href="https://huggingface.co/datasets/WUrbane/rebindeval-igsm-v1"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-rebindeval--igsm--v1-ff9d00"></a>
</p>

This repository holds evaluation records for **RebindEval** (*Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding*). Selected experiments also include the singular values of the change in each hidden weight matrix. The [model collection](https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a) hosts final weights for the original experiments.

**VarTrace on public base models.** The [12-model archive](https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/OPEN_WEIGHT_VARTRACE_12_20261217.zip) includes the original ten, OLMo 3 7B and LittleLearner 5B. It covers the one-epoch comparison and 48 replays at matched training loss. Download this archive alone for the [full exploratory study](https://github.com/WenbinWang12/RebindEval/tree/main/analysis/open_weight_vartrace_12_reading_20261217). The smaller ten-model archive is kept for the earlier release.

The [corrected equal-fit calculation for the original four scales](https://github.com/WenbinWang12/RebindEval/tree/main/analysis/vartrace_equal_fit_reading_20261217) uses separate inputs available directly on GitHub.

## Contents

| Package | Task | Scale | Runs | Blocks | Paper appendix | Size |
|:---|:---|:---:|:---|:---|:---|---:|
| `E4F_VARTRACE_1P2B_20261130.zip`<br>`E4F_VARTRACE_1P2B_20261130_spectra.zip` | VarTrace | 1.2B | component arms, 36 runs | k2-o22 | *Update-Level Interventions* | 55.2 MB |
| `E4F_VARTRACE_1P2B_SPECTRAL_FINAL_20261205.zip`<br>`E4F_VARTRACE_1P2B_SPECTRAL_FINAL_20261205_spectra.zip` | VarTrace | 1.2B | spectral arms, 40 runs: learning-rate grid and the selected arms | k0-o21, k0-o22, k2-o21, k2-o22 | *Update-Level Interventions* | 61.2 MB |
| `E4F_IGSM_130M_20261129.zip`<br>`E4F_IGSM_130M_20261129_spectra.zip` | iGSM | 130M | component arms, 144 runs | k0-o21, k0-o22, k0-o23, k2-o21, k2-o22, k2-o23 | *Update-Level Interventions* | 80.2 MB |
| `E4F_IGSM_300M_SPECTRAL_20261207.zip`<br>`E4F_IGSM_300M_SPECTRAL_20261207_spectra.zip` | iGSM | 300M | spectral arms, 34 runs: learning-rate grid and the selected arms | k0-o21, k0-o22, k2-o21, k2-o22 | *Update-Level Interventions* | 33.1 MB |
| `E4F_IGSM_1P2B_20261128.zip`<br>`E4F_IGSM_1P2B_20261128_spectra.zip` | iGSM | 1.2B | component arms, 72 runs | k0-o22, k2-o22 | *Update-Level Interventions* | 115.0 MB |
| `VT3H_1P2B_20261205.zip` | VarTrace, harder coverage variant, query depths 6 to 9 | 1.2B | 48 runs: 2 sources × 2 optimizers × 4 conditions × 3 worlds | k0-o22 | *A Harder Coverage Variant* | 5.4 MB |
| `VT3H32_1P2B_20261206.zip` | VarTrace, harder coverage variant, query depths 10 to 13 | 1.2B | 48 runs as above and 4 pilot runs | k0-o22 | *A Harder Coverage Variant* | 2.6 MB |
| `OPEN_WEIGHT_VARTRACE_20261217.zip` | VarTrace, ten public base checkpoints (eight pretrained with AdamW, two with Muon) | 135M to 7B | 130 runs: 100 learning-rate candidates, the 20 selected runs repeated on a second block, and 10 step-zero baselines | k0-o22, k2-o21 | exploratory, not in the paper | 11.4 MB |
| `OPEN_WEIGHT_VARTRACE_12_20261217.zip` | VarTrace, 12 public base checkpoints (eight AdamW, one SkipStepAdamW, three Muon) | 135M to 7B | 12 baselines, 124 learning-rate candidates, 24 fixed-rate repeats and 48 matched-loss replays | k0-o22, k2-o21 | exploratory extension | 18.7 MB |

14 ZIP files, 382.9 MB in total. Each `E4F_*` package has a companion `*_spectra.zip` with the update spectra of the same runs. A block `k<r>-o<nn>` is the training schedule with rotation `r` and order seed `202610<nn>`; *AdamW source* and *Muon source* are the pretrained checkpoints `OptimizerStudy/adamw_<scale>_4` and `OptimizerStudy/muon_<scale>_4`.

## Package layout

**Evaluation packages (`E4F_*`).** Each holds a short README (in Chinese) and

| Path | Content |
|:---|:---|
| `tables/E4F_UNITS_final.csv` | one row per run × test set × unit: task, size, block, cell, source, arm, main_lr, probe, unit, family, level, n, exact_acc, middle_acc, answer_acc |
| `tables/E4F_CELL_PROBE_LEVEL.csv` | one row per run × test set × frequency level (and `ALL`): n, the three scores and the mean gold negative log-likelihood |
| `tables/E4F_WORKERS.csv` | one row per run: arm, learning rate, share of hidden parameters under Muon, block, training and evaluation time |
| `tables/RESCORE_CHECK.json` | check of the rescored `middle_acc` against the evaluator's own unit summaries |
| `reports/…/CAMPAIGN.json` | registered specification of a group of runs, hashed before the runs |
| `reports/…/workers/<run>/STATUS.json` | state and timing of a run |
| `reports/…/evaluations/<run>/step<k>/COMPLETE.json` | scores at evaluation step `k` |
| `reports/…/*.jsonl` | per-problem outputs of the Train, Seen and Rebind sets at the final step |

The three scores are `exact_acc` (the output equals the gold solution), `middle_acc` (VarTrace: the answer is correct and every written line is valid; iGSM: the official iGSM check, the score of the paper) and `answer_acc` (final answer only). Test sets are named `M` = Train, `G1` = Seen, `G2` = Rebind, `S` = Val and `CF` = counterfactual.

**Spectra packages (`*_spectra.zip`).** One folder per run with `DW_SIGMA.npz` (singular values of the weight change between the pretrained and the fine-tuned model, for every hidden matrix) and `DW_SPECTRA.json` (summary statistics and provenance).

**Harder coverage variant (`VT3H*`).** Registrations, data audits (`data/…/DATA_AUDIT.json`), the run records under `reports/` in the layout above, run recipes, and a manifest with the SHA256 of every member.

**Public base checkpoints, complete study (`OPEN_WEIGHT_VARTRACE_12_20261217.zip`)**

- `combined/table1_open.csv` gives two-block means at one epoch and at equal fit. `recent/scan.json` and `combined/summary.json` contain the detailed results for all 12 bases.
- `audit/` contains the first ten baselines, the first 100 candidates and 20 repeats. `recent/` adds two baselines, 24 candidates and four repeats. Selection uses only Seen and Val. Those two panels are retained for every candidate.
- `equalfit/` and `recent/fit/` contain the 40 initial and eight additional replays. The records include per-item reference losses, the generated text on both sides of the first crossing of 0.01 loss, and comparisons against the original training traces.
- Extract the archive and run `python -B OPEN_WEIGHT_VARTRACE_12_20261217/verify.py` with Python 3.10+ and NumPy. The offline checks verify file hashes, rescore outputs, repeat learning-rate selection, compare 4,995 training steps and recompute the paired estimates and intervals. See the [training and evaluation code](https://github.com/WenbinWang12/RebindEval/tree/main/tools/open_adamw_vt) for a fresh run.

**Public base checkpoints, first ten (`OPEN_WEIGHT_VARTRACE_20261217.zip`).** An English README, `results/scan.json` with every number of the reading, the same numbers as flat tables (`tables/*.csv`), the figure, the protocol notes, and the pinned revision and pretraining-optimizer evidence of each checkpoint (`SOURCES.md`). `audit/` holds the configuration, the training trace (`metrics.jsonl`) and the per-problem outputs of all 130 runs, the four test sets, and the scoring code and every version of the training code named in the configurations. `python -B OPEN_WEIGHT_VARTRACE_20261217/audit/verify.py` checks the SHA256 of every member, rescores all outputs, repeats the learning-rate selection, recomputes the comparisons and the bootstrap intervals and compares them with `results/scan.json`; it needs Python 3.10 or later and NumPy, and no GPU. The code in `audit/` is under the MIT License. The reading and the caveats are in the [GitHub repository](https://github.com/WenbinWang12/RebindEval/tree/main/analysis/open_weight_vartrace_reading_20261217).

Paths in the records are relative to the project root. The evaluation packages and the `VT3H*` packages carry a manifest (`MANIFEST.json` or `PACKAGE_MANIFEST.json`) with the size and SHA256 of their members.

## Usage

```python
import zipfile

import pandas as pd
from huggingface_hub import hf_hub_download

path = hf_hub_download("WUrbane/rebindeval-results", "E4F_VARTRACE_1P2B_20261130.zip", repo_type="dataset")
with zipfile.ZipFile(path) as z:
    name = next(n for n in z.namelist() if n.endswith("tables/E4F_UNITS_final.csv"))
    units = pd.read_csv(z.open(name))

# mean valid-derivation accuracy per source, arm and test set over units
print(units.groupby(["source", "arm", "probe"])["middle_acc"].mean().unstack("probe"))
```

The paper's estimates average over families and blocks with bootstrap intervals; see its appendix for the exact aggregation.

## Not included

- Model weights: one final model per setting is in the model repositories of the collection. The runs on public base checkpoints were trained without saving weights.
- Full training states (optimizer state, random-number state) and intermediate checkpoints: not released; the runs are specified by their registrations and start from public pretrained checkpoints.
- Complete histories of intermediate model outputs. The public-base archives include training traces and the 12-model archive includes both evaluations around each loss crossing.

## Integrity

| File | Bytes | SHA256 |
|:---|---:|:---|
| `E4F_VARTRACE_1P2B_20261130.zip` | 7,805,406 | `b219a757c8935c8ea527a804a9a9bc120f6a9d53b11a7205f41abb4ad193dcdd` |
| `E4F_VARTRACE_1P2B_20261130_spectra.zip` | 47,368,233 | `be8df3665e0532ba6dc7b0d157ae262b4aae9711e18ddd7e77a4789d94175b2d` |
| `E4F_VARTRACE_1P2B_SPECTRAL_FINAL_20261205.zip` | 8,556,316 | `600f96e31fe210e51ec59d67b796c71f9a98a59302ca64de2f67a14d1ae99586` |
| `E4F_VARTRACE_1P2B_SPECTRAL_FINAL_20261205_spectra.zip` | 52,655,007 | `9da5058e238752c83281289b68914ae4b9269d4319f4f3bd3b7a34e8f89abf1b` |
| `E4F_IGSM_130M_20261129.zip` | 10,827,495 | `84a6994ae76f4f327749b776a66a1bed9107ecfce4eea1eb9bc32cbd5ca020fe` |
| `E4F_IGSM_130M_20261129_spectra.zip` | 69,419,935 | `f92128c9cf5b22889a85ef6bd81ab73f3e0be23c298b13236a193a09c9f72f1f` |
| `E4F_IGSM_300M_SPECTRAL_20261207.zip` | 9,628,143 | `4ce077c84b86b8db44aeb02229439bc88441e88602ba2497e573fb1bf058dddb` |
| `E4F_IGSM_300M_SPECTRAL_20261207_spectra.zip` | 23,442,611 | `31bee455f526f0ab982409685a684ce62a7b6aa1e0636e0f1386678b42e1f056` |
| `E4F_IGSM_1P2B_20261128.zip` | 20,404,246 | `5751e09e5fbdc050e5cbfef63bfe67c555e052f8e6bf696d67778122427d8c07` |
| `E4F_IGSM_1P2B_20261128_spectra.zip` | 94,628,921 | `9558251a24bd62e3a09559cee5f33892ecdf2f6dec14bd716180b309bf217544` |
| `VT3H_1P2B_20261205.zip` | 5,390,464 | `66603ccec04fdc8f878983581e5bdca993b04b87ba2178086e4b0f88b8230716` |
| `VT3H32_1P2B_20261206.zip` | 2,649,872 | `56497a5f51df2cdf3a520f7cc56bb344f4e6bacaa686e67e970881621cce7333` |
| `OPEN_WEIGHT_VARTRACE_20261217.zip` | 11,407,040 | `26facde9633e71412875ed96708d60c3d4b38bb13141d6c24a45a2cb48399bab` |
| `OPEN_WEIGHT_VARTRACE_12_20261217.zip` | 18,698,169 | `6909ece6f3a9c6f16c1a1b39e66f1c98fab9b4b447bff67a7675bd85e7881947` |

## Citation

```bibtex
@misc{rebindeval2026,
  title  = {Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding},
  author = {Wang, Wenbin and Mi, Lu},
  year   = {2026},
  url    = {https://wenbinwang12.github.io/RebindEval/}
}
```

## License

Data are released under CC BY 4.0. Code in the public-base archives is released under the MIT License.
