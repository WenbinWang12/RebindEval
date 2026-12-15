---
license: cc-by-4.0
pretty_name: RebindEval iGSM v1
annotations_creators:
- machine-generated
language_creators:
- machine-generated
multilinguality:
- monolingual
source_datasets:
- original
language:
- en
task_categories:
- text-generation
tags:
- rebindeval
- igsm
- synthetic
- reasoning
- variable-binding
- compositional-generalization
- math-word-problems
size_categories:
- 10K<n<100K
configs:
- config_name: default
  default: true
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/dev_monitor.jsonl
- config_name: probes
  data_files:
  - split: M
    path: probes/M.jsonl
  - split: G1
    path: probes/G1.jsonl
  - split: G2
    path: probes/G2.jsonl
- config_name: selection
  data_files:
  - split: test
    path: probes/S.jsonl
- config_name: schedules
  data_files:
  - split: k0_s20261021
    path: schedules/schedule_k0_s20261021.jsonl
  - split: k1_s20261021
    path: schedules/schedule_k1_s20261021.jsonl
  - split: k2_s20261021
    path: schedules/schedule_k2_s20261021.jsonl
  - split: k3_s20261021
    path: schedules/schedule_k3_s20261021.jsonl
  - split: k0_s20261022
    path: schedules/schedule_k0_s20261022.jsonl
  - split: k1_s20261022
    path: schedules/schedule_k1_s20261022.jsonl
  - split: k2_s20261022
    path: schedules/schedule_k2_s20261022.jsonl
  - split: k3_s20261022
    path: schedules/schedule_k3_s20261022.jsonl
  - split: k0_s20261023
    path: schedules/schedule_k0_s20261023.jsonl
  - split: k1_s20261023
    path: schedules/schedule_k1_s20261023.jsonl
  - split: k2_s20261023
    path: schedules/schedule_k2_s20261023.jsonl
  - split: k3_s20261023
    path: schedules/schedule_k3_s20261023.jsonl
---

# RebindEval iGSM v1

<p align="left">
  <a href="https://wenbinwang12.github.io/RebindEval/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-1f6feb"></a>
  <a href="https://github.com/WenbinWang12/RebindEval"><img alt="Code" src="https://img.shields.io/badge/GitHub-code-181717?logo=github"></a>
  <a href="https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a"><img alt="Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-23%20repositories-ffcc4d"></a>
  <a href="https://huggingface.co/collections/WUrbane/rebindeval-data-6b214e32a5a05d2729dc6220"><img alt="Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-3%20datasets-ffcc4d"></a>
</p>

The word-problem task of **RebindEval**, the benchmark of *Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding*. Its sibling task is [VarTrace](https://huggingface.co/datasets/WUrbane/vartrace-v1).

## Dataset summary

The problems are grade-school word problems from the iGSM generator of
[Ye et al. (2025)](https://github.com/facebookresearch/iGSM): each sentence defines one quantity, such as "the number
of each Victorian District's Peapod", from constants and other quantities, all arithmetic is modulo 23, and the
question asks for one quantity. The gold solution defines the needed quantities one at a time with temporary symbols
and ends with the answer.

This dataset arranges such problems for the study of **rebinding**. The entity names of a problem fill roles in its
dependency graph; the same computation can be written under different assignments of names to roles and under
different sentence orders. Training uses a few assignments per family, and the test sets ask for the same
computations under assignments that training never used, so a model can be tested on computations it was trained on
with the names moved to other roles. The data were built to study whether fine-tuning optimizers differ in how
strongly the learned computation is tied to the names used in training.

All problem texts come from the official iGSM generator at commit `a1ed1d04`. The families, assignments, splits and
training schedules were built by the authors. No human-written text and no personal data are included.

- **Curated by:** Wenbin Wang and Lu Mi
- **Paper:** *Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding*; [project page](https://wenbinwang12.github.io/RebindEval/)
- **Code:** [WenbinWang12/RebindEval](https://github.com/WenbinWang12/RebindEval)
- **Problem generator:** [facebookresearch/iGSM](https://github.com/facebookresearch/iGSM) (MIT License), commit `a1ed1d04`
- **Models trained on it:** [RebindEval models](https://huggingface.co/collections/WUrbane/rebindeval-models-6b02e99f64daa99e5a95a36a) (the `igsm-*` repositories)
- **Language:** English
- **License:** CC BY 4.0

## Example

A Rebind problem (`probes` / `G2`); the prompt is shown with the problem shortened:

```text
Solve the problem. All arithmetic is modulo 23; report residues from 0 to 22. Use the demonstrated Define/so solution format and finish with a separate line "Answer: n".

Problem:
The number of each Cultural Heritage District's Peapod equals the difference of each Victorian District's Shipt and each Cultural Heritage District's Bigbasket. The number of each Cultural Heritage District's Shipt equals 0. The number of each Cultural Heritage District's Bigbasket equals 16. ... How many Peapod does Cultural Heritage District have?

Solution:
```

Target:

```text
 Define Cultural Heritage District's Bigbasket as a; so a = 16. Define Victorian District's Peapod as b; so b = 5 * a = 5 * 16 = 11. Define Victorian District's Bigbasket as c; so c = 10 * b = 10 * 11 = 18. Define Victorian District's Shipt as d; so d = 9 * c = 9 * 18 = 1. Define Cultural Heritage District's Peapod as e; so e = d - a = 1 - 16 = 8.
Answer: 8
```

## Quick start

```python
from datasets import load_dataset

train = load_dataset("WUrbane/rebindeval-igsm-v1", split="train")                      # 16,384 training rows
seen = load_dataset("WUrbane/rebindeval-igsm-v1", "probes", split="G1")                # Seen
rebind = load_dataset("WUrbane/rebindeval-igsm-v1", "probes", split="G2")              # Rebind
order = load_dataset("WUrbane/rebindeval-igsm-v1", "schedules", split="k0_s20261021")  # one training block
```

A model is trained on the rows of `train` in the order of a schedule (see *Training schedules*), not in file order.
The model input is `prompt`, which ends with `Solution:`, and the training target is `target`. The paper encodes
prompts without a beginning-of-sequence token and decodes greedily with at most 768 new tokens.

## Supported tasks

- **Text generation / step-by-step reasoning.** Given `prompt`, generate `target` (the solution and the final answer).
- **Scoring.** Three scores are used with this dataset:
  - *official check* (the score of the paper): the official iGSM checker accepts the solution before the answer line;
    it parses every `Define` step and rejects, for example, a reused or undefined symbol, a step that does not match
    the problem and a wrong calculation. The generator record in `source_record` holds what the checker needs;
  - *exact match*: the generated solution equals `target`;
  - *final answer*: the number after `Answer:` equals `answer`.

## Dataset structure

### Terminology

| term | meaning |
|---|---|
| family | a fixed iGSM dependency structure over entity names. There are 16 families (`q0_f0` to `q3_f3`), each with 2 to 4 layers of 2 to 4 entities, 4 to 12 entity names and 4 to 12 premises; every problem asks for a quantity that takes five operations. |
| parent | a family with its constants fixed. 256 training parents per family, plus held-out parents for the test sets. |
| assignment (name map) | a permutation of the entity names within each layer. Twelve families have 8 training assignments, two have 4 and two have 2. |
| surface | an assignment together with a sentence (premise) order. Each family has 8 training orders. |
| variant | a parent shown under one surface. Every training parent has four variants (`variant_id` 0 to 3). |
| tier | an index from 0 to 3; each tier holds four families. |
| level | the number of training exposures a family receives in a schedule: 10,240, 512, 128 or 32. |

### Configurations and splits

| config | split | file | rows | content |
|---|---|---|---|---|
| `default` | `train` | `data/train.jsonl` | 16,384 | 16 families x 256 parents x 4 variants |
| `default` | `validation` | `data/dev_monitor.jsonl` | 128 | held-out parents on a training surface (8 per family), used to monitor the loss during training |
| `probes` | `M` | `probes/M.jsonl` | 256 | **memorized** items: training rows, 16 per family |
| `probes` | `G1` | `probes/G1.jsonl` | 256 | **new problems, seen surface**: 16 held-out parents per family under a training assignment and order |
| `probes` | `G2` | `probes/G2.jsonl` | 576 | **new problems, new assignments**: the G1 parents and order under held-out assignments; 48 rows per family in the 10 families with six held-out assignments, 16 in the 6 families with two |
| `selection` | `test` | `probes/S.jsonl` | 2,304 | panel for hyperparameter selection, in 14 families: further held-out parents under held-out assignments (`namex`: training order, `bothx`: held-out order). The two families with only two training assignments have no selection rows. |
| `schedules` | `k<r>_s<seed>` | `schedules/schedule_k<r>_s<seed>.jsonl` | 43,648 each | training order for rotation `r` (0 to 3) and order seed (20261021, 20261022, 20261023) |

The assignments of G2 occur neither in training nor in the selection panel, so G2 is not used for any selection.
Unlike VarTrace, an iGSM family has few names and its training assignments already place most names in most roles,
so 93% of the role–name pairs of a G2 problem occur in training; G2 changes the assignment as a whole.

### Names used in the paper

| config / split | name in the paper | rows |
|---|---|---|
| `probes` / `M` | **Train** | 256 |
| `probes` / `G1` | **Seen** | 256 |
| `probes` / `G2` | **Rebind** | 576 |
| `selection` / `test` | **Val** (its two halves are `namex` and `bothx`) | 2,304 |

A block of the paper is one schedule: rotation `k` (0 to 3) with order seed 20261021, 20261022 or 20261023, written
`k<r>-o<last two digits of the seed>` in run names.

### Training schedules

A model is not trained on `train.jsonl` in file order. A schedule lists 43,648 training events (682 optimizer steps
of 64 events). In rotation `k`, a family of tier `t` receives `LEVELS[(t + k) mod 4]` exposures with
`LEVELS = [10240, 512, 128, 32]`, so over the four rotations every family is seen at every frequency level.
Families at levels 128 and 32 use the first 128 or 32 parents of a fixed per-family order (nested subsets); level
512 shows all 256 parents twice and the top level all 256 parents 40 times. Events are shuffled with the order seed.

Each schedule row refers to a training row by `id`.

### Data fields

Common fields (`default`, `probes`, `selection`):

| field | type | description |
|---|---|---|
| `id` | string | unique row identifier |
| `family_id` | string | `q0_f0` to `q3_f3` |
| `parent_id` | string | identifier of the parent problem |
| `variant_id` | int | index of the surface variant of the parent |
| `tier`, `tier_name` | int, string | tier of the family (`head`, `upper_middle`, `lower_middle`, `tail` for tiers 0 to 3) |
| `condition` | string | `train`, `seen`, `name`, `namex` or `bothx` |
| `split` | string | `train` or `dev` (held-out parents) |
| `prompt` | string | instruction and problem text, ending with `Solution:` |
| `target` | string | gold solution with `Define` steps, then `Answer: <value>` |
| `answer` | int | value of the queried quantity (0 to 22) |
| `problem`, `solution` | string | problem text and solution steps without the instruction and the answer line |
| `canonical_symbol_map` | dict | renaming of the generator's temporary symbols to `a`, `b`, `c`, ... in order of definition |
| `name_mapping_index`, `name_mapping_sha256` | int, string | index and hash of the assignment |
| `order_index`, `order_signature_sha256` | int, string | index and hash of the sentence order |
| `transformation` | dict | the layer permutations and the premise order applied to the generated problem |
| `source_record` | dict | the generator record: settings, seed, program, official solution and checks |
| `source_commit` | string | commit of the iGSM generator |
| `protocol`, `source_protocol`, `symbol_scheme` | string | versions of the construction |
| `math_instance_key`, `numeric_graph_hash`, `mathematical_invariant_sha256`, `joint_surface_sha256`, `official_solution_sha256`, `problem_sha256`, `surface_plan_sha256` | string | hashes used by the audits |

Additional fields: `probe` and `probe_unit` (probes and selection; the unit used for unit-level averaging) and
`selection_condition` (selection: `namex` or `bothx`).

Schedule fields: `position` (event index), `id`, `parent_id`, `family_id`, `variant_id`, `tier`, `level`
(index of the frequency level of the family in this rotation), `family_exposures`, `parent_occurrence_index`,
`name_mapping_sha256`, `order_signature_sha256`.

## Dataset creation

### Curation rationale

Natural-language reasoning benchmarks do not allow the computation and its surface form to be varied independently,
and they cannot guarantee that a test item is new. Built on the iGSM generator, this dataset controls which
computations and which name assignments occur in training, how often each family is seen, and which assignments are
held out, while keeping the problems in natural language.

### Source data

Every problem is generated by the official iGSM generator at commit `a1ed1d04` with `op = 5`, `max_op = 8`,
`max_edge = 12`, `perm_level = 5`, `detail_level = 0` and `be_shortest = True`. Every evaluation problem is rebuilt
by the generator from its parameters, and its gold solution passes the official check. The files are published byte
for byte as they were used in the paper's runs; `MANIFEST.json` lists every file with its row count and SHA256, and
the training and evaluation code checks these hashes.

### Annotations

There are no human annotations. Gold solutions and answers come from the generator and are verified by the official
checker.

### Personal and sensitive information

None. Entity names come from the vocabulary of the iGSM generator.

## Considerations for using the data

- The problems are synthetic and narrow by design (arithmetic modulo 23 over a few quantities). Results on this
  dataset measure the tested behaviour in this controlled setting and do not by themselves establish it for other text.
- G2 is a report-only panel. Use the `selection` config for any choice of hyperparameters.
- The frequency levels are a property of a schedule, not of a training row: use the schedules when the exposure
  count of a family matters.

## Additional information

### Licensing information

CC BY 4.0. The problem texts are produced with the iGSM generator of Ye et al.
([facebookresearch/iGSM](https://github.com/facebookresearch/iGSM), MIT License, Copyright (c) Meta Platforms, Inc.
and affiliates); please also cite their paper.

### Citation

```bibtex
@misc{rebindeval2026,
  title  = {Same Fit, Different Bindings: Muon and AdamW Diverge on Variable Rebinding},
  author = {Wang, Wenbin and Mi, Lu},
  year   = {2026},
  url    = {https://wenbinwang12.github.io/RebindEval/}
}

@inproceedings{ye2024physics,
  title     = {Physics of Language Models: Part 2.1, Grade-School Math and the Hidden Reasoning Process},
  author    = {Ye, Tian and Xu, Zicheng and Li, Yuanzhi and Allen-Zhu, Zeyuan},
  booktitle = {International Conference on Learning Representations},
  year      = {2025}
}
```

### Contact

Please open an issue in the [code repository](https://github.com/WenbinWang12/RebindEval).
