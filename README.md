# RebindEval

**Does Muon’s advantage in associative memory extend to reasoning?**

[Project page](https://wenbinwang12.github.io/RebindEval/) · [Models and data on Hugging Face](https://huggingface.co/collections/WUrbane/rebindeval-models-and-data-6b02e99f64daa99e5a95a36a)

This repository accompanies a controlled study of optimizer-dependent learning and transfer. Models pretrained with AdamW or with Muon are fine-tuned with AdamW or with Muon on rule-generated reasoning tasks. The protocol separates fitting from reuse by pairing training probes with new numerical instances, renamed entities, counterfactuals, and multi-step compositions.

The project is organized around four ideas.

- **Matched probes** keep the computation fixed while changing the information the model must use.
- **Source and optimizer pairs** distinguish effects that come from pretraining from effects that arise during adaptation.
- **Mechanism follow-ups** inspect components, spectra, prefix rescue, and coverage variants.
- **Audit-first releases** preserve manifests, hashes, evaluation contracts, and explicit evidence status.

## Repository map

- [`docs/`](docs/) contains the project page (served by GitHub Pages).
- [`designs_4scale/`](designs_4scale/) contains the four-scale experiment specifications.
- [`designs_mechanism/`](designs_mechanism/) contains the specification of the component and spectral arms (`DESIGN_E4F.json`, registered before any of its runs; SHA256 `e069630bc545041ac5ebad775acdc11916c0153d0ab45ecbf6f9289e76e7b025`).
- [`analysis/`](analysis/) contains the curated public protocol summary.
- [`hf_dataset_cards/`](hf_dataset_cards/) contains draft dataset cards for review.
- [`tools/`](tools/) is a reference copy of the experiment machinery — the chain and registration
  scripts, the frozen per-task trainer and evaluator code, every env file that has run, the packaging
  and figure tools. `tools/SHA256SUMS.txt` records each file, and marks the 33 that are byte-identical
  to the hashes the frozen campaigns registered. Reference only: the copy that runs is on the servers.
- [`todo/`](todo/) is the work queue for compute that is available but not yet used: what to run, on which blocks, in which order, with the env files, the acceptance tests and the measured state the plan rests on. Start at [`todo/README.md`](todo/README.md).

Large run outputs, checkpoints, archives, generated row-level data, local sessions, and host-specific runtime files are intentionally excluded. The experimental record remains auditable through the manifests and reports that are selected for release.

## Models and data

Fine-tuned models are published on Hugging Face, one repository per experiment and model size, one subfolder per setting. Every subfolder is a complete model directory with a model card and an `EXPORT.json` that records hyperparameters, hashes, and the base model. The collection linked above lists all of them.

| repositories | content |
|---|---|
| `vartrace-multipass-{130m,300m,520m,1.2b}` | VarTrace, 1 to 8 passes over the training set |
| `vartrace-optimizer-arms-130m` | VarTrace, which hidden matrices Muon updates (component arms) |
| `vartrace-coverage-{130m,300m}` | VarTrace coverage variant |
| `igsm-finetune-{300m,520m,1.2b}` | iGSM fine-tuning |
| `biofacts-{300m,520m}`, `twohop-300m` | BioFacts and TwoHop fine-tuning |

Repository names are provisional, and some of the repositories listed here are still being uploaded. Further sizes are added as their runs finish. The datasets are being prepared for release; their draft cards are in [`hf_dataset_cards/`](hf_dataset_cards/).

## Citation

The manuscript title is **Does Muon’s Advantage in Associative Memory Extend to Reasoning?** The citation block will be added with the final bibliographic metadata.

## Status

The evidence base is still being extended across model scale and task family. The page marks ongoing work separately from completed analyses so that preliminary observations are not presented as final claims.
