# Hugging Face inventory under `WUrbane` — 2026-12-03

Measured today through `hf-mirror.com`. **Nothing has been deleted or made private.** Every size
below is an independent sum of per-file LFS sizes, because the `usedStorage` field came back empty
on this endpoint and a number that cannot be cross-checked should not drive a deletion.

**Total: 3.9 TiB over 30 repositories. 25 of them are public.**

---

## The two categories are completely different things

### 1. Published artefacts — keep. ~1.3 TiB, 22 public model repos

These hold `model.safetensors` exports (fine-tuned weights plus config and tokenizer, no optimizer
state). They are the paper's released models, collected in
`WUrbane/rebindeval-models-and-data`, which `README.md` links from line 5.
`todo/OSU_CHECKPOINTS_20261129.md` records the upload: 342 models, 0 errors, local copy deleted in
the same step.

| repo | size | safetensors |
|---|---:|---:|
| igsm-optimizer-arms-1.2b | 215.4 GiB | 36 |
| vartrace-optimizer-arms-1.2b | 214.9 GiB | 36 |
| vartrace-optimizer-arms-520m | 125.1 GiB | 42 |
| igsm-optimizer-arms-520m | 107.3 GiB | 36 |
| vartrace-multipass-1.2b / vartrace-coverage-1.2b | 95.5 GiB each | 16 each |
| vartrace-optimizer-arms-300m | 78.1 GiB | 42 |
| igsm-optimizer-arms-300m | 66.9 GiB | 36 |
| vartrace-multipass-520m / vartrace-coverage-520m | 47.7 GiB each | 16 each |
| vartrace-optimizer-arms-130m | 41.6 GiB | 42 |
| vartrace-multipass-300m / vartrace-coverage-300m | 29.8 GiB each | 16 each |
| igsm-finetune-1.2b | 23.9 GiB | 4 |
| vartrace-multipass-130m | 16.1 GiB | 16 |
| igsm-optimizer-arms-130m | 13.9 GiB | 14 |
| biofacts-520m, igsm-finetune-520m, twohop-520m | 11.9 GiB each | 4 each |
| vartrace-coverage-130m | 7.9 GiB | 8 |
| biofacts-300m, igsm-finetune-300m, twohop-300m | 7.5 GiB each | 4 each |

These are the ones that *should* be open. Nothing here looks like waste.

### 2. A backup archive — the whole problem. 2560.4 GiB, **public**

`WUrbane/rebindeval-h100x-results-20261128`, 7573 files:

* **7562 files under `checkpoints/`** — full *training-state* checkpoints (model **plus optimizer
  state**) of 280 E4F ablation cells, split into ~400 MiB content-addressed parts. This is
  **2.5 TiB, two thirds of all storage in the account.**
* 10 result/spectra ZIPs and ~560 JSON manifests and receipts, which are small.

Two things about it are worth stating plainly:

**It is public, and that was not the intent.** `archive_h100x_checkpoints.py` says so in its own
source: `'public' was authorized 2026-11-28 after the private storage quota was exhausted; the
default stays private`. So visibility was forced by quota, not chosen. 280 cells of raw training
state for an unpublished ablation are currently world-readable.

**It is not a publication artefact.** Nobody re-uses an optimizer state; it exists so a cell can be
resumed or re-evaluated. The published equivalent is already in category 1.

**Not touched.** It is cited 27 times in this repository and is the live transfer channel for the
H100X session, so deleting or hiding it would break another session's work mid-flight. Awaiting
that check.

### 3. Small and unrelated

| repo | size | private | note |
|---|---:|---|---|
| `rebindeval-transfer-20261127` | 0.2 GiB | yes | transfer tarballs, cited 17×, in use |
| `vartrace-v1` | 0.2 GiB | yes | the benchmark data |
| `icml2027-gla376`, `icml2027-gdn376` | small | yes | **a different project** — not touched |
| `mass-cap-la-tsweep-376m-10B` | 11.6 GiB | no | **a different project** — not touched |

---

## What this changes about the VT3H upload

The plan was to archive 1.63 TiB of VT3H full training-state checkpoints. That is *the same
category of object* as the 2.5 TiB above, and it would take the account to 5.5 TiB.

The operator has confirmed full checkpoints anyway, so that is what runs. Two measured facts go
with it, and the second is the serious one:

* **Private repo creation works.** `WUrbane/rebindeval-vt3h-checkpoints-20261203` was created
  private, so the 11-28 quota exhaustion does not block creating one. Whether 1.63 TiB *fits* is
  still unknown and is what the staged first cell is for.
* **Upload throughput is about 0.7–0.9 MB/s**, against 10–13.5 MB/s download, measured on the first
  cell with 2 workers. If that is the sustained rate, 1.63 TiB is **roughly 3 weeks of continuous
  uploading**, not the 2–4 days estimated from the download figure. Re-measuring with 4 workers now.

If the rate does not improve materially, full-checkpoint archiving of the whole grid is not viable
on this link regardless of quota, and the choice becomes: export weights only (~270 GiB, about 4
days at the same rate), archive a subset, or free the disk another way. That is a decision to bring
back rather than silently resolve.

---

## The alternative that already exists, for reference

`vtp_export_models.py` → `hfx_upload_hf.py --delete-local` is the proven path behind category 1:
hard-link the final weights, convert to an HF folder, **reload with transformers and compare every
tensor**, upload, delete the local copy. It is the same archive-then-delete shape, at ~1.9 GiB per
cell instead of 5.6 GiB, and it puts the result where the other 22 repos are. Recorded here because
it is the fallback if throughput rules out full checkpoints.

Raw data: `HF_INVENTORY.json` on the A100 at `/home/wenbin/Muon_reasoning/`.
