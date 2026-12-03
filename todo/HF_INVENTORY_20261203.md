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

**Not touched, and now confirmed as not touchable.** H100X replied on 2026-12-03
(`H100X_CHECKPOINT_NEEDS_REPLY_20261203.md`): this repo is its live destination, its watcher had
**64 VarTrace cells archived at 08:46 UTC today**, and the instruction is explicit --

> Do not silently select that destination for VT3H or change repository visibility.

So the 2.5 TiB is neither waste to clear nor ours to hide. It is an in-flight archive, and *both*
candidate actions on it -- delete, and make-private -- are refused from the other side. The
visibility question is still real (280 cells of raw training state are world-readable because a
quota forced it, not because anyone chose it), but it is the operator's to settle with H100X, not
part of a tidy-up.

**Consequence for the disk problem: none of this storage can be recycled.** The 2.5 TiB stays, so
the VT3H archive is additive on top of it.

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

* **The first cell is archived and its receipt passes.** `rrvt3h-300m-w0-anchor_cov-A-adamw-lr1e-4`,
  step 682: one unique object of **5,989,121,316 bytes** behind three aliases
  (`checkpoint-0682.pt`, `-best.pt`, `-final.pt`), which are hardlinks, so 5.58 GiB and not
  16.7 GiB. 15 parts, **15 of 15 remotely verified** at pinned revision `d4f29101`, manifest read
  back independently, `private`, `local_checkpoints_retained: true`. Private repo creation works,
  so the 11-28 quota exhaustion does not block a new one. Whether 1.63 TiB *fits* is still unknown.
* **Throughput is now measured, and it is the uplink.** The first cell's receipt implies 233 s for
  5.58 GiB (25.7 MB/s); that is contaminated and must not be quoted. A ~26-minute 2-worker run was
  killed by a dropped SSH connection between 08:33 and 08:59 UTC, HF parts are content-addressed,
  and the relaunch skipped whatever was already remote. A second, **never-attempted** cell was then
  timed, and measured three independent ways:

  | measurement | result |
  |---|---|
  | `/proc/net/dev` eth0 TX, 30 s sample, 4 workers | **0.89 MB/s aggregate** |
  | the uploader's own per-part counters | 0.23-0.96 MB/s per part, same total |
  | 64 MB POST to an unrelated endpoint, concurrently | 0.56 MB/s, i.e. it took a share of the same pipe |

  **4 workers is no faster than 2.** That rules out concurrency as the cause: the ceiling is the
  host's egress, roughly 1.5-3 MB/s shared, not the number of connections and not the choice of
  mirror. A 64 MB POST to `speed.cloudflare.com` ran at 0.56 MB/s while the archiver held
  0.89 MB/s -- the two sum to about the whole pipe.

  What that costs, at the measured 0.89 MB/s:

  | payload | time |
  |---|---|
  | one 300M cell (5.98 GB) | **~1.9 h** |
  | 300M stage, 48 cells (268 GiB) | **~3.8 days** |
  | the whole 1.63 TB grid | **~21 days** |

* **The mirror is also degraded right now**, which is separate from the ceiling and worse in the
  short term: `https://hf-mirror.com/api/whoami-v2` answered **503 on four of five probes** and
  timed out on the fifth. `https://huggingface.co` is still completely unreachable (http 000 after
  a 20 s connect timeout), so there is no second route to fall back to.

### The thing this breaks is the schedule, not the quota

Archive-then-delete was adopted to free disk before the 1.2B stage, which needs about 630 GB and is
roughly two days out. At 0.89 MB/s, uploading enough to free 630 GB takes **about 8 days**. So the
archive cannot deliver the disk in time, by a factor of four. This is not a quota problem and not a
mirror problem; it is arithmetic about the uplink.

Three options, none silently taken:

1. **Weights-only export** (`vtp_export_models.py` -> `hfx_upload_hf.py --delete-local`, the proven
   path below): ~1.9 GiB per cell instead of 5.58 GiB, so ~270 GiB for the grid and **~3.5 days** at
   this rate. Still slower than the 1.2B stage needs, and it gives up resumability -- the optimizer
   state is what a full checkpoint has and an export does not.
2. **Archive a subset** -- e.g. only the cells the paper reports -- and delete the rest against the
   evaluations already written, accepting that those cells become non-resumable.
3. **Free the disk without the archive**, i.e. delete 300M/520M checkpoints once their evaluations
   are written and accept the same loss of resumability, with the archive continuing behind it for
   whatever it manages to reach.

Option 3 is the only one that meets the 1.2B deadline. It is also the one the operator's recorded
instruction -- "upload to HF first, then delete" -- was specifically meant to prevent, so it is not
mine to take. **The 2.56 TB precedent is worth naming here:** H100X has uploaded 2.5 TiB from a
different host, which is why 1.63 TB looked routine. That host is not this host.

Nothing has been deleted. The archive keeps running in the meantime, so no time is lost either way.

---

## The alternative that already exists, for reference

`vtp_export_models.py` → `hfx_upload_hf.py --delete-local` is the proven path behind category 1:
hard-link the final weights, convert to an HF folder, **reload with transformers and compare every
tensor**, upload, delete the local copy. It is the same archive-then-delete shape, at ~1.9 GiB per
cell instead of 5.6 GiB, and it puts the result where the other 22 repos are. Recorded here because
it is the fallback if throughput rules out full checkpoints.

Raw data: `HF_INVENTORY.json` on the A100 at `/home/wenbin/Muon_reasoning/`.
