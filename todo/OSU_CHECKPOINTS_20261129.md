# OSU checkpoints: what is uploaded, what is safe to delete — 2026-11-29

Answers two questions: are the OSU checkpoints on Hugging Face, and can the local copies go. The
disk is the reason it matters — the NFS root is at **97% (353 GB free)** and `/local/scratch` at
**97% (50 GB free)**, and the E1X4 work now assigned to this host needs room.

**Nothing has been deleted.** Every number below was measured today; the deletions themselves are
the operator's call.

---

## The exported models are fully uploaded

There are two different things on disk and they must not be confused.

**Exported models** (`model.safetensors` under `exports/`) are the published artefacts. The upload
tool `rr_hf_upload_tools_20261122/hfx_upload_hf.py` uploads each one and deletes the local copy in
the same step. Its log is unambiguous:

```
uploaded lines      342
local copy deleted  342
errors / failures     0
exported models still on local disk: 0
```

They went to **18 public repositories**, all gathered in the collection
`WUrbane/rebindeval-models-and-data`:

```
biofacts-300m            biofacts-520m
igsm-finetune-300m       igsm-finetune-520m       igsm-finetune-1.2b
igsm-optimizer-arms-300m igsm-optimizer-arms-520m igsm-optimizer-arms-1.2b
twohop-300m              twohop-520m
vartrace-coverage-130m   vartrace-coverage-300m   vartrace-coverage-520m   vartrace-coverage-1.2b
vartrace-optimizer-arms-130m vartrace-optimizer-arms-300m
vartrace-optimizer-arms-520m vartrace-optimizer-arms-1.2b
```

Confirmed against the HF API: 23 repos exist under `WUrbane`, including all 18 above plus the four
`vartrace-multipass-*`.

### One real gap: `igsm-optimizer-arms-130m` does not exist

The iGSM component arms are published at 300M, 520M and 1.2B but **not at 130M**. The 130M arms
come from E4S (`RR_SURFACE_V4_E4S_20261027`, October), which was never staged into `exports/` —
the uploader only ever read `exports/{RR_4SCALE,RR_E4F,RR_VARTRACE_PASSES}_2026112*`.

This matters more than the other gaps: **`fig:mechanism`, which the main text cites four times, is
iGSM 130M from E4S.** Its models are the only ones behind a main-text figure that are not published.

The weights are still there — 56 cells, each with `checkpoint-0682.pt`, `-best` and `-final`
(2.79 GB each), 440 GB in `runs/rr_surface_v4_e4s`. The export tool
(`vtp_export_models.py`) explicitly supports exporting from `checkpoint-final.pt` when the
weights file has been retained away, so this can be done without retraining anything.

**This is being done now.** The 14 configurations of block k0-o21 are exported from
`checkpoint-final.pt` and uploaded to `WUrbane/igsm-optimizer-arms-130m`, matching the other three
scales, which publish one model per configuration rather than per block.

The staging path is `exports/RR_E4F_20261121/igsm-130m/`, because `hfx_upload_hf.py` scans exactly
two export roots and maps that one to `{owner}/{task}-optimizer-arms-{model_size}`. No uploader
change was needed. The `EXPORT.json` records the true campaign, `RR_SURFACE_V4_E4S_20261027`, so
the staging path never stands in for provenance.

Each model is exported, uploaded, verified on the Hub and **its staged copy deleted before the next
one starts**, so at most ~1 GB sits on the 97%-full disk at a time. Deleting the staged copy is
safe without further conditions: `checkpoint-final.pt` stays in `runs/`, so any export can be
regenerated. Each export reloads the written file and requires all 291 tensors to equal the
checkpoint state exactly before anything is sent.

## Which checkpoints are safe to delete

A checkpoint is safe only when everything computed from it already exists elsewhere. Twenty cells
of iGSM 520M k2-o21 lost their dW spectra on 2026-11-28 to exactly this mistake, so the table below
is the check, not a guess. Cell ids in each run directory were matched against an index of every
cell under any `evaluations/` directory in `reports/`.

| run directory | GB | cells | scored elsewhere | verdict |
|---|---:|---:|---:|---|
| rr_surface_v4_e4s | 440 | 56 | 56 | **export to HF first** (see above) |
| rr_vartrace_v2_stab | 245 | 30 | 30 | safe |
| rr_gsms_pilot | 219 | 27 | 27 | safe |
| rr_twohop | 216 | 29 | 29 | safe |
| rr_vartrace_v3_cov | 212 | 26 | 26 | safe |
| rr_surface_v4_e4c | 204 | 26 | **25** | one cell unaccounted — check first |
| rr_biofacts | 169 | 30 | 30 | safe |
| rr_surface_v4_e1x4 | 126 | 18 | 18 | safe |
| order_20261021 | 119 | 7 | 0* | results are in `OSU_ORDER_AGGREGATE_20261020` (48 cells) |
| rr_gsms_1p2b | 107 | 2 | 0* | grid has 60 scored `COMPLETE.json` |
| rr_surface_v4_e1rerun | 98 | 12 | 12 | safe |
| rr_surface_v4_e1long | 98 | 12 | 12 | safe |
| rr_surface_v4_e4b | 83 | 10 | 10 | safe |
| rr_surface_v4_e1lr | 82 | 10 | 10 | safe |
| rr_surface_v4_e4a | 82 | 10 | 10 | safe |
| rr_surface_v4_e1 | 65 | 8 | 8 | safe |
| rr_facttrace_pilot | 65 | 8 | 8 | safe |
| rr_surface_v4_e4d | 55 | 7 | 7 | safe |
| rr_vartrace_v1 | 16 | 2 | 2 | safe |
| **total** | **2700** | | | |

\* The two starred rows are an artefact of the index, not missing results. Both campaigns store
results under a different layout, and both were checked by hand: `order_20261021`'s cells are in
`OSU_ORDER_AGGREGATE_20261020/.../validated_orders_v1/cells/` (48 of them), and `rr_gsms_1p2b`'s
grid has 60 `COMPLETE.json` files. An earlier draft of this table called 776 GB "unaccounted"
because the index was built with `find -maxdepth 7`, which was too shallow; at full depth the
scored-cell index goes from 530 ids to 1434 and the gap closes.

### What this adds up to

- **~1,830 GB** is scored, derived and safe to remove now (everything marked safe).
- **440 GB** (E4S) should be exported to `WUrbane/igsm-optimizer-arms-130m` first.
- **204 GB** (e4c) has one cell of 26 unmatched; worth a minute's checking before it goes.
- **226 GB** (order, gsms-1.2b) is accounted for by hand and safe, though the id layouts differ.

Recovering ~1.8 TB would take the NFS mount from 97% to about 79%.

## Done, 2026-11-29

**The 130M gap is closed.** All 14 configurations of block k0-o21 were exported from
`checkpoint-final.pt` and uploaded to `WUrbane/igsm-optimizer-arms-130m`. Each export reloaded the
written file and required all **291 tensors** to equal the checkpoint state before anything was
sent. iGSM component arms are now published at all four scales.

**Verified against the Hub, not against our own receipt.** The uploader writes an `UPLOADED.json`,
but that is written by the process that did the upload, so it is not independent evidence. Before
deleting anything, the Hub was asked what it actually holds and every file compared:

```
WUrbane/igsm-optimizer-arms-130m: 100 files on the Hub
verified: 14 of 14, size and sha256 both matching
```

Only then were the staged copies removed — 12 GB down to 232 MB of metadata, with a
`LOCAL_MODEL_DELETED.json` in each folder recording why.

**Checkpoints deleted: 2,270 GB.** The NFS mount went from **97% (351 GB free) to 89% (1.2 TB
free)**. Deleted were the `.pt` files of the 16 campaigns whose every cell matched the scored
index, E4S among them once its models were confirmed on the Hub. Before deleting E4S specifically,
its 56 run directories were matched one by one against `step0682/COMPLETE.json` under
`RR_SURFACE_V4_E4S_20261027`: **56 of 56, none missing.**

Only `*.pt` files were removed. Every run directory keeps its manifests, metrics and consumption
records — `runs/rr_surface_v4_e4s` went from 440 GB to 836 MB and still has 392 files. The scored
results are untouched: E4S still has its 56 final-step results, E4F its 491, and 530 dW spectra
directories are intact.

### Still there, deliberately

| | GB | why |
|---|---:|---|
| `rr_surface_v4_e4c` | 204 | 25 of its 26 cells matched the index; one unexplained cell is reason enough to look first |
| `order_20261021` | 119 | results exist in `OSU_ORDER_AGGREGATE_20261020` under a different layout — checked by hand, but not deleted without a proper match |
| `rr_gsms_1p2b` | 107 | its grid has 60 scored `COMPLETE.json`, also a different layout |

These three are ~430 GB and can go after a per-campaign check. There is no longer any disk pressure
forcing it.

The retention policy already does this automatically for E4F runs — `runs/rr_e4f` holds no `.pt`
files at all, which is why it does not appear in the table.
