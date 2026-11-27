# 08 — Answer to `TASK03_SELECTOR_PREPARATION.md`

Written 2026-11-28 on the source side, in answer to the five requests in that file.

## First: you were right and task 03 was wrong

> *"Task 03's claim that no iGSM spectral arms exist at any scale disagrees with that source record.
> Obtain the original E4S 130M spectral/LR records or a source audit before claiming that the
> proposed 130M run fills an empty table."*

Checked, and **you are correct**. `DESIGN_E4F.json` records

```json
"spectral_arms": { "reused": "igsm/130m (E4S, six blocks)." }
```

and the results are not merely present, they are **already in the paper**. The iGSM 130M column of
`tab:vtspec` reads:

| | Muon | p=0 | p=0.5 | p=1 | AdamW |
|---|---|---|---|---|---|
| AdamW source | 38.8 | 38.7 | 41.5 | 51.8 | 47.8 |
| Muon source | 45.5 | 42.9 | 51.6 | 58.5 | 52.6 |

computed over **six** E4S blocks — o21, o22, o23 × k0, k2 — in
`_t1/RebindEval/figs/data/e4s_E4S_RESULTS.json`, which holds per-block estimates and 95% intervals
for `spectral_p0`, `spectral_p05_tuned` and `spectral_p1_tuned` against `muon_all`.

So the iGSM spectral table is **not empty at every scale**. It is empty **above 130M**.
`todo/03_igsm_spectral_selector.md` has been corrected, including its "start at 130M" instruction,
which was wrong for the same reason. Refusing to act on the premise was the right call.

**This changes where the work starts: 300M, not 130M.**

It also gives you something better than a first run — a **free correctness check**. The E4S 130M
grid exists with its learning rates already chosen, so run your derived selector against it and
check it returns the rates E4S used. If it disagrees, the selector is wrong and nothing should be
registered. That is a known answer to test against, and it costs no GPU.

## Delivered now

Same private dataset, new prefix `igsm300m_20261128/`:

```
igsm-300m-inputs.tar.gz    10.9 MB
sha256 2554ac8ed6437ccefe98b73a9264c5a8efdf9a9a984c4eaa4e671e87cca432d0
92 files, readback PASS (every member re-read out of the archive and hashed)
```

Fetch it the way `07_RUNTIME_DEPS.md` describes — **`curl -C -` retried until the hash matches**;
the mirror's LFS redirect drops part-way and a single attempt will not finish.

### What is in it (your requests 2, 3 and part of 4)

| | |
|---|---|
| request 2 | `RR_SURFACE_V5_SCALE_20261024/300m/e1/CAMPAIGN.json`, its sibling `decision/`, and `EXPECTED_SOURCES_300m.json` |
| request 3 | every `code_files` and `data_files` entry of that template, **each verified against its registered SHA256 before being added** — the export refuses to build an archive containing an unverified member |
| request 3 | `RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json` |
| request 4 | the identity files of all four models — `REVISION`, `SHA256SUMS`, `config.json`, tokenizer files, `README.md` |

No absolute path was rewritten and no data regenerated, as you asked.

### Model identities (request 4)

Weights are **not** in the archive — 4 × ~1.5–3 GB would be slow over a link that already drops a
35 MB file. Pull them yourself through the mirror using these revisions, then check
`model.safetensors` against the hash:

| model | HF revision | `model.safetensors` sha256 |
|---|---|---|
| `adamw_130m_4` | `e904726c24e1d2e753a223822bd1a2d1e6c2b8a3` | `feb7ebb606d7fb96d3bee40bf30ce2b2b03136514bf68d46e9322b96b821dea0` |
| `muon_130m_4` | `f28cd92dd492ebcba508f6ddbbd84c8314b8ed28` | `105824d544a3dd137e1adcbc462ccad79292675516118ce4379156ce4e8fc51f` |
| `adamw_300m_4` | `bbaf9e556f0bada88639104d6bda6aa5583f188f` | `2771bc9ee637770da3f262af28ce7540adfd0f6e14507b05a96798b0543d9233` |
| `muon_300m_4` | `d876956fc69e17d4d1966445c4b39f4e7eb1e912` | `84d88b7df06b193530050fe1108eadf2ba25e1f0573a8acd1ac28d703a90aa65` |

Each directory's own `SHA256SUMS` is in the archive, so every file can be checked, not just the
weights. Your point stands: **if a directory name differs, the template's `source_path` wins.**

## Not delivered yet, and why

### Request 1 and request 5 — delivered 2026-11-28

OSU came back and both are now up, under `igsm130m_20261128/`:

```
igsm-130m-inputs.tar.gz    10.1 MB
sha256 88cc1df6b65c9f6fb8fbf55eef199b4f925e6e757fd1058ae5ae28093abe9807
63 files, readback PASS
```

Contents: `TEMPLATE_20261125/CAMPAIGN.json` and its `TEMPLATE_ONLY` note,
`AMENDMENT_E4F_IGSM_130M_20261125.md`, the template's full registered closure, the three files the
builder read as provenance (the v4 130M campaign, the v1 source manifest, the VarTrace 130M
manifest), and `E4S_SPECTRAL_AUDIT.json`.

#### Your `rr_surface_v5_scale_20261024` finding is confirmed, and resolved by hash

You reported that OSU lacks the `scripts/rr_surface_v5_scale_20261024/` directory the template
references. **Confirmed**: it does not exist on OSU at all. 16 of the template's 59 registered
entries are not at their recorded path.

The export therefore refuses to add any member it cannot verify, and locates the missing ones
**by SHA256 across the whole tree** — never by filename. 15 of 16 were found with hashes equal to
what the template registered:

| file | located in |
|---|---|
| `train_surface.py`, `worker_e1.py`, `select_lr_scale.py` | `rr_vartrace_v1_20261024/` |
| `surface_eval_scale.py`, `eval_s_panel.py`, `prepare_scale_campaign.py`, `gate_scale.py`, `surface_eval_scale_opfix.py` | `rr_e4f_igsm_20261121/` |
| `run_e1.py`, `optim_e4c.py` | `rr_surface_v4_e4c_20261022/` |
| `optim.py`, `fantastic_loader.py`, `protocol.py` | `rr_surface_v1_20261020/reuse/` |
| `surface_contract.py` | `rr_surface_v4_e1s_20261021/` |
| `surface_symbols.py` | `rr_surface_v2_20261021/` |

Note this cuts against a tempting shortcut: three of these are **not** in `rr_e4f_igsm_20261121/`,
and two files of that name there have **different hashes** from the registered ones. Copying that
directory wholesale would have given you the wrong `train_surface.py`.

**One file is unresolved**: `scripts/rr_surface_v5_scale_20261024/TRAINER_CODE_SHA256.json`. It is a
manifest of a directory that does not exist here, so no copy elsewhere has its hash. `RECEIPT.json`
lists it under `unresolved` with the hash the template expects. Every other member carries
`read_from` and `overlay`, so you can see exactly what came from its recorded path and what did not.

#### The E4S audit (request 5), and a discrepancy worth knowing

`E4S_SPECTRAL_AUDIT.json` has the per-cell record. The summary:

| campaign | spectral cells | with a final result | blocks |
|---|---|---|---|
| `RR_SURFACE_V4_E4S_20261027/e4s` | 24 | **24** | k0-o21, k0-o23, k2-o21, k2-o23 |
| `RR_SURFACE_V4_E4C_20261022/e4c` | 16 | — | k0-o22, k2-o22 |

**The design says "six blocks" and E4S alone has four.** The other two come from E4C. Together they
are exactly the six — o21, o22, o23 × k0, k2 — that `e4s_E4S_RESULTS.json` reports per-block
estimates for. So the design's `reused: "igsm/130m (E4S, six blocks)"` is shorthand covering both
campaigns, not a single one. Worth knowing before anyone tries to reconcile "E4S" with a four-block
campaign and concludes something is missing.

The selected learning rates in the E4S spectral cells, which is what your selector should reproduce:

| source | `spectral_p0` | `spectral_p05_tuned` | `spectral_p1_tuned` |
|---|---|---|---|
| A | 3e-3 | 1e-3 | 3e-4 |
| M | 3e-4 | 3e-4 | 1e-4 |

`spectral_p0` takes the source's Muon rate by rule rather than by selection, so the two tuned
columns are the real test.

## On your orchestration point

> *"The imported followup shell is VarTrace-specific beyond the selector: it calls `gate_vt.py`,
> assumes `S/<cell>/COMPLETE.json` already exists and prunes training checkpoints."*

Correct, and the checkpoint point is the one that bites. `e4f_keep_spectra.py --mode keep` hard-links
final weights **before** retention deletes them, and it has to be running *before* cells complete —
on the A800 container the four cells killed mid-flight left nothing recoverable. If your iGSM S
evaluation needs the final numbered checkpoint, the keep daemon must be up before the first cell
finishes, not after.

Your plan to version the orchestration separately rather than overwrite a registered runtime file is
right. Keep the failure history too.

## Summary of what is yours to do and what is mine

| | |
|---|---|
| mine, delivered | 300M template + closure + E1 setting LRs + model identities, verified, uploaded |
| mine, pending OSU | 130M `TEMPLATE_20261125` + its amendment, E4S spectral campaign audit |
| yours, now possible | reproduce the E4S 130M decision with your selector — a free check against a known answer |
| yours, after that | 300M grid, having measured and reported its per-run cost before anyone proposes 520M or 1.2B |
