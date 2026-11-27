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

### Request 1 — the 130M `TEMPLATE_20261125`

```
reports/RR_E4F_20261121/igsm/130m/TEMPLATE_20261125/CAMPAIGN.json   not on the A100
```

It exists only on OSU storage, which has been unreachable from here for the last several attempts
(the two VPNs this machine needs are mutually exclusive, so OSU and the other hosts take turns).
It will go up under its own prefix when OSU is next reachable.

**It cannot be rebuilt elsewhere, and the attempt to do so is worth recording.** All four inputs
`make_igsm130_e4f_template.py` needs are reachable — three on the A100, and the 1.2B scale-study
campaign from the hash-verified `osu-complete.tar.gz` (`23c00fa7…`, identical in both copies) — so a
rebuild was tried on the A100 with the script's root repointed, the one-line diff printed for audit.

The script stopped on its **first** assertion:

```
assert v4['data_root'] == v5['data_root'], 'the two campaigns read different iGSM data'
```

```
v4 data_root: /home/wenbin/Muon_reasoning/data/rr_surface_v4_E1s
v5 data_root: /research/nfs_liu_1736/wang.21020/Muon_reasoning/data/rr_surface_v4_E1s
```

Same data, different absolute prefix, because v4 is the A100's copy and v5 came from OSU. The
assertion is doing its job: a template built from two differently-rooted campaigns would carry mixed
absolute paths into every campaign registered from it. The original on OSU is internally consistent
in a way a rebuild here would not be.

So: **wait for OSU and ship the original bytes**, which is what request 1 asked for anyway. The
sandbox was removed and nothing on the A100 was written.

Worth knowing while you wait: that template was **built**, not inherited. `AMENDMENT_E4F_IGSM_130M_20261125.md`
records why — the v4 main-experiment campaign `RR_SURFACE_V4_E1S_20261021/e1` cannot serve as an E4F
template because it names no `evaluator` and no `trainer_protocol`, so the worker falls back to
`surface_eval_scale.py`, which reads a `trainer_protocol` the v4 schema does not have.
`make_igsm130_e4f_template.py` builds `TEMPLATE_20261125` from the **1.2B** scale-study campaign with
the 130M models, fp32, the 130M source manifest and `surface_eval_scale_opfix.py`. All 46 frozen code
files were verified byte-identical to the registered iGSM 1.2B E4F campaign.

That also answers part of request 5: **`surface_eval_scale_opfix.py` is the evaluator**, chosen so
that the E4F arms of every scale are scored by the same code. The same choice is recorded in the
1.2B env files you already have.

### Request 5 — the audit of the existing 130M spectral runs

Partly answered above from the design and the analysis file: six E4S blocks, results in the paper.
A full campaign-level audit (paths, per-cell status, stage timings for the cost measurement) needs
OSU and will come with request 1.

One caution on reading cost from those timings: the E4S 130M runs were fp32 at a different
microbatch from the 1.2B work, so their seconds-per-cell will not scale directly. Treat them as a
lower bound and measure 300M yourself before anyone commits to 520M or 1.2B.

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
