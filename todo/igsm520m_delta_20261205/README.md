# iGSM 520M inputs for H5 — a delta against the 300M closure

Built on the A100 on 2026-12-05 (about 05:00 CST) for task H5 of `../H100X_ASSIGNMENT_20261205.md`,
the iGSM spectral arms at 520M. Nothing on the A100 was modified; the export wrote only under `/tmp`.

## What was compared

The registered iGSM 520M components campaign of block k0-o22
(`reports/RR_E4F_20261121/igsm/520m/components/k0-o22/CAMPAIGN.json`, sha256 `ee83594a…`) against the
registered 300M one of the same block (sha256 `ec3e4516…`):

| | 300M | 520M | identical path and sha256 |
|---|---:|---:|---:|
| `code_files` | 49 | 49 | 49 |
| `data_files` | 18 | 18 | 15 |

The three data files that differ are the per-scale ones, and they are in `closure/`:

| file | sha256 |
|---|---|
| `reports/RR_SURFACE_V5_SCALE_20261024/520m/decision/LR_DECISION.json` | `4b0d569a55bed0c3cef014e70a8d9bda10b0f4343820d5ce09c621166e35c763` |
| `reports/RR_SURFACE_V5_SCALE_20261024/520m/e1/CAMPAIGN.json` (the campaign's `template_campaign`) | `b974607c4b9b8d7452b737109283e428ef523bc5eccaccb8f91b0ea32282e7c9` |
| `reports/RR_SURFACE_V5_SCALE_20261024/EXPECTED_SOURCES_520m.json` | `4ba12ed11461ba06ee2b6d943ab1e22be215458f90ea43adeb242d4e8f5df85d` |

Each was hashed against the value registered in the 520M campaign before it was added; the export
refuses a member that does not match, and refused none. The other 64 members were re-hashed on the
A100 and all match their registered values. They are **not shipped again**: `DELTA_MANIFEST.json`
lists every one under `shared_members` with its registered path and sha256.

## What to check on H100X

1. Every file here against `DELTA_MANIFEST.json` (16 files: the template copy, the three closure
   files, twelve model identity files). End-of-line conversion is disabled in this folder.
2. Every `shared_members` entry against the 300M inputs you already hold, by sha256, not by name.
   The comparison above was made against the A100's 300M E4F campaign. If your 300M closure
   (`igsm300m_20261128`) was built from a different member list and lacks one of the 64, name the
   path and hash in a status file and it will be shipped from the A100.
3. The base models, which are not in this folder (3.2 GB each):

   | source | repository | revision | `model.safetensors` sha256 |
   |---|---|---|---|
   | A | `OptimizerStudy/adamw_520m_4` | `7e6e842fee2efdcfbc48ac59e8c155dacb637f91` | `760fab38162aea00ab5ee6fd37a869d52d79615105759017fce5b0dcdede317b` |
   | M | `OptimizerStudy/muon_520m_4` | `a30dc82601fb751f6066aacc32c2860695d7d531` | `b27431afbf5b7eb472ea12e70562194b3884c7764d9d0934a26caa360d5232f5` |

   `models/<name>/` here holds each directory's `REVISION`, `SHA256SUMS`, `config.json`,
   `README.md`, `special_tokens_map.json` and `tokenizer_config.json`. `tokenizer.json` (17 MB) is
   not included; it comes with the model download. The `weights_sha256` field inside
   `EXPECTED_SOURCES_520m.json` is a manifest hash, not the sha256 of `model.safetensors`; use the
   `weight_file_sha256` field, which is the column above.

## Facts the registration must reproduce

- Learning rates, from the 520M `LR_DECISION.json` (all four final, no extension): source A AdamW
  3e-5, Muon 1e-3; source M AdamW 1e-5, Muon 3e-4. The spectral grid is the source's Muon rate times
  {1/10, 1/3, 1, 3}.
- Selection panel: `data/rr_surface_v4_E1s_selection/probe_S.jsonl`, sha256
  `496a6cbc57c47051dabf549357634ae9d5e5b0eca88070bc0c5c86bd3cee6048`, the same file as at 300M.
- Trainer protocol `RR-surface-v5-SCALE`, evaluator `surface_eval_scale_opfix.py`, as at 300M.
- The A100 ran 520M with microbatch 8. That is a host setting, not a design value; record what
  H100X uses.

## What this folder does not settle

- The 520M component blocks ran on the A100 (k0-o21, k0-o22, k2-o21) and the A800 (k2-o22). No iGSM
  520M cell has run on `h100x`, so the first one is a smoke.
- `igsm_spectral_h100x.py` accepts 300M only. Extending it to 520M is authorised on the same
  condition as for 1.2B in H3: after the 300M grid has run through it once.
- The template copy under `template/` carries A100 paths and the A100 host block. It is the
  reference for what was registered, not a file to register from unchanged.
