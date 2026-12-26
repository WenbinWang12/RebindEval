# Table 1 role-gradient κ checks

All 40 logical tasks are missing evidence in the inspected scope. No run-level checks could be performed and no result was classified as protocol-clean.

## Expected inputs

Mixed frequency uses schedule `k0-o21`, rotation `0`, order seed `20261021`, the first 512 valid events and `max_length=512`. The four same-frequency conditions are `level_0_frequency_10240`, `level_1_frequency_512`, `level_2_frequency_128`, `level_3_frequency_32`. The main bootstrap expects `B=20000` and seed `20261225`.

Expected checkpoint repositories and revisions come from [transfer_sources.json](../../tools/math_cot_5pass/transfer_sources.json).

| Checkpoint label | Repository | Expected revision |
| --- | --- | --- |
| `adamw_130m_4` | `OptimizerStudy/adamw_130m_4` | `e904726c24e1d2e753a223822bd1a2d1e6c2b8a3` |
| `muon_130m_4` | `OptimizerStudy/muon_130m_4` | `f28cd92dd492ebcba508f6ddbbd84c8314b8ed28` |
| `adamw_300m_4` | `OptimizerStudy/adamw_300m_4` | `bbaf9e556f0bada88639104d6bda6aa5583f188f` |
| `muon_300m_4` | `OptimizerStudy/muon_300m_4` | `d876956fc69e17d4d1966445c4b39f4e7eb1e912` |
| `adamw_520m_4` | `OptimizerStudy/adamw_520m_4` | `7e6e842fee2efdcfbc48ac59e8c155dacb637f91` |
| `muon_520m_4` | `OptimizerStudy/muon_520m_4` | `a30dc82601fb751f6066aacc32c2860695d7d531` |
| `adamw_1p2b_4` | `OptimizerStudy/adamw_1.2b_4` | `573d75c184a5b4f21f70ac7b1403c5ad71e6fb7c` |
| `muon_1p2b_4` | `OptimizerStudy/muon_1.2b_4` | `4d7aac2618f2c860f6c366bb4348580645bd6c5a` |

## Run evidence

No matching `manifest.json`, `row_selection.json`, `direction_definitions.json`, `kappa.json`, `bootstrap_family_cluster.json`, `bootstrap_question_level.json`, `aggregate_kappa.json`, `per_question_gram.json`, `run.log` or source `queue_status.json` was found.

- Checkpoint repo, revision and direction-component provenance
- Decomposition and update row IDs and their intersection
- Family IDs and same-frequency level membership
- Schedule, valid event selection, max length, rotation and order seed
- Swap maps and their hash
- Noise definition and scale
- Main bootstrap replicate count and seed
- AdamW first-step proxy label
- Run GPU, software versions and terminal status

Flag `protocol_warning` for direction components from another checkpoint, stale `components.pt`, overlapping decomposition and update rows, unrecorded swap maps, mixed levels in a same-frequency run, missing AdamW first-step proxy labels, or a point estimate without bootstrap evidence.

Question-level κ uses per-question fits. Pooled-Gram κ fits the pooled Gram terms. Aggregate-mean-gradient κ fits the mean gradients. No measurements were available for any of the three estimands.

## Searches and completion evidence

- Searched `/root`, `/root/work` and `/tmp`. The paths `/root/scratch`, `/root/runs`, `/scratch` and `/local` were absent.
- Also inspected the RebindEval project roots on `/gemini/user/private`, including `RebindEval-runs`, `RebindEval-results`, `RebindEval-session` and the target of `/root/work/R`.
- The nearby Table 1 report at `/gemini/user/private/RebindEval-runs/reports/RR_GSM8K_MATHCOT_TABLE1_ALL_20261224/report.md`, last modified `2026-12-25T05:01:19+00:00` UTC, reports optimizer fine-tuning and evaluation. Its 40 audited pairs belong to that training study.
- No matching local experiment process was observed. The scheduler and terminal-session commands were unavailable on the inspected node.
