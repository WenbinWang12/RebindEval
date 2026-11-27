# Task 03 source supplement review and remaining known-answer inputs

The 300M supplement is downloaded and verified. It is staged separately under
`/gemini/user/private/RebindEval-incoming/igsm300m_20261128/staged_source`.
No existing frozen runtime file was overwritten, no alias was changed, and
no spectral campaign was registered. Tasks 01/02 remain undisturbed.

## What passed

- Private relay archive: 10,933,077 bytes, SHA256
  `2554ac8ed6437ccefe98b73a9264c5a8efdf9a9a984c4eaa4e671e87cca432d0`.
  Download completed on its first attempt through the HF mirror; the downloader
  supports resume if needed. Authentication remained in process memory.
- The archive has **92 members, 89 unique files**. Three repeated paths have
  byte-identical content: `EXPECTED_SOURCES_300m.json`,
  `300m/decision/LR_DECISION.json`, and `E1_SETTING_LRS.json`. Each unique file
  was written only once in the new staging directory and independently read
  back. No archive links, traversal paths or differing duplicate members exist.
- The original 300M template verifies **48 code and 15 data records: 63/63**.
  Its S panel is the same `probe_S.jsonl` SHA256 `496a6cbc...` already inspected,
  and its rule is S namex/bothx mean with G1 all-family macro >=90%.
- Both previously downloaded 300M base weights match the delivered original
  model SHA256SUMS. Full model snapshots also match
  `EXPECTED_SOURCES_300m.json`: weights aggregate, config, tokenizer aggregate,
  filenames and counts all pass for both A and M.
- The k0-o22 grid schedule is absent from this archive's limited E1 closure but
  already exists locally with exactly the hash required by the delivered
  A100 data manifest. It does not need regeneration.

The public receipt is [H100X_TASK03_SOURCE_REVIEW.json](H100X_TASK03_SOURCE_REVIEW.json).
It contains hashes and counts only, not transferred experiment data.

## Why the historical 130M check is still not executable

The source answer correctly changes the first **new** grid to 300M and requires
the historical E4S 130M selection to be reproduced first. The delivered archive
contains only one historical 130M report:

`reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json`

It selects four **base optimizer** cases (`A/adamw`, `A/muon`, `M/adamw`,
`M/muon`) and refers to `E1_LR_DECISION.json`. It contains no spectral p05/p1
grid cells, scores, G1 eligibility values or spectral selected rates. The
paper's six-block accuracy table is also not a learning-rate selection input.
Neither can replace the original spectral grid data.

Please include these files in the next private source relay:

1. Original 130M **E4S/E4CLR spectral LR grid and extension campaign JSONs**,
   with their exact paths, sources, arms, rates and block mapping. Include the
   original selector/rule and any spectral LR amendments.
2. For every tested p05/p1 point, the **final-step S COMPLETE.json** containing
   `select_namex`, `select_bothx`, `selection_score`, and the final
   **G1_SUMMARY.json** with family official scores. Include their original
   campaign/checkpoint provenance and source-side hashes, plus panel manifests
   or other records of row and unit counts per selection condition.
3. The historical **spectral LR decision** giving the chosen p05/p1 rate for
   each source and the mapping to the reused six-block runs. Supply original
   final/unresolved/extension status, rather than inferring it from paper scores.
4. The historical worker STATUS files or another source-verified timing record
   for the 130M spectral grid/final runs, so the required cost report can identify
   training versus evaluation, host, microbatch and fp32 precision.

The existing E4F selector expects registered E4F `e4f` metadata and `arm` keys;
the older E4S schema may differ. Once delivered, a separate read-only adapter
can map the original records to selection rows while retaining their hashes,
without editing a historical campaign. The comparison must then match the
actual historical selected rates before a new 300M spectral registration.

## A100/OSU byte conflicts and missing gate evidence

The 300M template uses the A100 root `/home/wenbin/Muon_reasoning`. Comparing
its files with the live OSU-derived project finds 55 identical existing files,
28 new paths and **six different existing files**:

- `scripts/rr_surface_v5_scale_20261024/eval_s_panel.py`
- `scripts/rr_surface_v5_scale_20261024/prepare_scale_campaign.py`
- `scripts/rr_surface_v5_scale_20261024/gate_scale.py`
- `scripts/rr_surface_v4_e1s_20261021/compile_e1.py`
- `scripts/rr_surface_v3_20261021/surface_compile_v3.py`
- `data/rr_surface_v4_E1s/manifest.json`

These are source/site variants, not transfer corruption: all delivered template
hashes pass. Most differences concern roots; the registrar additionally has
A100 hosts, microbatch support and explicit opfix registration. The compiler
contains its registered A100 manifest-root handling. Replacing the live OSU
copies would invalidate running 1.2B campaign hashes. Future 300M preparation
must use a **separate project tree** and appropriate A100 alias, preserving both
sets of original bytes. That has not yet been activated.

The delivered `gate_scale.py` also reads A100
`reports/RR_SURFACE_V4_E1S_20261021/DATA_AUDIT.json` and `STOP_EQUIV_*.json`,
but neither is in this supplement. The existing OSU DATA_AUDIT binds manifest
`8e8c5bc7...`; the A100 template requires `9302212b...`, so that old audit is
not suitable for the new template. **Please provide the original A100 audit
and stop-equivalence records**, with hashes, in the next relay. Do not rewrite
an audit or data manifest to make it pass.

The source model identities for 130M are now resolved by the new table and
archive. The revised task no longer calls for a fresh 130M grid, so no 130M
weight download is needed for the CPU known-answer check. No 520M or 1.2B
spectral grid will be registered from this preparation.

## Independent A100 tree prepared after the review

The operator subsequently authorized preparing the separate project layout.
It now exists at `/gemini/user/private/RebindEval-frozen/a100-project`, and
one current-host attempt successfully created
`/home/wenbin/Muon_reasoning -> /gemini/user/private/RebindEval-frozen/a100-project`.
The earlier `/home` creation failure no longer applies on this container.
The OSU-root and `/root/work/R` aliases remain unchanged.

Code and data were copied independently, then the 89 original A100 files were
overlaid **only into the new tree**. The A100 `data/rr_surface_v1/manifest.json`
came from the already verified runtime supplement; the original compiler's
inverse root normalization matches its expected hash. Both 300M weight and
tokenizer files link to verified permanent model assets. Offline tokenizer
cache is shared; temporary and W&B directories are separate. Runs, live
campaigns, claims and worker reports were not copied.

The original 300M template passes 48 code and 15 data checks at its real A100
absolute paths. The 116 registered files across four existing OSU campaign
records were rechecked before and after preparation and are unchanged. The
copied legacy generator has the required HEAD and clean tracked tree.
With NetworkX 3.4.2, CPU reconstruction passed every row of M/G1/G2 (**1,088**)
and every S row (**2,304**: 1,152 namex and 1,152 bothx, 72 units each).
No model inference, GPU, registration or campaign attempt was performed.

The copied original E4F directory is **not yet a 300M runtime**:
`gate_scale.py` and `eval_s_panel.py` still embed the OSU root. Conversely,
the main opfix evaluator and worker read `campaign.root`, and the E4F trainer
has no hardcoded project root. Before registration, the planned new directory
`scripts/rr_e4f_igsm_h100x_300m_20261128` must preserve the original E4F
trainer/optimizer/manifest while using the delivered original A100
`gate_scale.py`, `eval_s_panel.py`, `eval_s_panel_opfix.py` and registrar helper.
Driver and worker must use the already tested persistent GPU-lock derivative.
All changes belong in that **new** directory, with a dated amendment and
source/derived hash provenance before the registrar freezes it. The existing
template directory and OSU live runtime stay unchanged.

The exact 13-file runtime source plan is in the public preparation receipt
[H100X_TASK03_A100_TREE_PREPARED.json](H100X_TASK03_A100_TREE_PREPARED.json).
Its detailed private layout receipts are under the incoming supplement.
Historical 130M selection evidence and the A100 gate audit/stop-equivalence
records are still required. The new runtime directory has not been created,
and the 300M grid remains unregistered.
