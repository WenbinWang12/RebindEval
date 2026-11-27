# Task 03 preparation — iGSM spectral learning-rate selection

Prepared 2026-11-28 (host clock reads 2026-11-27 UTC). This is a code preparation
record, **not task acceptance**. No spectral grid was registered or run on H100X.
Tasks 01 and 02 retain GPU priority.

## Confirmed selection rule

The imported iGSM 1.2B scale-study template has:

- `selection_panel.path`: `data/rr_surface_v4_E1s_selection/probe_S.jsonl`
  under the OSU root alias;
- panel SHA256: `496a6cbc57c47051dabf549357634ae9d5e5b0eca88070bc0c5c86bd3cee6048`;
- `selection_rule`: highest mean of namex and bothx unit-macro official
  accuracy on S at the final step, eligible when final G1 **all-family** macro
  is at least 90%; extend by half a decade at an edge.

The imported `select_lr_scale.py` computes exactly that all-family gate.
`rr_e4f_igsm_20261121/select_lr_scale.py` and
`rr_surface_v5_scale_20261024/select_lr_scale.py` are byte-identical:
`061991ed4c9485a03c425302ac078fcac52158b84f7a6d09d69ce42333f16e04`.
The template's sibling `decision/LR_DECISION.json` and `.md` show the resulting
four final source/optimizer cases and the same S namex/bothx and G1 columns.

`DESIGN_E4F.json` explicitly distinguishes the iGSM all-family gate from the
VarTrace levels-0/1 gate in `spectral_arms.learning_rate.p05_and_p1`. Both use
the same S score, tie-break to smaller LR, and at most three half-decade
extensions. There is no need to invent an iGSM panel or criterion.

The iGSM S evaluator writes `select_namex`, `select_bothx`, `selection_score`
and `panel_sha256` in `S/<cell>/COMPLETE.json`. VarTrace instead names S in
`campaign.probes.S`; its S completion file has no `panel_sha256`. The derived
selector respects both formats.

## Code and verification

The new, separate [runtime/e4f_select_spectral_lr.py](runtime/e4f_select_spectral_lr.py)
derives from the reference stage selector. `--task igsm` imports `read`,
`neighbour` and `g1_macro` from the specified iGSM code directory's unchanged
`select_lr_scale.py`. VarTrace still imports `select_lr_vt.py` and applies
its levels-0/1 gate. Output retains the schema and
`decision[<source>/<arm>].final` / `.best_lr` consumed by the registrar.
The registrar's k0-o22 assertion is untouched. Frozen server code, campaigns,
and reference `tools/` files are unchanged.

The derived selector rejects empty inputs, repeated points, a wrong task,
stage or block, mixed scales or S panels, and missing or mismatched S results.
Missing cell results still return 2 without writing a decision. These checks
prevent an empty or mixed result tree from appearing final.

Verification performed:

- Both task `--self-test` invocations pass against the actual imported runtime
  selector modules. Each covers final, low/high extension, unresolved edge,
  no eligible point, smaller-LR tie, skipping an ineligible best, and one point.
- Eight CPU-only CLI tests pass. A 16-cell synthetic grid with the best S score
  at G1=100% for levels 0/1 but 75% across all families selects different LRs
  for the two tasks as required. The fixture gives families unequal sizes to
  catch accidental item weighting.
- VarTrace decisions, points, extensions, unresolved cases and completion
  match the original selector on the same fixture. Tests also check missing
  data, input identity and that selection never changes input JSON files.

Run the tests with temporary files on permanent storage:

```bash
TMPDIR=/gemini/user/private/RebindEval-assets/tmp \
  /gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python -I -B \
  todo/runtime/test_e4f_select_spectral_lr.py -v
```

Synthetic outputs are test evidence only; no production-grid acceptance is
claimed, and no production decision file was fabricated.

## Inputs and orchestration still needed before the 130M grid

The current source relay imported only the 1.2B iGSM/VarTrace templates and
decisions, and only the two 1.2B base models. The requested 130M and 300M iGSM
templates, sibling decisions, source manifests and four base models are absent.
Their exact template panels and prior decisions therefore cannot yet be
checked. Import original bytes and verify these before registering either scale;
do not synthesize a smaller template by editing the 1.2B campaign.

The design also says `spectral_arms.reused = igsm/130m (E4S, six blocks)` and
explains distinct A-source reference rates for these reused runs. Task 03's
claim that no iGSM spectral arms exist at any scale disagrees with that source
record. Obtain the original E4S 130M spectral/LR records or a source audit
before claiming that the proposed 130M run fills an empty table. The task's
explicit request to begin at 130M does not prove those historical runs absent.

The imported followup shell is VarTrace-specific beyond the selector: it calls
`gate_vt.py`, assumes `S/<cell>/COMPLETE.json` already exists and prunes training
checkpoints. The iGSM worker does not score S, and its S evaluator requires the
final numbered checkpoint. Before grid execution, create separately versioned
orchestration that uses the iGSM gate, explicitly scores S on idle locked GPUs,
and preserves the final checkpoint until S evaluation and verified packaging
are complete. Keep all failure history and do not copy this derivation over a
registered runtime file. A host amendment is also needed before registration.

The imported E4F iGSM directory has `eval_s_panel.py` but lacks
`eval_s_panel_opfix.py`; the latter exists in the imported scale-study directory.
Resolve and record the intended original evaluator bytes when building the new
runtime. Do not silently substitute the older checker, copy a reference file
onto frozen code, or assume the main evaluator's opfix covers S.

Read-only follow-up on 2026-11-28 found two additional source constraints:

- The imported `make_igsm130_e4f_template.py` explicitly removes
  `selection_panel`, `selection_rule` and the registered `probe_S.jsonl` data
  entry from the 130M component template, explaining that the scale-study LR
  grid was not run at 130M. Therefore that existing component template alone
  cannot register a spectral grid for the new selector. The source operator
  must identify the reviewed 130M selection provenance and supply an appropriate
  separately registered spectral template/amendment. H100X must not invent a
  panel by copying the 1.2B field into the frozen component template.
- A byte diff confirms that the imported E4F `eval_s_panel.py` does **not**
  contain the opfix exception handling. The original scale-study
  `eval_s_panel_opfix.py` additionally imports `traceback`, treats only the
  specific legacy `tools/tools_test.py:155` ValueError as an incorrect answer,
  and uses `ROOT=/home/wenbin/Muon_reasoning`; the E4F version uses the OSU
  alias. A runner using the original opfix must verify that its root resolves
  to this project's bytes before launch, or wait for an explicitly reviewed
  portable derivation. The earlier unavailable `/home` alias must not be
  silently ignored or worked around by running the older checker.

The 130M grid, its per-case decisions, 300M cost measurement, result packaging
and verified off-host copy remain outstanding. No 520M/1.2B spectral grid is
authorized by this preparation record; cost reporting must precede those runs.

## Request to the source-side operator

Please provide a private, byte-preserving supplement through the existing HF
relay, with its revision, archive SHA256 and per-file receipt. No credentials,
weights or raw experiment data should be committed to this public repository.
The source-side work needed is:

1. Export the **existing** 130M template actually named by both OSU E4F envs:
   `reports/RR_E4F_20261121/igsm/130m/TEMPLATE_20261125/CAMPAIGN.json`, plus
   `AMENDMENT_E4F_IGSM_130M_20261125.md` and its original provenance. The env
   comments say this template carries the scale-study structure/opfix evaluator,
   130M models and fp32. Task 03's generic scale-study 130M path is not enough
   to identify the actual template. Its builder intentionally removes the S
   panel registration; provide the source-reviewed spectral template/amendment
   and panel provenance as well. Also export the underlying 130M selection
   records, including
   `reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json` and the E4S /
   E4CLR spectral selection campaigns, decisions and amendments used by the
   design's reuse statement. Please identify their exact source paths.
2. Export the original
   `reports/RR_SURFACE_V5_SCALE_20261024/300m/e1/CAMPAIGN.json`, its sibling
   `decision/` directory and
   `reports/RR_SURFACE_V5_SCALE_20261024/EXPECTED_SOURCES_300m.json`.
3. For **both** templates, include every `code_files` and `data_files` entry
   at its registered SHA256; every referenced source manifest; the full data
   manifest, eval plan and schedules; and each `selection_panel` file with its
   registered hash. Include original support files read indirectly by S
   evaluation. The already verified shared 1.2B data can be reused if bytes
   match; missing/different files must be supplied with receipts. Do not rewrite
   absolute paths or regenerate data to fit the requested hashes.
4. Supply source manifests/file SHA256 tables for `models/adamw_130m_4`,
   `models/muon_130m_4`, `models/adamw_300m_4`, `models/muon_300m_4`, and their
   pinned HF repositories/revisions if available. H100X can download weights
   via the HF China mirror once those identities are known. If actual model
   directory names differ, the templates' original `source_path` values take
   precedence.
5. Identify the intended original **iGSM S evaluator** and its supporting
   frozen files for these templates. In particular confirm whether the
   scale-study `eval_s_panel_opfix.py` is required. Provide a fresh count/status
   audit of the original 130M E4S spectral runs and any existing iGSM E4F
   spectral grid/decision, so the task's claim of empty tables can be reconciled
   with the registered reuse record. Historical worker statuses can also supply
   existing 130M/300M spectral cost measurements, if their campaign identities
   and stage timings are preserved.

The current `todo/bootstrap/export_inputs.py` hardcodes the two 1.2B templates
and has no small-scale spectral profile. A new, separate export profile or
archive should follow the same closure/hash verification, without modifying
live frozen source files. Return the archive receipt and the source audit;
H100X will verify and import before any small-scale registration.

## Public HF model staging follow-up

Both 300M bases are now staged under permanent
`RebindEval-assets/hf-models/{adamw_300m_4,muon_300m_4}`. Public iGSM EXPORT
records pin `OptimizerStudy/adamw_300m_4` to
`bbaf9e556f0bada88639104d6bda6aa5583f188f` and `OptimizerStudy/muon_300m_4`
to `d876956fc69e17d4d1966445c4b39f4e7eb1e912`. Each weight file is
1,996,197,056 bytes; metadata Git/LFS identities, public-export config/tokenizer
hashes and independent weight-file readback all pass. At most two downloads
ran concurrently, using the HF mirror. The 300M source template manifests
still must be checked before using these bases in a campaign.

The two 130M repositories exist, but five public EXPORT records across
VarTrace component, multipass and coverage families all say
`base_revision: unknown`. Their `base_files_sha256` only covers config and
tokenizer files. Their top-level `model_safetensors_sha256` hashes the exported
**finetuned** model at step 682, so it cannot establish the original base
weight identity. No source/base manifest is included in these exports.
The inspected repository inventories contain no auxiliary source manifests.
The 130M weights have therefore not been downloaded as confirmed experiment
inputs. An original base-weight SHA256 table is sufficient even if no source
revision was recorded; please include it in the source supplement.

See [TASK03_HF_MODEL_STAGING.json](TASK03_HF_MODEL_STAGING.json) for pinned
300M hashes, current 130M repository revisions (observations only), and the
five public export evidence paths/hashes. This staging does not change any
frozen project file or complete task 03.
