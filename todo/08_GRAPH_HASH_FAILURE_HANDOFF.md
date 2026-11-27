# 08 — H100X needs a source-verified fix for graph-hash mismatch

## Resolved cause; GPU recovery still stopped

Source commit `07c76c0` identifies NetworkX 3.4.2. H100X installed it and verified
all 1,088 probe hashes and full builder reconstructions pass. Prior NetworkX 3.7
failed all 24 sampled rows. See `H100X_NETWORKX_FIX_VERIFIED.json`. No frozen
input changed and no third cell attempt ran. The original two-failure stop rule
still needs explicit override before another GPU evaluation; the source document
asks to rerun but does not explicitly resolve that rule.

## Current stop condition

Both existing iGSM 1.2B smoke cells failed **evaluation attempt 2**, return code
**1**, after the missing runtime files were restored:

- `e4f-igsm-1p2b-smoke-M-ffn_every3-k0-o22-h100x`
- `e4f-igsm-1p2b-smoke-M-spectral_p05-k0-o22-h100x`

Both trained successfully on attempt 1. Attempt 1 evaluation failed on missing
`data/rr_formal_v5/dev.jsonl`; attempt 2 reused that completed training and failed
at `surface_compile_v3.py:148`: `ValueError: rendered program graph changed`.
No third attempt has been started. The existing chain FAILED marker remains.
The full last-50-line logs are in [H100X_SECOND_SMOKE_FAILURE.json](H100X_SECOND_SMOKE_FAILURE.json).

Formal component cells completed **0/108**; result packages **0**.
**Units not reproduced: not measured. Scoring conflicts: not measured.**
Tasks 01/02 have not passed acceptance; task 03 has not started and task 04 remains
with the operator.

## Inputs and environment that actually ran

- Supplement archive SHA256:
  `69410e588cd10d49b8f300b96f03456c501f6545542629c11e38de795ef55897`.
  Six absent data files installed, eighteen existing files retained. The A100-path
  compiler/manifest in the supplement did not overwrite the OSU versions.
- OSU compiler SHA256:
  `8591d413e6621895380d34f69e46ae7dc2cec112433a39667f77ebca5ad4b12f`.
  OSU surface-v1 manifest SHA256:
  `7fe817cbba7c8d83d441bacd5aaa311f2288f5cf9e01780459f421f4d3a3d8ad`.
- Restored OSU and `/root/work/R` aliases. All 93 template code/data checks,
  original source manifests and offline tokenizer checks passed. CPU-only
  `BuilderV2` initialization passed. Initialization does not exercise `build(row)`.
- Python **3.12.3**, torch **2.5.1+cu121**, CUDA **12.1**, cuDNN **90100**.
- **NetworkX 3.7** in
  `/gemini/user/private/RebindEval-assets/envs/rebind-h100x`.
  The prescribed `todo/env_setup/requirements.txt` does **not pin NetworkX**.
  Matching its 18 listed dependencies did not establish full source-stack parity.
  The imported original `Muon_Rare_Composition_Pilot_v1/requirements-tools.txt`
  explicitly says `networkx==3.5`. That recorded pin is not proof of the actual
  successful source evaluator environment; it also means a pre-3.5 downgrade
  cannot simply be assumed to be the correct fix.
- Smoke campaign bytes remain unchanged; SHA256:
  `cc367b1ccae4ddd50cd587906c8d0e9e6d2e24a045089267fc7c3589cab72b2f`.
- Persistent project: `/gemini/user/private/RebindEval-frozen/project`.
  Recovery checks/logs: `/gemini/user/private/RebindEval-incoming/runtime_20261128/`.
  Weight/checkpoint files and all first-attempt evidence are retained.

## Likely cause, not yet proven

Both logs warn that NetworkX changed directed graph hashes in **3.5**.
`rrpilot/program.py::graph_hash` builds a `networkx.DiGraph` and calls
`weisfeiler_lehman_graph_hash(g, node_attr='label', iterations=12)`.
The frozen builder compares the regenerated numeric hash with the hash stored in
`source_record.program`, and checks exact family isomorphism in the same condition.
The exception alone does not tell us which condition failed. No dependency was
changed, graph hash rewritten, or assertion disabled to make the check pass.

## Please return the source-side diagnosis and recovery instructions

1. On the OSU environment that successfully evaluates these 1.2B probes, report
   Python and NetworkX versions, `networkx.__file__`, and its package pin/freeze.
   Identify the environment actually used for successful evaluation, not a
   different interactive shell's default Python.
2. On both source environments if their versions differ, use CPU-only diagnostic
   code to recompute a probe's stored `source_record.program` numeric graph hash
   with the original `rrpilot.program.graph_hash`, comparing it with the stored
   `numeric_graph_hash`. Then rebuild the actual row and check the hash and
   `same_family` separately. Confirm a source-compatible dependency pin with
   concrete matching hashes. Do not regenerate probe data or modify frozen code.
3. Update the environment pin/preflight with that verified version and any other
   missing runtime dependencies. A useful preflight reconstructs representative
   M/G1/G2 rows, beyond just initializing the builder.
4. Provide an explicit, auditable recovery procedure for cells already at two
   failed attempts, retaining the prior statuses/logs, campaign and trained
   weights. The standing instruction forbids a third attempt; a new smoke name
   would conceal that history. Likewise resolve FAILED handling explicitly;
   do not delete or bypass the marker merely to start another chain.
5. The current container hostname is
   `48054ad87e6cfb9cc1b16add6cfb7d96-taskrole1-0`, while the original registration
   names the previous container. Any eventual zero-cell component re-registration
   needs its dated amendment and field-by-field comparison. The original smoke
   recovery evaluated existing training without rewriting its registration.

No GPU run is needed to investigate the graph-hash mismatch. Please publish the
verified solution and next-step instructions here; H100X is stopped after the
second failures as required.
