# HOST_FACTS — the new 8×H100 host

## 2026-11-28 instructions: formal checkpoint archive and updated task 03

GitHub main through `24a7aae` corrects the entry-point plan. Task 03 reproduces
the original 130M E4S spectral decision on CPU, then starts a new 300M grid.
The 300M source bundle and both models are verified in a separate A100 source
tree; the serving OSU tree is preserved. The original 130M spectral records and
matching A100 audit/stop-equivalence evidence are still absent from the relay.
See `TASK03_SOURCE_FOLLOWUP_20261128.md`. Source now reports task 04 completed on
2026-11-27; no task 04 job was run on H100X.

The operator requested HF checkpoint uploads through the domestic mirror, then
clarified that **only formal experiment checkpoints** should be uploaded.
Smoke checkpoints are excluded. Full checkpoint coverage is now being added to
task 01/02 acceptance, alongside the existing result and spectra archives.
See `H100X_CHECKPOINT_ARCHIVE_20261128.md` for scope and activation evidence.

## Latest: smoke passed and task 01 launched

Both original iGSM smoke cells passed evaluation attempt 3 with NetworkX 3.4.2.
The unchanged smoke summary passes: 4/4 evaluation steps and 6/6 batch checks.
Both earlier failures remain recorded; original weight paths were removed only
after all four independent copies passed SHA256. The original FAILED marker
is archived with a resolution receipt after success, following upstream guidance.
See `H100X_SMOKE_RECOVERY_PASS.json`.

Formal k0-o22 was re-registered at zero attempted cells; full comparison shows
only hostname and creation time changed (`H100X_HOSTNAME_REREGISTRATION.json`).
Task 01 launched at 2026-11-27 19:44 UTC with GPUs 0-7, keep/work daemons running,
and no remaining FAILED marker. Task02 awaits full task01 acceptance and archive.
Formal completed cells remain 0/108 at launch; packager checks are unmeasured.
Task03 selector code/tests pass. Its original source request and later source
corrections are recorded above. No task04 action was taken on H100X.

## Operator authorized the fixed smoke recovery

The operator explicitly lifted the retry restriction for the fixed smoke.
Attempt 3 will reuse completed training with NetworkX 3.4.2; previous failure
evidence and all weights are preserved. See
`AMENDMENT_H100X_NETWORKX_RECOVERY_20261128.md`. GPU smoke acceptance remains
pending; formal cells remain 0/108. The earlier stop notes below are historical.

## Source NetworkX fix verified on CPU

Applied source commit `07c76c0`: NetworkX 3.7 -> **3.4.2** in the persistent
experiment environment. Before changing it, 24/24 sampled rows had mismatching
numeric hashes and failed full builder reconstruction. Afterwards **1,088/1,088**
registered M/G1/G2 probe rows matched their stored hashes and passed full
BuilderV2 reconstruction; pip check passes. No frozen code/data/campaign changed.
Archive member hashes pass 24/24; installed 22/24 match A100, with the two already
documented OSU path variants retained. Legacy tracked files/index are clean,
but untracked runtime __pycache__ directories exist.

This confirms the graph-hash failure was caused by the NetworkX version for
these probes. It does not establish GPU smoke acceptance. Both smoke cells
remain at two failed attempts; no third attempt, no FAILED removal, and no
component launch occurred. Original stop-rule override is required for another
cell evaluation. See `H100X_NETWORKX_FIX_VERIFIED.json`.

## Latest: second smoke failure — recovery stopped

Six missing original runtime data files were installed; eighteen existing files
were preserved. Restored OSU/root-work aliases, all input checks passed, and
BuilderV2 initialized. Both existing smoke cells reused successful training and
failed evaluation on attempt 2, return code 1: `rendered program graph changed`.
Logs warn of NetworkX directed graph hash changes since version 3.5; causal
confirmation is pending. H100X has NetworkX 3.7, omitted from the prescribed
environment pins; the imported original tools requirements say 3.5. The source
operator must confirm the actual successful evaluator version. See
`08_GRAPH_HASH_FAILURE_HANDOFF.md` for the requested diagnosis/recovery procedure. No third attempt is allowed or started. FAILED marker,
original campaigns, weights and first-attempt evidence remain intact.
`H100X_SECOND_SMOKE_FAILURE.json` contains both last-50-line logs. Formal cells
complete: 0/108; packages: 0; reproduction/scoring conflicts: unmeasured.

## Runtime supplement review — upstream 4fde162

Downloaded the 24-member runtime supplement; archive SHA256 passes. Per
`07_RUNTIME_DEPS.md`, import stopped on two existing-file differences: the incoming
compiler and manifest are A100-path variants of the retained OSU files. The
receipt lacks the per-member hashes described by the instructions. No frozen
file was overwritten, no supplement member installed and no smoke retried.
See `H100X_RUNTIME_BUNDLE_REVIEW.json` for hashes and the comparison.

## Continuation recheck — 2026-11-27T18:42:00.844036+00:00

Authenticated GitHub access and fetched main; no new upstream commits or HF relay
supplement were available. All five original runtime input files remain missing.
The existing iGSM FAILED marker is preserved; no retry or chain launch occurred.
Eight GPUs were idle. Current hostname is `48054ad87e6cfb9cc1b16add6cfb7d96-taskrole1-0`;
recorded launch envs belong to the previous container and must be rechecked before
any future authorized recovery. Formal progress remains 0/108; both packager check
numbers are unmeasured. See `H100X_CONTINUATION_CHECK.json`.

## Current status — 2026-11-27 13:40 UTC

**iGSM smoke stopped on missing runtime data; no component cells ran.** The older observations
below are a chronological record and are superseded by this section and the
dated follow-ups at the end of this file.

- Current hostname: `feedc0547f7eb794b03ae6d006fc9b22-taskrole1-0`;
  host class `h100x`, eight H100 80GB GPUs. All eight were idle immediately
  before launch; smoke initially uses GPUs 0 and 1, then the component driver
  may claim all eight when idle.
- Frozen project: `/gemini/user/private/RebindEval-frozen/project`;
  runs: `/gemini/user/private/RebindEval-runs`. Both task env files are filled.
- Private relay imported **493/493 files**; **93/93 template code/data checks**,
  original model manifests, legacy source HEAD and offline tokenizer checks pass.
  Historical input receipt: `H100X_INPUT_PASS_20261127.json`. Its PASS covered
  the then-known inputs, but omitted indirect builder dependencies; it does
  **not** establish runtime readiness. Both actual smoke evaluations exposed
  missing `data/rr_formal_v5/dev.jsonl`. Static tracing also found missing
  `train.jsonl`, `runner_v1/dev.jsonl`, `runner_v1/train_pool.jsonl` in that
  directory and `data/native80k/pool.jsonl`. This corrects the transfer plan.
- `/home/wenbin` is unnecessary for these OSU templates. Their registered
  paths resolve through the OSU and `/root/work/R` aliases. Only the additional
  bootstrap checker needed correction; no frozen input was rewritten.
- torch **2.5.1+cu121**, CUDA **12.1**, cuDNN **90100** match the source stack.
- The operator waived waiting for OSU queue release and explicitly requested
  local launch. OSU release remains **unconfirmed**; `queue_released=false`
  describes scheduling coordination, not an incomplete upload.
- The dated amendment preceded registration. Separate derived driver/worker
  copies use permanent GPU lock files because this container cannot create
  `/tmp` entries. Trainer, evaluator, data and original registered files are
  unchanged. Original frozen campaigns remain untouched.
- Launch at **13:30:18 UTC**: retention keep PID **1197**, spectra work PID
  **1198**, iGSM chain PID **1199**. All were checked alive with matching argv.
  The earlier rejected launch created no campaign or training attempt.
- iGSM k0-o22 registered **36 cells**, campaign SHA256
  `ba6056a31bd26dfcd30cc5bd43dcdef730a7fbae54a5a048d4be6fa0cc7fde42`.
  Its two-cell smoke trained successfully, then **both failed evaluation on
  attempt 1, return code 1**. The chain drained and wrote
  `chain_h100x_igsm_1p2b.FAILED` at **13:38:29 UTC**. No marker was cleared or
  fabricated, and no cell was retried. k2-o22 and VarTrace were not registered
  or run. The idle retention daemons were stopped after the chain drained;
  all GPUs were idle at 13:39 UTC. The failure report includes both log tails:
  `H100X_SMOKE_FAILURE_20261127.json`.
- A retention review found an evaluator/pruner timing race. The separately
  derived chain now retains every checkpoint until full acceptance, packaging
  and verified off-host copying; it refuses existing FAILED/DONE markers.
  The derived retention helper also handles source-path unlink after opening
  the file. These post-launch fixes are tested but **have not been launched**.
  Original frozen files and both registered campaign hashes are unchanged.
- Formal acceptance: **0/108 component cells complete** at this snapshot;
  no result package yet. **Units not reproduced: not measured;
  scoring conflicts: not measured.** No task is reported complete.

## Historical bootstrap observations

**Source-side follow-up, 2026-11-27:** the operator's Windows session has recovered and verified
a complete private OSU/A100 input bundle. Its 93 template code/data checks and all 493 archive
payload checks pass. See [`H100X_SOURCE_HANDOFF_20261127.md`](H100X_SOURCE_HANDOFF_20261127.md).
This does not change the H100X-local facts below: import, aliases, campaign source checks and smoke
still need to run there. The earlier statement that the operator must locate the source files is
superseded by this handoff.

Last measured on H100X, 2026-11-27: **bootstrap was blocked at step 3; tasks 01–03 had not started.** Hardware and persistent storage work. The source bundle is now available from the source-side handoff above, but its import on H100X has not been observed. Both base models are downloaded and verified against HF/public export provenance, and the prescribed environment and offline GPT-2 cache pass their checks.

The initial restricted session could not write the persistent disk, access the GPU driver, or connect to GitHub. After session permissions changed, all three checks succeeded; the facts below supersede those initial failures.

## Identity

- Hostname / future `HN`: `04d9f2813b9d70e4bf3b8c91a7d1b5cd-taskrole1-0`.
- User: root; Ubuntu 22.04.5 LTS; kernel `4.19.90-2102.2.0.0062.ctl2.x86_64`.
- **8 NVIDIA H100 80GB HBM3**, indices 0–7, **81,559 MiB each**. At **2026-11-27 10:33:35 UTC**, all reported 0 MiB used / 0% utilization, with no compute processes. This is sampled idleness, not exclusive ownership; recheck before claiming GPUs.
- 192 logical CPUs (`nproc`); 2,014 GiB RAM, approximately 1,985 GiB available; no swap.
- Host class: **h100x**, never h100.

## Storage

- OSU NFS shared? **Not mounted or available in this session**. `/research` and `/research/nfs_liu_1736/wang.21020/Muon_reasoning` are absent; no NFS/NFS4 mounts were found.
- Persistent storage: **`/gemini/user/private`**, filesystem `nvfile`, source `nvfile_nodev[/gemini-sharedata/user/wangwenbin]`. `df -h`: 8.5P total, 7.0P used, 1.5P available (83% used). These are filesystem-wide figures, not a measured user quota. A write/read/delete probe succeeded.
- The operator requires all new checkouts, environments, downloads, run directories, logs and packages on this persistent disk. Throughput has not been benchmarked; it is not verified fast scratch.
- Historical storage observation: cross-directory hard links on nvfile returned `EPERM`, while same-directory links and symlinks worked. **The operator subsequently instructed us not to pursue this issue and to use `/gemini/user/private` directly.** No further link investigation or alternative filesystem setup is planned. `STORAGE_LINK_REVIEW_20261127.json` preserves the measurements and this decision. No frozen script was changed; no experiment or result deletion has occurred.
- Git checkout: `/gemini/user/private/RebindEval`, shallow sparse checkout of main with todo/tools; initial source commit `629c153e720984c028cd50ccacb41ea9f56c425e`. This is **not the frozen experiment project root**.
- Experiment project root and path aliases: **not established**. No source project was pulled and no frozen paths were rewritten. The operator-selected run root is **`/gemini/user/private/RebindEval-runs`** (created; empty).
- Other storage: `/` and `/tmp` are overlay (14T total / 12T available); `/dev/shm` is 768G tmpfs. These are not selected for task files.

## Connectivity and source availability

- GitHub works intermittently through HTTP proxy `10.143.165.150:8081`. Full clone failed with TLS receive error / early EOF; filtered shallow clone succeeded. GitHub API reads supplied the four required documents in order while the full clone was pending.
- Direct port 22 timed out for A100 `8.130.9.139` and OSU hosts `ece-cnc197130s.coeit.osu.edu` / `ece-drf95318s.coeit.osu.edu`.
- Via proxy, A100 returned an OpenSSH banner. Strict SSH exited **255** because its host key is not in known_hosts; authentication was not attempted. Prescribed `~/.ssh/id_ed25519` is absent; an existing id_rsa is present, but no SSH agent is configured.
- OSU h100 proxy CONNECT returned **503** in one check and timed out in another; OSU h200 proxy CONNECT timed out. No authenticated OSU reads were possible. No host keys were accepted or server state changed.
- Bounded local searches found prior pro-worlds projects but no required RebindEval templates/report tree; this was not an exhaustive shared-storage search.
- Missing templates: `reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json` and `reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json`, their decisions and referenced frozen code/data. The plan says these are OSU-only. Base-model downloads alone do not establish these inputs.
- Persistent diagnostics: `/gemini/user/private/rebindeval_bootstrap_20261127/` contains `survey.txt`, `http_connect_proxy.py`, `a100_proxy_ssh.log`, `osu_proxy_connect.log`, `osu_h200_proxy_connect.log`. The survey's displayed time is CST; the GPU timestamp above is explicitly UTC.

## Software

- NVIDIA driver **580.82.07**; driver-supported CUDA **13.0**; nvcc **13.0.88**.
- Existing candidate `/root/miniconda3/envs/h100/bin/python`: Python **3.11.16**. Actual import reports torch **2.6.0+cu124**, bundled CUDA **12.4**, cuDNN **90100** (9.1.0), CUDA available True.
- That pre-existing environment does **not** match A100: torch/CUDA differ; cuDNN matches. NumPy was absent (torch warned). It is **not selected for experiments**; the fresh environment below replaces it for this task.
- Other interpreters: `/usr/bin/python3` 3.12.13; `/gemini/user/private/H100_ROOT/miniconda3/bin/python` 3.12.15; `/root/miniconda3/bin/python` 3.14.7. A fresh persistent environment is complete at **`/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python`**: Python **3.12.3**, torch **2.5.1+cu121**, CUDA **12.1**, cuDNN **90100**, matching the specified A100 stack. All **18 requirements match exactly**, all **32 verification checks pass**, and `pip check` reports no broken requirements. The unchanged prescribed installer exited 0. `ENV_VERIFICATION_20261127.json` records the evidence and installer hashes; complete commands/logs, 62-package pip freeze and conda explicit specification are in `RebindEval-assets/env-build-logs/`. All environment caches/temp/logs are persistent. No model or tensor computations were run.
- Hugging Face direct check failed; a proxied HTTPS check timed out. **hf-mirror.com works**. Both exact base repositories/revisions were confirmed by public EXPORT provenance and downloaded: `OptimizerStudy/adamw_1.2b_4@573d75c184a5b4f21f70ac7b1403c5ad71e6fb7c`, `OptimizerStudy/muon_1.2b_4@4d7aac2618f2c860f6c366bb4348580645bd6c5a`. Each weight file is 6,408,280,776 bytes; both weights/tokenizers/configs passed HF/export SHA256 checks and independent disk readback. All 44 transfers succeeded on attempt 1. Snapshots and retained chunks are under `/gemini/user/private/RebindEval-assets/hf-models/`; hashes are recorded in `HF_ASSETS_20261127.json`. GPT-2 tokenizer staging has five Git-blob/SHA256-verified files (2,854,566 bytes) at `openai-community/gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e`; its offline cache is installed at `HF_HOME=/gemini/user/private/RebindEval-assets/cache/huggingface`. Both `gpt2` and `openai-community/gpt2` load as GPT2TokenizerFast (vocab 50,257) with matching roundtrip output under `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `local_files_only=True`; no network or model computation was needed. No evaluator has run.
- Public HF discovery found 22 WUrbane model repositories with 406 exports and no public datasets. Their 2,886 listed files contain weights, tokenizer/config files, README files and EXPORT provenance, but no standalone CAMPAIGN.json, decisions, frozen scripts/data or archive files. Scope: current public model metadata and sampled exports; the collection endpoint returned 403. These published exports do not supply the complete bootstrap inputs.
- Credentials are not stored in this repository or diagnostic files.
- First bootstrap commit **`4057f88` was pushed to main** after resolving authentication. Initial HTTPS push lacked credentials. At the operator's request a dedicated Ed25519 key was generated outside the repository on persistent storage, linked at the default SSH path and loaded into an agent. The operator added the public key; GitHub authenticated as WenbinWang12. SSH push uses the HTTP proxy and GitHub's official published Ed25519 host key. No credential material is committed.

## Verification (bootstrap step 5)

- Template code/data SHA256 checks: **NOT RUN**; sources unavailable, totals unknown.
- Campaign `SHA256SUMS` checks for `adamw_1.2b_4` / `muon_1.2b_4`: **NOT RUN**, because the original manifests remain unavailable. Independent HF/public-export verification passed for both downloaded base models; that does not replace the campaign checks.
- `ls reports/RR_E4F_20261121/*.FAILED`: **NOT RUN against a source report tree**; that tree is unavailable. An absent local tree is not a clean marker check.
- OSU zero-cell counts and waiting-chain state: **not remeasured**. The earlier state document does not establish that these blocks are still movable.
- No campaigns registered/edited; no amendment asserted from unverified state; no chain or worker started/stopped; no marker cleared.

## Smoke and acceptance

- iGSM 1.2B smoke: **NOT RUN**. VarTrace 1.2B smoke: **NOT RUN**.
- iGSM 520M comparison smoke: **NOT RUN**; no local weight hashes or step-4 summaries. Bit-identical behavior has not been tested.

| Smoke cell | A100 reference SHA256 | Here |
|---|---|---|
| M ffn_every3 k0-o22 | `690b396122cf73c7843836a0d0925de2019c79377a063872d01fd923e904dec9` | NOT RUN |
| M spectral_p05 k0-o22 | `f19109df354ad04d996805d1dba49a75d447b3a8395694284d83704b74fbf83b` | NOT RUN |

- This session: **0 registered, 0 attempted, 0 completed cells; 0 packages**. Tasks 01/02 have not passed acceptance.
- Packager **units not reproduced: NOT MEASURED**; **scoring conflicts: NOT MEASURED** (packager not run).
- Task 03 waits for bootstrap; task 04 remains the user's decision.

## Env values

`HN=04d9f2813b9d70e4bf3b8c91a7d1b5cd-taskrole1-0`, `PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python` and `RUNS=/gemini/user/private/RebindEval-runs` are filled in both task env templates. Only `R` remains a FILL placeholder pending the original source project and its path aliases. **Do not launch these incomplete env files.** Keep `HC=h100x`, `GPUS=0,1,2,3,4,5,6,7`, fresh idle checks and existing GPU locks.


## Dataset follow-up and session handoff

- GitHub has a draft VarTrace v1 card and `hf_dataset_cards/hf_upload_dataset.py`.
  The uploader reads the repository owner/name from an external SPEC.json and
  creates datasets private by default. The tracked tree contains neither that
  upload spec nor a successful upload receipt/repository ID. Authenticated discovery subsequently found a private dataset; its snapshot has been downloaded and verified on permanent storage (22 files; all 19 manifest-listed data files passed byte-count, SHA256 and declared-row checks). It has no campaign template/decision/source code; original campaign hash verification remains pending. Public HF searches alone did not reveal that upload. See
  `HF_DATASET_SEARCH_20261127.md` for the exact evidence and query limits.
- The operator will provide the remaining source files later. Continue useful
  source discovery, but do not infer frozen-template equivalence from dataset
  names or reconstruct a campaign silently.
- Persistent continuation entry point:
  `/gemini/user/private/RebindEval-session/START_HERE.md`.
  It links a redacted user/assistant transcript and the current task state.
  Session exports are kept outside this public Git repository.


## Latest source import update

Pulled upstream `db910c8` and followed `06_RELAY_STATUS.md`. The private HF
relay downloaded successfully through hf-mirror.com; both parts and the complete
100,778,580-byte archive match the sender's SHA256. Imported all 493 files with
successful disk readback to `/gemini/user/private/RebindEval-frozen/project`.
This supersedes earlier statements that the frozen project is unavailable.

Both original model SHA256SUMS now pass. All 93 template code/data entries and
both templates' two source model manifests match. Legacy iGSM HEAD is the
required a1ed1d04600add811beb08b58d9912ed30999642 with a clean worktree.
OSU-root and /root/work/R aliases and the evaluator HF cache link are installed.
Original model small files were preserved and match HF downloads.

The full check **fails on one missing alias**: `/home/wenbin/Muon_reasoning`.
`/home` lists successfully, but mkdir/symlink and same-mode chmod return ENOENT.
No existing path was replaced. A persistent alias target is prepared at
`/gemini/user/private/RebindEval-path-aliases/wenbin`. The failed checks remain
in the assets receipts; `H100X_IMPORT_STATUS_20261127.json` captures the latest.
VarTrace's input/tokenizer check passed; the aggregate bootstrap did not.

The supplied OSU receipt explicitly says `queue_released=false`. Fresh queue
release evidence is still needed before registration. No campaign/smoke/chain
was launched. The local real E4F directory contains no FAILED markers; the source
spectral FAILED remains recorded and unresolved. The dated amendment is copied
to the project root/report directory with activation explicitly pending.

Both env files now have R filled; they are configuration only, not launch approval.
The separate `todo/packaging/make_e4f_components_pkg_h100x.py` derives from the
unchanged reference packager; hashes are recorded beside it. Alias/path-redaction
checks pass, including root/run_root key preservation. Its empty-tree invocation
exits 0 with "no completed component cells"; no result ZIP or scoring check
numbers were produced. A full tools/SHA256SUMS audit found five pre-existing
reference checksum discrepancies (four reuse files and paper_figs/make_comp_table.py);
Git reports no tools changes. Imported registered inputs have no hash mismatches.


## Operator activation instruction and corrected input check

The operator authorized starting these three blocks without waiting for OSU queue
release. We record this as local activation authority, not a claim that OSU was
stopped. The original source snapshot still has queue_released=false.
The /home alias is unnecessary: registered OSU gate_scale.py uses the OSU root.
Only the non-frozen bootstrap checker was corrected to campaign.root. Full r3
input check now PASS with 93 code/data records, all source manifests and both
GPT-2 offline checks. Frozen runtime files were not changed. Eight GPUs were
idle on the fresh prelaunch probe. Amendment activation is recorded before runs.


## Current execution container and launch portability

At 2026-11-27 13:26 UTC hostname is now
`feedc0547f7eb794b03ae6d006fc9b22-taskrole1-0`. It exposes eight idle H100 80GB GPUs.
The first launch attempt rejected the stale HN before registration; retention
helpers exited because /tmp cannot create lock files (ENOENT). Thus no training
attempt occurred. Both envs now use the current hostname. Separate derived task
runtime directories change only driver/worker flock paths to the shared persistent
`/gemini/user/private/RebindEval-runtime-locks`. All eight lock files pass flock
acquire/release checks. Imported frozen sources, scientific code and data are
untouched. See runtime/HOST_RUNTIME_PROVENANCE.json and the dated amendment.
