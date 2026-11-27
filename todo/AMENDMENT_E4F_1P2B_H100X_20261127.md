# Amendment: proposed transfer of three 1.2B component blocks to h100x

Dated 2026-11-27; written before any H100X registration or run.
**PENDING OSU RELEASE — this document does not assert that the blocks have been released.**

## Scope and source record

Move iGSM k0-o22 and k2-o22 (task 01; 72 cells), then VarTrace k2-o22
(task 02; 36 cells), from h200 to h100x. Retain the original OSU campaigns as
historical evidence; do not edit them or import their workers/claims into this
host's live report tree. VarTrace k0-o22 stays on OSU.

The source operator's snapshots at 2026-11-27 11:32:59 UTC on h200 and
11:33:37 UTC on h100 recorded zero completed cells, worker STATUS files,
claims, node-local run directories and final COMPLETE files for all three
proposed blocks. h200 had no relevant processes. These observations are not
current exclusive scheduling rights: H100X_SOURCE_RECEIPT_20261127.json
explicitly records queue_released=false. Before activation, obtain a fresh
source audit and a recorded arrangement preventing OSU relaunch of these
three items. Stop only any verified waiting wrapper, never an active worker.
Do not disturb VarTrace k0-o22, which had 3 completed cells and one claim.

| Block | Original OSU campaign SHA256 |
|---|---|
| iGSM k0-o22 | 3beba7284ea30622b4ce00b265c98a17617d352dda1589e67e04d9644f0858ae |
| iGSM k2-o22 | deff0174fd461e16d318fefb6d1208a7ae9ea227971a8d37ec8390c72df53e63 |
| VarTrace k2-o22 | 17b593dac0b9bd037c28a48b72988b39ce955c2c72eb0565842ecb06eefefd58 |

New campaign SHA256 values: not yet created. Source release receipt/PID/log:
not yet supplied. Append dated activation evidence before any registration.
The unresolved source spectral FAILED marker remains evidence for task 04;
no marker has been cleared and no task-04 decision has been made.

## Rationale and unchanged experiment

STATE_20261127.md measured 162 GPU-hours queued on h200, with as little as
one available worker: roughly eight days at that share versus about 20 hours
on eight H100s for the three moved blocks. This is the historical motivation,
not a new measurement of queue occupancy. iGSM accounts for about 131
GPU-hours and VarTrace about 31. Run task 01 through acceptance before task 02.

Keep tf32, 682 steps, all design learning rates/arms/schedules, data, scoring,
trainer/evaluator bytes and the original templates. Microbatch stays 4 for
iGSM and 16 for VarTrace. Templates are the OSU 1.2b/e1 CAMPAIGN.json files
under RR_SURFACE_V5_SCALE_20261024 and RR_VARTRACE_V1_20261024.
Use the verified OSU v3 bundle, not the tools reference copy or A100 variants.

## Destination and preparation

Host class h100x; hostname
04d9f2813b9d70e4bf3b8c91a7d1b5cd-taskrole1-0; eight H100 80GB HBM3 GPUs,
81,559 MiB each. Claim only idle devices with the existing flock protocol.
Python 3.12.3, torch 2.5.1+cu121, CUDA 12.1 and cuDNN 90100 match the
specified A100 environment. No bit-identical 520M smoke is claimed.

Project root: /gemini/user/private/RebindEval-frozen/project.
Runs: /gemini/user/private/RebindEval-runs.
All payloads stay on the operator-selected persistent disk. OSU/home/root
aliases preserve original paths without rewriting manifests. The /home/wenbin
alias is presently blocked by ENOENT on this host; no frozen input was edited.

The archive SHA256 is
653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf;
493/493 imported files pass readback. Both model SHA256SUMS pass, and both
templates' 93 code/data entries match. Full input preflight still fails on the
missing /home alias; smoke remains unrun. Retention and spectra outputs must
be checked in actual use; no further disk/link investigation is requested.

Activation requires resolving the alias, full input PASS, recorded OSU release,
and local FAILED inspection before smoke/chain. Each task retains its original
acceptance requirements including spectra, complete evaluation steps, verified
result packages and an off-host copy. An empty package test is not acceptance.


## Activation update, 2026-11-27

The operator explicitly instructed: “不需要管，你跑你的就行，启动这三个实验块”.
Proceed locally without waiting for an OSU queue release receipt. This supersedes
this amendment's earlier waiting condition; it does **not** assert that the OSU
queue has been stopped or released. Source queue_released remains false/unknown,
and any concurrent OSU outputs must remain distinguished by host/campaign hash.
No OSU process, campaign or FAILED marker is changed by this authorization.

The /home alias is unnecessary for the actual imported OSU runtime. Its
frozen gate uses the already-available OSU root. The non-frozen bootstrap checker
incorrectly required an A100 path; it now derives the audit path from campaign.root.
With that correction, full input check r3 passes: 93 code/data entries, four source
manifest checks and both offline tokenizer checks. No registered input bytes changed.

The prescribed permanent disk is used directly. A separate host retention helper
will copy/hash/atomically publish final weights if cross-directory hard links are
unsupported, and keep them through packaging. This changes preservation only;
the spectra function and frozen training/evaluation code remain unchanged. The
helper's original/derived hashes and verification results will be recorded before
it processes completed cells. Maximum failure count is two. Stop further launches
if preservation fails. No result package or acceptance is claimed by startup.


## Current-container portability update, before first registration

The execution container now reports hostname feedc0547f7eb794b03ae6d006fc9b22-taskrole1-0;
8 H100s remain idle. The first startup attempt exited before any campaign or cell
because HN still named the previous container. /tmp reads work, but creating a
lock file returns ENOENT. No training attempt was made by that startup.

Use separately versioned rr_e4f_{igsm,vartrace}_h100x_20261127 directories copied
from the imported OSU runtime. Only run_e1.py and worker_e1.py change: GPU flock
paths use /gemini/user/private/RebindEval-runtime-locks/rr_surface_gpu<N>.lock.
All chains on this machine share those locks; GPU memory/occupancy checks remain.
The derived launcher chooses those directories. Trainer, optimizer, evaluator,
data and original imported files are byte-identical. New campaigns will register
the derived driver/worker hashes before any run; no frozen campaign is edited.
HOST_RUNTIME_PROVENANCE.json records all original/derived file hashes. Retention
helper locks use the same persistent lock directory. Updated HN is in both envs.


## Post-launch record — 2026-11-27 13:40 UTC

The local activation at 13:30:18 UTC registered iGSM k0-o22 as
`ba6056a31bd26dfcd30cc5bd43dcdef730a7fbae54a5a048d4be6fa0cc7fde42`
and its two-cell smoke as
`cc367b1ccae4ddd50cd587906c8d0e9e6d2e24a045089267fc7c3589cab72b2f`.
Both smoke cells trained successfully but failed evaluation at attempt 1,
return code 1, on missing data/rr_formal_v5/dev.jsonl. Four further indirect
builder data dependencies are absent. The earlier static PASS did not test
this dependency closure. The natural chain FAILED marker is retained; no
retry, component training or VarTrace launch occurred. Original frozen code,
data and the two registered campaign hashes remain unchanged.

A separate retention review found that the original checkpoint pruner could
delete a fallback checkpoint before the copying daemon opened it. Before
any future launch, the derived chain now defers all checkpoint cleanup until
full acceptance, packaging and verified off-host copy. It also refuses any
FAILED marker or its own DONE marker instead of removing them. The derived
retention helper uses its already-open source descriptor if a later hard-link
operation fails with ENOENT. These changes affect orchestration/preservation
only, are covered by 12 tests, and were not used by the failed smoke run.
No frozen CAMPAIGN.json, trainer or evaluator was edited. Derived hashes are
recorded in runtime/HOST_RUNTIME_PROVENANCE.json and RETENTION_PROVENANCE.json.

## Runtime-input restoration and bounded evaluation recovery

Following the operator's clarification that the A100/OSU runtime data are the
same, the verified 24-member supplement installed six absent data files and
preserved all eighteen existing files, including the OSU compiler and manifest.
Input hashes and CPU BuilderV2 initialization pass after restoring lost aliases.
The two existing smoke cells may execute evaluation attempt 2 using their
completed training and unchanged campaign. The current container hostname is
recorded separately in worker status; no frozen hostname or scientific input is
edited for this evaluation-only recovery. The standalone evaluator does not
claim a new training unit. GPU locks and fresh idle checks still apply. Attempt
1 evidence and the chain FAILED marker remain intact. A second failure stops
recovery; no third attempt is permitted. Weight files remain on disk until
packaging/retention and smoke acceptance requirements are reconciled.
