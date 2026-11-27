# 00 — Bootstrap the new 8×H100 host

Nothing in tasks 1–3 can start until this passes. Work through it in order and **write the answers
into `todo/HOST_FACTS.md` and commit it** — the rest of the plan branches on them, and the person
who wrote this plan does not know them.

**2026-11-27 follow-up:** a complete private source bundle is now available, including exact-hash
recovery of stale/missing source references. Follow
[`H100X_SOURCE_HANDOFF_20261127.md`](H100X_SOURCE_HANDOFF_20261127.md) for its receipt, import tools,
the extra `/root/work/R` alias, cache wiring and OSU coordination. An operator can relay this bundle;
H100X itself does not need direct OSU connectivity.

## Step 1 — identify the machine

```bash
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
nproc; free -g | head -2
df -h / /tmp /dev/shm
```

Record: hostname (this becomes `HN` in every env file), how many H100s and how much memory each,
and where there is fast scratch with room for run directories. A 1.2B run root needs about 25 GB
per concurrent cell for checkpoints before retention deletes them; with 8 cells at once, plan for
**200 GB** of scratch.

For this host, the operator explicitly chose direct storage under
`/gemini/user/private` on 2026-11-27. Use
`RUNS=/gemini/user/private/RebindEval-runs`; keep the project, environments,
downloads, logs, packages and session handoff on the same permanent storage.
The earlier cross-directory hard-link observation is retained in `HOST_FACTS.md`
for history; the operator instructed us to stop investigating it and use this
storage directly. Packaging and result-preservation rules still apply.

## Step 2 — the decisive question: does this machine share OSU's storage?

```bash
ls -d /research/nfs_liu_1736/wang.21020/Muon_reasoning 2>/dev/null && echo "SHARED" || echo "NOT SHARED"
```

**If SHARED**, the bootstrap is nearly finished and the plan is much simpler: the code, the data, the
models, the template campaigns and the whole report tree are already there and already SHA256-correct.
Skip to step 5. Note the project root is `/research/nfs_liu_1736/wang.21020/Muon_reasoning` and that
it was about 97% full in November — check `df -h` on it before registering anything.

**If NOT SHARED**, you must pull everything from a host that has it. Continue to step 3.

## Step 3 (only if not shared) — pull the project onto this machine

Two hosts can serve you. **A100** (`wenbin@8.130.9.139`, key `~/.ssh/id_ed25519`, public-key only)
has the 300M and 520M templates, every model including 1.2B, and all the iGSM code. **OSU h100**
(`wang.21020@ece-cnc197130s.coeit.osu.edu`, password auth, needs the OSU VPN) additionally has the
**1.2B template campaigns**, which the A100 does **not**:

```
A100  reports/RR_SURFACE_V5_SCALE_20261024/{300m,520m}/e1/CAMPAIGN.json      <- no 1.2b
A100  reports/RR_VARTRACE_V1_20261024/{300m,520m}/e1/CAMPAIGN.json           <- no 1.2b
OSU   reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json             <- needed by task 1
OSU   reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json                  <- needed by task 2
```

Both 1.2B templates are site copies of the A800 archive on the OSU storage. Tasks 1 and 2 need
these exact templates, either fetched directly or delivered in the verified private bundle linked
above. Direct OSU connectivity from H100X is not required when an operator relays that bundle.
If neither the original templates nor the verified bundle is available, stop and report the missing input.

The reference pattern for this pull is `tools/bootstrap/pull_igsm520_20261125.sh` in this repo,
written for the A800 container, which did exactly this from the A100. Read it before writing your
own; the parts that matter are:

- it pulls **byte copies**, never rewrites a file, and uses `--skip-old-files`;
- large weight files come in ~400 MB chunks with a SHA256 check, because a single large transfer gets
  "Connection reset by peer";
- it makes `/home/wenbin/Muon_reasoning` (or whatever local root) a **path alias** of the real
  storage, so the absolute paths recorded inside the frozen campaign and the data manifests stay
  valid and no file has to be rewritten. **Do this.** It is the reason the A800 container could run
  a campaign registered elsewhere without touching a single registered path.

What to pull, at minimum, for tasks 1 and 2:

```
scripts/rr_e4f_igsm_20261121          scripts/rr_e4f_vartrace_20261121
scripts/rr_e4f_stage_tools_20261121   scripts/rr_surface_v5_scale_20261024
scripts/rr_vartrace_passes_stage_tools_20261121
scripts/rr_vartrace_v1_20261024       scripts/rr_vartrace_rescore_20261025
scripts/rr_surface_v4_e1s_20261021    scripts/rr_surface_v3_20261021
scripts/rr_surface_v1_20261020        iGSM_legacy_a1ed1d0
Muon_Rare_Composition_Pilot_v1
data/  (the directories named by the two template campaigns' data_files)
models/adamw_1.2b_4  models/muon_1.2b_4
reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json      + its decision/ dir
reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json           + its decision/ dir
reports/RR_SURFACE_V5_SCALE_20261024/EXPECTED_SOURCES_1.2b.json
reports/RR_E4F_20261121/DESIGN_E4F.json
reports/RR_E4F_20261121/REGISTRATION_E4F.json
```

The spectra daemon also imports
`scripts/rr_vartrace_passes_stage_tools_20261121/vtp_keep_export_spectra.py`.
Pull that serving-host directory as a byte copy and verify its dependencies;
the earlier minimum list omitted this required helper.

The A800 run found files the frozen list does not name but the evaluator needs. Expect them:

- `data/rr_surface_v1` — read by `surface_compile_v3.py`, not in the frozen `code_files`/`data_files`.
  Its absence failed the first smoke in the evaluate stage.
- the **gpt2 tokenizer cache**, because the machine may have no Hugging Face access. The second smoke
  failed on this. Copy the cache and set `HF_HUB_OFFLINE=1`.
- if the iGSM source tree is copied as root or another user, `git`'s ownership check will refuse it;
  set ownership to the running user. Contents must stay identical (`HEAD` a1ed1d04, clean).

The actual H100X smoke on 2026-11-27 found five more indirect dependencies of
`BuilderV2` that the original transfer allowlist omitted:
`data/rr_formal_v5/dev.jsonl`, `data/rr_formal_v5/train.jsonl`,
`data/rr_formal_v5/runner_v1/dev.jsonl`,
`data/rr_formal_v5/runner_v1/train_pool.jsonl`, and `data/native80k/pool.jsonl`.
Copy original bytes, never regenerate substitutes. Four exact hashes are in
the frozen surface-v1 provenance; the native pool needs a source transfer
receipt. The corrected exporter/checker enforce these dependencies. See
[`H100X_MISSING_RUNTIME_INPUTS_20261127.json`](H100X_MISSING_RUNTIME_INPUTS_20261127.json)
for a five-file supplement command and verified import procedure. The old
493-file bundle is byte-correct but incomplete for actual iGSM evaluation.

## Step 4 (only if not shared) — build the python environment

Mirror the serving host's versions rather than taking whatever `pip` offers today. A100 is
**torch 2.5.1+cu121, cuDNN 9.1.0**. A different PyTorch or cuDNN can select different kernels and sum
tf32 products in a different order, which over 682 steps diverges.

```bash
<venv>/bin/python -c "import torch;print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())"
```

Record it in `HOST_FACTS.md`. If it differs from 2.5.1+cu121 / 9.1.0, say so plainly in the amendment
you write in task 1 — it does not stop the work, but it is a fact about the data that belongs in the
record.

## Step 5 — verify before registering anything

```bash
# every file the template names must match the SHA256 the template records
<venv>/bin/python -I - <<'PY'
import json, hashlib, sys
from pathlib import Path
C = json.load(open("<template CAMPAIGN.json>"))
bad = []
for e in C["code_files"] + C["data_files"]:
    p = Path(e["path"])
    if not p.is_file():
        bad.append((str(p), "missing")); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != e["sha256"]:
        bad.append((str(p), "sha256 differs"))
print(len(C["code_files"]), "code,", len(C["data_files"]), "data files checked")
print("PROBLEMS:", bad if bad else "none")
PY

# the model weights against SHA256SUMS
cd models/muon_1.2b_4 && sha256sum -c SHA256SUMS

# and nothing is blocked
ls reports/RR_E4F_20261121/*.FAILED 2>/dev/null
```

All three must come back clean. A SHA256 mismatch on a frozen file is not something to work around:
report it and stop.

## Step 6 — the smoke

`e4f_chain.sh` runs a four-step smoke automatically the first time it sees a new host class, with one
component arm (`ffn_every3`) and one spectral arm (`p=0.5`) from the M source. Let it. It is how the
A800 run discovered all three missing-file problems above, cheaply.

While you are there, there is a **free and decisive check** worth recording. Both OSU and the A800
container ran the same 4-step smoke for iGSM 520M (M source, `ffn_every3` and `spectral_p05`,
lr 3e-4, from `muon_520m_4`), and `COMPLETE.json` records `weights_sha256` of the result. On the A100
these are:

| smoke cell | A100 `weights_sha256` |
|---|---|
| `…-smoke-M-ffn_every3-k0-o22-…` | `690b396122cf73c7843836a0d0925de2019c79377a063872d01fd923e904dec9` |
| `…-smoke-M-spectral_p05-k0-o22-…` | `f19109df354ad04d996805d1dba49a75d447b3a8395694284d83704b74fbf83b` |

If this machine's own iGSM 520M smoke reproduces those hashes, its software stack is bit-identical to
the A100's and no caveat about mixing hosts is needed anywhere. If it does not, the step-4 summaries
beside the hashes show the size of the gap. Either way, record it in `HOST_FACTS.md`. This is cheap
(four steps) and settles a question the project has been carrying since the A800 ran.

## When this file is done

`todo/HOST_FACTS.md` exists and is committed, with: hostname, GPU count and memory, scratch path and
free space, shared-or-pulled, project root, python path, torch/cuDNN versions, verification results,
smoke result, and the two smoke hashes. Then start task 1.
