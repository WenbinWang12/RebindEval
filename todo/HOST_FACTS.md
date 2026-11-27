# HOST_FACTS — the new 8×H100 host

**This file is a template. Fill it in during `00_BOOTSTRAP.md` and commit it.** The rest of the plan
branches on these answers and the person who wrote the plan does not know them.

Until this file is filled in, tasks 1 and 2 cannot start: their env files have four `FILL` values
each that come from here.

---

## Identity

- hostname (`hostname`): …
- GPUs (`nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader`): …
- CPU cores, RAM: …
- who else uses this machine, and which GPUs are ours: …

## Storage

- shares OSU NFS (`/research/nfs_liu_1736/wang.21020/Muon_reasoning`)? **yes / no**
- project root used: …
- if pulled rather than shared: from which host, when, and is the root a **path alias** of the real
  storage (so the absolute paths inside the frozen campaigns stay valid)? …
- run root (fast scratch) and free space: …

## Software

- python / venv path: …
- `torch.__version__`, `torch.version.cuda`, `torch.backends.cudnn.version()`: …
- matches the A100's **2.5.1+cu121 / 9.1.0**? **yes / no** — if no, say so in the amendment
- Hugging Face reachable? If not, is the gpt2 tokenizer cache in place and `HF_HUB_OFFLINE=1` set? …

## Verification (bootstrap step 5)

- template `code_files` + `data_files` SHA256 check: … of … files, problems: …
- model weights `sha256sum -c SHA256SUMS` for `adamw_1.2b_4`, `muon_1.2b_4`: …
- `ls reports/RR_E4F_20261121/*.FAILED` at bootstrap time: …

## Smoke

- host-class smoke for iGSM 1.2B: pass / fail, and if it failed, what was missing …
- host-class smoke for VarTrace 1.2B: …

### The software-stack check (bootstrap step 6)

If an iGSM **520M** smoke was run here, its `weights_sha256` against the A100's:

| smoke cell | A100 | here |
|---|---|---|
| `…-smoke-M-ffn_every3-k0-o22-…` | `690b396122cf73c7843836a0d0925de2019c79377a063872d01fd923e904dec9` | … |
| `…-smoke-M-spectral_p05-k0-o22-…` | `f19109df354ad04d996805d1dba49a75d447b3a8395694284d83704b74fbf83b` | … |

Match → this machine's stack is bit-identical to the A100's and no caveat about mixing hosts is
needed anywhere. Mismatch → record the step-4 summaries beside the hashes so the size of the gap is
known. Either way this is four steps of compute and settles a question the project has carried since
the A800 container ran.

## Env values for the task files

Copy these into the four `FILL` slots of each env file in `todo/env/`:

```
R=
PY=
HN=
RUNS=
```

`HC=h100x` and `GPUS=0,1,2,3,4,5,6,7` are already set and should not change — see the host class note
in `README.md` for why this machine must not call itself `h100`.
