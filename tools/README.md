# tools — the experiment machinery, for reference

Pulled from the A100 server and OSU on 2026-11-27 so that whoever runs the work in [`../todo/`](../todo/)
can read the machinery before touching it. **This is a reference copy, not the thing that runs.**

## Read this before using anything here

The copy that runs is the one on the server, under `scripts/rr_e4f_stage_tools_20261121/` and
`scripts/rr_e4f_{igsm,vartrace}_20261121/`. Those files are **frozen**: every campaign records the
SHA256 of each one it uses, and the worker refuses to start if any of them has changed —
`surface_eval_e1.py` raises `Changed frozen file:` on the first mismatch.

So:

- **Do not** copy a file from here over a file on a server that has run campaigns. If it differs by a
  byte, every campaign registered against the old hash stops working.
- **Do** read these files to understand what a stage does, what an env file must contain, what the
  acceptance conditions mean, and what the trainer actually computes.
- On a **new** machine, the code must be pulled from a server that has it (see
  `../todo/00_BOOTSTRAP.md`), not from this repository. This copy exists to be read and diffed, and
  as a record of what the code was on 2026-11-27.

`SHA256SUMS.txt` records every file here. Of the 110 files, **33 are byte-identical to the SHA256
recorded in the frozen campaigns** (iGSM 520M k0-o22 and VarTrace 300M k0-o22); 0 differ. The rest
are helpers, env files and tooling written after those campaigns were registered, so no campaign
names them. Each file is compared only against its own task's campaign — iGSM and VarTrace have
files of the same name that are legitimately different.

```bash
cd tools && grep -v '^#' SHA256SUMS.txt | awk '{print $1"  "$2}' | sed 's|  tools/|  |' | sha256sum -c
```

## What is here

### `stage/` — the campaign machinery

The layer the todo tasks drive. Read these in this order:

| file | what it does |
|---|---|
| `e4f_chain.sh` | the entry point. Takes an env file, and for each item registers the campaign if it does not exist, runs the host-class smoke the first time it sees a new class, then runs the driver. **Refuses to run unless `hostname` equals the env file's `HN`**, and skips any campaign registered for a different host class. Writes `chain_<NAME>.log` and a `.DONE` / `.FAILED` marker. |
| `prepare_e4f_campaign.py` | builds a `CAMPAIGN.json` from a template plus the design. This is where the arms, the learning rates, the blocks and the frozen file lists come from. Line 139 pins the spectral LR grid to block k0-o22; line 157 requires `--decision` for `--stage spectral` on any other block. Both matter for `../todo/03`. |
| `e4f_wait_then_chain.sh` | waits for another chain's `.DONE` marker, then starts a chain. How the queues on OSU are built — and why one `.FAILED` stalls five of them. |
| `e4f_spectral_followup.sh` | the spectral sequence: grid → selection → extension rounds → `E4F_SPECTRAL_LR_DECISION.FINAL` → the arms on the remaining blocks. |
| `e4f_select_spectral_lr.py` | the learning-rate selection rule. Line 79 is `choices=("vartrace",)` — the single reason the iGSM spectral arms are empty at every scale. Its self-tests at lines 59–71 are the model for the ones `../todo/03` must add. |
| `e4f_keep_spectra.py` | CPU-only daemon. `--mode keep` hard-links final weights before retention deletes them; `--mode work` computes the dW spectra. **Must be running before cells complete**, or the weights are gone. |
| `e4f_shares.py` | the fraction of hidden parameters each arm puts under Muon — the `Share` column of the component tables. |
| `make_e4f_code.py` | assembles a task's frozen code directory. |

### `stage/env/` — 33 real env files

Every chain that has run on every host: `a100_*`, `h100_*`, `h200_*`, `a800_*`. These are the best
documentation of the format, because each one actually ran. Worth noting as you read them:

- microbatch is per task and scale, not per host: iGSM 1.2B uses **4**, VarTrace 1.2B uses **16**;
- `RUNS` is fast local scratch, never the shared NFS;
- `HC` is the host class and `HN` the exact hostname; both appear in the campaign record;
- the a800 files show a chain running against a **path alias** of someone else's storage layout,
  which is the pattern a new machine needs if it cannot share OSU's NFS.

### `e4f_code/igsm/` and `e4f_code/vartrace/` — the frozen per-task code

What a worker actually runs. `train_surface.py` is the trainer, `optim.py` holds Muon's
Newton–Schulz, `worker_e1.py` claims a GPU under `flock` on `/tmp/rr_surface_gpu<N>.lock` and runs
train then evaluate, `surface_eval_*.py` and `vt_eval.py` do the scoring, and `TRAINER_CODE_SHA256.json`
is the directory's own hash record. The gate scripts (`gate_e4.py`, `gate_vt.py`, `gate_scale.py`)
are the checks that run before a campaign is allowed to start.

### `packaging/`

| file | what it does |
|---|---|
| `make_e4f_components_pkg_remote.py` | builds the result packages. Needs a `PROFILES` entry per host — see `../todo/pkg_profile_h100x.patch.md`. **Note the two tables it writes, `E4F_UNITS_final.csv` and `E4F_CELL_PROBE_LEVEL.csv`, are not final-step data despite the name**: the evaluation step is not part of their key, so all ten steps accumulate into one row. Read `evaluations/<cell>/step0682/COMPLETE.json` instead. |
| `vt_final_rescore.py` | VarTrace valid-derivation at the final step. That column is **not** in `COMPLETE.json`, which carries only `official` and `answer`; it has to be recomputed with `vt_rescore.score` over the per-item jsonl on the machine holding the runs. Must report `scoring_conflicts: 0`. |

### `bootstrap/`

`pull_igsm520_20261125.sh` is the script that brought a whole campaign's worth of code, data, models
and templates onto a bare A800 container from the A100. **Read it before writing any pull of your
own** (`../todo/00_BOOTSTRAP.md` step 3). It is the proven pattern: byte copies with
`--skip-old-files`, weights in ~400 MB chunks with SHA256 checks because a single large transfer gets
reset, and a path alias so the absolute paths inside frozen campaigns stay valid.

`e4f_chain_if_time.sh` starts a chain only if its campaign is expected to finish before a deadline —
written for the 45-hour container. Useful for any host with a known end time.

### `paper_figs/`

The three scripts that turn results into the appendix tables: `prep_e4f_components.py` (iGSM),
`prep_e4f_vt_components.py` (VarTrace), and `make_comp_table.py`, which writes the rows between the
`% generated:begin` / `% generated:end` markers in the appendix. If the todo tasks produce the 1.2B
blocks, these are what put them in the paper.

Both prep scripts drop any block whose 36 cells are not all complete, and print why. That is
deliberate: a block with a partial set of arms would bias the comparison between arms.

## The conventions worth knowing before you run anything

- **A campaign is frozen at registration.** Changing one means re-registering, which changes
  `campaign_sha256`, which needs a dated amendment written first. There are several in the project
  folder as models — `AMENDMENT_E4F_A800_20261125.md` is the closest to the todo situation.
- **One host class per block**, so every contrast inside a block is between runs on the same hardware.
- **GPUs are taken only when idle**, under `flock`; exit code 75 means deferred, not failed.
- **A `.FAILED` marker stops everything behind it.** Check `ls reports/RR_E4F_20261121/*.FAILED`
  before starting a chain, and never clear one to get past it.
- **Package before anything is deleted.** A result that exists only on a machine that can go away is
  not a result yet.
