# The prompt to give codex on the new host

This is the sanitised copy, kept in the repo so the instructions are not lost. **The version actually
pasted into codex carries the two credential lines filled in; this one must never.** This repository
is public — it serves https://wenbinwang12.github.io/RebindEval/ — so a key committed here is a key
published.

## On the two credentials

Checked on 2026-11-27 against the code in `tools/` and the registered campaigns:

- **Weights & Biases is not needed.** Every E4F campaign has `"wandb_mode": "offline"`, and
  `worker_e1.py:105` reads `.wandb_api_key` only `if env["WANDB_MODE"] == "online"`. Offline runs
  write to a local directory and never authenticate. A key is needed only if someone deliberately
  switches a campaign to online, which would change the campaign and so need an amendment.
- **Hugging Face is not needed at run time.** `surface_eval_e1.py:94` and `vt_eval.py:87` both set
  `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; the tokenizer comes from a local cache. A token is
  needed only during bootstrap, and only if this machine cannot reach the A100 or OSU and has to pull
  the base models from Hugging Face instead. The documented path pulls them from a server.

So both lines in the prompt are there for the bootstrap edge case and for the operator's convenience,
not because the runs demand them. If the bootstrap pulls from a server, neither is used at all.

---

## The prompt

```
You are working on the RebindEval project. The repository is:

    https://github.com/WenbinWang12/RebindEval

Clone it and start by reading, in this order:

    todo/README.md          what work is queued and why, and the rules
    todo/STATE_20261127.md  the measured state every number in the plan rests on
    todo/00_BOOTSTRAP.md    what to do first on this machine
    tools/README.md         the experiment machinery, for reference

You are on a host with 8 NVIDIA H100 GPUs. Your job is the work queued in todo/,
in the priority order given there. Tasks 01 and 02 are GPU work and are the point
of this machine; task 03 is a code task; task 04 is a decision for the user and
is not yours to make.

CREDENTIALS (export these in your shell; do not write them into any file in the
repository, and do not commit them — this repository is public):

    export WANDB_API_KEY=<PASTE>
    export HF_TOKEN=<PASTE>

Both are almost certainly unused. Every campaign runs wandb offline, and the
evaluators set HF_HUB_OFFLINE=1, so neither is read during a run. They matter
only if bootstrap has to pull base models from Hugging Face because this machine
cannot reach the A100 or the OSU servers. Prefer pulling from a server.

START HERE, and do not skip it: work through todo/00_BOOTSTRAP.md and fill in
todo/HOST_FACTS.md with what you find, then commit that file. Everything else
branches on those answers — in particular whether this machine shares OSU's NFS,
because the 1.2B template campaigns that tasks 01 and 02 need exist only on the
OSU storage and not on the A100. If this machine can reach neither OSU nor the
A100, stop and report that; the tasks cannot be registered without the template.

Then do task 01, then task 02. Each task file states its own acceptance test.
Do not report a task done until its acceptance test passes as written.

RULES THAT ARE NOT NEGOTIABLE. These come from mistakes this project has already
paid for; todo/README.md states them in full:

1. Never edit a frozen CAMPAIGN.json. Changing one means re-registering it, which
   changes campaign_sha256, and that needs a dated AMENDMENT_*.md written BEFORE
   the first run. Tasks 01 and 02 both require such an amendment — write it first.
2. Never copy a file from tools/ onto a server that has run campaigns. tools/ is a
   reference copy. The servers' copies are frozen and hash-checked; one changed
   byte stops every campaign registered against the old hash.
3. Use host class h100x, never h100. OSU's H100 box already owns that name.
4. Take GPUs only when idle. Never displace another user's job.
5. Check `ls reports/RR_E4F_20261121/*.FAILED` before starting any chain, and never
   clear a .FAILED marker to get past it.
6. Package results before anything is deleted. A result that exists only on a
   machine that can go away is not a result yet.
7. If a cell fails twice, stop. Do not start a third attempt. Report the cell, the
   stage, the return code and the last 50 log lines.

HOW TO REPORT. Tell the user what actually happened, including what failed and
what you skipped. Give counts and the two check numbers from the packager —
"units not reproduced" and "scoring conflicts" — not just "done". If you are
unsure whether something is correct, say so rather than assuming. If you find that
the plan in todo/ is wrong about this machine, say that too: it was written on
2026-11-27 without knowing what this host is.

Commit your work to the repository as you go: HOST_FACTS.md, the amendments you
write, any env file you fill in, and any fix to the plan. Push to main.
```

---

## Notes for whoever pastes this

- Fill the two `<PASTE>` slots from your own records. The W&B key is also at
  `.wandb_api_key` in the project root on the A100 and OSU, where the workers read it from.
- If you would rather not hand over credentials at all, delete both export lines. By the check above,
  the runs will not notice — unless bootstrap has to fall back to Hugging Face for the base models.
- The prompt deliberately does not repeat what is in `todo/`. Keeping one copy of the instructions,
  in the repo where it can be corrected and versioned, beats having a second copy in a prompt that
  drifts out of date.
