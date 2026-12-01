# Amendment: restart of VarTrace 520M spectral block k0-o21 on the OSU h100 — 2026-12-01

Written when the ghost state was archived and the chain restarted, as the project requires for
work on a registered campaign.

## What was wrong

The rest-chain started a driver on the h100 at 2026-11-29 08:43 EST. Four of the block's six
cells trained normally for about three hours and then stopped, all four within the same second
(unix 1795970623, 11:43 EST), together with their driver.

```
e4f-vt-520m-M-spectral_p0-k0-o21    step 532 of 682
e4f-vt-520m-M-spectral_p05-k0-o21   step 527 of 682
e4f-vt-520m-M-spectral_p1-k0-o21    step 522 of 682
e4f-vt-520m-A-spectral_p0-k0-o21    step 488 of 682
```

`A-spectral_p05` and `A-spectral_p1` never started.

**This corrects the 2026-11-30 reading of the same incident**, which recorded "driver started and
died immediately, worker logs 0 bytes". That was the state of the *empty* `driver_h100.log` and
the worker *stdout* files; the real training logs, `workers/<cell>/train.attempt1.log`, are
120-130 KB each and run for three hours.

## Why it stopped: not known

Each training log ends mid-run on an ordinary metrics line — no traceback, no CUDA error, no loss
or gradient anomaly. The host did not reboot (up 11 days at the check), `nvidia-smi` reports no
Xid and no ECC errors, the project filesystem was at 89% with 1.2 TB free, `/dev/shm` at 37%, and
no `.FAILED` marker was written. Four workers and their parent dying in one second points outside
the jobs. The chain's stdout was never redirected to a file, so nothing recorded it.

**The restart redirects stdout** to `chain_h100_520m_vartrace_spectral_rest.out`, so a second
death leaves evidence. That is the one change to how this chain is launched.

## What was done, and what was not

Archived, **moved and not deleted**, into
`reports/RR_E4F_20261121/vartrace/520m/spectral/k0-o21/stalled_20261201/` with a `WHY.md`:
the four worker directories whose `STATUS.json` said `running`, their stdout files, the two
claims naming dead driver pid 2870646, the empty `driver_h100.log` and `RUN_STATE_h100.json`.
The four partial run directories on `/dev/shm` (27 GB each, nine checkpoints
`weights-0020`…`weights-0460`) were renamed `stalled_20261201_*` in place; their listings,
recipes and metrics were copied into the archive.

Refusal conditions checked before anything moved: no live driver on this campaign, no claim
naming a live pid, and no `COMPLETE.json` anywhere in the block.

**The partial checkpoints are not resumed.** The budget is 682 steps, so no final-step weights
exist and no evaluation ever ran. `train_surface.py` is not bitwise reproducible — it seeds the
RNG but never calls `torch.use_deterministic_algorithms()` and leaves cuDNN benchmarking on — so
a fresh run is a valid run of the same configuration, not a continuation. A cell's weights, dW
spectra and scores must come from one execution, which is the rule the 20 voided cells of
2026-11-28 established. All six cells are re-run whole.

Nothing was re-registered. `CAMPAIGN.json` (sha256 `911615af3727d105…`) and the execution gate
are untouched, and the frozen registrar, driver, worker, gate and evaluator are the ones already
in place.

## Host

| | |
|---|---|
| host class | h100 (the block is frozen to this class; `hosts: {h100}`) |
| hostname | the OSU h100 |
| GPUs | 0–3 |
| run root | `/dev/shm` (37% used, 479 GB free) |

At the restart all four cards held another user's VLLM work, about 88 GB each. The chain was
started anyway: `run_e1.py` claims only cards whose memory is free and waits indefinitely
otherwise, so it takes nothing from the other user and begins the moment a card frees. Confirmed
after launch — driver alive, `status: running`, no claims, no jobs.

The keep and work daemons were verified up (4 processes) **before** the chain started, which is
the omission that cost twenty cells their spectra on 2026-11-28.

## Expected cost and what it buys

Six cells, about 4.0 h each from the matching k2-o22 block, four at a time: roughly 8 h of
wall-clock once cards free.

It gives the VarTrace 520M spectral arms `p=0.5` and `p=1` a **second block**. They rest on one
block today (`tab:vtspec`, 520M column, filled 2026-12-01), so their entries carry no
between-block spread at all. `p=0` would go from two blocks to three, and Muon and AdamW from
four to five.

## Stopping conditions

- Any `.FAILED` marker under `RR_E4F_20261121` stops the chain; it is not cleared without
  understanding what produced it.
- If the four cells die together a second time, the `.out` file is read first and the cause is
  established before any further restart.
- The second item of this env file, block k2-o21, is not yet registered; it registers and runs
  behind k0-o21 in the ordinary course.

---

## Note added 2026-12-01 06:07 EST: the wait may be long

54 minutes after the restart the driver is healthy and has claimed nothing, which is correct
behaviour — but the four cards are held by **`VLLM::EngineCore` processes of another user, each
about 88 GB and each already running 7.5 hours**. That is an inference server, not a training job
with a finite step budget, so there is no basis for predicting when it ends. The earlier estimate
of "~8 h once cards free" stands, but "once cards free" may be a long time.

Two things were considered and rejected:

- **Taking the cards.** Not done, and `run_e1.py` would not do it either; it claims only cards
  whose memory is free. The standing rule is to never use GPUs held by other users.
- **Moving the block to the OSU h200**, whose GPUs 4–7 are idle. This would mean rewriting a
  registered `CAMPAIGN.json` — the frozen record names `hosts: {h100}` only, and `run_e1.py`
  indexes `campaign["hosts"][host_class]`, so an h200 driver cannot start against it. The project
  rule is that registered campaigns are never rewritten and that a block stays in one host class.
  On 2026-11-27 the user declined to touch a frozen record to save 16 cells; the same reasoning
  applies to these 6. **This is the user's call, not an operator decision, and it has not been
  made.**

The chain stays queued. If the h100 cards do not free, the VarTrace 520M spectral `p=0.5` and
`p=1` entries remain on one block, which the paper already states.
