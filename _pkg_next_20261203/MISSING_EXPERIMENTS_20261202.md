# The three remaining experiments: what is arranged, what was not (2026-12-02)

Checked against the servers, not against the design files. One premise in the request needs
correcting before the plan makes sense, so that comes first.

---

## 1. Role-wise iGSM 130M — **arranged and running**

`reports/RR_ROLEWISE_130M_20261202`, 24 cells, launched 2026-12-02 on OSU h100 GPUs 0–3 and
h200 GPUs 4–7. At the time of writing: **14 complete, 7 running, 0 failed**.

It already reads exactly what was asked: `G2_trained_pairs` and `G2_heldout_pairs` are two
`probe_unit`s inside one probe file, scored on the same checkpoint, so

```
D        = G2_trained_pairs - G2_heldout_pairs      per optimizer
contrast = D(Muon) - D(AdamW)                        the "pair seen x optimizer" interaction
```

### The block question, answered in advance

The concern was that two or three blocks per source would put every interval across zero. It is
**6 blocks per source**, not two or three:

```
rotations k0, k2  x  order seeds o21, o22, o23   = 6 blocks
x sources A, M  x  optimizers adamw, muon        = 24 cells
primary families (full contrast): 10 of 16
```

Two things work in its favour and are worth stating before the numbers exist: **D is paired within
a single checkpoint** — both panels are scored on the same model, so the ~10-point run-to-run
scatter that dominates a single absolute iGSM reading largely cancels — and the clustering is
two-way over 10 families x 6 blocks.

Against it: `D(Muon) - D(AdamW)` does cross checkpoints and puts that scatter back. If the
intervals cover zero, that is the result and it will be reported as such. The bootstrap is
registered in advance: two-way cluster over families and blocks, 2000 draws, seed 20261121.

---

## 2. Coverage variant at larger scale — **the premise needs correcting first**

> "300M 以上没测出东西，是因为变体太简单"

The diagnosis is right but the implied gap is not. **Nothing is missing — every condition was
already run.** The full grid exists on disk:

| scale | AdamW source | Muon source | where |
|---|---|---|---|
| 130M | 24 cells | 24 cells | OSU `RR_4SCALE_20261121/VT3/130m/main_A`, `RR_VARTRACE_V3_COV_20261026/main` |
| 300M | 24 cells | 24 cells | A100 `RR_4SCALE_20261121/VT3/300m/main_{A,M}` |
| 520M | 24 cells | 24 cells | A100 `.../VT3/520m/main_{A,M}` |
| 1.2B | 24 cells | 24 cells | OSU `.../VT3/1.2b/main_{A,M}` |

Each is 3 worlds (w0–w2) x 4 conditions x 2 optimizers. So "8 个条件里只有 1 个成立" is not a
coverage gap in the runs — it is a **ceiling problem**: from 300M on, both optimizers solve 76% to
97% of the variant's Rebind problems, and there is no room left for a difference to appear.

That changes what "补" means. Adding more scales or more sources buys nothing. The two useful moves
are the ones named in the request, and only those.

### 办法二 — more blocks at 130M, both sources. **Started.**

This is the cheap, well-defined one, and it needs no new design: `vt3_generate.py` keys every draw
by `--world`, so more blocks is literally more worlds.

**Done 2026-12-02 on the A100** (all 8 GPUs were idle, and the v3 tooling, the shared cov data and
the 130M models were already there):

```
w3  rotation 3, order seed 20261022
w4  rotation 0, order seed 20261021     <- mirrors the main experiment's (rotation x seed) blocks
w5  rotation 1, order seed 20261021
```

All three generated and **all 12 regime-worlds pass `vt3_audit.py`** (16,384 train rows,
probes M 256 / CF 256 / G1 256 / G2 768 / SW 768 / S 512, 682 steps, each the same shape as w0–w2).

That takes 130M from 3 blocks to **6 blocks per source**, matching the role-wise tranche.

**Still to run**: 3 worlds x 4 conditions x 2 optimizers x 2 sources = **48 cells at 130M**.
Registration notes, which matter because two different registrars are involved:

- the Muon-source campaign uses `scripts/rr_vartrace_v3_coverage_20261026/prepare_vt3_campaign.py`,
  which **hardcodes `ROOT` to the OSU path, the M-source LRs (AdamW 3e-5, Muon 3e-4) and worlds
  0–2** — it needs a derived copy for worlds 3–5, the same way the role-wise runtime was derived;
- the 4-scale campaigns use `scripts/rr_4scale_stage_tools_20261121/` with `a100_vt3.env`, carry
  `world` as an explicit cell field, and use the **A-source 130M LRs (AdamW 1e-4, Muon 1e-3)`**.

Do not copy one registrar's learning rates into the other's source.

### 办法一 — a harder variant. **Designed, not yet built.**

Target: Rebind accuracy in **30%–70%** at 300M and above, from the current 76%–97%.

The lever is *not* family size. The variant reuses the main benchmark's own family templates
(`vt3_generate.py` calls v1's `make_template`), so its families are already the 16 VarTrace families
at depth 2–5. What makes it easy is **assignment diversity in training**: a quarter of the exposures
are "minor" rows, each carrying a *fresh* name map, so the model sees far more distinct assignments
than the main benchmark's 8 and learns "names are arbitrary" much better.

So the honest difficulty knobs, in order of how directly they attack that:

1. **Fewer distinct minor maps** — draw minor rows from a small fixed pool instead of a fresh map
   each time. This is the closest analogue of the main benchmark's 8 training assignments and the
   most likely to reproduce its difficulty.
2. **A smaller minor-row fraction** — currently exactly 3/4 of exposures are major; raising that
   reduces diversity without touching the map pool.
3. **Less training** — the budget knob named in the request. Cheapest to implement, but it moves
   away from the fixed-budget protocol, so it is the fallback rather than the first choice.

**This should be calibrated by a short pilot, not guessed.** One world, 300M, the `anchor_unc`
condition only, 2 optimizers = 2 cells per setting; sweep knob 1 over a small pool size and keep the
setting whose Rebind lands in 30–70%. Only then compile the full variant. Guessing the knob and
running 48 cells risks landing at a different ceiling or at the floor.

---

## 3. Dose–response — **not arranged; part of it is free**

### (a) From role-wise iGSM, no new runs

The re-registered rule relaxed four families, and the compiler already carries `moved_fraction` on
every Rebind row:

| family | moved fraction |
|---|---|
| q0_f2 | 0.50 |
| q0_f1, q2_f2, q3_f2 | 0.75 |
| the other twelve | 1.00 |

So the trend "does the deficit grow with the share of unseen pairs" is readable from the campaign
that is already running, over three distinct levels (0.50 / 0.75 / 1.00). This was registered in
advance in `AMENDMENT_ROLEWISE_20261202.md` under **Dilution**, so it is a pre-registered secondary
analysis and not a post-hoc trend hunt.

Caveat to state when reporting it: the three levels are **confounded with family identity** — only
one family sits at 0.50, three at 0.75 — so this is suggestive, not a controlled dose-response. It
costs nothing, which is exactly why it is worth reporting alongside, not instead of, (b).

### (b) VarTrace partial move — the controlled version, not built

Move 1 name, 2 names, or all names per Rebind problem, within one family, so the dose varies with
family identity held fixed. This is the clean test and it needs new data: a generator variant that
emits Rebind maps at a chosen Hamming distance from the trained map, plus an audit that the intended
number of pairs really is unseen.

Not started. It is the lowest priority of the three because (a) gives a first read for free.

---

## What to run where

| work | cells | where | state |
|---|---|---|---|
| role-wise iGSM 130M | 24 | OSU h100 0–3 + h200 **4–7 only** | running, 14/24 |
| coverage w3–w5 data | — | A100 | **done, audited** |
| coverage w3–w5, 130M, both sources | 48 | A100 (8 idle) or another cluster | ready to register |
| harder-variant pilot | ~6 | any | needs the knob-1 change first |
| harder variant, 300M+ | 48+ | A100 / other | after the pilot |
| VarTrace partial move | 48 | any | needs a generator variant |
| role-wise dose–response | 0 | — | analysis only, after the campaign |

**OSU H200: GPUs 4–7 only.** Every registrar in this repo already pins
`HOSTS["h200"]["gpus"] = [4, 5, 6, 7]`; keep it that way for anything new.

The 48 coverage cells are the best next use of an outside cluster: the data is compiled and audited,
the models are small, and the registration path is documented above.
