# Runbook: running these cells on a cluster that is not OSU or the A100

Two tranches are ready to run. Both need only a GPU, the frozen project runtime and the model
checkpoints — no network access to OSU, and no part of the analysis is re-implemented.

| tranche | cells | scale | data | where it stands |
|---|---|---|---|---|
| A | 48 | 130M | `rr_vartrace_v3_cov/w{3,4,5}` | compiled and audited on the A100 |
| B | 144 | 300M / 520M / 1.2B | `rr_vartrace_v3_harder_d69/w{0,1,2}` | compiled and audited; **gated on the pilot** |

Tranche A is the better first use of an outside cluster: small models, data already audited, and it
is the step the collaborator called 最划算. Tranche B's 300M slice is worth taking only after the
pilot reading is known — see the gate below.

---

## 0. What you must copy to the cluster

```
scripts/rr_vartrace_v3_coverage_20261026/     the frozen runtime (tranche A)
scripts/rr_vartrace_v3_harder_20261203/       the derived runtime (tranche B)
data/rr_vartrace_v3_cov/w3 w4 w5              tranche A data
data/rr_vartrace_v3_harder_d69/w0 w1 w2       tranche B data
models/{adamw,muon}_<scale>_4                 the base checkpoints of each scale you run
reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_<scale>.json
```

Do **not** copy a `CAMPAIGN.json` from another host and edit it. Register fresh on the cluster: the
campaign records host, GPU list, run root and python path, and the gate re-verifies all of them.

Re-run the data audit after copying, before registering anything. It is cheap and it is the only
thing that catches a truncated transfer:

```
for w in w3 w4 w5; do for r in anchor_cov perm_cov anchor_unc perm_unc; do
  $PY scripts/rr_vartrace_v3_coverage_20261026/vt3_audit.py --data data/rr_vartrace_v3_cov/$w/$r
done; done
```

Every one must print `"status": "pass"`. If instead you want to regenerate rather than copy the data,
both generators are deterministic — see §4.

---

## 1. The environment rule that will bite you

**Never `pip install` into the project venv.** It is frozen, and `train_surface.py` verifies its own
code hashes against `TRAINER_CODE_SHA256.json` before training. If the cluster needs an extra package,
add it on a `.pth` path alongside the venv with `--no-deps`; do not touch the venv itself.
`--system-site-packages` does **not** inherit it.

GPU rule: idle GPUs only. On OSU's H200 the project uses **GPUs 4–7 only**; H100 uses 0–3. On your own
cluster, pass whatever is genuinely free to `--gpus`.

---

## 2. Tranche A — 48 coverage cells at 130M

### Three things that will bite you, in the order you will hit them

**1. The registrars hardcode worlds 0–2.** `prepare_vt3_campaign.py` enumerates worlds 0–2 and
hardcodes `ROOT` to the OSU path; the 4-scale registrar hardcodes `for world in range(3)`. Use
`coverage/make_vt3w_registrar.py`, which derives a registrar with a `--worlds` argument from the
4-scale one:

```
python -I make_vt3w_registrar.py <tools>/prepare_b2_vt2_campaign.py prepare_vt3w_campaign.py
python -I prepare_vt3w_campaign.py --task vt3 --size 130m --phase MAIN --worlds 3,4,5     --design <reports>/RR_4SCALE_20261121/DESIGN_VT3_4SCALE.json --sources A   # then again with M
```

The study string and cell-id prefix are deliberately unchanged: these are more blocks of the
registered study, not a new one, and they must land in the same analysis. Verified strict — re-
registering the published 300M A-source campaign through it gives **all 24 cells identical in every
field**.

**2. World ≠ rotation for w4 and w5.** The published registrar assumes `rotation == world` and one
global order seed. That holds for worlds 0–2 and is false for the top-up:

| world | rotation | order seed |
|---|---:|---:|
| w3 | 3 | 20261022 |
| w4 | **0** | **20261021** |
| w5 | **1** | **20261021** |

w4 and w5 deliberately mirror the main experiment's (rotation × seed) block structure. The derived
registrar reads both from each world's manifest instead of inferring them, so it fails loudly on a
missing schedule key rather than registering the wrong schedule. Registering w4 with the published
registrar dies on `KeyError: 'schedule_k4_s20261022'` — which is the good outcome; the bad one would
have been a silently wrong block.

**3. The two sources carry different learning rates.** This is the one that produces a plausible
wrong number rather than a crash:

| source | 130M learning rates |
|---|---|
| Muon (M) | AdamW 3e-5, Muon 3e-4 |
| AdamW (A) | AdamW 1e-4, Muon 1e-3 |

Do not copy one into the other. The derived registrar reads them from
`DESIGN_VT3_4SCALE.json` per scale and source, which is what keeps them apart.

### Combining worlds 0–2 with worlds 3–5 for the reading

`vt3_analyze.py` takes a **single** `--campaign` and finds every evaluation under that campaign's one
`eval_root`. Its `worlds` list is derived from whatever cells it finds, so pointing it at only the new
campaign reports a three-world result **with no error** — the six-block reading you wanted silently
becomes a three-block one.

`coverage/merge_vt3_campaigns.py` builds the combined view: one `CAMPAIGN.json` plus an `eval_root` of
symlinks into each source campaign. It copies nothing and modifies no registered file, and the result
is marked `analysis_view_not_a_registered_campaign` so it cannot be mistaken for something runnable.

```
python -I merge_vt3_campaigns.py --out <view> <w0-2>/CAMPAIGN.json <w3-5>/CAMPAIGN.json
python -I vt3_analyze.py --campaign <view>/CAMPAIGN.json     --rescore <rescore-dir>/vt_rescore.py --out <view>/RESULT
```

It refuses to merge across sources, across scales, across learning rates, or where cell ids collide,
and by default refuses if any cell has no evaluations yet (`--allow-incomplete` overrides). Each of
those refusals is tested. Note `--out` of the analyzer is a **directory**; it writes `VT3_RESULTS.md`
and `VT3_RESULTS.json` into it.

Read the result with the **unmodified** `vt3_analyze.py`. It carries the pre-registered equivalence
margin as a constant:

```python
EQUIV = 0.29          # no-effect bound for I_P on the log-odds scale
```

Run that file as-is on 6 worlds rather than porting its estimator. Same estimator, same hierarchical
bootstrap, same `(-0.29, +0.29)` criterion, same `I_P` / `I_C` / `P×C` decomposition — that is what
makes a 6-block reading comparable to the published 3-block one.

**Scope of "unmodified".** It is the final-step reading that the unmodified script produces, and the
6-world reading above is a final-step reading, so this is the file to run. A reading at an *earlier*
step — Route A of `AMENDMENT_VT3H_20261203.md` — cannot use it: `vt3_analyze.py` fixes
`final = max(c["eval_steps"])` and has no step argument. That reading uses `vt3_analyze_at.py`
(`coverage_runtime_bundle/derived/`), which changes the checkpoint and nothing else, and with no
`--step` is byte-identical to this one. Write "the estimator is unchanged; the step is a registered
choice", not "the unmodified analyzer".

**If the 130M Muon-source result weakens with 6 blocks, it is reported weakened.** The margin was
fixed before any of these runs; adding blocks is how we find out.

---

## 3. Tranche B — the harder variant

### The pilot gate comes first

Do not compile or run the 144 cells until the pilot reading is in. Pilot: 300M, world 0,
`anchor_unc`, both sources, both optimizers — 4 cells.

```
cd scripts/rr_vartrace_v3_harder_20261203
# smoke first; its report dir MUST be named smoke* or gate_vt2.py cannot find it
$PY -I prepare_vt3h_campaign.py --task vt3 --size 300m --phase SMOKE \
  --design <reports>/RR_VT3H_20261203/DESIGN_VT3H_20261203.json --root $R --code-dir $PWD \
  --data $R/data/rr_vartrace_v3_harder_d69 \
  --source-manifest $R/reports/RR_VARTRACE_V1_20261024/EXPECTED_SOURCES_300m.json \
  --report <reports>/RR_VT3H_20261203/smoke_<hostclass> --run-root $R/runs/rr_vt3h/300m \
  --host-class <hc> --hostname <host> --gpus <idle> --python $PY --microbatch 16 \
  --sources A --smoke-tag <hc>
$PY gate_vt2.py --campaign <...>/smoke_<hc>/CAMPAIGN.json --smoke-root <reports>/RR_VT3H_20261203
$PY run_vt2.py --campaign <...>/smoke_<hc>/CAMPAIGN.json \
  --campaign-sha256 $(sha256sum <...>/smoke_<hc>/CAMPAIGN.json | cut -d' ' -f1) --host-class <hc>
$PY smoke_summary_vt.py --campaign <...>/smoke_<hc>/CAMPAIGN.json

# then the pilot, one campaign per source, --phase PILOT
```

`run_vt3h_pilot.sh` in that directory does all of the above in order; read it before running it.

### Read the pilot blind

```
$PY -I pilot_calibrate.py --read mean <reports>/RR_VT3H_20261203/pilot_main_A pilot_main_M
```

`--read` is required and the tool reports exactly one of `mean` (average over both optimizers) or
`adamw`. **Do not compute the Muon − AdamW gap while deciding the knob.** Choosing a knob by the size
of that gap selects the variant on the effect it exists to measure, and a reviewer would be right to
call the variant tuned. The tool has no flag to re-enable that, and reporting both readings is the
same mistake by arithmetic: with the mean *m* and AdamW *a*, Muon is 2*m* − *a*.

| pilot reading | action |
|---|---|
| 30–70% | run the full grid at `--family-offset 16`, unchanged |
| above 70% | re-register at `--family-offset 32` (depth 10–13), then run |
| below 30% | re-register at `--family-offset 8` (depth 4–7), then run |

Once a setting is registered, the knob is not re-opened after any optimizer gap has been seen.

### The full grid

3 scales × 2 sources × 2 optimizers × 4 regimes × 3 worlds = 144. Stage **300M → 520M → 1.2B** so it
can be stopped early if the reading is clear at 300M. Use `--phase MAIN`, one campaign per source;
worlds 0–2, world *w* on schedule rotation *w*, order seed 20261022, launch order cov block first.

---

## 4. Regenerating the data instead of copying it

Both generators are deterministic in `(--world, --rotation, --seed)`:

```
# tranche A worlds
$PY vt3_generate.py  --world 3 --rotation 3 --seed 20261022 --out <data>/rr_vartrace_v3_cov/w3
$PY vt3_generate.py  --world 4 --rotation 0 --seed 20261021 --out <data>/rr_vartrace_v3_cov/w4
$PY vt3_generate.py  --world 5 --rotation 1 --seed 20261021 --out <data>/rr_vartrace_v3_cov/w5

# tranche B worlds
for w in 0 1 2; do
  $PY vt3h_generate.py --world $w --rotation $w --seed 20261022 \
      --out <data>/rr_vartrace_v3_harder_d69/w$w --family-offset 16
done
```

`--out` is the **world** directory; the generator creates `<out>/<regime>/` under it. It refuses to
overwrite an existing directory.

**Generate into the final path.** The manifest records the compile-time `train.path`, and the contract
compares it by `resolve()`, so a directory renamed after the fact fails registration. Both of this
project's compile steps have been caught by exactly this.

Sanity check that the harder knob is doing what it claims, and nothing else: at `--family-offset 0`
the derived generator reproduces the registered world 0 byte for byte — 40 of 40 data files; the 4
manifests differ only in `compiler_sha256`, the output path and the new `family_offset` field.

---

## 5. Sending results back

A result package must stay **under 30 MB**. Ship the campaign's `CAMPAIGN.json`, every
`workers/<cell>/STATUS.json`, every `evaluations/<cell>/step*/COMPLETE.json`, the `DATA_AUDIT.json` of
each data dir used, and the `RUNTIME_PROVENANCE.json` of the runtime. That is enough to re-run the
analysis here; the per-item `jsonl` files are what blow the limit, so leave them unless asked.

If a registration goes wrong, **do not edit a registered `CAMPAIGN.json`.** Move the directory to
`_failed_<name>_<timestamp>/` with a `WHY.txt` saying what happened and whether anything was read from
it, then re-register. There are examples of both in this project's report trees.

One more specific trap, met twice here: if you re-register a campaign whose cell ids match a previous
run, the worker may find the old run directory, decide training is already complete, and then fail in
evaluation because that run's checkpoints were pruned after scoring. Clear the stale run dirs, or use
a fresh `--run-root`.
