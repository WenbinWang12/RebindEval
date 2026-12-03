# Making the coverage variant measurable at 300M and above (2026-12-03)

Registered before any model was trained on the new data. Two independent routes to the same
objection, one of which turns out to need no GPU time at all.

The objection, as the collaborator put it: *"300M 以上没测出东西，是因为变体太简单、准确率接近天花板，
并不是说明没有效应。审稿人会指出『8 个条件里只有 1 个成立』。"* That diagnosis is right. From 300M up,
both optimizers solve 76–97% of the variant's Rebind problems at the final step, so there is no room
for a difference to appear.

---

## Route A — read the registered data at a step fixed in advance. **No new runs.**

Every RR-vartrace-v3 cell was already evaluated at ten steps (20, 30, 45, 70, 100, 150, 220, 320,
460, 682), so the variant's whole difficulty curve is on disk. Rebind passes through the 30–70% band
on the way up, at **every one of the four scales and both sources**:

| scale | src | step | Rebind, mean over regimes | range over the 4 regimes | Train% | Seen% |
|---|---|---:|---:|---|---:|---:|
| 130M | A | 460 | 45.4 | 36.4 – 52.9 | 75.9 | 72.8 |
| 130M | M | 460 | 55.0 | 46.4 – 61.8 | 80.7 | 77.7 |
| 300M | A | 320 | 51.0 | 44.4 – 55.8 | 73.7 | 70.4 |
| 300M | M | 320 | 54.3 | 49.4 – 58.8 | 75.1 | 73.8 |
| 520M | A | 220 | 47.4 | 41.2 – 53.1 | 67.3 | 64.9 |
| 520M | M | 220 | 47.7 | 40.5 – 53.5 | 67.0 | 66.5 |
| 1.2B | A | 150 | 53.5 | 47.4 – 60.2 | 68.7 | 69.2 |
| 1.2B | M | 150 | 53.9 | 47.7 – 59.2 | 67.8 | 68.2 |

Produced by `step_band_scan.py`. The selection rule is fixed in advance and is not "best step per
cell": **all four regimes must be in band at one shared step**, because reading each regime at its
own best step would vary the amount of training across the very conditions the 2×2 compares. Among
the steps that qualify, the one whose mean Rebind is closest to 50% is taken. Several steps qualify
in every row, so the choice is not delicate.

**Blinding.** The step is chosen from one reading only — the average over both optimizers, or AdamW
alone — never from the Muon − AdamW gap. `step_band_scan.py` requires `--read {mean,adamw}` and
reports that one reading. Reporting both would defeat the rule by arithmetic: with the mean *m* and
AdamW *a*, Muon is 2*m* − *a*. The same hole was present in `pilot_calibrate.py` as first shipped —
it printed an AdamW column and a mean column side by side — and has been closed the same way.

**What this reading is not.** It compares partly-trained models: Train accuracy is 67–81%, not at
ceiling. So difficulty is matched by undertraining rather than by a harder task, and a reviewer can
fairly object that Muon converges faster, so at a fixed early step Muon has effectively trained more.
That objection is the reason Route B exists. The published main reading stays at step 682.

---

## Route B — a genuinely harder variant at full budget. **Queued.**

### The knob, and the two knobs that were tried and rejected

The lever is *not* family size: `vt3_generate.py` already reuses the main benchmark's own templates,
so its families are the 16 VarTrace families at depth 2–5.

**Chosen: `vt3h_generate.py --family-offset 16`.** `make_template` derives difficulty from the family
index alone — `depth = 2 + family // 4`, `shape = family % 4` — so shifting the index set from
`range(16)` to `range(16, 32)` gives query **depth 6–9** over the same four shapes, with
`tier = family % 4` still cycling 0–3. Prompts grow from a median of 182 characters to 242.

It leaves everything the 2×2 measures alone. Measured on the generated worlds:

| | registered v3 | harder, depth 6–9 |
|---|---|---|
| role predictability, anchor | 0.803 – 0.809 | 0.787 – 0.790 |
| role predictability, perm | 0.216 – 0.221 | 0.131 – 0.136 |
| G2 `unseen_names` | 0.0 | **0.0** |
| distinct minor maps per family | 256 | 256 |
| `vt3_audit.py` | pass | **pass, all 12 regime-worlds** |

**Rejected knob 1: a smaller pool of distinct minor maps.** This was the lever named first in the
plan — the closest analogue of the main benchmark's 8 training assignments — so it was built and
measured rather than argued about. It fails twice:

* `vt3_audit.py` rejects every world with `regime_rule_minor_repeats: 16`. The design *requires* 256
  distinct minor maps per family; a pool of P gives P (measured: 257 distinct maps per family in the
  registered variant, against 9 / 5 / 3 at P = 8 / 4 / 2).
* It confounds the outcome. Shrinking the pool shrinks the names training ever sees — mean
  `names_exposed` 18.6 / 26.0 / 36.1 at P = 2 / 4 / 8 — so Rebind's share of never-seen names rises
  from 0.00 to **0.64 / 0.47 / 0.24**. Rebind would stop being a rebinding test and become partly an
  unseen-token test, which is exactly what the coverage arm exists to hold fixed.

**Rejected knob 2: a larger major-row fraction.** `vt3_audit.py` asserts exactly 256 minor rows per
family, so changing the 3/4 major fraction fails the audit too.

### The derivation is one line of code

`scripts/rr_vartrace_v3_harder_20261203/` is derived from `rr_vartrace_v3_coverage_20261026`. All 32
inherited files are **byte-identical**; the trainer, evaluator, schedule rule, probe set and gate are
untouched. The only new file is `vt3h_generate.py`, which differs from `vt3_generate.py` in four
places: the knob's definition, its argument, the loop bound `range(FAMILY_OFFSET, FAMILY_OFFSET + 16)`,
and two extra fields in the design block.

**At `--family-offset 0` the derived generator reproduces the registered world 0 byte for byte** —
40 of 40 data files identical; the 4 manifests differ only in `compiler_sha256`, the output path, and
the new `family_offset` field. So the knob is provably off when it is off. Verified on the OSU H100
against `data/rr_vartrace_v3_cov/w0`.

`prepare_vt3h_campaign.py` is derived from the published 4-scale registrar with **two identity
strings** changed — study `RR-vartrace-v3-coverage` → `RR-vartrace-v3-harder-depth6_9`, prefix
`rrvt3` → `rrvt3h` — so a harder cell can never be confused with a registered coverage cell. (The
prefix lives in two places in that file, a table entry *and* a hardcoded f-string; both had to move.)

### Pilot gate, registered in advance

The full grid is **not** compiled until the pilot reading lands in the band. Pilot: 300M, world 0,
`anchor_unc`, both sources, both optimizers — 4 cells. Decision rule, fixed now:

| pilot reading | action |
|---|---|
| 30–70% | run the full grid at this setting, unchanged |
| above 70% | retry at `--family-offset 32` (depth 10–13); re-register first |
| below 30% | fall back to `--family-offset 8` (depth 4–7); re-register first |

The knob is not re-opened once a setting is registered and any optimizer gap has been seen.

### Full grid, after the gate

3 scales (300M, 520M, 1.2B) × 2 sources × 2 optimizers × 4 regimes × 3 worlds = **144 runs**. Staged
300M → 520M → 1.2B so it can be stopped early. Data for w0–w2 is compiled and audited.

---

## The estimator does not change. For Route A, the step does.

**Correction, 2026-12-03.** An earlier version of this document said `vt3_analyze.py` is run
*unmodified* on both routes. That is true of Route B and **false of Route A**: the published
analyzer fixes `final = max(c["eval_steps"])` and has no step argument, so every reading it can
produce is at step 682. Route A, which reads an earlier step on purpose, cannot be run with it.

The correction is a derived analyzer, `vt3_analyze_at.py`, built by `make_vt3_step_analyzer.py`
with one behavioural change: `--step` selects the checkpoint the reading is taken at. Everything
that makes the number comparable to the published one is untouched — the log-odds estimator with
the +0.5 correction, both bootstraps and their seeds, the `I_P` / `I_C` / `P×C` decomposition, and
the pre-registered `EQUIV = 0.29`.

So the claim to make in the paper is the narrow one, and it should be made in these words:

> the estimator is unchanged; the step it is applied to is a registered choice

Checked, not asserted:

| check | result |
|---|---|
| with no `--step`, output vs the published analyzer on the 300M A campaign | **byte-identical**, `VT3_RESULTS.md` and `.json` |
| `--step 320` | runs, and every heading names step 320 rather than "the final step" |
| `--step 999` (never evaluated) | refused, naming the cells — it will not silently drop cells and change which worlds enter the reading |

Route B needs none of this: it runs at the full budget and reads the final step, so it uses
`vt3_analyze.py` itself, unmodified. The same goes for the 6-world coverage reading in
`RUNBOOK_EXTERNAL_CLUSTER.md`, which is also a final-step reading.

**The registered design file is left exactly as registered.**
`DESIGN_VT3H_20261203.json` still says `"analysis": "vt3_analyze.py, UNMODIFIED, ..."`, and it is
not being edited. Two reasons. Its sha256 — `bb149bcb9b6207c3024143fcc5c5d777492baccb303eaf3cae5202369f8a2115`,
unchanged — is the thing that makes "registered in advance" checkable, and quietly rewriting a
registered file to match what was later discovered is the failure mode the registration exists to
prevent. And the sentence sits under `protocol_identical_to_the_registered_variant`, whose other
keys are the harder variant's data, training and evaluation; read in its own block it describes
Route B, where it is true. Route A appears in a separate key,
`relationship_to_the_matched_step_reading`, which claims no analyzer and names
`step_band_scan.py` for the step choice. So the design is not wrong, only capable of being
misread — and this paragraph, not an edit to the file, is the remedy.

## Gate result, 2026-12-03 04:2x — OPEN at the registered setting

The 300M pilot finished all four cells at the declared final step (682). `pilot_calibrate.py
--read mean` reports the one blinded statistic the rule allows — Rebind accuracy averaged over both
optimizers — and nothing else:

| pilot | Rebind %, mean over both optimizers | band [30, 70] |
|---|---:|---|
| source A | 50.5 | in band |
| source M | 53.3 | in band |

`GATE: accept`. Both sources land within three points of the band's midpoint, so the decision is not
near an edge and does not turn on which reading was taken. Under the rule registered before any
model was trained, the action is **run the full grid at `--family-offset 16`, unchanged**. The knob
is now closed: it will not be re-opened whatever the optimizer gap turns out to be.

Nothing about the setting changed, so `DESIGN_VT3H_20261203.json` is not re-registered and its
sha256 is still `bb149bcb9b6207c3024143fcc5c5d777492baccb303eaf3cae5202369f8a2115`. The two
alternative offsets the design names — 32 if the reading had come out above the band, 8 if below —
are not used and were never compiled.

The reading was produced by the mechanical path: `run_vt3h_full.sh` parses only the `GATE:` line and
refuses to run on any other verdict. No Muon − AdamW gap was computed by the tool that opened the
gate, and none was seen.

## Status

| | state |
|---|---|
| Route A scan | **done**, all 8 conditions in band, no GPU time |
| harder data, w0–w2 | **compiled and audited** on OSU and A100 independently; 12/12 regime-worlds pass |
| derived runtime + registrar | **installed** on the A100, provenance recorded |
| `DESIGN_VT3H_20261203.json` | **registered**, sha256 `bb149bc…`, unchanged by the gate |
| 300M pilot smoke | **passed** |
| 300M pilot, 4 cells | **done**, 10/10 evaluations each |
| **pilot gate** | **OPEN** — 50.5 / 53.3, `GATE: accept` |
| full grid, 144 cells | **running**, staged 300M → 520M → 1.2B on the A100 |

---

## Disclosure, 2026-12-03: per-optimizer numbers seen during a debugging check

While verifying that `pilot_calibrate.py` reads the *declared* final step rather than the latest
step present on disk, I ran a diagnostic showing what the old rule would have returned for the
half-finished source-A pilot. It printed two per-optimizer Rebind accuracies: AdamW 48.4% at step
682, Muon 43.1% at step 460.

This does not compromise the gate, for three reasons:

1. **The readings are at different steps** (682 vs 460). Their difference is dominated by 222 steps
   of extra training, not by the optimizer. The quantity the blinding rule protects — the gap at a
   matched step — was not observed.
2. **The decision is mechanical and was fixed before any cell ran.** `pilot_calibrate.py` emits one
   blind reading and a `GATE:` verdict; `run_vt3h_full.sh` acts on that line. The band and the
   next-setting rules are in the registered design. No part of the choice routes through my
   judgement.
3. The knob will not be chosen by any gap at any point.

Recorded because the point of blinding machinery is that departures from it are stated rather than
quietly absorbed. If a reviewer considers this disqualifying for the source-A pilot, the remedy is
cheap: re-run the pilot on an untouched world (w1 or w2) at the same registered settings and gate on
that. The 130M top-up and the role-wise reading are unaffected.
