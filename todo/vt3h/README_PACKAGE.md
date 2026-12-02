# Next experiments: rules, runbooks and the analysis that must not change

Packaged 2026-12-03. Agreed priority, and the state of each item:

| order | work | cells | state |
|---|---|---|---|
| 1 | role-wise iGSM 130M | 24 | **23/24 complete, 0 failed** — one cell finishing |
| 2 | coverage variant, 130M, worlds 3–5, both sources | 48 | data compiled and audited; ready to register |
| 3 | harder variant, 300M+ | 144 | **data compiled and audited, registered, pilot running** |
| — | matched-step reading of the registered data | 0 | **done — all 8 conditions in band, no GPU time** |
| — | dose–response (a) | 0 | script here, appendix only |
| — | dose–response (b) VarTrace partial move | — | deferred to future work, as agreed |

~7 weeks to the deadline.

**Change since the first version of this package**, at the user's instruction ("300M 以上的也排上吧"):
the 300M+ variant is now queued rather than held back for the case where role-wise and the 130M
top-up both come out weak. Section 3 below is rewritten accordingly — the difficulty knob is chosen,
registered and running, and one of the two knobs the plan named was tried and rejected on evidence.

---

## 1. Role-wise iGSM 130M

### The re-registered rule, in full

> Per family, hold out role–name pairs in the subset $S$ of layers that **maximizes the number of
> names held out**, subject to at least one admissible training assignment existing. Ties are broken
> in hash order. The held-out assignment $h$ is the first effective assignment, in hash order, that
> admits training; among those, one supporting the full contrast is preferred.

`rolewise/APPENDIX_C3_REPLACEMENT.md` is drop-in prose for Appendix C.3: the rule, why the original
was infeasible, the proof that the rule subsumes the original where the original works (12 of 16
families unchanged, checked as a hard audit failure), the per-family table, the registered primary /
secondary / dilution analyses, and the derived-runtime note. `rolewise/AMENDMENT_ROLEWISE_20261202.md`
is the registration document itself.

### Reporting order, fixed in advance

1. **Primary**: the interaction $D(\text{Muon}) - D(\text{AdamW})$ with its 95% interval.
2. Alongside it, **each optimizer's own $D$** — $D = $ `G2_trained_pairs` $-$ `G2_heldout_pairs`.
3. Over the **10 full-contrast families** (primary) and the **7 original-rule families**
   (secondary, registered in advance). Both are reported; neither is picked after the fact.
4. Two-way cluster bootstrap over families and blocks, 2000 draws, seed 20261121.
5. **If an interval covers zero, that is the result and it is written as such.** Section 3.2's
   wording follows the outcome, per the two forms already agreed.

6 blocks per source (rotations k0, k2 × order seeds o21, o22, o23). $D$ is paired within a single
checkpoint, so the ~10-point per-cell iGSM scatter largely cancels; $D(\text{Muon}) -
D(\text{AdamW})$ does cross checkpoints and puts part of it back.

### Dose–response (a), appendix only

`rolewise/rolewise_dose_response.py` — no new runs. Reads the contrast against `moved_fraction`
(0.50 for q0_f2, 0.75 for q0_f1/q2_f2/q3_f2, 1.00 for the other twelve) with the registered
bootstrap. The script prints its own confound: the dose is tied to family identity, one family at
0.50 and three at 0.75, so it is **suggestive, not a controlled dose-response**. Appendix only; at
most one sentence in the main text noting the direction agrees.

```
python -I rolewise/rolewise_dose_response.py <report dir> --out dose.json
```

---

## 2. Coverage variant, 130M, worlds 3–5

### What is already done

Worlds w3, w4 and w5 are generated on the A100 and **all 12 regime-worlds pass `vt3_audit.py`**:

```
w3  rotation 3, order seed 20261022
w4  rotation 0, order seed 20261021    <- mirrors the main (rotation x seed) block structure
w5  rotation 1, order seed 20261021
```

Each has 16,384 train rows and probes M 256 / CF 256 / G1 256 / G2 768 / SW 768 / S 512 over 682
steps — the same shape as w0–w2. Data at `data/rr_vartrace_v3_cov/w{3,4,5}/<regime>/` on the A100,
regenerable anywhere from `coverage/vt3_generate.py` with the arguments above.

### Still to run: 48 cells

3 worlds × 4 regimes (`anchor_cov`, `perm_cov`, `anchor_unc`, `perm_unc`) × 2 optimizers × 2 sources,
all at 130M. This is the piece best suited to an outside cluster: small models, data already
compiled and audited.

**The one way to get the registration wrong.** Two different registrars are involved and they carry
different sources' learning rates:

| source | registrar | 130M learning rates |
|---|---|---|
| Muon (M) | `coverage/prepare_vt3_campaign.py` | AdamW 3e-5, Muon 3e-4 |
| AdamW (A) | `scripts/rr_4scale_stage_tools_20261121/` + `a100_vt3.env` | AdamW 1e-4, Muon 1e-3 |

Do not copy one into the other. `prepare_vt3_campaign.py` additionally hardcodes `ROOT` to the OSU
path and enumerates worlds 0–2 only, so worlds 3–5 need a derived copy with recorded provenance —
the same pattern as `scripts/rr_rolewise_20261202` (one documented change, everything else
byte-identical, `RUNTIME_PROVENANCE.json` with source/derived sha256 per file).

**OSU H200: GPUs 4–7 only.** Every registrar here already pins `HOSTS["h200"]["gpus"] = [4,5,6,7]`.

### The analysis must not change — so run the original script

`coverage/vt3_analyze.py` is the **unmodified** original, and it reads the **final step**. The
pre-registered equivalence margin is a constant inside it:

```python
EQUIV = 0.29          # no-effect bound for I_P on the log-odds scale (half of v2 maps8 - random)
```

Run this file as-is on 6 worlds rather than porting its estimator. That is what makes the 6-block
reading comparable to the published 3-block one: same estimator, same hierarchical bootstrap, same
`(-0.29, +0.29)` no-effect criterion, same `I_P` / `I_C` / `P x C` decomposition.

`coverage/DESIGN.md` is the original design, which states the criterion independently:
*"no predictability effect: CI of I_P inside (−0.29, +0.29) (half of v2's maps8 − random contrast of
−0.58)"*.

A reading at an *earlier* step — Route A — cannot use this file; see "Which analyzer each route
uses" below.

**If the 130M Muon-source result weakens with 6 blocks, it is reported weakened.** The whole point of
adding blocks is to find out, and the margin was fixed before any of these runs.

---

## 3. Making the variant measurable at 300M+ — two routes, both registered

`AMENDMENT_VT3H_20261203.md` is the registration document; `harder_variant/DESIGN_VT3H_20261203.json`
is the design file (sha256 `bb149bcb9b6207c3024143fcc5c5d777492baccb303eaf3cae5202369f8a2115`).

### Route A — read the registered data at a step fixed in advance. **No new runs.**

Every v3 cell was already evaluated at ten steps, so the difficulty curve is on disk. Rebind passes
through 30–70% on the way up at **all four scales and both sources**:

| scale | src | step | Rebind, mean over regimes | range over 4 regimes | Train% |
|---|---|---:|---:|---|---:|
| 130M | A | 460 | 45.4 | 36.4 – 52.9 | 75.9 |
| 130M | M | 460 | 55.0 | 46.4 – 61.8 | 80.7 |
| 300M | A | 320 | 51.0 | 44.4 – 55.8 | 73.7 |
| 300M | M | 320 | 54.3 | 49.4 – 58.8 | 75.1 |
| 520M | A | 220 | 47.4 | 41.2 – 53.1 | 67.3 |
| 520M | M | 220 | 47.7 | 40.5 – 53.5 | 67.0 |
| 1.2B | A | 150 | 53.5 | 47.4 – 60.2 | 68.7 |
| 1.2B | M | 150 | 53.9 | 47.7 – 59.2 | 67.8 |

`harder_variant/step_band_scan.py`. The rule is fixed in advance and is **not** "best step per cell":
all four regimes must be in band at one shared step, because reading each regime at its own best step
would vary training across the conditions the 2×2 compares. Several steps qualify in every row.

Its weakness, stated rather than hidden: Train is 67–81%, so difficulty is matched by undertraining,
and a reviewer can fairly say Muon converges faster and has therefore trained more at a fixed early
step. That is why Route B exists. The published main reading stays at step 682.

### Route B — a harder variant at full budget

**The knob is query depth, via the family index.** `make_template` derives difficulty from the family
index alone (`depth = 2 + family // 4`), so `vt3h_generate.py --family-offset 16` gives depth 6–9 over
the same four shapes. Measured against the registered variant:

| | registered v3 | harder, depth 6–9 |
|---|---|---|
| role predictability, anchor / perm | 0.803–0.809 / 0.216–0.221 | 0.787–0.790 / 0.131–0.136 |
| G2 `unseen_names` | 0.0 | **0.0** |
| distinct minor maps per family | 256 | 256 |
| `vt3_audit.py` | pass | **pass, 12/12 regime-worlds** |

**At `--family-offset 0` the generator reproduces the registered world 0 byte for byte**, so the knob
is provably off when off.

**The knob this package first recommended was tried and rejected.** "A smaller pool of distinct minor
maps" was built and measured rather than argued about, and it fails twice: `vt3_audit.py` requires 256
*distinct* minor maps per family and a pool of P gives P; and shrinking the pool cuts the names
training ever sees, so Rebind's share of never-seen names rises from 0.00 to 0.64 / 0.47 / 0.24 at
P = 2 / 4 / 8. That would make Rebind partly an unseen-token test — the thing the coverage arm exists
to hold fixed. "A larger major-row fraction" fails the same audit assertion. Both are recorded in the
design file so the rejection is auditable.

### Which analyzer each route uses

**Correction to the earlier version of this package.** It said `vt3_analyze.py` runs unmodified on
both routes. True for Route B; false for Route A. The published analyzer fixes
`final = max(c["eval_steps"])` and has no step argument, so it can only ever read step 682 — Route A
reads an earlier step by design and cannot use it.

| route | analyzer |
|---|---|
| B (harder variant, full budget, final step) | `vt3_analyze.py`, **unmodified** |
| A (registered data, earlier step) | `vt3_analyze_at.py`, derived by `make_vt3_step_analyzer.py`, adding `--step` |

The derived one changes only which checkpoint is read. The log-odds estimator, the +0.5 correction,
both bootstraps and their seeds, the `I_P`/`I_C`/`P×C` decomposition and `EQUIV = 0.29` are
untouched. With no `--step` its output is byte-identical to the published analyzer's, checked on the
300M A-source campaign; `--step` relabels every heading with the step; and a step that was not
evaluated for all cells is refused rather than silently dropping them.

Say "the estimator is unchanged; the step is a registered choice" — not "the unmodified analyzer".

### Calibrating without selecting on the outcome

Target: Rebind in **30–70%**. Pilot: 300M, world 0, `anchor_unc`, both sources, both optimizers.
Decision rule, fixed now: in band → run the full grid unchanged; above → `--family-offset 32`
(depth 10–13); below → `--family-offset 8` (depth 4–7); re-register before running either.

`harder_variant/pilot_calibrate.py` and `step_band_scan.py` both **require `--read {mean,adamw}`**
and report exactly one reading. This closes a hole in the version first shipped in this package,
which printed an AdamW column and a mean column side by side — with both, Muon is `2*mean - AdamW`,
so showing both is showing the gap. Neither tool has a flag to re-enable that.

```
python -I harder_variant/step_band_scan.py --read mean <campaign dirs...> --out scan.json
python -I harder_variant/pilot_calibrate.py --read mean <pilot report dirs...>
```

## Manifest

```
MISSING_EXPERIMENTS_20261202.md      the full audit of what was and was not arranged
rolewise/AMENDMENT_ROLEWISE_20261202.md   the registration document
rolewise/APPENDIX_C3_REPLACEMENT.md       drop-in replacement prose for Appendix C.3
rolewise/rolewise_dose_response.py        dose-response (a), prints its own confound
rolewise/rolewise_build_plan.py           the name plan under the re-registered rule
rolewise/rolewise_compile.py              the compiler
rolewise/rolewise_audit_independent.py    row-level audit, independent of the plan
rolewise/rolewise_prepare_campaign.py     campaign registrar
coverage/vt3_analyze.py              UNMODIFIED original — carries EQUIV = 0.29; final step only
coverage/vt3_analyze_at.py           same estimator with --step, for Route A only (see below)
coverage/vt3_generate.py             world generator (--world keys every draw)
coverage/vt3_audit.py                per-regime audit
coverage/prepare_vt3_campaign.py     M-source registrar (worlds 0-2, OSU ROOT hardcoded)
coverage/DESIGN.md                   original design, states the no-effect criterion
harder_variant/DESIGN_VT3H_20261203.json   the registered design, incl. the rejected knobs
harder_variant/vt3h_generate.py      derived generator; --family-offset is the only knob
harder_variant/step_band_scan.py     Route A; requires --read, reports exactly one reading
harder_variant/step_band_scan_300m_520m.json  the 300M/520M scan output
harder_variant/pilot_calibrate.py    Route B calibration; requires --read, one reading
harder_variant/make_vt3h_registrar.py   derives the registrar (two identity strings)
AMENDMENT_VT3H_20261203.md           the registration document for both routes
```
