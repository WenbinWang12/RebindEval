# VarTrace v3: coverage-controlled name–role predictability (pre-registration, 2026-10-26)

Written after the v2 results and the 2026-10-26 Codex review, before any v3 training run. The user asked to proceed
("看一下codex最新的comments然后继续推进").

## Why v3
v2 (RR_VARTRACE_V2_STAB_20261025) found Muon − AdamW on G2 valid of −1.9 (fixed), −8.9 (maps8), −1.0 (random) pp;
pre-registered verdict **mixed** (stays mixed). Codex's main objection: the v2 regimes also changed what G2 tests
relative to training — fixed: ~85% of G2 names unseen in the family's training; maps8: names seen, G2 slot–name pairs
unseen; random: every G2 slot–name pair seen. So "random removes the gap" cannot be attributed to name–role
predictability. v3 varies predictability while holding name vocabulary, per-name token exposures and G2 slot–name
pair exposures identical.

## Manipulation (data `data/rr_vartrace_v3_cov/w{0,1,2}/{anchor,perm}_{cov,unc}`, compiler `vt3_generate.py`)
Everything except training names is v2's (families, templates, parents, orders, probe maps, schedule, LRs, trainer,
evaluator); the shared probe files G1/G2/SW/S equal v2's byte for byte (audited). Training rows of a family in
exposure-priority order (occurrence index, then schedule parent rank); row k is minor iff k % 4 == 3, so exactly 3/4 of
the exposures at every frequency level are major rows.

| regime | major rows (3/4) | minor rows (1/4) | role predictability (rows / events) |
|---|---|---|---|
| anchor_cov | base map 0 | fresh map from family names | 0.80 / 0.84 |
| perm_cov | permutation of map 0's names (≠ map 0, no G2 pair) | same maps as anchor_cov, row for row | 0.22 / 0.27 |
| anchor_unc | base map 0 | fresh map, no G2 slot–name pair | 0.81 / 0.84 |
| perm_unc | permutation of map 0's names (≠ map 0, no G2 pair) | same maps as anchor_unc | 0.22 / 0.27 |

Audited (DATA_AUDIT.json, all 12 pass): anchor_x and perm_x have identical minor maps, identical per-name token
exposures and identical G2 slot–name pair exposures in every family; cov exposes ~570–680 G2 pair events per family
(~24–29 distinct pairs), unc none; every G2 name occurs in training in all regimes. Not matched by design: perm exposes
SW slot–name pairs ~20× more than anchor (SW is therefore descriptive only), the number of distinct training surfaces,
and G1's status (map 0 is a training map only under anchor).

2 optimizers × 4 regimes × 3 worlds = 24 runs at the v1/v2 130m M-source LRs (AdamW 3e-5, Muon 3e-4), 682 steps,
evaluation at steps 20 … 460, 682 (vt2_eval.py; M, G1, G2, SW, CF every step, S at the end). Launch order: the cov
block (worlds 0–2) before the unc block. No LR check (v2: S-best LR was ×1 in fixed and ×3 for both optimizers in random;
the random-regime null held at S-best LRs).

## Primary analysis (fixed before results)
* Outcome: G2 valid-derivation accuracy at the final step (vt_rescore.score, as in v2).
* Scale: per world, pool G2 items over the 16 families; Δ_r,w = logit(Muon) − logit(AdamW) with +0.5 correction;
  Δ_r = mean over worlds. (Pre-registered here on the log-odds scale because v2 showed pp differences are compressed
  near floor and ceiling.) The pp family-macro difference is reported alongside.
* Primary contrast: I_P = ½[(Δ_anchor_cov − Δ_perm_cov) + (Δ_anchor_unc − Δ_perm_unc)].
* Uncertainty: 2000 draws (seed 20261026) resampling families within each world, the same draw for all regimes and both
  optimizers; this CI is conditional on the three worlds. Reported with the three per-world values and, as secondary,
  a hierarchical bootstrap (worlds, then families).
* Reading:
  * **predictability effect**: I_P < 0, CI excludes 0, and I_P < 0 in each world;
  * **no predictability effect**: CI of I_P inside (−0.29, +0.29) (half of v2's maps8 − random contrast of −0.58);
  * otherwise **inconclusive**, with magnitudes.
* Speed vs capacity: a final-step null does not exclude slower learning; AUC over log-step and G2 at matched M gold NLL
  (0.01) are reported for every contrast and interpreted separately.

## Secondary
Coverage effect I_C = ½[(Δ_anchor_unc − Δ_anchor_cov) + (Δ_perm_unc − Δ_perm_cov)] and the P×C interaction; per-arm
Δ; pp scale; G1, M, CF; SW (descriptive, coverage-confounded); foreign-name analysis (vt2_explore.py categories, with
name-frequency control: token exposures of the substituted name vs the problem name); error taxonomy with chance
references; comparison with v2 (anchor_unc ≈ maps8-like: G2 pairs unseen, predictability 0.81; perm_cov ≈ random-like).
