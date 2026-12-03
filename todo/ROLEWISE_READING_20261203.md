# Role-wise iGSM 130M: the registered reading, and why its null is uninformative

Campaign `RR_ROLEWISE_130M_20261202`, **24/24 cells complete** at step 682, read on the OSU H100 on
2026-12-03 with `rolewise_primary.py` and `rolewise_dose_response.py` exactly as registered in
`AMENDMENT_ROLEWISE_20261202.md`. Both sources, both family subsets, nothing chosen after the fact.

## 1. The registered primary reading, as registered

Primary quantity is the interaction, with D = `G2_trained_pairs` − `G2_heldout_pairs` in points,
mean over (family, block), two-way cluster bootstrap over families and blocks, 2000 draws, seed
20261121.

| source | subset | D(Muon) − D(AdamW) | 95% CI | verdict |
|---|---|---:|---|---|
| A | full-contrast (10 fams, primary) | **−1.46** | [−12.50, +10.42] | covers zero |
| A | original-rule (7 fams, secondary) | **−6.55** | [−19.05, +2.38] | covers zero |
| M | full-contrast (10 fams, primary) | **+1.15** | [−13.75, +17.82] | covers zero |
| M | original-rule (7 fams, secondary) | **−7.59** | [−23.52, +5.65] | covers zero |

Each optimizer's own D is large and excludes zero everywhere (+69 to +81 points). Sensitivity, from
the bootstrap's own width: SE 5.5–8.1 points, so these readings could only detect a gap of 15–23
points at 80% power.

**All four intervals cover zero. That is the registered result and it is reported as such.**

## 2. But the estimand is not identified in most families

The reason to go further is not the width of the intervals. It is that `G2_heldout_pairs` sits at
**exactly 0.0% for both optimizers** in 8 of 10 families (source A) and 7 of 10 (source M).

When heldout is zero for both optimizers, the interaction degenerates:

```
D(Muon) − D(AdamW) = (trained_M − 0) − (trained_A − 0) = trained_M − trained_A
```

Checked, not argued: across the floored families the mean interaction and the mean trained-pair gap
are **identical to machine precision** (source A: both −4.8; source M: both −8.6).

So in those families the registered primary quantity measures the **general-ability gap on trained
pairs** — precisely the thing the difference-in-differences was built to remove. They carry no
rebinding information whatever, and they are the majority of the weight.

Splitting the same families by whether the contrast is defined at all:

| source | families with heldout = 0 for both | their mean interaction | families off the floor | their mean interaction |
|---|---:|---:|---:|---:|
| A | 8 of 10 | −4.8 (= the trained gap) | 2 | **+12.0** |
| M | 7 of 10 | −8.6 (= the trained gap) | 3 | **+23.9** |

The registered average is these two cancelling. Per family, where the heldout panel is off the floor:

```
source A  q0_f2 (dose 0.50)  heldout AdamW 46.9 vs Muon 13.5   interaction +33.3
source M  q0_f2 (dose 0.50)  heldout AdamW 62.5 vs Muon 26.0   interaction +35.4
source M  q0_f1 (dose 0.75)  heldout AdamW 44.8 vs Muon 13.5   interaction +31.2
```

Positive means Muon's trained-minus-heldout deficit is the larger one — the direction the paper's
account predicts, at a size the campaign would comfortably have resolved.

**This is not the result, and must not be reported as one.** Choosing the off-floor families after
seeing which way they point is selecting on the outcome, which is the thing the registration exists
to prevent. What is legitimate to say is narrower and stronger:

> The registered estimand is undefined in most families of this campaign, because the heldout panel
> is at floor. The null therefore means "not measurable here", not "no effect".

Whether a family's heldout panel is at floor is a property of the task and the training budget. It
could have been checked before the optimizers were compared, and was not; the registration says
nothing about floors. That is a design oversight, recorded here rather than absorbed.

## 3. The dose-response (appendix, registered as suggestive)

| source | dose 0.50 (1 fam) | dose 0.75 (2 fams) | dose 1.00 (7 fams) | slope / unit dose |
|---|---:|---:|---:|---|
| A | +33.33 [−3.12, +67.71] | −1.04 [−4.17, +4.17] | −6.55 [−19.05, +2.38] | −64.0 [−137.9, +9.6] |
| M | +35.42 [+7.29, +65.65] | +14.58 [−6.25, +59.38] | −7.59 [−23.52, +5.65] | −86.7 [−205.8, +0.9] |

Both slopes are negative in both sources and both intervals include zero (source M's barely).

The registration already flags that dose is confounded with family identity (one family at 0.50, two
at 0.75, seven at 1.00). **A second confound is now visible and is worse:** dose is confounded with
*floor status*. Lower dose means fewer unseen pairs, which is easier, which is exactly what lifts a
family off the floor. The families at dose 0.50 and 0.75 are the off-floor ones; the dose-1.00
families are almost all floored, where the contrast is structurally pinned to the trained-pair gap.

So the apparent dose-response is substantially a floor-escape response. It stays an appendix item
and the extra confound goes in the appendix text. It is not evidence for dilution.

## 4. What this changes

The role-wise campaign cannot settle the question it was built for, and no re-analysis of it can,
because the information is absent from 7–8 of 10 families rather than merely noisy. Two ways
forward, neither of which is a re-reading of this data:

1. **Re-register an analysis restricted to families where the contrast is defined**, with the
   floor criterion fixed in advance and independent of the optimizer comparison (e.g. heldout ≥ 5%
   pooled over optimizers), then read this campaign under it. Legitimate only because the criterion
   can be stated without reference to the gap — but it must be written down *before* it is run, and
   this document is not that registration.
2. **Calibrate a new campaign so the heldout panel is off the floor**, which is the same lesson the
   VarTrace harder variant already acts on: a quantity pinned against a bound cannot show a
   difference. The VT3H pilot gate exists for exactly this and opened at 50.5 / 53.3%.

Option 1 is cheap and should be registered before anything else is read. Option 2 is the honest
test.

## 5. Appendix C.3

`APPENDIX_C3_REPLACEMENT.md` was written to be dropped in once this reading existed. It should not
be dropped in as it stands: it anticipated a null or a positive interaction, not an undefined
estimand. The replacement text needs the floor finding in it, because a reader told only "the
interval covers zero" would draw a conclusion the data does not support in either direction.

---

Files: `_rolewise_result/ROLEWISE_PRIMARY.json`, `_rolewise_result/ROLEWISE_DOSE.json`; on OSU under
`reports/RR_ROLEWISE_130M_20261202/`.
