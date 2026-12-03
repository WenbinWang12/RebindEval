# External benchmarks, panel 2: tasks chosen to load on one construct each

Models with results: 36 of 36.

Panel 1 could not separate anything: its twelve tasks all load on general ability, so a
model that is better overall looks better on every one. Panel 2 groups three constructs
(the redundancy of both panels is re-measured at the bottom of this file):

* **parametric memory** -- triviaqa, nq_open, webqs
* **language modelling** -- wikitext, wikitext
* **pure procedure** -- arithmetic_2ds, arithmetic_3da

QA tasks are generate_until, capped at 2000 documents (SE about 0.4 points at the observed
accuracies -- far finer than any difference this panel could resolve). wikitext and the
arithmetic tasks are scored in full. Perplexity is lower-is-better; every difference
column below is signed so POSITIVE means better, for every metric.

## Raw scores

| model | triviaqa EM | nq open EM | webqs EM | wikitext ppl | wikitext bpb | arithmetic 2ds acc | arithmetic 3da acc |
|---|---|---|---|---|---|---|---|
| ig-1.2b-padamw-fadamw | 0.154 | 0.059 | 0.052 | 14.9 | 0.729 | 0.020 | 0.001 |
| ig-1.2b-padamw-fmuon | 0.008 | 0.007 | 0.001 | 53.1 | 1.072 | 0.060 | 0.002 |
| ig-1.2b-pmuon-fadamw | 0.123 | 0.043 | 0.048 | 33.2 | 0.945 | 0.157 | 0.007 |
| ig-1.2b-pmuon-fmuon | 0.165 | 0.066 | 0.088 | 16.4 | 0.754 | 0.157 | 0.018 |
| ig-300m-padamw-fadamw | 0.038 | 0.024 | 0.024 | 29.1 | 0.909 | 0.002 | 0.000 |
| ig-300m-padamw-fmuon | 0.007 | 0.011 | 0.006 | 30.8 | 0.924 | 0.012 | 0.001 |
| ig-300m-pmuon-fadamw | 0.045 | 0.029 | 0.035 | 28.8 | 0.906 | 0.011 | 0.001 |
| ig-300m-pmuon-fmuon | 0.062 | 0.035 | 0.037 | 23.4 | 0.850 | 0.008 | 0.001 |
| ig-520m-padamw-fadamw | 0.066 | 0.035 | 0.032 | 17.7 | 0.775 | 0.021 | 0.002 |
| ig-520m-padamw-fmuon | 0.010 | 0.029 | 0.004 | 27.6 | 0.895 | 0.019 | 0.002 |
| ig-520m-pmuon-fadamw | 0.021 | 0.015 | 0.015 | 31.1 | 0.928 | 0.040 | 0.001 |
| ig-520m-pmuon-fmuon | 0.007 | 0.010 | 0.003 | 40.3 | 0.997 | 0.009 | 0.001 |
| pre-adamw-1.2b | 0.201 | 0.068 | 0.060 | 13.9 | 0.709 | 0.068 | 0.003 |
| pre-adamw-130m | 0.026 | 0.015 | 0.013 | 27.8 | 0.897 | 0.013 | 0.001 |
| pre-adamw-300m | 0.041 | 0.029 | 0.026 | 20.8 | 0.818 | 0.013 | 0.001 |
| pre-adamw-520m | 0.081 | 0.041 | 0.035 | 17.3 | 0.769 | 0.015 | 0.002 |
| pre-muon-1.2b | 0.213 | 0.084 | 0.095 | 13.7 | 0.706 | 0.180 | 0.018 |
| pre-muon-130m | 0.041 | 0.014 | 0.019 | 26.9 | 0.888 | 0.013 | 0.001 |
| pre-muon-300m | 0.062 | 0.037 | 0.033 | 20.4 | 0.813 | 0.013 | 0.001 |
| pre-muon-520m | 0.125 | 0.047 | 0.050 | 17.0 | 0.765 | 0.017 | 0.002 |
| vt-1.2b-padamw-fadamw | 0.201 | 0.073 | 0.101 | 14.7 | 0.726 | 0.102 | 0.003 |
| vt-1.2b-padamw-fmuon | 0.212 | 0.070 | 0.100 | 14.9 | 0.730 | 0.091 | 0.002 |
| vt-1.2b-pmuon-fadamw | 0.195 | 0.085 | 0.122 | 16.5 | 0.756 | 0.170 | 0.017 |
| vt-1.2b-pmuon-fmuon | 0.190 | 0.072 | 0.124 | 14.9 | 0.729 | 0.050 | 0.008 |
| vt-130m-padamw-fadamw | 0.035 | 0.012 | 0.004 | 28.9 | 0.907 | 0.013 | 0.001 |
| vt-130m-padamw-fmuon | 0.001 | 0.006 | 0.001 | 35.1 | 0.960 | 0.013 | 0.001 |
| vt-130m-pmuon-fadamw | 0.033 | 0.008 | 0.011 | 39.6 | 0.993 | 0.013 | 0.001 |
| vt-130m-pmuon-fmuon | 0.019 | 0.007 | 0.005 | 34.7 | 0.957 | 0.013 | 0.001 |
| vt-300m-padamw-fadamw | 0.046 | 0.026 | 0.026 | 21.6 | 0.829 | 0.013 | 0.001 |
| vt-300m-padamw-fmuon | 0.025 | 0.017 | 0.019 | 24.3 | 0.860 | 0.013 | 0.001 |
| vt-300m-pmuon-fadamw | 0.048 | 0.023 | 0.029 | 26.1 | 0.880 | 0.013 | 0.001 |
| vt-300m-pmuon-fmuon | 0.017 | 0.004 | 0.015 | 30.0 | 0.918 | 0.013 | 0.001 |
| vt-520m-padamw-fadamw | 0.074 | 0.037 | 0.035 | 17.5 | 0.772 | 0.016 | 0.003 |
| vt-520m-padamw-fmuon | 0.030 | 0.013 | 0.018 | 21.5 | 0.827 | 0.013 | 0.001 |
| vt-520m-pmuon-fadamw | 0.113 | 0.044 | 0.044 | 19.3 | 0.799 | 0.037 | 0.003 |
| vt-520m-pmuon-fmuon | 0.070 | 0.045 | 0.038 | 18.5 | 0.788 | 0.034 | 0.002 |

## Fine-tuned minus its own pretrained source

Negative means fine-tuning on the narrow synthetic task cost that capability.

| model | triviaqa EM | nq open EM | webqs EM | wikitext ppl | wikitext bpb | arithmetic 2ds acc | arithmetic 3da acc |
|---|---|---|---|---|---|---|---|
| vt-130m-padamw-fadamw | +0.8 | -0.3 | -0.9 | -1.05 | -1.0 | +0.0 | +0.0 |
| vt-130m-padamw-fmuon | -2.5 | -0.9 | -1.2 | -7.28 | -6.3 | +0.0 | +0.0 |
| vt-130m-pmuon-fadamw | -0.8 | -0.6 | -0.9 | -12.73 | -10.5 | +0.0 | +0.0 |
| vt-130m-pmuon-fmuon | -2.2 | -0.7 | -1.4 | -7.79 | -6.9 | +0.0 | +0.0 |
| vt-300m-padamw-fadamw | +0.5 | -0.3 | +0.1 | -0.81 | -1.0 | +0.0 | +0.0 |
| vt-300m-padamw-fmuon | -1.7 | -1.2 | -0.7 | -3.50 | -4.2 | +0.0 | +0.0 |
| vt-300m-pmuon-fadamw | -1.5 | -1.4 | -0.4 | -5.77 | -6.7 | +0.0 | +0.0 |
| vt-300m-pmuon-fmuon | -4.5 | -3.3 | -1.8 | -9.68 | -10.5 | +0.0 | +0.0 |
| vt-520m-padamw-fadamw | -0.6 | -0.4 | +0.0 | -0.20 | -0.3 | +0.1 | +0.1 |
| vt-520m-padamw-fmuon | -5.0 | -2.7 | -1.6 | -4.14 | -5.8 | -0.2 | -0.1 |
| vt-520m-pmuon-fadamw | -1.2 | -0.3 | -0.6 | -2.31 | -3.4 | +2.0 | +0.1 |
| vt-520m-pmuon-fmuon | -5.5 | -0.2 | -1.2 | -1.53 | -2.3 | +1.7 | +0.0 |
| vt-1.2b-padamw-fadamw | +0.0 | +0.5 | +4.1 | -0.88 | -1.7 | +3.4 | +0.0 |
| vt-1.2b-padamw-fmuon | +1.2 | +0.2 | +4.0 | -1.09 | -2.0 | +2.3 | -0.1 |
| vt-1.2b-pmuon-fadamw | -1.8 | +0.1 | +2.8 | -2.78 | -5.0 | -1.1 | -0.1 |
| vt-1.2b-pmuon-fmuon | -2.3 | -1.1 | +2.9 | -1.17 | -2.2 | -13.1 | -1.0 |
| ig-300m-padamw-fadamw | -0.3 | -0.6 | -0.2 | -8.34 | -9.1 | -1.1 | -0.1 |
| ig-300m-padamw-fmuon | -3.4 | -1.8 | -1.9 | -10.00 | -10.6 | -0.1 | +0.0 |
| ig-300m-pmuon-fadamw | -1.8 | -0.8 | +0.2 | -8.42 | -9.3 | -0.2 | +0.0 |
| ig-300m-pmuon-fmuon | +0.0 | -0.2 | +0.4 | -3.02 | -3.7 | -0.5 | +0.0 |
| ig-520m-padamw-fadamw | -1.4 | -0.5 | -0.3 | -0.36 | -0.6 | +0.6 | +0.0 |
| ig-520m-padamw-fmuon | -7.1 | -1.1 | -3.1 | -10.25 | -12.5 | +0.4 | +0.0 |
| ig-520m-pmuon-fadamw | -10.4 | -3.2 | -3.6 | -14.13 | -16.3 | +2.4 | -0.1 |
| ig-520m-pmuon-fmuon | -11.8 | -3.7 | -4.7 | -23.28 | -23.3 | -0.8 | -0.1 |
| ig-1.2b-padamw-fadamw | -4.6 | -1.0 | -0.8 | -1.07 | -2.0 | -4.8 | -0.1 |
| ig-1.2b-padamw-fmuon | -19.2 | -6.1 | -5.9 | -39.21 | -36.2 | -0.8 | -0.1 |
| ig-1.2b-pmuon-fadamw | -8.9 | -4.1 | -4.7 | -19.44 | -23.8 | -2.4 | -1.1 |
| ig-1.2b-pmuon-fmuon | -4.8 | -1.8 | -0.6 | -2.67 | -4.8 | -2.4 | -0.1 |

## Muon-fine-tuned minus AdamW-fine-tuned, same source

The external analogue of the paper's rebinding interaction. The paper's account predicts
no reliable difference here: the rebinding deficit is specific to re-reading operands
through new bindings, not a loss of general ability, parametric memory or arithmetic.

| task/size/source | triviaqa EM | nq open EM | webqs EM | wikitext ppl | wikitext bpb | arithmetic 2ds acc | arithmetic 3da acc |
|---|---|---|---|---|---|---|---|
| vt 130m adamw-source | -3.4 | -0.6 | -0.4 | -6.24 | -5.3 | +0.0 | +0.0 |
| vt 130m muon-source | -1.4 | -0.1 | -0.5 | +4.93 | +3.6 | +0.0 | +0.0 |
| vt 300m adamw-source | -2.2 | -0.9 | -0.8 | -2.68 | -3.2 | -0.0 | +0.0 |
| vt 300m muon-source | -3.0 | -1.9 | -1.4 | -3.91 | -3.8 | +0.0 | +0.0 |
| vt 520m adamw-source | -4.4 | -2.4 | -1.6 | -3.94 | -5.5 | -0.3 | -0.1 |
| vt 520m muon-source | -4.3 | +0.1 | -0.6 | +0.78 | +1.1 | -0.3 | -0.1 |
| vt 1.2b adamw-source | +1.2 | -0.3 | -0.2 | -0.21 | -0.4 | -1.1 | -0.1 |
| vt 1.2b muon-source | -0.5 | -1.2 | +0.2 | +1.61 | +2.8 | -12.0 | -0.9 |
| ig 300m adamw-source | -3.1 | -1.2 | -1.7 | -1.66 | -1.5 | +1.1 | +0.1 |
| ig 300m muon-source | +1.8 | +0.6 | +0.2 | +5.40 | +5.6 | -0.3 | +0.0 |
| ig 520m adamw-source | -5.6 | -0.6 | -2.9 | -9.89 | -12.0 | -0.2 | +0.0 |
| ig 520m muon-source | -1.4 | -0.5 | -1.1 | -9.14 | -6.9 | -3.1 | +0.0 |
| ig 1.2b adamw-source | -14.6 | -5.2 | -5.1 | -38.15 | -34.2 | +4.0 | +0.1 |
| ig 1.2b muon-source | +4.2 | +2.3 | +4.0 | +16.77 | +19.0 | +0.0 | +1.0 |

## Did panel 2 decorrelate the tasks?

Panel 1 is re-measured here with the same function on the same models, rather than
quoted: the figures in circulation for it (0.69 and 0.79) come from different model and
task subsets, so neither is comparable to panel 2's as drawn. Neither panel counts a
task against itself -- wikitext's perplexity and its bits-per-byte correlate at ~1 by
arithmetic, not by evidence.

| panel | models | mean \|r\| raw | mean \|r\| within scale | pairs |
|---|---:|---:|---:|---:|
| **2** (this one) | 36 | **0.70** | **0.55** | 20 |
| 1 (same models, same method) | 36 | 0.70 | 0.42 | 66 |

The raw column is dominated by scale: these models span 130M to 1.2B, and scale moves
every benchmark at once, so pooled correlations mostly restate 'bigger is better at
everything'. Every contrast this panel is read for -- fine-tuned minus its own source,
Muon-fine-tuned minus AdamW-fine-tuned -- lives WITHIN one scale, so the within-scale
column is the one that decides whether those contrasts are separable.

**No -- panel 2 is MORE redundant than the panel it replaced.** Within a scale its
tasks correlate at 0.55 against panel 1's 0.42, so the redesign did not achieve
what it was built for, and a difference on one of its columns is no more
attributable to the construct that column names than panel 1's was.

This is the outcome, not the hoped-for one, and it should be stated wherever panel 2
is cited. Two things to weigh before concluding the construct separation is
impossible rather than merely unachieved here:

* Panel 2 rests on 20 task pairs against panel 1's 66, so its estimate is the
  noisier of the two.
* Both arithmetic tasks sit near the floor for most of these models (accuracies of a
  few percent), and a near-floor column carries little signal to be separable with.
  Panel 1's commonsense_qa was set aside for exactly this reason; the same objection
  applies here and is not being applied selectively.
