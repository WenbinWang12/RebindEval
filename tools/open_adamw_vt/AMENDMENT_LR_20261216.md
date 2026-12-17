# Learning rates and untreated bases, 2026-12-16

The initial exploratory pilot measured SmolLM3 using transferred rates.
The large positive gap was known when this follow-up was requested.
No pilot output is eligible for the grid because those runs lack Val
and recoverable weights. The original Qwen-7B pilot is stopped early.

Evaluate each untouched release once, with the same raw prompts and
decoding as the fine-tunes. There are no demonstrations, no chat template,
no special prompt tokens and no update. All three panels use their full
sizes. Report exact, valid and answer accuracy plus answer parse rates.

For each model and optimizer, independently run the 682-step schedule at
three rates spaced by roughly half a decade around the transferred rate.
AdamW uses 1e-5, 3e-5 and 1e-4. Muon uses 1e-4, 3e-4 and 1e-3.
The auxiliary AdamW rate remains 3e-5 in all arms. Use the primary pilot
schedule, training recipe, seed, target masking and scoring rules.
The candidate jobs include the full 512-example Val panel at step 682.

Select on the mean exact accuracy across the two Val conditions, macro
averaged over units within each condition. Require at least 90% exact
Seen accuracy averaged over families in the two most frequent tiers.
Break ties toward the lower rate. A boundary winner triggers the next
half-decade on that side. Limit this exploratory search to two extensions
per side and flag any unresolved boundary or lack of eligible rates.
Keep duplicate model and optimizer runs out of the selection. Do not
use Train or Rebind scores to select rates. Compare selected runs only
when both choices are final. Keep the original pilot separately labelled.
