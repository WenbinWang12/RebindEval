# Two additional Muon-pretrained bases

This exploratory follow-up was specified after observing the completed
AdamW-source pairs except Qwen-7B, which was still in its LR search.
Freeze it before any VarTrace measurements on the new releases.

Include [OSP-1.4B-100B-Muon](https://huggingface.co/dmis-lab/OSP-1.4B-100B-Muon/tree/19f83e88dd2c1e8c32cb54ba4525e9d38a289ffb)
and [LittleLearner unfiltered-1.3b-base](https://huggingface.co/littlelearner/unfiltered-1.3b-base/tree/f8c9336d572666a486c386ef0a90842995478935).
Both releases document Muon pretraining, have comparable total parameters
and pretraining budgets (100B and 88B tokens), use dense architectures and
provide public base weights. The former is the standard Muon ablation
without SSNorm and EmbProj. The latter is an independently trained Qwen3
architecture, with no claim about Alibaba's own checkpoints.

Apply all rules of [the six-model expansion](AMENDMENT_EXPAND_20261216.md)
including zero-step evaluation, five rates per optimizer, eligibility,
separate Val selections, boundary checks, the 682-step budget and a
fixed-rate second block (k2, seed 20261021). Use microbatch 32. Include
all results regardless of direction. Compare the two fine-tuning methods
within each release. Differences from the AdamW-pretrained releases also
reflect differences in data, training budgets, architecture and tokenizers.
