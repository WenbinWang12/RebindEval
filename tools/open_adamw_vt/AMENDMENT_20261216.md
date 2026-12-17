# Open AdamW checkpoints on VarTrace v1, 2026-12-16

This is an exploratory paired run at one rotation and order per size. It
uses only checkpoints with a public AdamW training recipe. The earlier
Qwen3 attempt was stopped before evaluation and excluded because the
pretraining optimizer could not be verified in primary sources.

- [SmolLM3-3B-Base](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/tree/d78a42f79198603e614095753484a04c10c2b940).
  All five [official configs](https://github.com/huggingface/smollm/tree/438be18dae658a638f3a6976fdf5190bb6d68619/text/pretraining/smollm3)
  specify adamW, including both context extensions.
- [Qwen-7B](https://huggingface.co/Qwen/Qwen-7B/tree/ef3c5c9c57b252f3149c1408daf4d649ec8b6c85).
  The [original Qwen report](https://arxiv.org/pdf/2309.16609#page=7)
  explicitly specifies AdamW in section 2.4 and includes 7B in Table 1.
  Prioritize this over the previously considered OLMo-2 after checking
  Qwen and Llama. Split the fused QKV tensor for the three individual
  matrix updates. Keep FP32 optimizer state in CPU RAM between steps.
  Compare optimizers within each model. The two bases differ in more than size.

For each size, start both full-parameter fine-tunes at the same weights.
Use rotation 0, seed 20261022, 682 steps of 64 VarTrace events. Transfer
the 1.2B A-source peak rates without tuning. AdamW uses 3e-5 on hidden
matrices and Muon uses 3e-4 on those matrices. Both use AdamW at 3e-5 on
embeddings, the output head and norms. Keep the original warmup, decay,
clipping, loss weighting, Muon NS5 and AdamW betas. Use BF16 autocast and
SDPA for throughput with FP32 weights and optimizer states.

Read the first two distinct parents per family on M, G1 and G2 at step 64 for a
progress check only. Report all 256 M, 256 G1 and 768 G2 rows at step 682.
Use greedy decoding up to 256 tokens and the original valid derivation
scorer. Also retain exact and answer accuracy. The main contrast is Muon
minus AdamW in percentage points on G2, interpreted alongside M and G1.
Do not choose rates from the reported probes. One block cannot estimate
run variation or replace the paper's Val-based rate selection and repeats.
