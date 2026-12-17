# LittleLearner 5B search and the final eight loss-matched replays

The [two additional releases](AMENDMENT_RECENT_20261217.md) used the same
selection rule as the six-model expansion. The [memory check](MEMORY_20261217.md)
reduced the LittleLearner 5B microbatch to two before the search.

## LittleLearner 5B

To run independent candidates in parallel, we added H200 NVL after the first
five H100 NVL candidates had Seen and Val scores. Each run used one GPU.
The revision, trainer, optimizer settings, microbatch, total batch of 64 and
682 updates remained fixed throughout the search. No Rebind score entered
the scheduling or selection decisions. Changing GPU types may change results.

| GPU | AdamW candidates | Muon candidates |
|---|---|---|
| H100 NVL | 3e-6, 1e-5, 3e-5, 1e-4, 1e-3 | 3e-5, 1e-4, 3e-4 |
| H200 NVL | 3e-4 | 1e-3, 3e-3, 1e-2, 3e-2 |

The untouched base ran on H100 NVL. The first upper neighbours (AdamW
1e-3 and Muon 1e-2) started in isolation before the initial grid finished.
Only the standard boundary rule could admit either result. Both qualified
for inclusion in the search.

While the last Muon candidate (3e-2) was running, the only possible interior
pair was AdamW 3e-4 and Muon 1e-2. We ran its second block in isolation
and included it only after the first block selected those rates. All four
selected runs across the two blocks used H200 NVL. The OLMo 3 search,
baseline and both selected blocks also used H200 NVL.

## Equal fit

After the one-epoch results for OLMo 3 and LittleLearner 5B were known,
we applied the [ten-model protocol](equalfit/PROTOCOL.md) to their eight
selected trajectories. The threshold, measurements, interpolation and
bootstrap were unchanged. The two LittleLearner 5B replays at rotation 2
used H100 NVL. The other six and all 40 earlier replays used H200 NVL.
The two arms of each block always used the same GPU type.

The 48 replays all crossed the threshold. All 4,995 recorded minibatch
losses matched the corresponding original updates exactly. We separately
rescored the 98,304 generations at the two ends of the brackets. Agreement
in training losses alone cannot establish identical decoding on different
hardware. The matched quantity is the mean token loss on the highest
exposure tier within a base and block. Other tiers can differ, and losses
across different tokenizers need not be comparable.
