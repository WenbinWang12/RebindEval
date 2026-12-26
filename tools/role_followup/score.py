"""Score preselected first-operand positions and unmodified behavioral probes."""
from pathlib import Path
import sys

import numpy as np


def metrics(logps):
    # [site, name variant A/B, candidate value a/b/correct]
    z = np.asarray(logps, dtype=float)
    if z.ndim != 3 or z.shape[1:] != (2, 3) or not np.isfinite(z).all():
        raise ValueError("Invalid log probabilities")
    old = z[:, (0, 1), (0, 1)]
    other = z[:, (0, 1), (1, 0)]
    return dict(attraction=(old - other).mean(axis=1),
                preference=np.sign(old - other).mean(axis=1),
                correct_margin=(z[:, :, 2] - old).mean(axis=1))


def score_sites(model, tokenizer, pairs, batch):
    """Next-token log P for three distinct single-token numbers. No BOS."""
    import torch
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    out = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch):
            chunk = pairs[start:start + batch]
            texts = [text for p in chunk for text in p["prefixes"]]
            inputs = tokenizer(texts, padding=True, add_special_tokens=False,
                               return_tensors="pt").to(model.device)
            ids, mask = inputs.input_ids, inputs.attention_mask
            pos = (mask.cumsum(1) - 1).clamp_min(0)
            # Only the final position is needed. Avoid the full sequence x vocabulary tensor.
            h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            use_cache=False).last_hidden_state[:, -1]
            logits = model.lm_head(h).float()
            tokens = torch.tensor([p["token_ids"] for p in chunk], device=model.device)
            scores = logits.log_softmax(-1).gather(1, tokens.repeat_interleave(2, dim=0))
            if start == 0:
                # Independent, unpadded full causal-LM check on the first two variants.
                for i in (0, 1):
                    one = ids[i, mask[i].bool()][None]
                    ref = model(input_ids=one, use_cache=False).logits[0, -1].float()
                    torch.testing.assert_close(scores[i], ref.log_softmax(-1)[tokens[0]],
                                               atol=1e-3, rtol=1e-4)
            out.extend(scores.reshape(-1, 2, 3).cpu().tolist())
    metrics(out)
    return out


def generation(model, tokenizer, data, batch):
    """FP32 free behavior, separately from the teacher-forced intervention."""
    import torch
    tools = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(tools / d) for d in ("e4f_code/vartrace", "analysis", "open_adamw_vt")]
    import probes
    families = probes.vt_rescore.family_maps(probes.vt_task, probes.vt_generate)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token_id
    output = {}
    with torch.inference_mode():
        for panel in ("M", "G1", "G2"):
            records = []
            rows = probes._panel(data / f"probe_{panel}.jsonl", panel, False)
            for i in range(0, len(rows), batch):
                chunk = rows[i:i + batch]
                inputs = tokenizer([r["prompt"] for r in chunk], add_special_tokens=False,
                                   padding=True, return_tensors="pt").to(model.device)
                ids = model.generate(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                                     max_new_tokens=256, use_cache=True, do_sample=False, num_beams=1,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=eos)
                for r, seq in zip(chunk, ids[:, inputs.input_ids.shape[1]:].tolist(), strict=True):
                    prefix = seq[:seq.index(eos)] if eos in seq else seq
                    text = tokenizer.decode(prefix, skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
                    records.append(probes._record(r, text, eos in seq, families))
            output[panel] = records
    return output
