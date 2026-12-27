"""VarTrace inference. Generation and candidate scoring are separate measurements."""
import math
import re

from . import order, probes

ANSWER_LINE = re.compile(r"Answer:\s*-?\d+\s*\n")


def generation_record(row, text, eos):
    end = ANSWER_LINE.search(text)
    if end:
        text = text[:end.end()].rstrip("\n")
    checked = probes.vt_task.check(row, text)
    walk = order.walk(row, text)
    valid = order.valid(row, text)
    return dict(id=row["id"], family_id=row["family_id"], parent_id=row["parent_id"],
                generated_text=text, stop_reason="answer_line" if end else "eos" if eos else "token_cap",
                valid=valid, exact=checked["solution_correct"], answer=checked["answer_correct"],
                predicted_answer=checked["predicted_answer"], gold_answer=row["answer"],
                dep=walk["dep"], gold=walk["gold"], first=walk["first"],
                first_index=walk["first_index"], n_lines=len(walk["lines"]),
                early_false=walk["first"] == "early", ready_false=walk["first"] == "ready",
                unknown_false=walk["first"] == "unknown",
                no_false_invalid=walk["first"] is None and not valid)


def generate(model, tokenizer, rows, batch=16):
    """Same greedy protocol as role_followup.score, accepting arbitrary variable names."""
    import torch
    if batch < 1 or tokenizer.eos_token_id is None:
        raise ValueError("Need a positive batch size and EOS")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token_id
    out = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            chunk = rows[i:i+batch]
            enc = tokenizer([row["prompt"] for row in chunk], padding=True,
                            add_special_tokens=False, return_tensors="pt").to(model.device)
            n = enc.input_ids.size(1)
            if n + 256 > model.config.max_position_embeddings:
                raise ValueError("Generation context too short")
            sequences = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                                       max_new_tokens=256, do_sample=False, num_beams=1, use_cache=True,
                                       pad_token_id=tokenizer.pad_token_id, eos_token_id=eos)
            for row, seq in zip(chunk, sequences[:, n:].tolist(), strict=True):
                prefix = seq[:seq.index(eos)] if eos in seq else seq
                text = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                out.append(generation_record(row, text, eos in seq))
    return out


def continuations(model, tokenizer, sites, batch=16):
    """Teacher-force the whole ' NAME =' string, including all subword pieces and delimiter.

    Each list of scores follows the slot order in the panel. Right padding leaves the
    true positions unchanged. Only apply the vocabulary head to scored positions.
    """
    import torch
    if batch < 1 or not sites:
        raise ValueError("Need sites and a positive batch size")
    model.eval()
    device = model.device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pending, out = [], []
    checked = False

    @torch.inference_mode()
    def flush():
        nonlocal checked
        cap = max(len(e) for _, _, e, _ in pending)
        if cap > model.config.max_position_embeddings:
            raise ValueError("No truncation permitted")
        ids = torch.tensor([e+[pad]*(cap-len(e)) for _, _, e, _ in pending], device=device)
        mask = torch.tensor([[1]*len(e)+[0]*(cap-len(e)) for _, _, e, _ in pending], device=device)
        h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        which, positions = zip(*((i, j) for i, (_, _, e, start) in enumerate(pending)
                                 for j in range(start, len(e))))
        a = torch.tensor(which, device=device)
        b = torch.tensor(positions, device=device)
        logits = model.lm_head(h[a, b-1]).float()
        lp = logits.log_softmax(-1).gather(1, ids[a, b, None]).flatten()
        if not checked:
            _, _, e, start = pending[0]
            ref = model(input_ids=ids[:1, :len(e)], use_cache=False).logits[0, start-1:-1].float()
            ref = ref.log_softmax(-1).gather(1, ids[0, start:len(e), None]).flatten()
            torch.testing.assert_close(lp[:len(ref)], ref, rtol=2e-4, atol=2e-3)
            checked = True
        values, at = lp.tolist(), 0
        for idx, slot, e, start in pending:
            n = len(e) - start
            value = math.fsum(values[at:at+n])
            if not math.isfinite(value):
                raise ValueError("Nonfinite score")
            out[idx]["logp"][slot] = value
            out[idx]["lengths"][slot] = n
            at += n
        pending.clear()

    for i, site in enumerate(sites):
        names, prefix = site["names"], site["prefix"]
        head = tokenizer.encode(prefix, add_special_tokens=False)
        tails = tokenizer([prefix+" "+x+" =" for x in names], add_special_tokens=False)["input_ids"]
        out.append(dict(id=site["id"], logp=[None]*len(names), lengths=[None]*len(names)))
        for j, e in enumerate(tails):
            if not head or len(e) <= len(head) or e[:len(head)] != head:
                raise ValueError(f"Context boundary mismatch {site['id']}")
            pending.append((i, j, e, len(head)))
            if len(pending) == batch:
                flush()
    if pending:
        flush()
    return out
