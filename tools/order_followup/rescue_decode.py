"""Free-running VarTrace LHS interventions on the frozen WUrbane Llama models.

Only the prompt and actual generated tokens enter the intervention. Each arm
gets one replacement per eligible proposal. Later proposals can differ across
arms. The name arm can repeat a name. Ready and sham exclude written names.
"""
import math
import re

from . import infer, order

MODES = ("greedy", "replay", "name", "ready", "combined", "sham")
CAP = 256
# Anchor at a solution boundary. A copy RHS such as " abc = xyz =" also
# contains " xyz =", which must never trigger a second LHS intervention.
LHS = re.compile(r"(?:^|(?<=\n)|(?<=\.)(?=[ \t]))([ \t]*)([a-z]{3}) =")


def _proposal(prem, text, match):
    prefix = text[:match.start()]
    if "Answer:" in prefix:
        return None
    previous = order.produced(prefix)
    written = {name for name, _ in previous if name in prem}
    original = match[2]
    if original not in prem:
        status = "unknown"
    elif not _ready(original, prem, written):
        status = "early"
    else:
        return None
    return dict(line=len(previous), status=status, original=original, chosen=original), written


def _ready(name, prem, written):
    return all(x in written for x in order.NAME.findall(prem[name]))


def _choose(mode, event, prem, written):
    """Resolve a scored trigger. Ties follow the displayed premise order."""
    scores = event["scores"]
    choice = event["original"]
    if event["status"] == "unknown":
        choice = event["name_choice"] = max(scores, key=scores.get)
    if mode in ("ready", "combined", "sham") and not _ready(choice, prem, written):
        candidates = [x for x in prem if x != choice and x not in written
                      and (mode == "sham" or _ready(x, prem, written))]
        event["candidates"] = candidates
        if candidates:
            choice = max(candidates, key=scores.get)
    return event["original"] if mode == "replay" else choice


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _boundary(tokenizer, ids, text, match):
    """Retain native token IDs, even if the generated name was noncanonical."""
    # Some tokenizers may attach leading whitespace to the previous token.
    for cut in range(match.start(), match.start(2) + 1):
        suffix = text[cut:]
        for length in range(1, min(len(ids), len(suffix)) + 1):
            start = len(ids) - length
            if (_decode(tokenizer, ids[start:]) == suffix
                    and _decode(tokenizer, ids[:start]) == text[:cut]):
                return start, text[cut:match.start(2)]
    raise ValueError("No token boundary at the start of a VarTrace LHS")


def _tails(tokenizer, space, prem):
    tails = {}
    for name in prem:
        text = space + name + " ="
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or _decode(tokenizer, ids) != text:
            raise ValueError(f"Cannot preserve LHS surface form {text!r}")
        tails[name] = ids
    return tails


def _score(model, cache, mask, positions, pending, batch):
    """Score complete LHS strings on forks of the in-flight cache.

    Each request contains (row, exact prefix IDs incl. left padding, tails,
    score dict). Feed the last prefix token too, to score the first piece of
    every name. A fork holds at most one batch and never mutates generation.
    """
    import torch
    from transformers import DynamicCache
    jobs = [(i, head, name, ids, scores) for i, head, tails, scores in pending
            for name, ids in tails.items()]
    for offset in range(0, len(jobs), batch):
        chunk = jobs[offset:offset+batch]
        start = min(len(head) for _, head, *_ in chunk) - 1
        stop = max(len(head) + len(ids) - 1 for _, head, _, ids, _ in chunk)
        if stop > mask.size(1):
            raise ValueError("Scoring would exceed the model context")
        rows = torch.tensor([job[0] for job in chunk], device=model.device)
        fork = DynamicCache()
        for layer in range(len(cache)):
            if hasattr(cache, "layers"):
                key, value = cache.layers[layer].keys, cache.layers[layer].values
            else:
                key, value = cache[layer]
            fork.update(key[:, :, :start].index_select(0, rows),
                        value[:, :, :start].index_select(0, rows), layer)
        # Right padding follows every scored position and is causally masked.
        inputs = [head[start:] + ids[:-1] + [0]*(stop - len(head) - len(ids) + 1)
                  for _, head, _, ids, _ in chunk]
        hidden = model.model(input_ids=torch.tensor(inputs, device=model.device),
                             attention_mask=mask.index_select(0, rows)[:, :stop],
                             position_ids=positions.index_select(0, rows)[:, start:stop],
                             past_key_values=fork, use_cache=True).last_hidden_state
        targets = [(j, len(head)-1-start+k, token)
                   for j, (_, head, _, ids, _) in enumerate(chunk) for k, token in enumerate(ids)]
        a, b, y = torch.tensor(targets, device=model.device).T
        logits = model.lm_head(hidden[a, b]).float()
        lp = logits.log_softmax(-1).gather(1, y[:, None]).flatten().tolist()
        pos = 0
        for _, _, name, ids, scores in chunk:
            score = math.fsum(lp[pos:pos+len(ids)])
            if not math.isfinite(score):
                raise ValueError("Nonfinite LHS log probability")
            scores[name] = score
            pos += len(ids)
        del fork, logits, hidden


def _chunk(model, tokenizer, prompts, mode, batch):
    import torch
    from transformers import DynamicCache
    enc = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    n = enc.input_ids.size(1)
    prompt_ids = enc.input_ids.tolist()
    context = model.config.max_position_embeddings
    if n + CAP > context:
        raise ValueError("Generation context too short")
    mask = torch.nn.functional.pad(enc.attention_mask, (0, min(CAP+8, context-n)), value=1).to(model.device)
    positions = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
    inputs = enc.input_ids.to(model.device)
    prem = [order.premises(prompt) for prompt in prompts]
    seq = [[] for _ in prompts]
    events = [[] for _ in prompts]
    done = [False for _ in prompts]
    cache = DynamicCache()
    pieces = {}
    t = 0
    while t < CAP and not all(done):
        # t is the next token index. The cache excludes the current input.
        out = model.model(input_ids=inputs, attention_mask=mask[:, :n+t],
                          position_ids=positions[:, n+t-inputs.size(1):n+t],
                          past_key_values=cache, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, 0].float()
        if t == 0 and model.generation_config.begin_suppress_tokens:
            logits[:, model.generation_config.begin_suppress_tokens] = -math.inf
        proposed = logits.argmax(-1).tolist()
        pending, changes = [], []
        for i, token in enumerate(proposed):
            ids = seq[i]
            if done[i] or t < len(ids):  # forced part of a rollback, never score twice
                continue
            if token == tokenizer.eos_token_id:
                done[i] = True
                ids.append(token)
                continue
            ids.append(token)
            if token not in pieces:
                pieces[token] = _decode(tokenizer, [token])
            piece = pieces[token]
            if "\n" in piece and infer.ANSWER_LINE.search(_decode(tokenizer, ids)):
                done[i] = True
            if not piece.endswith("="):
                continue
            text = _decode(tokenizer, ids)
            match = LHS.search(text, max(text.rfind("."), text.rfind("\n"))+1)
            if not match or match.end() != len(text):
                continue
            trigger = _proposal(prem[i], text, match)
            if trigger is None:
                continue
            event, written = trigger
            events[i].append(event)
            if (mode == "name" and event["status"] != "unknown" or
                    mode in ("ready", "sham") and event["status"] != "early"):
                continue
            start, space = _boundary(tokenizer, ids, text, match)
            tails = _tails(tokenizer, space, prem[i])
            event["scores"] = {}
            pending.append((i, prompt_ids[i] + ids[:start], tails, event["scores"]))
            changes.append((i, start, written, tails, event))

        rewind = t + 1
        if pending:
            _score(model, cache, mask, positions, pending, batch)
            for i, start, written, tails, event in changes:
                choice = _choose(mode, event, prem[i], written)
                if choice != event["original"]:
                    if start + len(tails[choice]) > CAP:
                        event["over_cap"] = True
                        continue
                    seq[i][start:] = tails[choice]
                    event["chosen"] = choice
                elif mode != "replay":
                    continue
                rewind = min(rewind, start + 1)
        # Roll back the batch to a common cache length. Replay the known
        # tokens in each row, including untouched peers, at their original
        # positions. Shorter replacements resume greedy decoding earlier.
        if rewind <= t:
            cache.crop(n + rewind - 1)
        t = rewind
        inputs = torch.tensor([[ids[t-1] if len(ids) >= t else tokenizer.pad_token_id]
                               for ids in seq], device=model.device)

    for ids, trace in zip(seq, events, strict=True):
        eos = bool(ids and ids[-1] == tokenizer.eos_token_id)
        yield _decode(tokenizer, ids[:-1] if eos else ids), eos, trace


def _attach(record, mode, events):
    record.update(mode=mode, events=events,
                  n_unknown=sum(e["status"] == "unknown" for e in events),
                  n_early=sum(e["status"] == "early" for e in events),
                  n_interventions=sum(e["chosen"] != e["original"] for e in events))
    return record


def generate(model, tokenizer, rows, mode, batch=16):
    """Return infer.generation_record plus raw proposal and intervention counts."""
    import torch
    if mode not in MODES or batch < 1 or tokenizer.eos_token_id is None:
        raise ValueError("Need a known rescue mode, positive batch size and EOS")
    if mode == "greedy":
        records = infer.generate(model, tokenizer, rows, batch)
        for row, record in zip(rows, records, strict=True):
            prem, text = order.premises(row["prompt"]), record["generated_text"]
            events = [p[0] for m in LHS.finditer(text) if (p := _proposal(prem, text, m))]
            _attach(record, mode, events)
        return records
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    records = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch):
            chunk = rows[offset:offset+batch]
            generated = _chunk(model, tokenizer, [r["prompt"] for r in chunk], mode, batch)
            for row, (text, eos, events) in zip(chunk, generated, strict=True):
                records.append(_attach(infer.generation_record(row, text, eos), mode, events))
    return records
