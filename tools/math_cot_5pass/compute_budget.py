"""Analytic training FLOPs for SmolLM3 and Llama, with one multiply-add = 2.

Charge dense and causal-attention matrix products for forward, input gradients
and weight/second-input gradients. Count padded positions in the transformer
and only supervised positions in the output head, as in loss_for().
Charge the actual optimizer families once per global batch. Scalar arithmetic,
division and square root each count as one operation in the optimizer estimate.

Omit embedding lookups, non-matmul model operations (including normalization,
RoPE, activations, softmax and loss), clipping, per-tensor scalar setup, casting,
memory traffic, kernel-specific tiling/recomputation, failed retries and all
evaluation work. This is an algorithmic estimate independent of GPU throughput.
"""

_MODEL = dict(model_type="smollm3", hidden_size=2048, intermediate_size=11008,
              num_attention_heads=16, num_hidden_layers=36, num_key_value_heads=4,
              tie_word_embeddings=True, vocab_size=128256)
_BATCH = 64
_STEPS = 500
_NS_STEPS = 5


def _layout(config):
    kind = config.get("model_type")
    if kind == "smollm3":
        for key, expected in _MODEL.items():
            if type(config.get(key)) is not type(expected) or config[key] != expected:
                raise ValueError(f"Expected SmolLM3 {key}={expected!r}")
    elif kind != "llama":
        raise ValueError(f"Unsupported model type {kind!r}")
    if (config.get("attention_bias", False) or config.get("mlp_bias", False)
            or config.get("sliding_window") is not None or config.get("use_sliding_window", False)):
        raise ValueError("Expected bias-free projections with full causal attention")
    dimensions = ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
                  "num_key_value_heads", "vocab_size")
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in dimensions):
        raise ValueError("Expected positive integer model dimensions")
    if type(config.get("tie_word_embeddings")) is not bool:
        raise ValueError("Expected explicit weight tying configuration")
    d, layers = config["hidden_size"], config["num_hidden_layers"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    head_dim, remainder = divmod(d, heads)
    if remainder or heads % kv_heads or config.get("head_dim") not in (None, head_dim):
        raise ValueError("Unexpected attention head width")
    kv = head_dim * kv_heads
    # Short side first, matching the transpose in vartrace/reuse/optim.py.
    shapes = [(d, d)] * 2 + [(kv, d)] * 2 + [(d, config["intermediate_size"])] * 3
    hidden = layers * sum(m * n for m, n in shapes)
    head = d * config["vocab_size"]
    embeddings_and_head = head if config["tie_word_embeddings"] else 2 * head
    aux = embeddings_and_head + (2 * layers + 1) * d  # include all RMSNorm weights
    partition = dict(hidden_matrices=layers * len(shapes), hidden_parameters=hidden,
                     aux_parameters=aux)
    if kind == "smollm3" and (hidden, aux) != (2812280832, 262817792):
        raise ValueError("Unexpected SmolLM3 parameter counts")
    for key, expected in partition.items():
        for source in (config, config.get("partition", {})):
            if key in source and source[key] != expected:
                raise ValueError(f"Unexpected {key}, expected {expected}")
    return d, layers, shapes, head, partition


def step_flops(config, lengths, target_tokens, microbatch, optimizer):
    """Return integer FLOP estimates and audit counts for one successful update."""
    d, layers, shapes, head, partition = _layout(config)
    if optimizer not in ("adamw", "muon"):
        raise ValueError("Unknown optimizer")
    if type(microbatch) is not int or microbatch < 1 or _BATCH % microbatch:
        raise ValueError("Microbatch must be a positive divisor of 64")
    widths = list(lengths)
    if len(widths) != _BATCH or any(type(s) is not int or s < 2 for s in widths):
        raise ValueError("Expected 64 sequence lengths including prompt and target")
    if type(target_tokens) is not int or not _BATCH <= target_tokens <= sum(widths) - _BATCH:
        raise ValueError("Invalid number of supervised positions")
    # train.update sorts by sequence length before loss_for pads each microbatch.
    padded_widths = sorted(widths)[microbatch - 1::microbatch]
    padded_tokens = microbatch * sum(padded_widths)
    pairs = microbatch * sum(s * (s + 1) // 2 for s in padded_widths)
    hidden = partition["hidden_parameters"]
    dense = 6 * hidden * padded_tokens
    lm_head = 6 * head * target_tokens
    attention = 12 * layers * d * pairs  # QK^T and AV over all query heads
    model = dense + lm_head + attention

    # AdamW, zero weight decay, shared bias-correction constants. Per parameter
    # charge 3 for m, 4 for v, 3 for sqrt(v)/correction + eps, 3 for the update.
    adamw = 13 * (partition["aux_parameters"] + (hidden if optimizer == "adamw" else 0))
    ns_matmul = muon_other = 0
    if optimizer == "muon":
        for m, n in shapes:
            # Per NS iteration: G=X X^T, G G, and polynomial(G) X.
            ns_matmul += layers * _NS_STEPS * (4 * m * m * n + 2 * m**3)
            # Momentum + Nesterov (6), norm + division (3), scaling + update (3).
            # Inside NS: scale/add the two Gram terms and scale/add X.
            muon_other += layers * (12 * m * n + _NS_STEPS * (3 * m * m + 2 * m * n))
    opt = adamw + ns_matmul + muon_other
    return dict(model=model, optimizer=opt, total=model + opt, dense=dense, lm_head=lm_head,
                attention=attention, adamw=adamw, muon_ns_matmul=ns_matmul, muon_other=muon_other,
                padded_tokens=padded_tokens, target_tokens=target_tokens, causal_pairs=pairs,
                **partition)


def cumulative(config, order, optimizer, microbatch=8):
    """Cumulative training FLOPs at steps 0 through 500 of train.schedule's main path."""
    if len(order) != _STEPS * _BATCH:
        raise ValueError("Expected 500 full main-path batches")
    costs = [0]
    for offset in range(0, len(order), _BATCH):
        rows = order[offset:offset + _BATCH]
        lengths = [len(r["ids"]) for r in rows]
        starts = [r["start"] for r in rows]
        if any(type(p) is not int or not 0 < p < s for p, s in zip(starts, lengths)):
            raise ValueError("Invalid target start")
        step = step_flops(config, lengths, sum(lengths) - sum(starts), microbatch, optimizer)
        costs.append(costs[-1] + step["total"])
    return costs
