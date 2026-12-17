"""Read original Qwen-1.8B and Qwen-7B tensors without running repository code.

For contexts below 8192 tokens, dynamic NTK and log-n scaling are inactive.
The native Qwen2 class implements this short-context computation with the
separate Q/K/V matrices used by RebindEval. No Qwen2 weights are used.
"""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.modeling_utils import no_init_weights

REVISION = "ef3c5c9c57b252f3149c1408daf4d649ec8b6c85"
REVISION_1_8B = "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"
# Hidden width, heads, layers, original (two branches) MLP width, parameters.
SPECS = {
    REVISION: (4096, 32, 32, 22016, 7_721_324_544),
    REVISION_1_8B: (2048, 16, 24, 11008, 1_836_828_672),
}


def _source_config(root):
    revision = (root / "REVISION").read_text().strip()
    if revision not in SPECS:
        raise ValueError("Expected the pinned Qwen/Qwen-1_8B or Qwen/Qwen-7B revision")
    dim, heads, layers, mlp, total = SPECS[revision]
    src = json.loads((root / "config.json").read_text())
    expected = dict(model_type="qwen", hidden_size=dim, intermediate_size=mlp,
                    num_attention_heads=heads, num_hidden_layers=layers, kv_channels=128,
                    vocab_size=151936, layer_norm_epsilon=1e-6, tie_word_embeddings=False,
                    no_bias=True, rotary_pct=1., rotary_emb_base=10000, seq_length=8192,
                    scale_attn_weights=True, attn_dropout_prob=0., emb_dropout_prob=0.)
    for field, value in expected.items():
        if src.get(field) != value:
            raise ValueError(f"Unexpected original Qwen {field} for {revision}")
    return src, total


def translate(name, value):
    global_keys = {"transformer.wte.weight": "model.embed_tokens.weight",
                   "transformer.ln_f.weight": "model.norm.weight",
                   "lm_head.weight": "lm_head.weight"}
    if name in global_keys:
        yield global_keys[name], value
        return
    base, idx, part = name.removeprefix("transformer.").split(".", 2)
    if base != "h":
        raise KeyError(name)
    prefix = f"model.layers.{int(idx)}."
    if part in ("attn.c_attn.weight", "attn.c_attn.bias"):
        # The original checkpoint stores Q, K, V consecutively, including biases.
        for tag, w in zip("qkv", value.chunk(3, dim=0), strict=True):
            yield prefix + f"self_attn.{tag}_proj." + part.split(".")[-1], w
    else:
        # QWenMLP.forward computes w1(x) * silu(w2(x)).
        key = {"ln_1": "input_layernorm", "ln_2": "post_attention_layernorm",
               "attn.c_proj": "self_attn.o_proj", "mlp.w1": "mlp.up_proj",
               "mlp.w2": "mlp.gate_proj", "mlp.c_proj": "mlp.down_proj"}[part.removesuffix(".weight")]
        yield prefix + key + ".weight", value


@torch.no_grad()
def load_model(path, *, check=False):
    root = Path(path)
    src, expected_total = _source_config(root)
    cfg = Qwen2Config(vocab_size=src["vocab_size"], hidden_size=src["hidden_size"],
                      intermediate_size=src["intermediate_size"] // 2,
                      num_hidden_layers=src["num_hidden_layers"],
                      num_attention_heads=src["num_attention_heads"],
                      num_key_value_heads=src["num_attention_heads"],
                      hidden_act="silu", max_position_embeddings=src["seq_length"],
                      rope_theta=float(src["rotary_emb_base"]), rms_norm_eps=src["layer_norm_epsilon"],
                      use_sliding_window=False, tie_word_embeddings=False,
                      bos_token_id=None, eos_token_id=151643, pad_token_id=151643,
                      attention_dropout=0., attn_implementation="sdpa")
    with no_init_weights():
        model = Qwen2ForCausalLM(cfg)
    manifest = json.loads((root / "model.safetensors.index.json").read_text())
    index = manifest["weight_map"]
    if (manifest["metadata"]["total_size"] != 2 * expected_total
            or len(index) != 8 * src["num_hidden_layers"] + 3):
        raise ValueError("Original Qwen tensor index size mismatch")
    params = dict(model.named_parameters())
    source_total = 0
    for shard in sorted(set(index.values())):
        with safe_open(root / shard, framework="pt") as f:
            if set(f.keys()) != {k for k, file in index.items() if file == shard}:
                raise ValueError(f"Invalid index for {shard}")
            for key in f.keys():
                original = f.get_tensor(key)
                if original.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 checkpoint tensor {key}")
                source_total += original.numel()
                for new, tensor in translate(key, original):
                    param = params.pop(new)
                    if param.shape != tensor.shape or param.dtype != torch.float32:
                        raise ValueError(f"Invalid parameter {new}")
                    param.copy_(tensor)
    if params:
        raise ValueError(f"Missing parameters {list(params)}")
    if source_total != expected_total or model.num_parameters() != expected_total:
        raise ValueError(f"Expected {expected_total} parameters in source and converted model")
    if check:
        check_forward(root, index, model.eval())
    return model


@torch.inference_mode()
def check_forward(root, index, model):
    """Independent short-sequence reference using the original fused layout."""
    import torch.nn.functional as F
    from qwen_tokenizer import build_tokenizer
    src, _ = _source_config(root)
    heads, width = src["num_attention_heads"], src["kv_channels"]
    tokens = build_tokenizer(root)("Variables (arithmetic modulo 23):\nros = 8.\nSolution:",
                                   add_special_tokens=False, return_tensors="pt").input_ids
    def w(key):
        with safe_open(root / index[key], framework="pt") as f:
            return f.get_tensor(key)

    def norm(x, key):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + src["layer_norm_epsilon"]) * w(key).float()

    x = w("transformer.wte.weight")[tokens].float()
    freqs = src["rotary_emb_base"] ** (-torch.arange(0, width, 2) / width)
    theta = torch.outer(torch.arange(x.shape[1]).float(), freqs)
    angles = torch.cat((theta, theta), -1)
    def rotate(t):
        a, b = t.chunk(2, dim=-1)
        return t * angles.cos() + torch.cat((-b, a), dim=-1) * angles.sin()
    for layer in range(src["num_hidden_layers"]):
        p = f"transformer.h.{layer}."
        def linear(t, key, bias=False):
            b = w(p + key + ".bias").float() if bias else None
            return F.linear(t, w(p + key + ".weight").float(), b)
        packed = linear(norm(x, p + "ln_1.weight"), "attn.c_attn", True)
        q, k, v = [t.reshape(1, -1, heads, width).transpose(1, 2) for t in packed.chunk(3, -1)]
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + linear(y.transpose(1, 2).reshape_as(x), "attn.c_proj")
        y = norm(x, p + "ln_2.weight")
        x = x + linear(linear(y, "mlp.w1") * F.silu(linear(y, "mlp.w2")), "mlp.c_proj")
    expected = F.linear(norm(x[:, -1], "transformer.ln_f.weight"), w("lm_head.weight").float())
    actual = model(tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.0001)
    print("Original fused vs split logits", float((expected - actual).abs().max()),
          "top token", int(actual.argmax()), flush=True)


if __name__ == "__main__":
    import sys
    torch.set_num_threads(8)
    load_model(sys.argv[1], check=True)
    print("PASS")
