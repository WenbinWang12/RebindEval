"""Pinned base releases backed by explicit pretraining optimizer evidence."""
from pathlib import Path


ORIGINAL = {
    "smol3b": ("HuggingFaceTB/SmolLM3-3B-Base", "d78a42f79198603e614095753484a04c10c2b940"),
    "qwen7b": ("Qwen/Qwen-7B", "ef3c5c9c57b252f3149c1408daf4d649ec8b6c85"),
}
MUON_SOURCES = {
    "osp1p4b": ("dmis-lab/OSP-1.4B-100B-Muon", "19f83e88dd2c1e8c32cb54ba4525e9d38a289ffb"),
    "little1p3b": ("littlelearner/unfiltered-1.3b-base", "f8c9336d572666a486c386ef0a90842995478935"),
    "little5b": ("littlelearner/unfiltered-5b-base", "5a4b4c69fbcf940d1d19009b6c2fea37f9ee9066"),
}
EXPANDED = {
    "smol135m": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "smol360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "qwen1p8b": ("Qwen/Qwen-1_8B", "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed"),
    "tiny1p1b": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "59f6f375b26bde864a6ca194a9a3044570490064"),
    "olmo1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"),
    "smol1p7b": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "olmo3p7b": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
    **MUON_SOURCES,
}
MODELS = {**ORIGINAL, **EXPANDED}
MICROBATCH = dict(smol135m=64, smol360m=64, qwen1p8b=16, tiny1p1b=32, olmo1b=32, smol1p7b=32,
                  smol3b=16, qwen7b=4, osp1p4b=32, little1p3b=32, olmo3p7b=8, little5b=2)


def pretraining(repo):
    for key, (name, _) in MODELS.items():
        if name == repo:
            if key == "olmo3p7b":
                return "SkipStepAdamW"
            return "Muon" if key in MUON_SOURCES else "AdamW"
    raise ValueError(f"No pretraining evidence for {repo}")


def identify(root, kind):
    revision = (Path(root) / "REVISION").read_text().strip()
    for model, (repo, rev) in MODELS.items():
        if rev != revision:
            continue
        expected = ("qwen" if model.startswith("qwen") else "olmo2" if model == "olmo1b"
                    else "olmo3" if model == "olmo3p7b" else "smollm3" if model == "smol3b"
                    else "qwen3" if model.startswith("little") else "llama")
        if kind != expected:
            raise ValueError(f"Expected {expected} for {repo}")
        return repo, rev
    raise ValueError(f"Unexpected source revision {revision}")
