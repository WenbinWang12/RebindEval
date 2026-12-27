"""A paired rank intervention on hidden displacements with a norm-matched control."""
import math
from pathlib import Path


def factors(delta, fractions):
    import torch
    if delta.ndim != 2 or not all(0 < f <= 1 for f in fractions):
        raise ValueError("Expect a matrix and rank fractions in (0,1]")
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    total = s.double().square().sum()
    for f in fractions:
        k = math.ceil(f*len(s))
        head = (u[:, :k]*s[:k]) @ vh[:k]
        alpha = ((s[:k].double().square().sum()/total).sqrt().item()
                 if total.item() else 0.)
        yield k, head, alpha


def evaluate(model, base_dir, evaluate_arm, fractions=(.25, .5)):
    """Keep endpoint embeddings, output head, and all other non-hidden parameters."""
    import torch
    from safetensors import safe_open
    from tools.role_gradient_decomp_20261225 import hidden_parameters
    hidden = hidden_parameters(model)
    if len(hidden) != 224:
        raise ValueError("Unexpected hidden parameter set")
    base, end, stats = {}, {}, {}
    heads = {f: {} for f in fractions}
    with torch.no_grad(), safe_open(str(Path(base_dir)/"model.safetensors"), framework="pt", device="cpu") as sf:
        for name, w in hidden:
            old = sf.get_tensor(name)
            if w.dtype != torch.float32 or old.dtype != w.dtype or old.shape != w.shape:
                raise ValueError("Base/endpoint mismatch: "+name)
            b = base[name] = old.to(w.device)
            end[name] = w.detach().clone()
            delta = w-b
            for f, (k, head, alpha) in zip(fractions, factors(delta, fractions), strict=True):
                if not math.isfinite(alpha):
                    raise ValueError("Nonfinite norm ratio")
                heads[f][name] = head
                stats.setdefault(f, {})[name] = dict(rank=k, alpha=alpha)
    try:
        for f in fractions:
            for kind in ("head", "scale"):
                with torch.no_grad():
                    for name, w in hidden:
                        b = base[name]
                        diff = (heads[f][name] if kind == "head"
                                else (end[name]-b)*stats[f][name]["alpha"])
                        w.copy_(b+diff)
                evaluate_arm(kind+str(round(100*f)), stats[f])
    finally:
        with torch.no_grad():
            for name, w in hidden:
                w.copy_(end[name])
