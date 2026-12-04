"""Local LM optimizers; no changes to mgeom are required."""
from __future__ import annotations
import math
from typing import Iterable
import torch
from torch.optim import Optimizer


def ns5(a: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    if a.ndim != 2:
        raise ValueError("Muon requires 2-D matrices")
    # Compute the Newton-Schulz polynomial in float32 on CUDA/CPU.  The model
    # parameters remain in their declared dtype; this is an explicit precision
    # choice recorded in the run metadata.
    x = a.float()
    trans = x.shape[0] > x.shape[1]
    if trans:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = 3.4445*x + (-4.7750*gram + 2.0315*(gram @ gram)) @ x
    if trans:
        x = x.T
    return x.to(dtype=a.dtype)


class MuonLM(Optimizer):
    """Muon for explicit hidden 2-D matrices with shared hyperparameters."""
    def __init__(self, params: Iterable[torch.Tensor], lr: float, beta: float = .95,
                 nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.):
        if lr <= 0 or not 0 <= beta < 1 or weight_decay < 0:
            raise ValueError("invalid Muon arguments")
        super().__init__(params, dict(lr=float(lr), beta=float(beta),
                                      nesterov=bool(nesterov), ns_steps=int(ns_steps),
                                      weight_decay=float(weight_decay)))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("closure unsupported")
        for group in self.param_groups:
            beta = group["beta"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("Muon received a non-matrix parameter")
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError("nonfinite gradient")
                st = self.state[p]
                buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                st["step"] = int(st.get("step", 0)) + 1
                buf.lerp_(p.grad, 1.0-beta)
                direction = (1.0-beta)*p.grad + beta*buf if group["nesterov"] else buf
                update = ns5(direction, group["ns_steps"])
                # Match the matrix optimizer's shape scaling in the toy
                # protocol.  This is explicit and included in config hashes.
                update = update * math.sqrt(max(1, p.shape[0]/p.shape[1]))
                if group["weight_decay"]:
                    p.mul_(1.0-group["lr"]*group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


def make_optimizers(model, optimizer: str, lr: float, aux_lr: float = 3e-4,
                    weight_decay: float = 0.0):
    hidden = [p for _, p in model.hidden_parameters()]
    aux = [p for _, p in model.auxiliary_parameters()]
    if optimizer == "muon":
        main = MuonLM(hidden, lr=lr, weight_decay=weight_decay)
    elif optimizer == "adamw":
        main = torch.optim.AdamW(hidden, lr=lr, betas=(.9, .95),
                                  eps=1e-8, weight_decay=weight_decay, foreach=False)
    else:
        raise ValueError("optimizer must be muon or adamw")
    # Embeddings/head/norm/bias always use common AdamW.  No parameters are
    # silently omitted: the caller records the parameter-group names.
    aux_opt = torch.optim.AdamW(aux, lr=aux_lr, betas=(.9, .95), eps=1e-8,
                                weight_decay=weight_decay, foreach=False)
    return main, aux_opt
