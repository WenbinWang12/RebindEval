"""E4c optimizers: spectrum-interpolated Muon and a two-phase Muon -> AdamW schedule.

SpectralMuon: same momentum/Nesterov direction as MuonLM, but the update is U diag(w) V^T with
w = (sigma / sigma_max)^p rescaled so ||update||_F = sqrt(rank) (the Frobenius norm of Muon's
U V^T). p = 0 is exact-SVD Muon; p = 1 is the normalised momentum direction (gradient-descent
spectrum). With anneal_steps > 0, p rises linearly from 0 to 1 over that many steps. The shape factor
sqrt(max(1, rows/cols)) of MuonLM is kept, so only the spectral shape changes, not the size.

SwitchMuonAdamW: identical to MuonLM (NS5) for steps <= switch_step; afterwards AdamW with fresh
moments (torch.optim.AdamW arithmetic) at adamw_lr times the group's scheduled LR factor, with a
linear warm-up over `warmup` steps after the switch.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer

from reuse.optim import ns5


def spectral_update(direction: torch.Tensor, power: float) -> torch.Tensor:
    x = direction.float()
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    if power == 0:
        w = torch.ones_like(s)
    else:
        w = (s / s.max().clamp_min(1e-30)) ** power
    w = w * (math.sqrt(s.numel()) / w.norm().clamp_min(1e-30))
    return (u * w) @ vh


class SpectralMuon(Optimizer):
    def __init__(self, params: Iterable[torch.Tensor], lr: float, beta: float = .95, nesterov: bool = True,
                 power: float = 0.0, anneal_steps: int = 0, weight_decay: float = 0.):
        if lr <= 0 or not 0 <= beta < 1 or not 0 <= power <= 1 or anneal_steps < 0:
            raise ValueError("invalid SpectralMuon arguments")
        super().__init__(params, dict(lr=float(lr), beta=float(beta), nesterov=bool(nesterov), power=float(power),
                                      anneal_steps=int(anneal_steps), weight_decay=float(weight_decay)))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("closure unsupported")
        for group in self.param_groups:
            beta = group["beta"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2 or not torch.isfinite(p.grad).all():
                    raise ValueError("SpectralMuon needs finite 2-D gradients")
                st = self.state[p]
                buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                st["step"] = int(st.get("step", 0)) + 1
                buf.lerp_(p.grad, 1.0 - beta)
                direction = (1.0 - beta) * p.grad + beta * buf if group["nesterov"] else buf
                power = min(1.0, st["step"] / group["anneal_steps"]) if group["anneal_steps"] else group["power"]
                st["last_power"] = power
                update = spectral_update(direction, power).to(p.dtype)
                update = update * math.sqrt(max(1, p.shape[0] / p.shape[1]))
                if group["weight_decay"]:
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


class SwitchMuonAdamW(Optimizer):
    def __init__(self, params: Iterable[torch.Tensor], lr: float, adamw_lr: float, switch_step: int, warmup: int = 20,
                 beta: float = .95, nesterov: bool = True, ns_steps: int = 5, betas=(.9, .95), eps: float = 1e-8,
                 weight_decay: float = 0.):
        if lr <= 0 or adamw_lr <= 0 or switch_step < 1 or warmup < 0:
            raise ValueError("invalid SwitchMuonAdamW arguments")
        super().__init__(params, dict(lr=float(lr), adamw_scale=float(adamw_lr) / float(lr), switch_step=int(switch_step),
                                      warmup=int(warmup), beta=float(beta), nesterov=bool(nesterov), ns_steps=int(ns_steps),
                                      betas=tuple(betas), eps=float(eps), weight_decay=float(weight_decay)))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("closure unsupported")
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2 or not torch.isfinite(p.grad).all():
                    raise ValueError("SwitchMuonAdamW needs finite 2-D gradients")
                st = self.state[p]
                st["step"] = int(st.get("step", 0)) + 1
                if st["step"] <= group["switch_step"]:
                    beta = group["beta"]
                    buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                    buf.lerp_(p.grad, 1.0 - beta)
                    direction = (1.0 - beta) * p.grad + beta * buf if group["nesterov"] else buf
                    update = ns5(direction, group["ns_steps"]) * math.sqrt(max(1, p.shape[0] / p.shape[1]))
                    if group["weight_decay"]:
                        p.mul_(1.0 - group["lr"] * group["weight_decay"])
                    p.add_(update.to(p.dtype), alpha=-group["lr"])
                    continue
                k = st["step"] - group["switch_step"]
                ramp = min(1.0, k / group["warmup"]) if group["warmup"] else 1.0
                lr = group["lr"] * group["adamw_scale"] * ramp
                beta1, beta2 = group["betas"]
                m = st.setdefault("exp_avg", torch.zeros_like(p))
                v = st.setdefault("exp_avg_sq", torch.zeros_like(p))
                if group["weight_decay"]:
                    p.mul_(1.0 - lr * group["weight_decay"])
                m.lerp_(p.grad, 1.0 - beta1)
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
                bc1, bc2 = 1.0 - beta1 ** k, 1.0 - beta2 ** k
                denom = (v.sqrt() / math.sqrt(bc2)).add_(group["eps"])
                p.addcdiv_(m, denom, value=-lr / bc1)
