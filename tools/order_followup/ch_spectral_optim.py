"""The power-1 member of the spectral family without a decomposition.

SpectralMuon in the frozen trainer writes U diag(w) V^T with w = (s / s_max)^p rescaled to
Frobenius norm sqrt(rank), times Muon's shape factor. At p = 1 the matrix U diag(s) V^T is the
Nesterov input itself, so the update is the input times sqrt(min(rows, cols)) / ||input||_F.
test_ch_spectral.py compares this class with the frozen one step by step.
"""
from __future__ import annotations

import math

import torch


class Unrotated(torch.optim.Optimizer):
    """Momentum, Nesterov input and state layout of MuonLM; the step is the rescaled input."""

    def __init__(self, params, lr, beta=.95, nesterov=True):
        if lr <= 0 or not 0 <= beta < 1:
            raise ValueError("invalid Unrotated arguments")
        super().__init__(params, dict(lr=float(lr), beta=float(beta), nesterov=bool(nesterov), power=1.0))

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
                    raise ValueError("Unrotated needs finite 2-D gradients")
                st = self.state[p]
                buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                st["step"] = int(st.get("step", 0)) + 1
                buf.lerp_(p.grad, 1.0 - beta)
                direction = ((1.0 - beta) * p.grad + beta * buf if group["nesterov"] else buf).float()
                scale = math.sqrt(min(p.shape)) / direction.norm().clamp_min(1e-30)
                update = direction * scale * math.sqrt(max(1, p.shape[0] / p.shape[1]))
                p.add_(update.to(p.dtype), alpha=-group["lr"])
