"""Hidden update that changes one feature of AdamW's direction at a time, at AdamW's step lengths.

See FOLLOWUP_20261230_HI.md, part H. As in ch_optim.Shadow, the states of both native optimizers
see the same gradients at every step. From the weights of the run AdamW takes its real step. The
Frobenius length of that step in a matrix, times kappa, is the length of the step of the run in
that matrix. Its direction is one of four, named as in the one-step factorial of ch_optim:

    a_diag_a  AdamW's first moment divided coordinate-wise by the root of its second moment
    a_id_a    AdamW's first moment as it is
    m_diag_a  Muon's Nesterov momentum divided coordinate-wise by the root of AdamW's second moment
    m_id_a    Muon's Nesterov momentum as it is

No direction is orthogonalized. a_diag_a at kappa 1 is the native AdamW step, bit for bit. Muon's
momentum is kept as ch_optim.Shadow keeps it under AdamW: after its first step it follows the
gradients without the Newton-Schulz iteration. The lengths are those AdamW takes at this point of
this run, not those of a native run.
"""
from __future__ import annotations

import math

import torch

from .ch_optim import Shadow, _apply, _copies, _nesterov

# arm -> (source of the momentum, whether it is divided coordinate-wise)
ARMS = {"a_diag_a": ("a", True), "a_id_a": ("a", False), "m_diag_a": ("m", True), "m_id_a": ("m", False)}
NATIVE = "a_diag_a"


class Bridged:
    """Drop-in first optimizer for mixed.step_model. All of its state lives in the two native optimizers."""

    def __init__(self, main_a, main_m, arm, kappa=1.0):
        if arm not in ARMS:
            raise ValueError(f"Unknown hidden policy {arm}")
        if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0:
            raise ValueError(f"The length factor must be a positive number, not {kappa!r}")
        # Shadow checks the registered settings and that both hold the same FP32 matrices in order.
        # Its AdamW branch takes AdamW's real step and lets Muon's momentum follow the same gradients.
        self.shadow = Shadow(main_a, main_m, "adamw")
        self.ps = self.shadow.ps
        self.a, self.m, self.arm, self.kappa = main_a, main_m, arm, float(kappa)
        self.last = {}

    @property
    def param_groups(self):
        """AdamW's group. Its scheduled rate sets the step length in every arm."""
        return self.a.param_groups

    def zero_grad(self, set_to_none=True):
        self.a.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if any(p.grad is None for p in self.ps):
            raise ValueError("Missing hidden gradient")
        source, divided = ARMS[self.arm]
        native = self.arm == NATIVE and self.kappa == 1.0
        start = _copies(self.ps)
        self.shadow.step()
        group = self.a.param_groups[0]
        b1, b2 = group["betas"]
        rows = []
        for p, w in zip(self.ps, start, strict=True):
            st = self.a.state[p]
            step = int(st["step"])
            if self.m.state[p]["step"] != step:
                raise ValueError("The two optimizer states have seen different numbers of gradients")
            own = w - p
            radius = own.norm()
            if not native:
                d = st["exp_avg"] / (1 - b1 ** step) if source == "a" else _nesterov(self.m, p)
                if divided:
                    d = d / (st["exp_avg_sq"].sqrt() / math.sqrt(1 - b2 ** step) + group["eps"])
                _apply(p, w, d, self.kappa * radius)
            moved = w - p
            rows.append(torch.stack((radius, moved.norm(), (own * moved).sum())))
        # One small transfer for the whole step.
        radius, moved, dot = torch.stack(rows).double().cpu().unbind(dim=1)
        if not torch.isfinite(moved).all() or not torch.isfinite(dot).all():
            raise FloatingPointError("Nonfinite hidden update")
        target = self.kappa * radius
        if bool(((moved == 0) & (target > 0)).any()):
            raise ValueError("A matrix has a length to take and no direction")
        error = (moved - target).abs()[target > 0] / target[target > 0]
        both = float(radius.norm() * moved.norm())
        self.last = dict(
            adamw_length=float(radius.norm()), applied_length=float(moved.norm()),
            # Of the movement of the run with the movement AdamW would have made from the same weights.
            # The sums are taken in FP32, so two equal movements give 1 only up to rounding.
            cosine=max(-1., min(1., float(dot.sum()) / both)) if both > 0 else 0.,
            length_error=float(error.max()) if len(error) else 0.)
