"""Hidden update with the direction of one optimizer and the per-matrix step length of the other.

See FOLLOWUP_20261230.md, part D. As in ch_optim.Shadow, both native optimizers see the same
gradients at every step and keep their own state. From the same weights each takes its real step.
The arm says which of the two movements gives the direction of a matrix and which gives its
Frobenius length:

    adamw      direction AdamW, length AdamW   the native AdamW step, bit for bit
    muon       direction Muon,  length Muon    the native Muon step, bit for bit
    adir_mlen  direction AdamW, length Muon
    mdir_alen  direction Muon,  length AdamW

A direction is the realized FP32 movement of a matrix, so the rate of the optimizer that gives it
cancels. The rate of the other one sets the length. The lengths are those the two rules take at
this point of this run, not those of a native run.
"""
from __future__ import annotations

import torch

from .ch_optim import Shadow, _apply, _copies, _restore

# arm -> (source of the direction, source of the length)
ARMS = {"adamw": ("a", "a"), "muon": ("m", "m"), "adir_mlen": ("a", "m"), "mdir_alen": ("m", "a")}


class Crossed:
    """Drop-in first optimizer for mixed.step_model. All of its state lives in the two native optimizers."""

    def __init__(self, main_a, main_m, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown hidden policy {arm}")
        # Shadow checks the registered settings and that both hold the same FP32 matrices in order.
        self.ps = Shadow(main_a, main_m, "adamw").ps
        self.a, self.m, self.arm = main_a, main_m, arm
        self.last = {}

    @property
    def param_groups(self):
        """The group whose scheduled rate sets the step length."""
        return (self.a if ARMS[self.arm][1] == "a" else self.m).param_groups

    def zero_grad(self, set_to_none=True):
        self.a.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if any(p.grad is None for p in self.ps):
            raise ValueError("Missing hidden gradient")
        source, length = ARMS[self.arm]
        start = _copies(self.ps)
        self.a.step()
        ends = _copies(self.ps)
        _restore(self.ps, start)
        self.m.step()
        rows = []
        for p, w, end in zip(self.ps, start, ends, strict=True):
            da, dm = w - end, w - p
            ra, rm = da.norm(), dm.norm()
            if source != length:
                _apply(p, w, da if source == "a" else dm, rm if length == "m" else ra)
            elif source == "a":
                p.copy_(end)
            rows.append(torch.stack((ra, rm, (da * dm).sum(), (p - w).norm())))
        # One small transfer for the whole step.
        ra, rm, dot, moved = torch.stack(rows).double().cpu().unbind(dim=1)
        if not torch.isfinite(moved).all():
            raise FloatingPointError("Nonfinite hidden update")
        target, given = (rm, ra) if length == "m" else (ra, rm)
        if source != length and bool(((given == 0) & (target > 0)).any()):
            raise ValueError("A matrix has a length to take and no direction")
        both = (ra > 0) & (rm > 0)
        ratio = rm[both] / ra[both]
        error = (moved - target).abs()[target > 0] / target[target > 0]
        self.last = dict(
            adamw_length=float(ra.norm()), muon_length=float(rm.norm()), applied_length=float(moved.norm()),
            cosine=float(dot.sum() / (ra.norm() * rm.norm())) if both.any() else 0.,
            ratio_min=float(ratio.min()) if both.any() else 0., ratio_max=float(ratio.max()) if both.any() else 0.,
            # Geometric mean over the matrices of the longer of the two lengths over the shorter.
            ratio_typical=float(ratio.log().abs().mean().exp()) if both.any() else 0.,
            length_error=float(error.max()) if len(error) else 0.)
