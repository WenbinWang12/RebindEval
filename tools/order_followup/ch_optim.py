"""One-step factorial interventions and matched-norm suffixes for E4F.

Use both native hidden optimizers on exactly the same ordered parameters.
The training loop owns the auxiliary optimizer, clipping and all three LR
schedulers. Checkpoint both native optimizer states, including the inactive
one. They describe gradients along this parent only.
"""
from __future__ import annotations

from itertools import product
import math
import sys

import torch


KEYS = tuple("_".join(x) for x in product(("a", "m"), ("id", "diag", "ns"), ("a", "m")))
NATIVE = {"adamw": "a_diag_a", "muon": "m_ns_m"}
BRANCHES = (*NATIVE, "no_ns")


def _copies(params):
    return [p.detach().clone() for p in params]


def _restore(params, point):
    for p, w in zip(params, point, strict=True):
        p.copy_(w)


def _max_abs(params, point):
    return float(torch.stack([(p - w).abs().max() for p, w in zip(params, point, strict=True)]).max())


def _nesterov(muon, p):
    beta = muon.param_groups[0]["beta"]
    return (1.0 - beta) * p.grad + beta * muon.state[p]["momentum_buffer"]


def _apply(p, start, direction, radius):
    # Match the norm of the *realized* FP32 movement, including LR and shape
    # scaling. A zero direction stays zero even at a positive requested radius.
    size = direction.norm()
    scale = radius / torch.where(size > 0, size, torch.ones_like(size))
    p.copy_(start - direction * scale)
    return size


def _audit(rows):
    # One small transfer for the entire optimizer. Only used on interventions.
    vals = torch.stack(rows).double().cpu()
    if not torch.isfinite(vals).all():
        raise FloatingPointError("Nonfinite candidate displacement")
    goal, actual, direction = vals.unbind(dim=1)
    err = (actual - goal).abs()
    rel = torch.where(goal > 0, err / goal, 0.)
    return dict(matrices=len(rows), target_norm=float(goal.norm()), update_norm=float(actual.norm()),
                max_norm_abs_error=float(err.max()), max_norm_rel_error=float(rel.max()),
                zero_directions=int((direction == 0).sum()), zero_radii=int((goal == 0).sum()),
                unmatched_zero_directions=int(((direction == 0) & (goal > 0)).sum()))


class Shadow:
    """Drop-in first optimizer for mixed.step_model with separately scheduled a/m.

    Set capture=True just before a probed update and call probe(fn) after
    stepping the auxiliary group too. fn(key) reads the current model in place.
    It should manage model.eval()/train() and inference backend settings.
    """

    def __init__(self, main_a, main_m, arm):
        if arm not in BRANCHES:
            raise ValueError(f"Unknown hidden policy {arm}")
        if len(main_a.param_groups) != 1 or len(main_m.param_groups) != 1:
            raise ValueError("Expected a single hidden parameter group")
        a, m = main_a.param_groups[0], main_m.param_groups[0]
        ps = list(a["params"])
        if (not ps or list(map(id, ps)) != list(map(id, m["params"]))
                or len(set(map(id, ps))) != len(ps)
                or any(p.ndim != 2 or p.device != ps[0].device or p.dtype != torch.float32 for p in ps)):
            raise ValueError("Both optimizers must share the same unique FP32 matrices in order")
        if (not isinstance(main_a, torch.optim.AdamW) or a["weight_decay"] or m["weight_decay"]
                or a["amsgrad"] or a["maximize"] or a["foreach"] is not False or a.get("fused")
                or a["betas"] != (.9, .95) or a["eps"] != 1e-8
                or not m["nesterov"] or m["beta"] != .95 or m["ns_steps"] != 5):
            raise ValueError("Unexpected E4F optimizer settings")
        self.a, self.m, self.arm, self.ps = main_a, main_m, arm, ps
        # Resolve the exact implementation imported by the frozen trainer.
        self._ns = sys.modules[type(main_m).__module__].ns5
        self.capture = False
        self._point = None
        self.last = {}

    @property
    def param_groups(self):
        return (self.a if self.arm == "adamw" else self.m).param_groups

    def zero_grad(self, set_to_none=True):
        self.a.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if self.arm not in BRANCHES or self._point is not None:
            raise RuntimeError("Unknown policy or unconsumed one-step probe")
        if any(p.grad is None for p in self.ps):
            raise ValueError("Missing hidden gradient")
        self.last = {}
        if self.capture:
            if self.arm not in NATIVE:
                raise ValueError("Capture requires a native parent")
            self._capture()
            return
        if self.arm == "adamw":
            # The only persistent state of MuonLM is its buffer and count.
            # Invoke it on first use for state initialization and LR hooks.
            # Subsequent inactive steps need no NS5 or per-matrix GPU sync.
            if not self.m.state:
                start = _copies(self.ps)
                self.m.step()
                _restore(self.ps, start)
            else:
                beta = self.m.param_groups[0]["beta"]
                for p in self.ps:
                    st = self.m.state[p]
                    st["momentum_buffer"].lerp_(p.grad, 1.0 - beta)
                    st["step"] += 1
            self.a.step()
            return
        start = _copies(self.ps)
        self.a.step()
        _restore(self.ps, start)
        self.m.step()
        if self.arm == "no_ns":
            rows = []
            for p, w in zip(self.ps, start, strict=True):
                target = (p - w).norm()
                size = _apply(p, w, _nesterov(self.m, p), target)
                rows.append(torch.stack((target, (p - w).norm(), size)))
            self.last = _audit(rows)
            if self.last["unmatched_zero_directions"]:
                raise ValueError("Nonzero NS5 update from zero Nesterov input")

    def _capture(self):
        # Use real optimizer steps, both from exactly the same pre-update
        # weights. Their states advance once. No parameter writes survive
        # except the designated parent's original native update.
        start = _copies(self.ps)
        self.a.step()
        a_end = _copies(self.ps)
        _restore(self.ps, start)
        self.m.step()
        m_end = _copies(self.ps)
        a, m = self.a.param_groups[0], self.m.param_groups[0]
        step = self.m.state[self.ps[0]]["step"]
        b1, b2 = a["betas"]
        bc1, bc2 = 1 - b1 ** step, math.sqrt(1 - b2 ** step)
        raw_m, ns_m, ns_a, radii, errors = [], [], [], [], []
        for p, w, wa, wm in zip(self.ps, start, a_end, m_end, strict=True):
            st = self.a.state[p]
            # Recompute both native corners independently from the two
            # post-update buffers, using the training matmul precision.
            if (self.m.state[p]["step"] != step or st["step"].device.type != "cpu"
                    or int(st["step"].item()) != step):
                raise ValueError("Mismatched shadow histories")
            denom = (st["exp_avg_sq"].sqrt() / bc2).add_(a["eps"])
            check_a = w.clone().addcdiv_(st["exp_avg"], denom, value=-a["lr"] / bc1)
            dm = _nesterov(self.m, p)
            um = self._ns(dm, m["ns_steps"])
            check_m = w.clone().add_(um * math.sqrt(max(1, p.shape[0] / p.shape[1])), alpha=-m["lr"])
            errors.append(torch.stack(((check_a-wa).abs().max(), (check_m-wm).abs().max())))
            radii.append(((wa-w).norm(), (wm-w).norm()))
            raw_m.append(dm)
            ns_m.append(um)
            ns_a.append(self._ns(st["exp_avg"] / bc1, m["ns_steps"]))
        err_a, err_m = torch.stack(errors).amax(dim=0).tolist()
        if not all(math.isfinite(e) and e <= 1e-7 for e in (err_a, err_m)):
            raise FloatingPointError(f"Native update check failed A={err_a} M={err_m}")
        if self.arm == "adamw":
            _restore(self.ps, a_end)
        self._point = dict(start=start, ends={"adamw": a_end, "muon": m_end},
                           parent=self.arm, raw_m=raw_m, ns_m=ns_m, ns_a=ns_a,
                           radii=radii, bc1=bc1, bc2=bc2, eps=a["eps"])
        self.last = dict(step=int(step), adamw_max_abs_error=err_a, muon_max_abs_error=err_m,
                         lr_a=float(a["lr"]), lr_m=float(m["lr"]))

    def _install(self, key, point):
        source, transform, norm = key.split("_")
        rows = []
        for i, (p, w) in enumerate(zip(self.ps, point["start"], strict=True)):
            target = point["radii"][i][int(norm == "m")]
            st = self.a.state[p]
            if transform == "ns":
                d = point["ns_" + source][i]
            else:
                d = point["raw_m"][i] if source == "m" else st["exp_avg"] / point["bc1"]
                if transform == "diag":
                    d = d / (st["exp_avg_sq"].sqrt() / point["bc2"] + point["eps"])
            # Use exact native snapshots on the two corners, avoiding the
            # extra rounding incurred by normalizing and rescaling.
            if key in NATIVE.values():
                p.copy_(point["ends"]["adamw" if source == "a" else "muon"][i])
                size = d.norm()
            else:
                size = _apply(p, w, d, target)
            rows.append(torch.stack((target, (p - w).norm(), size)))
        return dict(**self.last, **_audit(rows))

    @torch.no_grad()
    def probe(self, fn):
        point = self._point
        if point is None:
            raise RuntimeError("Capture an update before probing it")
        parent = point["ends"][point["parent"]]
        device = self.ps[0].device
        devices = [device.index] if device.type == "cuda" else []
        results = {}
        try:
            if _max_abs(self.ps, parent) != 0:
                raise RuntimeError("Parent was modified before probing")
            for key in KEYS:
                audit = self._install(key, point)
                with torch.random.fork_rng(devices=devices):
                    results[key] = dict(result=fn(key), audit=audit)
        finally:
            _restore(self.ps, parent)
            self.capture, self._point = False, None
            if _max_abs(self.ps, parent) != 0:
                raise RuntimeError("Failed to restore parent after probing")
        for r in results.values():
            r["audit"]["restored_exactly"] = True
        return results
