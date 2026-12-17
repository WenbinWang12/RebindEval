"""Keep full-precision optimizer buffers in host RAM between GPU updates."""
import torch


class Offloaded:
    """Chunk without splitting any matrix, preserving the optimizer's update.

    Caller clips the global gradient once before either optimizer steps.
    Copies and updates all use the same CUDA stream. State counters remain
    where the underlying optimizer created them.
    """
    def __init__(self, base, budget=150_000_000):
        self.param_groups = base.param_groups
        group, = self.param_groups
        self.host = {}
        self.keys = ("exp_avg", "exp_avg_sq") if isinstance(base, torch.optim.AdamW) else ("momentum_buffer",)
        self.base = base
        self.chunks = []
        chunk = []
        elements = 0
        for param in group["params"]:
            if chunk and elements + param.numel() > budget:
                self.chunks.append(chunk)
                chunk, elements = [], 0
            chunk.append(param)
            elements += param.numel()
        if chunk:
            self.chunks.append(chunk)

    @torch.no_grad()
    def step(self):
        group, = self.param_groups
        full = group["params"]
        try:
            for chunk in self.chunks:
                group["params"] = chunk
                for p in chunk:
                    if p.grad is None:
                        raise ValueError("Missing gradient")
                    for key, cpu in self.host.get(p, {}).items():
                        self.base.state[p][key] = cpu.to(p.device, non_blocking=True)
                self.base.step()
                for p in chunk:
                    host = self.host.setdefault(p, {})
                    for key in self.keys:
                        value = self.base.state[p].pop(key)
                        if key not in host:
                            host[key] = torch.empty_like(value, device="cpu", pin_memory=p.is_cuda)
                        host[key].copy_(value, non_blocking=True)
                    p.grad = None
        finally:
            group["params"] = full


def test(device):
    from optim import MuonLM
    torch.manual_seed(11)
    for kind in ("adamw", "muon"):
        def build(ps):
            if kind == "muon":
                return MuonLM(ps, lr=3e-4)
            return torch.optim.AdamW(ps, lr=3e-5, betas=(.9, .95), eps=1e-8,
                                     weight_decay=0., fused=device == "cuda")
        ref = [torch.randn(i, 128, device=device, requires_grad=True) for i in (32, 64, 128, 32)]
        other = [p.detach().clone().requires_grad_() for p in ref]
        opt, streamed = build(ref), Offloaded(build(other), budget=13000)
        for _ in range(5):
            for a, b in zip(ref, other):
                a.grad = torch.randn_like(a)
                b.grad = a.grad.clone()
            opt.step()
            streamed.step()
            for a, b in zip(ref, other):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        print(kind, device, "offload parity PASS", flush=True)


if __name__ == "__main__":
    import sys
    test(sys.argv[1])
