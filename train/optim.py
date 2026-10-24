"""AdamW with decoupled decay, built from ops DirectML runs on the GPU.

Stock torch.optim.AdamW falls back to the CPU for aten::lerp on DirectML
(probe/RESULTS.md). This class follows probe/worker.py::ManualAdamW and adds
parameter groups so norms skip weight decay.
"""
import torch


class ManualAdamW:
    def __init__(self, groups, lr, betas=(0.9, 0.95), eps=1e-8):
        """groups: list of (params, weight_decay)."""
        self.groups = [(list(p), wd) for p, wd in groups]
        self.lr, self.betas, self.eps = lr, betas, eps
        self.params = [p for ps, _ in self.groups for p in ps]
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.wds = [wd for ps, wd in self.groups for _ in ps]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        self.t += 1
        c1 = 1 - b1 ** self.t
        c2 = 1 - b2 ** self.t
        for p, m, v, wd in zip(self.params, self.m, self.v, self.wds):
            g = p.grad
            if g is None:
                continue
            if wd:
                p.mul_(1 - self.lr * wd)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v / c2).sqrt().add_(self.eps)
            p.addcdiv_(m, denom, value=-self.lr / c1)

    def state_dict(self):
        return {"t": self.t, "m": [x.cpu() for x in self.m],
                "v": [x.cpu() for x in self.v]}

    def load_state_dict(self, sd):
        self.t = sd["t"]
        for dst, src in zip(self.m, sd["m"]):
            dst.copy_(src)
        for dst, src in zip(self.v, sd["v"]):
            dst.copy_(src)
