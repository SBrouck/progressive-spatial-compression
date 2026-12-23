import torch
from torch import nn


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 12, bias=False))

    def basis(self, x, reference, k=16):
        # reference is a fixed train geometry. No query-dependent statistics.
        def affine(t):
            return torch.cat([torch.ones_like(t[:, :1]), t], 1)

        full = affine(reference)
        coef = torch.linalg.solve(full.T @ full, full.T @ self.net(reference))
        residual = self.net(reference) - full @ coef
        norm = (residual.square().mean(0) + 1e-5).sqrt()
        local = (self.net(x) - affine(x) @ coef) / norm
        return torch.cat([affine(x), local], 1)[:, :k]

    def encode(self, x, v, ref):
        a = self.basis(x, ref)
        penalty = a.new_tensor([0] + [0.1] * 3 + [1.0] * 12)
        l = torch.linalg.cholesky(a.T @ a + torch.diag(penalty))
        return torch.linalg.solve_triangular(l, a.T @ v, upper=False), l

    def decode(self, q, ref, z, l, k):
        d = self.basis(q, ref, k)
        weights = torch.linalg.solve_triangular(l[:k, :k].T, z[:k], upper=True)
        return d @ weights


def check(seed=11):
    torch.manual_seed(seed)
    model = Field().double()
    ref = torch.randn(43, 3, dtype=torch.double)
    x, v, q = (
        ref[:16],
        torch.randn(16, 3, dtype=torch.double),
        torch.randn(7, 3, dtype=torch.double),
    )
    z, l = model.encode(x, v, ref)
    losses = []
    error = 0.0
    for k in (1, 4, 8, 16):
        a = model.basis(x, ref, k)
        reg = torch.diag(a.new_tensor(([0] + [0.1] * 3 + [1.0] * 12)[:k]))
        g = a.T @ a + reg
        direct = torch.linalg.solve_triangular(torch.linalg.cholesky(g), a.T @ v, upper=False)
        torch.testing.assert_close(z[:k], direct, rtol=1e-10, atol=1e-10)
        assert torch.equal(z[:k].float(), direct.float())
        pred = model.decode(q, ref, z, l, k)
        expected = model.basis(q, ref, k) @ torch.linalg.solve(g, a.T @ v)
        error = max(error, float((pred - expected).abs().max().detach()))
        torch.testing.assert_close(pred, expected)
        if k >= 8:
            losses.append(pred.square().mean())
    sum(losses).backward()
    norms = [float(p.grad.norm()) for p in model.parameters()]
    assert all(0 < n < float("inf") for n in norms)
    # Compare a central directional derivative against all parameter gradients.
    dirs = [torch.randn_like(p) for p in model.parameters()]
    analytic = sum((p.grad * d).sum().item() for p, d in zip(model.parameters(), dirs))

    def evaluate(sign):
        with torch.no_grad():
            for p, d in zip(model.parameters(), dirs):
                p.add_(d, alpha=sign * 1e-6)
            a, b = model.encode(x, v, ref)
            value = sum(model.decode(q, ref, a, b, k).square().mean().item() for k in (8, 16))
            for p, d in zip(model.parameters(), dirs):
                p.add_(d, alpha=-sign * 1e-6)
            return value

    numeric = (evaluate(1) - evaluate(-1)) / 2e-6
    assert abs(analytic - numeric) < 1e-5 * (1 + abs(numeric))
    return dict(
        seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        norms=norms,
        max_error=error,
        analytic=analytic,
        numeric=numeric,
    )
