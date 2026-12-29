import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drcl.prox import (drs_solve, drs_update, make_prox_g, prox_weighted_l1, prox_weighted_l2sq,  # noqa: E402
                       soft_threshold)


def test_soft_threshold_values():
    u = torch.tensor([-3.0, -0.5, 0.0, 0.2, 2.0])
    out = soft_threshold(u, 1.0)
    assert torch.allclose(out, torch.tensor([-2.0, 0.0, 0.0, 0.0, 1.0]))


def test_prox_l1_is_argmin():
    torch.manual_seed(0)
    grid = torch.linspace(-5, 5, 200001, dtype=torch.float64)
    for _ in range(20):
        v, xo, tau = (torch.randn(3, dtype=torch.float64) * 2).unbind()
        tau = tau.abs()
        obj = tau * (grid - xo).abs() + 0.5 * (grid - v) ** 2
        best = grid[obj.argmin()]
        assert abs(prox_weighted_l1(v, xo, tau) - best) < 1e-4


def test_prox_l2_is_argmin():
    torch.manual_seed(1)
    grid = torch.linspace(-5, 5, 200001, dtype=torch.float64)
    for _ in range(20):
        v, xo, c = (torch.randn(3, dtype=torch.float64) * 2).unbind()
        c = c.abs()
        obj = 0.5 * c * (grid - xo) ** 2 + 0.5 * (grid - v) ** 2
        assert abs(prox_weighted_l2sq(v, xo, c) - grid[obj.argmin()]) < 1e-4


def test_small_reflection_keeps_old_value():
    xo = torch.randn(1000)
    F = torch.rand(1000) + 0.1
    gamma, lam = 5e-3, 10.0
    tau = gamma * lam * F
    y = xo + 0.3 * tau * torch.randn(1000).clamp(-1, 1)
    x = xo + 0.3 * tau * torch.randn(1000).clamp(-1, 1)
    prox_g = make_prox_g("l1", [xo], [F], gamma, lam)
    z, _ = drs_update([y], [x], prox_g)
    small = (2 * x - y - xo).abs() < tau
    assert small.any()
    assert torch.equal(z[0][small], xo[small])


def test_drs_converges_to_composite_minimiser():
    torch.manual_seed(0)
    n, d = 40, 15
    A = torch.randn(n, d, dtype=torch.float64)
    b = torch.randn(n, dtype=torch.float64)
    xo = torch.randn(d, dtype=torch.float64)
    F = torch.rand(d, dtype=torch.float64) + 0.2
    lam, gamma = 3.0, 0.05
    H = A.T @ A
    M = torch.linalg.inv(H + torch.eye(d, dtype=torch.float64) / gamma)

    def prox_f(ys):
        return [M @ (A.T @ b + ys[0] / gamma)]

    prox_g = make_prox_g("l1", [xo], [F], gamma, lam)
    z, x, y, res = drs_solve(prox_f, prox_g, [xo.clone()], iters=3000)
    L = torch.linalg.eigvalsh(H).max()
    w = xo.clone()
    for _ in range(20000):
        w = xo + soft_threshold(w - (H @ w - A.T @ b) / L - xo, lam * F / L)
    assert torch.allclose(z[0], w, atol=1e-6), (z[0] - w).abs().max()
    assert res[-1] < 1e-8
    assert ((z[0] - xo) == 0).any()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
