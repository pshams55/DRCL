"""Proximal operators and the DRS step."""
from __future__ import annotations

from typing import Callable, List, Sequence

import torch

Tensor = torch.Tensor


def soft_threshold(u: Tensor, tau: Tensor | float) -> Tensor:
    """Soft-threshold."""
    return torch.sign(u) * torch.clamp(u.abs() - tau, min=0.0)


def prox_weighted_l1(v: Tensor, x_old: Tensor, tau: Tensor | float) -> Tensor:
    """Weighted l1 prox."""
    return x_old + soft_threshold(v - x_old, tau)


def prox_weighted_l2sq(v: Tensor, x_old: Tensor, c: Tensor | float) -> Tensor:
    """Weighted l2 prox."""
    return (v + c * x_old) / (1.0 + c)


def make_prox_g(kind: str, x_old: Sequence[Tensor], F: Sequence[Tensor], gamma: float, lam: float,
                mults: Sequence[float] | None = None, en_l2: float = 0.0):
    """Return prox_{gamma g}."""
    mults = mults or [1.0] * len(F)
    if kind == "l1":
        taus = [gamma * lam * m * f for f, m in zip(F, mults)]

        def prox(vs, scale=1.0):
            if en_l2 > 0:
                return [xo + soft_threshold(v - xo, t * scale) / (1.0 + 2.0 * en_l2 * t * scale)
                        for v, xo, t in zip(vs, x_old, taus)]
            return [prox_weighted_l1(v, xo, t * scale) for v, xo, t in zip(vs, x_old, taus)]
    elif kind == "l2":
        cs = [2.0 * gamma * lam * m * f for f, m in zip(F, mults)]

        def prox(vs, scale=1.0):
            return [prox_weighted_l2sq(v, xo, c * scale) for v, xo, c in zip(vs, x_old, cs)]
    else:
        raise ValueError(f"unknown regulariser {kind!r}")
    return prox


@torch.no_grad()
def drs_update(y: List[Tensor], x: List[Tensor], prox_g: Callable[..., List[Tensor]],
               alpha: float = 1.0, scale: float = 1.0):
    """One DRS update. Returns z_{k+1}, y_{k+1}."""
    y_ref = [2.0 * xi - yi for xi, yi in zip(x, y)]
    zs = prox_g(y_ref) if scale == 1.0 else prox_g(y_ref, scale=scale)
    z, y_new = [], []
    for zi, yi, xi in zip(zs, y, x):
        if zi is None:
            z.append(xi.clone())
            y_new.append(xi.clone())
        else:
            z.append(zi)
            y_new.append(yi + alpha * (zi - xi))
    return z, y_new


def drs_update_l1_fused(y: List[Tensor], x: List[Tensor], x_old: List[Tensor], taus: List[Tensor],
                        shared: Sequence[bool], alpha: float = 1.0, scale: float = 1.0):
    """Faster drs_update for the l1 prox."""
    S = [i for i, s in enumerate(shared) if s]
    xS, yS, xoS = [x[i] for i in S], [y[i] for i in S], [x_old[i] for i in S]
    tS = [taus[i] * scale for i in S]
    r = torch._foreach_mul(xS, 2.0)                          # y_ref = 2 x - y
    torch._foreach_sub_(r, yS)
    u = torch._foreach_sub(r, xoS)                           # v - x_old
    m = torch._foreach_abs(u)                                # clamp(|u| - tau, 0)
    torch._foreach_sub_(m, tS)
    torch._foreach_clamp_min_(m, 0.0)
    st = torch._foreach_sign(u)                              # sign(u) * clamp(...)
    torch._foreach_mul_(st, m)
    zS = torch._foreach_add(xoS, st)                         # z = x_old + S_tau(v - x_old)
    d = torch._foreach_sub(zS, xS)                           # y_new = y + alpha (z - x)
    torch._foreach_mul_(d, alpha)
    ynS = torch._foreach_add(yS, d)
    z, y_new = [None] * len(x), [None] * len(x)
    for j, i in enumerate(S):
        z[i], y_new[i] = zS[j], ynS[j]
    for i, s in enumerate(shared):
        if not s:
            z[i], y_new[i] = x[i].clone(), x[i].clone()
    return z, y_new


def drs_solve(prox_f: Callable[[List[Tensor]], List[Tensor]],
              prox_g: Callable[[List[Tensor]], List[Tensor]],
              y0: List[Tensor], iters: int, tol: float = 0.0):
    """Generic DRS loop."""
    y = [t.clone() for t in y0]
    residuals = []
    z = x = None
    for _ in range(iters):
        x = prox_f(y)
        z, y_new = drs_update(y, x, prox_g)
        r = torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(y_new, y))).item()
        residuals.append(r)
        y = y_new
        if tol > 0 and r < tol:
            break
    return z, x, y, residuals
