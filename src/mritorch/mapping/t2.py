"""
Transverse relaxation (T2) fits for multi-echo spin-echo data.

- `fit_monoexp`: least-squares mono-exponential ``S0 exp(-TE/T2)`` (log-linear
  start, Gauss-Newton refinement); replaces MATLAB Curve Fitting Toolbox
  ``fit(.., 'exp1')`` with ``err`` = RMSE on n - 2 degrees of freedom.
- `fit_monoexp_ml`: maximum likelihood under the non-central chi magnitude
  model (`mritorch.mapping.noise.ncchi_logpdf`) with known sigma; removes the
  noise-floor bias of late echoes (Sijbers et al., IEEE TMI 1998;17:357-61).
"""
from __future__ import annotations
from typing import Optional, Sequence

import torch

from mritorch.mapping.noise import ncchi_logpdf


def _select(mag: torch.Tensor, te: torch.Tensor, include):
    te = torch.as_tensor(te, dtype=torch.float64, device=mag.device).reshape(-1)
    y = mag.abs().to(torch.float64)
    if include is not None:
        y, te = y[..., include], te[include]
    return y.reshape(-1, y.shape[-1]), te, y.shape[:-1]


def _loglinear(y: torch.Tensor, te: torch.Tensor):
    ly = torch.log(y.clamp_min(torch.finfo(y.dtype).tiny))
    tm = te.mean()
    slope = ((te - tm) * (ly - ly.mean(-1, keepdim=True))).sum(-1) / ((te - tm) ** 2).sum()
    return torch.exp(ly.mean(-1) - slope * tm), -slope                # s0, r2


def fit_monoexp(
        mag: torch.Tensor,
        te: torch.Tensor,
        include: Optional[slice | Sequence[int]]=None,
        max_iter: int=50,
        rtol: float=1e-10,
        ) -> dict[str, torch.Tensor]:
    """
    Least-squares fit of ``S0 exp(-TE/T2)`` along the last axis.

    Parameters
    ----------
    mag : torch.Tensor
        Echo magnitudes ``(..., n_echo)``.
    te : torch.Tensor
        Echo times ``(n_echo,)``.
    include : slice or sequence of int, optional
        Echoes used (e.g. ``slice(1, None)`` drops echo 1, as recon.m).

    Returns
    -------
    dict with ``t2``, ``s0`` and ``err`` (RMSE with n - 2 degrees of freedom), each ``mag.shape[:-1]``.
    Non-decaying voxels give negative or infinite T2 (as MATLAB ``exp1`` does);
    no voxel is masked.
    """
    y, t, lead = _select(mag, te, include)
    s0, r = _loglinear(y, t)
    lam = torch.full_like(s0, 1e-3)

    def sse(s0_, r_):
        return ((s0_[:, None] * torch.exp(-r_[:, None] * t) - y) ** 2).sum(-1)

    cur = sse(s0, r)
    for _ in range(max_iter):
        e = torch.exp(-r[:, None] * t)
        res = s0[:, None] * e - y
        j0, j1 = e, -s0[:, None] * t * e
        a00, a01, a11 = (j0 * j0).sum(-1), (j0 * j1).sum(-1), (j1 * j1).sum(-1)
        g0, g1 = (j0 * res).sum(-1), (j1 * res).sum(-1)
        a00d, a11d = a00 * (1 + lam), a11 * (1 + lam)
        det = a00d * a11d - a01 * a01
        d0 = -(a11d * g0 - a01 * g1) / det
        d1 = -(a00d * g1 - a01 * g0) / det
        new = sse(s0 + d0, r + d1)
        ok = torch.isfinite(new) & (new <= cur)
        s0, r = torch.where(ok, s0 + d0, s0), torch.where(ok, r + d1, r)
        rel = (cur - torch.where(ok, new, cur)) / cur.clamp_min(torch.finfo(cur.dtype).tiny)
        cur = torch.where(ok, new, cur)
        lam = torch.where(ok, lam * 0.3, lam * 10.0)
        if bool((ok & (rel < rtol) | ~ok & (lam > 1e8)).all()):
            break
    n = t.numel()
    err = torch.sqrt(cur / max(n - 2, 1))
    return {"t2": (1.0 / r).reshape(lead), "s0": s0.reshape(lead), "err": err.reshape(lead)}


def fit_monoexp_ml(
        mag: torch.Tensor,
        te: torch.Tensor,
        sigma: float | torch.Tensor,
        n_coils: int,
        include: Optional[slice | Sequence[int]]=None,
        max_iter: int=50,
        rtol: float=1e-6,
        chunk: int=16384,
        ) -> dict[str, torch.Tensor]:
    """
    Maximum-likelihood ``S0 exp(-TE/T2)`` fit under non-central chi noise (2 x `n_coils` d.o.f.).

    Starts from `fit_monoexp` and runs damped Newton (Levenberg-Marquardt) on
    the negative log-likelihood in ``(log S0, log T2)``.

    Parameters
    ----------
    sigma : float or torch.Tensor
        Noise sigma per real component (scalar or ``mag.shape[:-1]``), e.g.
        from `mritorch.mapping.noise.cartesian_noise_sigma`.
    n_coils : int
        Coils of the prewhitened root-sum-of-squares (1 = Rician).
    max_iter, rtol : optional
        Iteration limit and relative change of the negative log-likelihood at
        which a voxel is converged (plan D26: 50, 1e-6).

    Restrict `mag` to the voxels of interest (plan D26: phantom mask); every
    voxel passed is fitted.

    Returns
    -------
    dict with ``t2``, ``s0``, ``nll`` (negative log-likelihood) and ``converged``
    (relative NLL change below `rtol` at the last accepted step), each ``mag.shape[:-1]``.
    """
    from torch.func import grad, hessian, vmap
    y, t, lead = _select(mag, te, include)
    sig = torch.as_tensor(sigma, dtype=torch.float64, device=y.device)
    sig = sig.expand(lead).reshape(-1) if sig.ndim else sig.expand(y.shape[0])
    init = fit_monoexp(y, t, max_iter=max_iter)
    t2_0 = torch.where(torch.isfinite(init["t2"]) & (init["t2"] > 0), init["t2"], t[-1])
    theta = torch.stack([torch.log(init["s0"].clamp_min(1e-12)), torch.log(t2_0)], -1)

    def nll(th, m, s):
        a = torch.exp(th[0] - t / torch.exp(th[1]))
        return -ncchi_logpdf(m, a, s, n_coils).sum()

    g_fn, h_fn, f_fn = vmap(grad(nll)), vmap(hessian(nll)), vmap(nll)
    out_t2, out_s0, out_nll, out_conv = [], [], [], []
    for c0 in range(0, y.shape[0], chunk):
        yc, sc, th = y[c0:c0 + chunk], sig[c0:c0 + chunk], theta[c0:c0 + chunk]
        cur = f_fn(th, yc, sc)
        lam = torch.full_like(cur, 1e-3)
        conv = torch.zeros_like(cur, dtype=torch.bool)
        eye = torch.eye(2, dtype=th.dtype, device=th.device)
        for _ in range(max_iter):
            g, h = g_fn(th, yc, sc), h_fn(th, yc, sc)
            hd = h + lam[:, None, None] * (eye * h.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1e-12)[:, None, :])
            step = -torch.linalg.solve(hd, g[..., None])[..., 0]
            step = torch.nan_to_num(step)
            new = f_fn(th + step, yc, sc)
            ok = torch.isfinite(new) & (new <= cur)
            rel = (cur - torch.where(ok, new, cur)).abs() / cur.abs().clamp_min(1.0)
            th = torch.where(ok[:, None], th + step, th)
            cur = torch.where(ok, new, cur)
            lam = torch.where(ok, lam * 0.3, lam * 10.0)
            conv = conv | (ok & (rel < rtol)) | (~ok & (lam > 1e8))
            if bool(conv.all()):
                break
        out_conv.append(conv)
        out_s0.append(torch.exp(th[:, 0]))
        out_t2.append(torch.exp(th[:, 1]))
        out_nll.append(cur)
    cat = lambda v: torch.cat(v).reshape(lead)                         # noqa: E731
    return {"t2": cat(out_t2), "s0": cat(out_s0), "nll": cat(out_nll), "converged": cat(out_conv)}
