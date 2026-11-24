"""
Inversion-recovery T1 mapping.

Port of the MATLAB grid search in FUSLab_SA/hodeen/IRfun (`fitT1_IR(...,
'Magnitude')` -> `rdNlsPr` with `getNLSStruct`), batched over voxels:
Barral et al., "A robust methodology for in vivo T1 mapping", MRM
2010;64:1057-67. The model ``|a + b exp(-TI/T1)|`` is fitted to magnitude
data; for fixed T1 the best (a, b) are linear, so only T1 is searched
(1 ms grid, then one zoomed 21-point search between the neighbours of the
best grid point). Polarity is restored by negating the samples up to (case 1)
or before (case 2) the signal minimum and keeping the case with the smaller
relative residual.
"""
from __future__ import annotations
from typing import Optional

import torch


def _best(d: torch.Tensor, e: torch.Tensor):
    """Grid argmax of |rho^T y|^2 / ||rho||^2 for data d (V, N) and exponentials e (V or 1, N, G)."""
    n = d.shape[-1]
    ysum = d.sum(-1)                                                  # (V,)
    esum = e.sum(-2)                                                  # (V|1, G)
    rho_norm = (e ** 2).sum(-2) - esum ** 2 / n                       # (V|1, G)
    rho_ty = torch.einsum("vn,vng->vg", d, e.expand(d.shape[0], -1, -1)) - esum * ysum[:, None] / n
    ind = torch.argmax(rho_ty.abs() ** 2 / rho_norm, dim=-1)          # first maximum, as MATLAB max
    return ind, rho_ty, rho_norm, ysum, esum


def fit_t1_rdnls_pr(
        data: torch.Tensor,
        ti: torch.Tensor,
        t1_grid: Optional[torch.Tensor]=None,
        zoom_len: int=21,
        chunk: int=8192,
        ) -> dict[str, torch.Tensor]:
    """
    Fit T1 to magnitude inversion-recovery data (MATLAB ``im_fit('t1_fast')``).

    Parameters
    ----------
    data : torch.Tensor
        Magnitude (or complex; the magnitude is used) signal, shape ``(..., N)``
        with the inversion times along the last axis.
    ti : torch.Tensor
        Inversion times, shape ``(N,)``, in the units of `t1_grid` (ms by
        default). Need not be sorted.
    t1_grid : torch.Tensor, optional
        Coarse T1 grid. Defaults to 1, 2, ..., 5000 (as `fitT1_IR`).
    zoom_len : int, optional
        Points of the zoomed search between the neighbours of the coarse
        optimum (MATLAB ``T1LenZ``). Defaults to 21.
    chunk : int, optional
        Voxels per batch.

    Returns
    -------
    dict of torch.Tensor, each of shape ``data.shape[:-1]`` (float64)
        ``t1``, ``a``, ``b`` (model ``a + b exp(-TI/T1)`` of the
        polarity-restored data), ``res`` (``||1 - model/data|| / sqrt(N)``;
        MATLAB ``err``) and ``idx`` (number of leading samples, in TI order,
        whose sign was flipped).
    """
    dev = data.device
    mag = data.abs().to(torch.float64)
    t = torch.as_tensor(ti, dtype=torch.float64, device=dev).reshape(-1)
    order = torch.argsort(t, stable=True)
    t = t[order]
    mag = mag[..., order]
    lead = mag.shape[:-1]
    y = mag.reshape(-1, mag.shape[-1])
    n = y.shape[-1]
    grid = (torch.arange(1.0, 5001.0, dtype=torch.float64, device=dev) if t1_grid is None
            else torch.as_tensor(t1_grid, dtype=torch.float64, device=dev).reshape(-1))
    g_len = grid.numel()
    e0 = torch.exp(-t[:, None] / grid[None, :])[None]                 # (1, N, G)
    pos = torch.arange(n, device=dev)

    keys = ("t1", "a", "b", "res", "idx")
    out = {k: torch.empty(y.shape[0], dtype=torch.float64, device=dev) for k in keys}
    for c0 in range(0, y.shape[0], chunk):
        yc = y[c0:c0 + chunk]
        v = yc.shape[0]
        min_ind = torch.argmin(yc, dim=-1) + 1                         # MATLAB 1-based index of the minimum
        cands = []
        for k in (min_ind, min_ind - 1):                               # flip samples 1..k (case 1), 1..k-1 (case 2)
            d = yc * torch.where(pos[None, :] < k[:, None], -1.0, 1.0)
            ind, *_ = _best(d, e0)
            lo = torch.where(ind == 0, 0, torch.where(ind == g_len - 1, g_len - 3, ind - 1))
            hi = lo + 2
            frac = torch.linspace(0.0, 1.0, zoom_len, dtype=torch.float64, device=dev)
            zgrid = grid[lo][:, None] + (grid[hi] - grid[lo])[:, None] * frac[None, :]     # (V, Z), = linspace
            ez = torch.exp(-t[None, :, None] / zgrid[:, None, :])                          # (V, N, Z)
            zi, rho_ty, rho_norm, ysum, esum = _best(d, ez)
            sel = torch.arange(v, device=dev)
            t1 = zgrid[sel, zi]
            b = rho_ty[sel, zi] / rho_norm[sel, zi]
            a = (ysum - b * esum[sel, zi]) / n
            model = a[:, None] + b[:, None] * torch.exp(-t[None, :] / t1[:, None])
            res = torch.linalg.vector_norm(1 - model / d, dim=-1) / n ** 0.5
            cands.append((t1, a, b, res, k.to(torch.float64)))
        r1 = torch.nan_to_num(cands[0][3], nan=float("inf"))
        r2 = torch.nan_to_num(cands[1][3], nan=float("inf"))
        pick2 = r2 < r1                                                # MATLAB min: first on ties, NaN ignored
        for name, a1, a2 in zip(keys, cands[0], cands[1]):
            out[name][c0:c0 + v] = torch.where(pick2, a2, a1)
    return {k: val.reshape(lead) for k, val in out.items()}
