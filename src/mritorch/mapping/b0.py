"""
B0 (off-resonance) maps from multi-echo complex images, and checks on them.

Sign convention (plan D8): positive = precessing faster than the reference
frequency, i.e. the phase of ``S(TE)`` grows with TE:
``df = angle(S_b conj(S_a)) / (2 pi (TE_b - TE_a))``. MATLAB recon.m used
``angle(S_a conj(S_b))`` (the opposite sign) and the pathway spacing instead
of the echo spacing.
"""
from __future__ import annotations
import math
from typing import Optional, Sequence

import torch

GAMMA_HZ_PER_T = 42.577478518e6


def b0_from_echoes(
        im: torch.Tensor,
        te: torch.Tensor,
        pairs: Sequence[tuple[int, int]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Magnitude-weighted off-resonance from echo pairs, averaged over pathways and pairs.

    Parameters
    ----------
    im : torch.Tensor
        Complex images ``(pathway, echo, ...)``.
    te : torch.Tensor
        Echo times in ms, ``(pathway, echo)``.
    pairs : sequence of (int, int)
        Echo pairs (a, b), TE_a < TE_b. Use pairs with the same readout
        polarity for bipolar acquisitions (e.g. [(0, 2)]).

    Returns
    -------
    (Hz, Tesla), each of shape ``im.shape[2:]``; voxels with zero weight are 0.
    """
    t = torch.as_tensor(te, dtype=torch.float64, device=im.device)
    num = torch.zeros(im.shape[2:], dtype=torch.float64, device=im.device)
    den = torch.zeros_like(num)
    for a, b in pairs:
        dte = (t[:, b] - t[:, a]) * 1e-3                                # s, per pathway
        dphi = torch.angle(im[:, b] * im[:, a].conj()).to(torch.float64)
        f = dphi / (2 * math.pi * dte.reshape((-1,) + (1,) * (im.ndim - 2)))
        w = 0.5 * (im[:, a].abs() + im[:, b].abs()).to(torch.float64)
        num = num + (w * f).sum(0)
        den = den + w.sum(0)
    hz = torch.where(den > 0, num / den.clamp_min(torch.finfo(den.dtype).tiny), torch.zeros_like(num))
    return hz, hz / GAMMA_HZ_PER_T


def fit_sphere_dipole(
        b0: torch.Tensor,
        positions: torch.Tensor,
        centre: torch.Tensor,
        radius: float,
        b0_axis: torch.Tensor,
        shell: tuple[float, float]=(1.3, 2.5),
        exclude: torch.Tensor | None=None,
        ) -> dict[str, float]:
    """
    Fit the exterior field of a uniformly magnetised sphere to a B0 map.

    Model in the shell ``shell[0] R <= r <= shell[1] R``:
    ``b0 = k (R/r)^3 (3 cos^2(theta) - 1) + c0 + c . (x - centre)``, theta
    measured from `b0_axis`. For a sphere ``k = dchi/3 * B0``, so ``k > 0``
    means paramagnetic relative to its surroundings (the plan's real-data sign
    check, criterion 4(a3)).

    Parameters
    ----------
    b0 : torch.Tensor
        Off-resonance map (any units), shape ``positions.shape[:-1]``.
    positions : torch.Tensor
        Voxel positions in mm (same frame as `centre`, `b0_axis`), ``(..., 3)``.
    exclude : torch.Tensor, optional
        Boolean mask of voxels to leave out (e.g. neighbouring spheres, outside the object).

    Returns
    -------
    dict with ``k``, its standard error ``se``, ``snr`` = |k| / se and ``n`` voxels used.
    """
    p = positions.to(torch.float64) - centre.to(torch.float64)
    r = p.norm(dim=-1)
    u = (b0_axis / b0_axis.norm()).to(torch.float64)
    sel = (r >= shell[0] * radius) & (r <= shell[1] * radius) & torch.isfinite(b0)
    if exclude is not None:
        sel &= ~exclude
    rs, ps, ys = r[sel], p[sel], b0[sel].to(torch.float64)
    cos = (ps @ u) / rs
    X = torch.stack([(radius / rs) ** 3 * (3 * cos ** 2 - 1), torch.ones_like(rs), ps[:, 0], ps[:, 1], ps[:, 2]], 1)
    coef = torch.linalg.lstsq(X, ys[:, None]).solution[:, 0]
    res = ys - X @ coef
    dof = max(len(ys) - X.shape[1], 1)
    s2 = (res @ res) / dof
    cov = s2 * torch.linalg.inv(X.T @ X)
    k, se = coef[0].item(), cov[0, 0].sqrt().item()
    return {"k": k, "se": se, "snr": abs(k) / se if se > 0 else math.inf, "n": int(sel.sum())}


def compare_b0_slope(
        b0_a: torch.Tensor,
        b0_b: torch.Tensor,
        mask: torch.Tensor,
        max_abs_hz: float=70.0,
        min_spread_hz: float=10.0,
        wrap_b_hz: Optional[float]=None,
        wrap_margin_hz: float=10.0,
        ) -> dict[str, float | bool]:
    """
    Orthogonal (Deming, equal noise) regression of ``b0_b`` on ``b0_a`` inside `mask`.

    Voxels are selected on ``b0_a`` only (``|b0_a| < max_abs_hz``, to stay
    clear of phase wrapping), so selection does not bias the fit. A slope of 1
    means equal scale; the intercept is the frequency drift between the scans.
    If the selected field spread (5th-95th percentile) is below
    `min_spread_hz`, the slope is reported as not testable.

    If ``b0_b`` wraps at ``+-wrap_b_hz`` (``1 / (2 dTE)``) and the scans differ
    by a frequency drift d, voxels of ``b0_a`` near the selection limit can
    wrap in ``b0_b``. With `wrap_b_hz` given, d is estimated as the median of
    ``b0_b - b0_a`` over the selection and voxels are further restricted to
    ``|b0_a + d| < wrap_b_hz - wrap_margin_hz`` (still a selection on ``b0_a``
    plus one scalar). The estimate is returned as ``drift_hz`` (NaN if unused).
    """
    sel = mask & torch.isfinite(b0_a) & torch.isfinite(b0_b) & (b0_a.abs() < max_abs_hz)
    drift = math.nan
    if wrap_b_hz is not None and bool(sel.any()):
        drift = (b0_b[sel] - b0_a[sel]).to(torch.float64).median().item()
        sel = sel & ((b0_a + drift).abs() < wrap_b_hz - wrap_margin_hz)
    x, y = b0_a[sel].to(torch.float64), b0_b[sel].to(torch.float64)
    if x.numel() < 3:
        return {"slope": math.nan, "intercept": math.nan, "spread_hz": 0.0, "n": int(x.numel()), "testable": False,
                "drift_hz": drift}
    q = torch.quantile(x, torch.tensor([0.05, 0.95], dtype=torch.float64, device=x.device))
    spread = (q[1] - q[0]).item()
    xm, ym = x.mean(), y.mean()
    sxx, syy, sxy = ((x - xm) ** 2).mean(), ((y - ym) ** 2).mean(), ((x - xm) * (y - ym)).mean()
    if sxy.abs().item() == 0.0:
        return {"slope": math.nan, "intercept": math.nan, "spread_hz": spread, "n": int(x.numel()), "testable": False,
                "drift_hz": drift}
    slope = ((syy - sxx) + torch.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return {"slope": slope.item(), "intercept": (ym - slope * xm).item(), "spread_hz": spread,
            "n": int(sel.sum()), "testable": spread >= min_spread_hz, "drift_hz": drift}
