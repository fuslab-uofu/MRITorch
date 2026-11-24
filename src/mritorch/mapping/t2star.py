"""T2* from multi-echo magnitudes by a log-linear fit (MATLAB ``linLSQSolve`` on ``log|S|``)."""
from __future__ import annotations

import torch


def fit_t2star(mag: torch.Tensor, te: torch.Tensor) -> torch.Tensor:
    """
    Per-pathway T2* (units of `te`) from magnitudes ``(pathway, echo, ...)``.

    Unweighted least-squares line through ``log|S|`` against the pathway's own
    echo times ``te`` ``(pathway, echo)`` (only within-pathway TE differences
    matter); ``T2* = -1 / slope``. Returns ``(pathway, ...)``. Zero magnitudes
    give NaN, as in MATLAB.
    """
    m = mag.abs().to(torch.float64)
    t = torch.as_tensor(te, dtype=torch.float64, device=m.device)
    t = t.reshape(t.shape + (1,) * (m.ndim - 2))
    ly = torch.log(m)
    tm = t.mean(1, keepdim=True)
    slope = ((t - tm) * (ly - ly.mean(1, keepdim=True))).sum(1) / ((t - tm) ** 2).sum(1)
    return -1.0 / slope
