"""
Linear coil combine with fixed sensitivity maps.

With maps ``b`` fixed, the Roemer combine ``y = b^H Psi^-1 p`` (Roemer et al., MRM 1990) is linear in the coil
data ``p``, so its noise is complex Gaussian and its magnitude Rician: the output is true complex data for any
downstream use (magnitude or complex fits, phase differences). Unlike the self-referenced combines in
`mritorch.coils.combine` (`ci4_combine`, `virtual_coil_combine`), the weights do not depend on the data being
combined; estimate the maps once (e.g. from echo 1 or baseline frames) and reuse them.

Two output units (``units``, default ``"rho"``):

- ``"snr"``: ``y = b^H Psi^-1 p / sqrt(b^H Psi^-1 b)``, unit complex noise variance in the units of ``Psi``
  (Kellman & McVeigh, MRM 2005); the magnitude is the image SNR.
- ``"rho"``: ``y = b^H Psi^-1 p / (b^H Psi^-1 b)``. Maps are normalized per voxel to ``sum_j |b_j|^2 = 1`` (the
  BART/ESPIRiT convention), so for ``p = m * B`` with true maps ``B``, ``y = m * ||B||``: the object times the
  root-sum-of-squares receive profile (not proton density without a receive-profile correction). The noise SD
  is ``sigma_rho = 1 / sqrt(b^H Psi^-1 b)``.

``Psi`` is the noise covariance per k-space sample at the imaging dwell
(`mritorch.recon.cartesian.imaging_noise_covariance`). With the orthonormal FFT, image-domain variances are
``Psi`` times the acquired fraction of k-space (partial Fourier) and the window's mean square
(`mritorch.mapping.noise.cartesian_noise_sigma`).
"""
from __future__ import annotations
from typing import NamedTuple

import torch

from mritorch.coils.combine import _quad

UNITS = ("snr", "rho")


class LinearCombine(NamedTuple):
    """Output of `linear_combine`."""
    image: torch.Tensor          #: combined complex image, coil axis removed
    weights: torch.Tensor        #: per-voxel weights ``w`` (coil axis kept): ``image = sum_coil conj(w) * p``
    scale: torch.Tensor          #: ``sqrt(b^H Psi^-1 b)`` with normalized maps; ``image_snr = scale * image_rho``
    sigma_rho: torch.Tensor      #: complex noise SD of the ``"rho"`` image, ``1 / scale`` (inf where maps are 0)


def _apply(mat: torch.Tensor, x: torch.Tensor, coil_dim: int) -> torch.Tensor:
    """``mat @ x`` along the coil axis."""
    return torch.einsum("jk,...k->...j", mat, x.movedim(coil_dim, -1)).movedim(-1, coil_dim)


def linear_combine(
        im: torch.Tensor,
        maps: torch.Tensor,
        psi: torch.Tensor,
        *,
        units: str="rho",
        coil_dim: int=-4,
        ) -> LinearCombine:
    """
    Combine coil images linearly with fixed sensitivity maps.

    Parameters
    ----------
    im : torch.Tensor
        Complex coil images, coil axis at `coil_dim`.
    maps : torch.Tensor
        Complex sensitivity maps, broadcastable to `im` (e.g. a singleton echo axis to apply one map set to every
        echo). Only their direction per voxel matters for ``"snr"``; they are normalized to unit root-sum-of-squares
        per voxel. Voxels where all maps are zero give zero output.
    psi : torch.Tensor
        Noise covariance ``Psi[j, k] = E[n_j conj(n_k)]`` per k-space sample at the imaging dwell, shape
        ``(coil, coil)``.
    units : {"snr", "rho"}, optional
        Output units (keyword-only; default "rho", see the module docstring).
    coil_dim : int, optional
        Coil axis. Defaults to -4.

    Returns
    -------
    LinearCombine
        ``(image, weights, scale, sigma_rho)``.
    """
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, got {units!r}")
    n_coil = im.shape[coil_dim]
    if maps.ndim != im.ndim:
        raise ValueError(f"maps ({maps.ndim} dims) need as many dims as im ({im.ndim}); add singleton axes")
    if maps.shape[coil_dim] != n_coil or tuple(psi.shape) != (n_coil, n_coil):
        raise ValueError(f"coil axis {coil_dim}: im has {n_coil} coils, maps {maps.shape[coil_dim]}, "
                         f"psi {tuple(psi.shape)}")
    cdt = torch.promote_types(torch.promote_types(im.dtype, maps.dtype), torch.complex64)
    im = im.to(cdt)
    maps = maps.to(device=im.device, dtype=cdt)
    invcov = torch.linalg.inv(psi.to(device=im.device, dtype=torch.complex128)).to(cdt)

    rss = maps.abs().pow(2).sum(dim=coil_dim, keepdim=True).sqrt()
    nonzero = rss > 0
    bn = torch.where(nonzero, maps / torch.where(nonzero, rss, torch.ones_like(rss)), torch.zeros_like(maps))
    q = _quad(bn, invcov, bn, coil_dim).real                                    # b^H Psi^-1 b, >= 0
    ok = q > 0
    scale = q.clamp_min(0).sqrt()
    safe = torch.where(ok, scale, torch.ones_like(scale))
    denom = safe if units == "snr" else safe ** 2
    weights = _apply(invcov, bn, coil_dim) / denom.unsqueeze(coil_dim)
    weights = torch.where(ok.unsqueeze(coil_dim), weights, torch.zeros_like(weights))
    image = torch.sum(weights.conj() * im, dim=coil_dim)
    sigma_rho = torch.where(ok, 1 / safe, torch.full_like(scale, float("inf")))
    return LinearCombine(image=image, weights=weights, scale=scale, sigma_rho=sigma_rho)


def snr_efficiency(weights: torch.Tensor, maps: torch.Tensor, psi: torch.Tensor, coil_dim: int=-4) -> torch.Tensor:
    """
    SNR of a linear combine relative to the optimum for the true maps.

    ``|w^H b| / sqrt(w^H Psi w * b^H Psi^-1 b)``, which is 1 for ``w`` proportional to ``Psi^-1 b`` and below 1
    otherwise (Cauchy-Schwarz). Voxels with zero weights or maps give 0.

    Parameters
    ----------
    weights : torch.Tensor
        Per-voxel weights ``w`` (output ``sum conj(w) p``), coil axis at `coil_dim`.
    maps : torch.Tensor
        True sensitivity maps ``b``, broadcastable to `weights`.
    psi : torch.Tensor
        Noise covariance ``(coil, coil)``.
    coil_dim : int, optional
        Coil axis. Defaults to -4.
    """
    cdt = torch.promote_types(torch.promote_types(weights.dtype, maps.dtype), torch.complex64)
    weights, maps = torch.broadcast_tensors(weights.to(cdt), maps.to(device=weights.device, dtype=cdt))
    psi128 = psi.to(device=weights.device, dtype=torch.complex128)
    invcov = torch.linalg.inv(psi128).to(cdt)
    psi = psi128.to(cdt)
    signal = torch.sum(weights.conj() * maps, dim=coil_dim).abs()
    noise = _quad(weights, psi, weights, coil_dim).real * _quad(maps, invcov, maps, coil_dim).real
    ok = noise > 0
    return torch.where(ok, signal / torch.where(ok, noise, torch.ones_like(noise)).sqrt(), torch.zeros_like(signal))
