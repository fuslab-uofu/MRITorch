"""
Sensitivity maps and phase gauges for `mritorch.coils.linear.linear_combine`.

From array data alone, sensitivities are known only up to a smooth complex factor per voxel, so the estimators
below return maps up to that factor and `apply_gauge` fixes its phase.

Estimators (estimate once, e.g. from echo 1 or the mean of baseline frames, then combine every image with the same
maps):

- `vc_sensitivities`: Parker's virtual reference coil (Parker et al., MRM 2014, doi:10.1002/mrm.24932) used as a
  Bydder-type reference (Bydder et al., MRM 2002, doi:10.1002/mrm.10092): remove each coil's smoothed phase, sum
  the coils into a virtual coil ``v``, and take the smoothed products ``b_k = LP(p_k conj(v))`` as the complex
  sensitivities. This replaces `virtual_coil_combine`'s per-image weights ``|p_k| e^{i angle(...)}``, whose raw
  magnitude makes that combine quadratic in the data.
- `espirit_sensitivities`: ESPIRiT (Uecker et al., MRM 2014, doi:10.1002/mrm.24751) on prewhitened coil images,
  un-whitened afterwards.

Gauges (`apply_gauge`): each is a virtual coil ``v = sum_j c_j p_j``; the maps are rotated per voxel so that
``sum_j c_j b_j`` is real and positive.

- ``"a"`` (Parker's code): ``c_j(r) = exp(-i angle(LP(p_j)(r)))``. Removes the smooth object phase of the reference
  too: the output phase is the object phase minus its smoothed phase.
- ``"b"`` (Parker's paper, Eq. 15, cancelling sign): constant ``c_j = exp(-i angle(sum_{x in R} p_j(x)))`` over a
  reference region R (default: the object mask).
- ``"c"`` (constant virtual body coil): ``g = L u`` with ``u`` the dominant eigenvector of the prewhitened coil
  covariance over the object mask (``Psi = L L^H``), first gain real and positive; ``v = g^H Psi^-1 p``. One ``g``
  for the whole volume.

A constant-weight virtual coil ((b), (c)) can vanish where coils have opposed phases, giving phase singularities;
(a) cannot, but its output phase is relative to the reference's smoothed phase.

Smoothing (`lowpass`) is a separable k-space Hann low-pass over the last two (y, x) axes with cutoff
``1 / width_mm`` cycles/mm. The default widths follow the legacy `vcCombinePH` rule (`legacy_vc_widths`): its
Hann filters of half-width ``fix(nx / 24)`` (phase removal) and 12 (product) k-space samples along the readout are
widths ``nx dx / fix(nx / 24)`` (about ``24 dx``) and ``nx dx / 12``, so the physical smoothing scales with the grid.
"""
from __future__ import annotations
import math
from typing import Optional, Sequence

import torch

from mritorch.coils.combine import dominant_gain
from mritorch.coils.espirit import espirit_maps
from mritorch.fft import fftc

GAUGES = ("a", "b", "c")


def legacy_vc_widths(nx: int, dx: float) -> tuple[float, float]:
    """
    Default (phase-removal, product) smoothing widths in mm: the legacy `vcCombinePH` filters on this grid.

    `vcCombinePH` smooths with `dlpsmooth` Hann windows of half-width ``fix(nx / 24)`` and 12 k-space samples; on a
    readout of `nx` samples (including oversampling) at spacing `dx` mm the cutoff is ``half_width / (nx dx)``, so the
    widths for `lowpass` are ``nx dx / fix(nx / 24)`` and ``nx dx / 12``: the same Hann window and cutoff as
    `dlpsmooth` along x, except that `dlpsmooth`'s window is centred one k-space sample off DC (its ``fftshift``
    should be ``ifftshift``) and `lowpass`'s is centred. Along y, `lowpass` uses the same mm width, whereas
    `dlpsmooth` uses the same number of samples, i.e. a width ``ny dy / half_width``: the two differ by
    ``FOV_y / FOV_x`` (with 2x readout oversampling and a square FOV, `lowpass` smooths 2x wider along y).
    """
    if nx < 24:
        raise ValueError(f"the legacy width rule needs nx >= 24 (fix(nx / 24) > 0), got nx = {nx}; "
                         "pass widths_mm explicitly")
    fov = nx * float(dx)
    return fov / (nx // 24), fov / 12


def _default_widths(widths_mm, ref: torch.Tensor, voxel_size) -> tuple[float, float]:
    if voxel_size is None:
        raise ValueError("voxel_size = (dy, dx) in mm is required")
    return tuple(widths_mm) if widths_mm is not None else legacy_vc_widths(ref.shape[-1], voxel_size[1])


def lowpass(x: torch.Tensor, width_mm: float, voxel_size: Sequence[float]) -> torch.Tensor:
    """
    Separable k-space Hann low-pass over the last two axes (y, x).

    The window is ``cos^2(pi f width / 2)`` for ``|f| < 1 / width`` (``f`` in cycles/mm) and 0 beyond, along each
    axis. Circular (FFT) filtering, as in the legacy `dlpsmooth`.

    Parameters
    ----------
    x : torch.Tensor
        Complex image(s); the last two axes are (y, x).
    width_mm : float
        Smoothing width in mm (the reciprocal of the cutoff frequency).
    voxel_size : (dy, dx)
        Voxel size in mm along y and x.
    """
    if len(voxel_size) != 2:
        raise ValueError(f"voxel_size must be (dy, dx), got {tuple(voxel_size)}")
    xc = x.to(torch.promote_types(x.dtype, torch.complex64))
    h = None
    for n, d in zip(x.shape[-2:], voxel_size):
        f = torch.fft.fftfreq(n, d=float(d), dtype=torch.float64, device=x.device)
        w = torch.where(f.abs() < 1.0 / width_mm, torch.cos(math.pi * f * width_mm / 2) ** 2, torch.zeros_like(f))
        h = w if h is None else h[:, None] * w[None, :]
    h = h.to(xc.real.dtype)
    return torch.fft.ifft2(torch.fft.fft2(xc) * h)


def phase_residues(phase: torch.Tensor, mask: torch.Tensor) -> int:
    """
    Number of 2 pi phase residues in 2 x 2 loops over the last two axes whose four corners all lie in `mask`.

    Parameters
    ----------
    phase : torch.Tensor
        Phase in radians, ``(..., y, x)``.
    mask : torch.Tensor
        Boolean mask broadcastable to `phase`.
    """
    mask = torch.broadcast_to(mask.to(phase.device), phase.shape)

    def wrap(d):
        return torch.remainder(d + math.pi, 2 * math.pi) - math.pi

    p00, p01 = phase[..., :-1, :-1], phase[..., :-1, 1:]
    p11, p10 = phase[..., 1:, 1:], phase[..., 1:, :-1]
    circ = wrap(p01 - p00) + wrap(p11 - p01) + wrap(p10 - p11) + wrap(p00 - p10)
    res = torch.round(circ / (2 * math.pi)) != 0
    inside = mask[..., :-1, :-1] & mask[..., :-1, 1:] & mask[..., 1:, 1:] & mask[..., 1:, :-1]
    return int((res & inside).sum())


def _cholesky(psi: torch.Tensor, device) -> torch.Tensor:
    return torch.linalg.cholesky(psi.to(device=device, dtype=torch.complex128))


def _whiten(x: torch.Tensor, chol: torch.Tensor, coil_dim: int) -> torch.Tensor:
    """``L^-1 x`` along the coil axis."""
    xm = x.to(torch.complex128).movedim(coil_dim, -1).unsqueeze(-1)
    z = torch.linalg.solve_triangular(chol, xm, upper=False).squeeze(-1)
    return z.movedim(-1, coil_dim)


def object_mask(
        ref: torch.Tensor,
        psi: torch.Tensor,
        *,
        noise_var_scale: float=1.0,
        factor: float=5.0,
        coil_dim: int=-4,
        ) -> torch.Tensor:
    """
    Voxels whose prewhitened root-sum-of-squares exceeds `factor` x its noise-only mean.

    Parameters
    ----------
    ref : torch.Tensor
        Complex coil images.
    psi : torch.Tensor
        Noise covariance per k-space sample (as for `linear_combine`).
    noise_var_scale : float, optional
        Image-domain noise variance relative to `psi` (fraction of acquired k-space x window mean square).
    factor : float, optional
        Threshold relative to the noise-only mean, ``Gamma(N + 1/2) / Gamma(N)`` for N coils (unit-variance
        complex noise). Defaults to 5.
    coil_dim : int, optional
        Coil axis. Defaults to -4.

    Returns
    -------
    torch.Tensor
        Boolean mask with the coil axis removed.
    """
    n = ref.shape[coil_dim]
    z = _whiten(ref, _cholesky(psi, ref.device), coil_dim) / math.sqrt(noise_var_scale)
    rss = z.abs().pow(2).sum(dim=coil_dim).sqrt()
    noise_mean = math.exp(math.lgamma(n + 0.5) - math.lgamma(n))
    return rss > factor * noise_mean


def vc_sensitivities(
        ref: torch.Tensor,
        widths_mm: Optional[Sequence[float]]=None,
        voxel_size: Optional[Sequence[float]]=None,
        coil_dim: int=-4,
        ) -> torch.Tensor:
    """
    Complex sensitivity maps from Parker's virtual reference coil.

    ``c_j = exp(-i angle(LP_1(p_j)))``, ``v = sum_j c_j p_j``, ``b_k = LP_2(p_k conj(v))``. Maps are known up to a
    smooth real factor and (approximately) gauge (a); apply a gauge with `apply_gauge`. Equivariant to a global data
    phase: ``p -> e^{i alpha} p`` gives ``b -> e^{i alpha} b``.

    Parameters
    ----------
    ref : torch.Tensor
        Complex coil images to estimate the maps from (e.g. echo 1), ``(..., coil, ..., y, x)``.
    widths_mm : (w_phase, w_product), optional
        Smoothing widths in mm for the phase removal and for the product (`lowpass`). Defaults to the legacy rule
        on the grid of `ref` (`legacy_vc_widths`, from its last axis and ``dx``).
    voxel_size : (dy, dx)
        Voxel size in mm (required).
    coil_dim : int, optional
        Coil axis. Defaults to -4.

    Returns
    -------
    torch.Tensor
        Maps with the shape of `ref`.
    """
    w_phase, w_product = _default_widths(widths_mm, ref, voxel_size)
    c = torch.exp(-1j * torch.angle(lowpass(ref, w_phase, voxel_size)))
    v = torch.sum(c * ref, dim=coil_dim, keepdim=True)
    return lowpass(ref * v.conj(), w_product, voxel_size)


def espirit_sensitivities(
        ref_images: torch.Tensor,
        psi: torch.Tensor,
        *,
        coil_dim: int=-4,
        crop: float=0.0,
        **espirit_options,
        ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ESPIRiT maps of prewhitened coil images, un-whitened.

    The images are prewhitened (``z = L^-1 p``, ``Psi = L L^H``), transformed with `fftc` (so the maps match the
    images' orientation, as in `reconstruct_cartesian`'s ESPIRiT mode), passed to `espirit_maps` with
    ``phase_reference="none"``, and un-whitened (``b = L b_w``). Use unwindowed images.

    Parameters
    ----------
    ref_images : torch.Tensor
        Complex coil images ``(..., coil, z, y, x)`` (coil axis at `coil_dim`); leading axes are looped over.
    psi : torch.Tensor
        Noise covariance ``(coil, coil)``.
    coil_dim : int, optional
        Coil axis. Defaults to -4.
    crop : float, optional
        ESPIRiT eigenvalue crop (maps are zero below it). Defaults to 0 (no cropping).
    **espirit_options
        Passed to `espirit_maps` (``calib_size``, ``kernel_size``, ``threshold``, ...).

    Returns
    -------
    maps : torch.Tensor
        Maps with the shape of `ref_images`.
    eigenvalues : torch.Tensor
        ESPIRiT eigenvalues, the shape of `ref_images` without the coil axis.
    """
    if "phase_reference" in espirit_options or "n_maps" in espirit_options:
        raise ValueError("espirit_sensitivities sets phase_reference='none' and n_maps=1")
    chol = _cholesky(psi, ref_images.device)
    x = ref_images.movedim(coil_dim, -4)
    lead = x.shape[:-4]
    flat = x.reshape((-1,) + tuple(x.shape[-4:]))
    maps, evs = [], []
    for vol in flat:
        z = _whiten(vol, chol, 0)
        k = fftc(z, dim=(-3, -2, -1))
        mw, ev = espirit_maps(k, crop=crop, phase_reference="none", n_maps=1, **espirit_options)
        maps.append(torch.einsum("jk,k...->j...", chol, mw[0]))
        evs.append(ev[0])
    maps = torch.stack(maps).reshape(lead + tuple(x.shape[-4:])).movedim(-4, coil_dim)
    evs = torch.stack(evs).reshape(lead + tuple(x.shape[-3:]))
    return maps.to(torch.promote_types(ref_images.dtype, torch.complex64)), evs


def virtual_coil_weights(
        ref: torch.Tensor,
        psi: torch.Tensor,
        gauge: str,
        *,
        widths_mm: Optional[Sequence[float]]=None,
        voxel_size: Optional[Sequence[float]]=None,
        mask: Optional[torch.Tensor]=None,
        noise_var_scale: float=1.0,
        coil_dim: int=-4,
        ) -> torch.Tensor:
    """
    Virtual-coil weights ``c`` of a gauge (``v = sum_j c_j p_j``); see the module docstring.

    Parameters
    ----------
    ref : torch.Tensor
        Complex coil images defining the gauge (normally those the maps were estimated from).
    psi : torch.Tensor
        Noise covariance ``(coil, coil)``.
    gauge : {"a", "b", "c"}
        Gauge.
    widths_mm, voxel_size : optional
        Gauge "a" smooths with the phase-removal width ``widths_mm[0]`` (default: `legacy_vc_widths` on the grid of
        `ref`) and needs `voxel_size`.
    mask : torch.Tensor, optional
        Gauge "b": the reference region R; gauge "c": the voxels ``g`` is estimated from. Defaults to
        `object_mask` (with `noise_var_scale`).
    coil_dim : int, optional
        Coil axis. Defaults to -4.

    Returns
    -------
    torch.Tensor
        For "a", the shape of `ref`; for "b" and "c", the coil axis only (other axes 1).
    """
    if gauge not in GAUGES:
        raise ValueError(f"gauge must be one of {GAUGES}, got {gauge!r}")
    if gauge == "a":
        if voxel_size is None:
            raise ValueError("gauge 'a' needs voxel_size")
        w_phase = _default_widths(widths_mm, ref, voxel_size)[0]
        return torch.exp(-1j * torch.angle(lowpass(ref, w_phase, voxel_size)))

    n = ref.shape[coil_dim]
    shape = [1] * ref.ndim
    shape[coil_dim] = n
    if mask is None:
        mask = object_mask(ref, psi, noise_var_scale=noise_var_scale, coil_dim=coil_dim)
    x = ref.movedim(coil_dim, 0)
    m = torch.broadcast_to(mask.to(x.device), x.shape[1:])
    if not bool(m.any()):
        raise ValueError("mask selects no voxels")
    xs = x[:, m].to(torch.complex128)                                   # (coil, n_mask)
    if gauge == "b":
        c = torch.exp(-1j * torch.angle(xs.sum(dim=1)))
    else:
        g = dominant_gain(xs, psi.to(torch.complex128))                 # first gain real and positive
        c = torch.linalg.solve(psi.to(device=x.device, dtype=torch.complex128), g).conj()   # v = g^H Psi^-1 p
    return c.reshape(shape).to(torch.promote_types(ref.dtype, torch.complex64))


def apply_gauge(
        maps: torch.Tensor,
        ref: torch.Tensor,
        psi: torch.Tensor,
        gauge: str,
        *,
        widths_mm: Optional[Sequence[float]]=None,
        voxel_size: Optional[Sequence[float]]=None,
        mask: Optional[torch.Tensor]=None,
        noise_var_scale: float=1.0,
        coil_dim: int=-4,
        ) -> torch.Tensor:
    """
    Rotate maps per voxel so that ``sum_j c_j b_j`` is real and positive for the gauge's virtual coil ``c``.

    Arguments as for `virtual_coil_weights`; `maps` must broadcast with `ref`. Voxels where ``sum_j c_j b_j = 0``
    are left unchanged.
    """
    c = virtual_coil_weights(ref, psi, gauge, widths_mm=widths_mm, voxel_size=voxel_size, mask=mask,
                             noise_var_scale=noise_var_scale, coil_dim=coil_dim)
    maps = maps.to(torch.promote_types(maps.dtype, c.dtype))
    s = torch.sum(c * maps, dim=coil_dim, keepdim=True)
    mag = s.abs()
    rot = torch.where(mag > 0, s.conj() / torch.where(mag > 0, mag, torch.ones_like(mag)), torch.ones_like(s))
    return maps * rot
