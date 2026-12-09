"""
Magnitude noise models for multi-coil MR images.

The magnitude of a single linear complex image is Rician; the
root-sum-of-squares of N noise-prewhitened coil images (and the
self-referenced CI4 / optimal combine, which reduce to it) is non-central chi
with 2N degrees of freedom (Constantinides et al., MRM 1997;38:852-7). With
per-component noise standard deviation sigma and underlying signal amplitude
A (the root-sum-of-squares of the noiseless coil signals):

    p(m) = m^N / (sigma^2 A^(N-1)) exp(-(m^2 + A^2) / (2 sigma^2)) I_(N-1)(A m / sigma^2)

N = 1 is the Rice distribution; A = 0 the central chi distribution.

Modified Bessel functions of integer order: torch provides only orders 0 and
1, so log I_nu is evaluated at a high order with the Debye uniform asymptotic
expansion and brought down by the (stable) downward recurrence of the ratios
I_(k+1)/I_k; order 0 uses torch's exponentially scaled `i0e`/`i1e`.
"""
from __future__ import annotations

import math

import torch

_DEBYE_MIN_ORDER = 30
_SMALL_Z = 1e-30                                                       # below: leading term of the power series


def _debye_log_i(nu: int, z: torch.Tensor) -> torch.Tensor:
    """log I_nu(z) by the Debye uniform asymptotic expansion (accurate for nu >= ~30, all z > 0)."""
    x = z / nu
    s = torch.sqrt(1.0 + x * x)
    t = 1.0 / s
    eta = s + torch.log(x / (1.0 + s))
    t2 = t * t
    u1 = t * (3.0 - 5.0 * t2) / 24.0
    u2 = t2 * (81.0 - 462.0 * t2 + 385.0 * t2 * t2) / 1152.0
    u3 = t * t2 * (30375.0 - 369603.0 * t2 + 765765.0 * t2 ** 2 - 425425.0 * t2 ** 3) / 414720.0
    u4 = t2 * t2 * (4465125.0 - 94121676.0 * t2 + 349922430.0 * t2 ** 2 - 446185740.0 * t2 ** 3
                    + 185910725.0 * t2 ** 4) / 39813120.0
    series = 1.0 + u1 / nu + u2 / nu ** 2 + u3 / nu ** 3 + u4 / nu ** 4
    return nu * eta - 0.5 * math.log(2 * math.pi * nu) - 0.25 * torch.log1p(x * x) + torch.log(series)


def _ratios(nu: int, z: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """log I_M(z) at M = max(nu, 30) + 1 and the ratios R_k = I_(k+1)/I_k for k = nu..M-1 (downward recurrence)."""
    m = max(nu, _DEBYE_MIN_ORDER) + 1
    log_im = _debye_log_i(m, z)
    r = torch.exp(_debye_log_i(m + 1, z) - log_im)                     # R_M
    ratios = []
    for k in range(m, nu, -1):                                         # R_(k-1) = 1 / (2k/z + R_k)
        r = 1.0 / (2.0 * k / z + r)
        ratios.append(r)
    return log_im, ratios[::-1]                                        # ratios[j] = R_(nu + j)


def log_bessel_i(nu: int, z: torch.Tensor) -> torch.Tensor:
    """
    log of the modified Bessel function of the first kind I_nu(z), integer nu >= 0, z > 0.

    Differentiable; float64 recommended. Agrees with `scipy.special.ive` to
    1e-9 (relative and absolute) over z in [1e-4, 1e5] (tested).
    """
    nu = int(nu)
    if nu < 0:
        raise ValueError("nu must be >= 0")
    if nu == 0:
        return torch.log(torch.special.i0e(z)) + z
    small = z < _SMALL_Z                                               # series limit: (z/2)^nu / nu!
    zs = torch.where(small, torch.ones_like(z), z)
    log_im, ratios = _ratios(nu, zs)
    big = log_im - sum(torch.log(r) for r in ratios)
    return torch.where(small, nu * torch.log(z.clamp_min(torch.finfo(z.dtype).tiny) / 2) - math.lgamma(nu + 1), big)


def bessel_ratio(nu: int, z: torch.Tensor) -> torch.Tensor:
    """I_(nu+1)(z) / I_nu(z) for integer nu >= 0, z > 0."""
    nu = int(nu)
    if nu == 0:
        return torch.special.i1e(z) / torch.special.i0e(z)
    small = z < _SMALL_Z                                               # series limit: z / (2 (nu + 1))
    zs = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, z / (2 * (nu + 1)), _ratios(nu, zs)[1][0])


def ncchi_logpdf(m: torch.Tensor, a: torch.Tensor, sigma: float | torch.Tensor, n_coils: int) -> torch.Tensor:
    """
    Log-density of the non-central chi magnitude distribution (2N degrees of freedom).

    Parameters
    ----------
    m : torch.Tensor
        Observed magnitudes (> 0).
    a : torch.Tensor
        Noiseless signal amplitude (>= 0), broadcastable to `m`.
    sigma : float or torch.Tensor
        Noise standard deviation per real component (per coil, after
        prewhitening), broadcastable to `m`.
    n_coils : int
        Number of (prewhitened) coils N; N = 1 gives the Rice distribution.

    Magnitudes are clamped to the smallest positive float: an exact zero has
    density zero (log-density very negative) instead of NaN.
    """
    n = int(n_coils)
    m = torch.as_tensor(m)
    m = m.clamp_min(torch.finfo(m.dtype).tiny)
    m, a = torch.broadcast_tensors(m, torch.as_tensor(a, dtype=m.dtype))
    s2 = torch.as_tensor(sigma, dtype=m.dtype) ** 2
    # central chi at A = 0: 2 m^(2N-1) / ((2 s^2)^N Gamma(N)) exp(-m^2 / 2 s^2)
    central = (math.log(2.0) + (2 * n - 1) * torch.log(m) - n * torch.log(2 * s2) - math.lgamma(n)
               - m * m / (2 * s2))
    tiny = a <= 0
    a_safe = torch.where(tiny, torch.ones_like(a), a)
    z = a_safe * m / s2
    noncentral = (n * torch.log(m) - torch.log(s2) - (n - 1) * torch.log(a_safe)
                  - (m * m + a_safe * a_safe) / (2 * s2) + log_bessel_i(n - 1, z))
    return torch.where(tiny, central, noncentral)


def background_sigma(mag: torch.Tensor, mask: torch.Tensor, n_coils: int) -> float:
    """
    Noise sigma (per real component) from signal-free magnitude voxels.

    Uses the mean of the central chi distribution with 2N degrees of
    freedom: E[m] = sigma sqrt(2) Gamma(N + 1/2) / Gamma(N). For N = 1 this is
    the Rayleigh mean sigma sqrt(pi/2); using that for a root-sum-of-squares
    image of N coils would overestimate sigma by about sqrt(4N/pi).
    """
    n = int(n_coils)
    vals = mag[mask].to(torch.float64)
    mean_factor = math.sqrt(2.0) * math.exp(math.lgamma(n + 0.5) - math.lgamma(n))
    return float(vals.mean() / mean_factor)


def cartesian_noise_sigma(
        ks,
        window: str | None=None,
        window_params=None,
        *,
        window_before_combine: bool,
        crop_phase_oversampling: bool=True,
        combine: str="ci4",
        crop_readout_oversampling: bool=True,
        ) -> float:
    """
    Noise sigma (per real component) of a 'ci4'/'optimal'/'linear' `reconstruct_cartesian` image.

    The combine prewhitens with the noise covariance rescaled to the imaging
    dwell and corrected for the receiver noise bandwidth
    (`imaging_noise_covariance`, default ``noise_bandwidth_correction=True``;
    without the correction the prewhitened noise variance is larger by
    1/relativeReceiverNoiseBandwidth), so before windowing every coil voxel
    has complex noise variance equal to the fraction of acquired k-space
    samples (orthonormal FFT; zero-filled partial-Fourier lines carry no
    noise). A per-coil window ``w`` scales this to
    ``sum_acquired(w^2) / N_grid`` on the grid it is applied on. The
    self-referenced combine then gives non-central chi magnitudes (2 x coils
    degrees of freedom) with ``sigma = sqrt(variance / 2)``.

    For ``combine='linear'`` (SNR units) the output is complex Gaussian with the
    same variance, so the magnitude is Rician (non-central chi with 2 degrees of
    freedom) with this sigma; a window after the combine scales it the same way
    (exactly for spatially constant weights, approximately for the smooth
    weights of fixed maps) and is allowed. In ``'rho'`` units the sigma map is
    this value times ``meta['linear']['sigma_rho']``.

    The sigma assumes the default bandwidth-corrected covariance
    (``noise_bandwidth_correction=True``) and a flat noise level across the grid;
    with ``crop_readout_oversampling=False`` the kept readout margins lie in the
    receiver's anti-aliasing roll-off, where the noise is lower.

    Parameters mirror `reconstruct_cartesian`. For the self-referenced combines
    ('ci4', 'optimal'), a window applied after the combine
    (``window_before_combine=False``) breaks the non-central chi model (it keeps
    the noise-floor mean but shrinks its variance) and is rejected.
    """
    from mritorch.filters import separable_window
    from mritorch.io.header import encoding_info
    if window is not None and not window_before_combine and combine != "linear":
        raise ValueError("a window after the coil combine does not give non-central chi noise; "
                         "use window_before_combine=True")
    data = ks.data
    ny_enc, nx_enc = data.shape[-2], data.shape[-1]
    from mritorch.utils.array import acquired_mask
    nonzero = acquired_mask(data)                                              # (kz, ky, kx)
    ky_acq = nonzero.any(dim=(0, 2))
    kx_acq = nonzero.any(dim=(0, 1))
    if not bool(kx_acq.all()):
        raise NotImplementedError("readout zero-fill (asymmetric echo) is not supported")
    info = encoding_info(ks.header) if ks.header is not None else None
    rx = info.recon_matrix[0] if (info is not None and crop_readout_oversampling) else nx_enc
    ny = ny_enc
    if info is not None and crop_phase_oversampling and info.recon_matrix[1] < ny_enc:
        if not bool(ky_acq.all()):
            raise NotImplementedError("phase-oversampling crop with partial Fourier is not supported")
        ny = info.recon_matrix[1]
        ky_acq = torch.ones(ny, dtype=torch.bool)
    # reconstruct_cartesian mirrors the image about N // 2 (D34), so its k-space (where the window acts) is the
    # raw k-space mirrored about N // 2: mirror the acquired-line mask the same way (matters for partial Fourier)
    from mritorch.utils.array import mirror_about_centre
    ky_acq = mirror_about_centre(ky_acq, dims=(0,))
    w2 = torch.ones(ny, rx, dtype=torch.float64)
    if window is not None:
        params = window_params if window_params is not None else [None, 0.5, 0.5]
        w = separable_window(window, (1, ny, rx), params, dtype=torch.float64)[0]
        w2 = w ** 2
    var = float((w2 * ky_acq[:, None].to(torch.float64)).sum() / (ny * rx))
    return math.sqrt(var / 2.0)
