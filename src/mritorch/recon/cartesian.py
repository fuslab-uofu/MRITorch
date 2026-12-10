"""
Cartesian reconstruction.

Replaces MATLAB `kspace_to_imspace_cartesian` + `crop_to_size` + k-space
windowing + `zfi_to_size`. Partial-Fourier zero-filling happens when the
k-space is read (`mritorch.io.read_kspace` places lines about the k-space
center).
"""
from __future__ import annotations
from typing import Literal, Optional, Sequence

import torch

from mritorch.data import KSpace, Image, LOOP_DIMS
from mritorch.fft import ifftc, fftc
from mritorch.filters import apply_window
from mritorch.utils.array import acquired_mask, crop_to_size, mirror_about_centre, resize_center
from mritorch.coils import noise_covariance, sos, ci4_combine, optimal_combine, espirit_maps, sense_combine
from mritorch.coils import apply_gauge, espirit_sensitivities, linear_combine, vc_sensitivities
from mritorch.recon.corrections import drift_correction
from mritorch.io.header import encoding_info

Combine = Literal["ci4", "optimal", "sos", "espirit", "linear", "none"]


def reconstruct_cartesian(
        ks: KSpace,
        combine: Combine="ci4",
        t_ave: tuple[int, int]=(0, 1),
        drift_baseline: int=0,
        window: Optional[str]=None,
        window_params: Optional[Sequence[Optional[float]]]=None,
        matrix: Optional[Sequence[int]]=None,
        espirit: Optional[dict]=None,
        crop_phase_oversampling: bool=True,
        window_before_combine: bool=False,
        linear: Optional[dict]=None,
        crop_readout_oversampling: bool=True,
        noise_bandwidth_correction: bool=True,
        ) -> Image:
    """
    Reconstruct fully sampled (or zero-filled) Cartesian k-space.

    Steps: optional drift correction, inverse FFT over (kz, ky, kx), in-plane
    orientation correction (see below), coil combine, crop to the recon matrix (removes readout oversampling; MATLAB
    order), optional k-space window (after the combine by default, as MATLAB
    does), optional zero-filled interpolation. With combine 'none'/'espirit'
    or `window_before_combine` the crop (and window) come before the combine.

    Orientation: with the ISMRMRD/Siemens k-space convention the inverse FFT
    gives an image whose y and x run opposite to the acquisition
    ``phase_dir``/``read_dir`` (a 180 degree in-plane rotation; the readout
    and phase reversal that `Geometry.from_mpme_header` encodes for MPME). The
    image is therefore mirrored about index N // 2 (`mirror_about_centre`)
    along y and x right after the transform, on the full encoded grid
    (identical to a forward FFT, as the MATLAB reconstruction uses), so the
    arrays run along the geometry's directions. Verified against the scanner's own DICOM images
    (tests/test_cartesian_orientation.py) for 2D head-first-supine Siemens
    scans in sagittal, coronal and axial orientation. The slice/partition axis
    is left as is; 3D data and recorded patient positions other than HFS warn
    (not validated).

    Parameters
    ----------
    ks : KSpace
        K-space in `KSPACE_DIMS` layout, from `mritorch.io.read_kspace`.
    combine : {'ci4', 'optimal', 'sos', 'espirit', 'linear', 'none'}, optional
        Coil combination. 'ci4' reproduces `CreateImg4` mode 3 (contrast is
        the echo axis, repetition the dynamic axis); 'optimal' uses each
        image as its own reference; 'espirit' estimates ESPIRiT maps from the
        first contrast/repetition/average of each slice (BART ``ecalib`` options
        of the MPME reconstruction by default, see `espirit`) and combines with
        `sense_combine` (as BART ``pics`` does for fully sampled data); the
        combination acts on the image cropped to the recon matrix; 'none' keeps
        the coil axis. 'linear' combines with fixed sensitivity maps
        (`mritorch.coils.linear_combine`, output linear in the data, complex Gaussian noise; options in `linear`).
        'ci4', 'optimal' and 'linear' need a noise scan. Defaults to 'ci4'.
    t_ave : tuple of int, optional
        Half-open range of repetitions used as the 'ci4' reference and, for 'linear', averaged as the
        reference the maps are estimated from (baseline frames of dynamic data). The default ``(0, 1)`` uses
        the first repetition only.
    drift_baseline : int, optional
        If > 0, apply `drift_correction` over repetitions with this many
        baseline dynamics.
    espirit : dict, optional
        Options for `espirit_maps` (calib_size, kernel_size, threshold, crop, n_maps) and ``reg`` for
        `sense_combine` (default 0). Defaults: 24, 6, 1e-3, 0.8, 1 and 0 (the MPME reconstruction uses
        ``reg = 5e-4``, BART ``pics -r``).
    window : str, optional
        Window name ('tukey', 'hann', 'fermi') applied to the k-space of the
        cropped image.
    window_params : sequence of float or None, optional
        Window parameter for (z, y, x); None skips an axis.
    matrix : sequence of int, optional
        Output matrix (x, y, z) for zero-filled interpolation. Defaults to the
        recon matrix.
    crop_phase_oversampling : bool, optional
        Crop y to the recon matrix (default). False keeps every encoded
        phase-encode line, as MATLAB ``crop_to_size(im, [lBaseResolution,
        lPhaseEncodingLines])`` does; the geometry's y FOV grows accordingly.
    linear : dict, optional
        Options of ``combine='linear'``. The maps are estimated once, from the unwindowed, readout-oversampled
        image of the first set/phase/contrast/average and the mean of repetitions ``t_ave`` of each slice
        (echo 1 for multi-echo data, the baseline frames for dynamic data), then applied to every image:

        - ``units``: ``"rho"`` (default) or ``"snr"`` (see `linear_combine`). `cartesian_noise_sigma` returns the
          ``"snr"``-unit sigma; for ``"rho"`` multiply it by ``meta['linear']['sigma_rho']``.
        - ``estimator``: ``"vc"`` (`vc_sensitivities`, default) or ``"espirit"`` (`espirit_sensitivities`); not used
          when ``maps`` is given.
        - ``maps``: sensitivity maps on the encoded (readout-oversampled) grid, broadcastable to the coil images
          (e.g. ``(coil, z, y, x)``), instead of estimating them.
        - ``gauge``: ``"a"`` (default), ``"b"``, ``"c"`` or None (no rotation), see `apply_gauge`.
        - ``widths_mm``: (phase-removal, product) smoothing widths in mm for ``"vc"`` and gauge ``"a"``; defaults to
          the legacy `vcCombinePH` rule on the encoded (readout-oversampled) grid, `legacy_vc_widths`.
        - ``espirit``: options for `espirit_sensitivities` (crop defaults to 0).
        - ``voxel_size``: (dy, dx) in mm; defaults to the spacing the output geometry gives the encoded grid (recon
          FOV / recon matrix where the encoded grid is at least the recon matrix, i.e. oversampling; recon FOV /
          encoded samples where it is smaller, e.g. phase resolution < 100 %).
        - ``noise_var_scale``: image noise variance relative to the covariance, for the gauge's object mask;
          defaults to the acquired fraction of k-space.

        The combine runs on the readout-oversampled grid before the crop, or after the crop (maps cropped too) with
        `window_before_combine`. ``meta['linear']`` holds ``units``, ``scale`` = ``sqrt(b^H Psi^-1 b)`` and
        ``sigma_rho`` = ``1 / scale`` on the recon grid (before any `matrix` interpolation).
    crop_readout_oversampling : bool, optional
        Crop x to the recon matrix (default). False keeps the readout oversampling; the geometry's x FOV grows.
    noise_bandwidth_correction : bool, optional
        Passed to `imaging_noise_covariance` for 'ci4', 'optimal' and 'linear' (default True). The sigma of
        `mritorch.mapping.noise.cartesian_noise_sigma` assumes True; with False the prewhitened noise variance is
        larger by ``1 / relativeReceiverNoiseBandwidth``.
    window_before_combine : bool, optional
        Apply `window` to each coil image before the combine instead of after
        it (the coil images are then cropped before the combine too, which
        changes the single-echo 'ci4' virtual-coil smoothing kernel). A window after a non-linear combine (ci4/optimal/sos) keeps the
        noise-floor mean but shrinks its variance, so magnitude noise is no
        longer non-central chi; windowing the (linear) coil images first keeps
        it non-central chi with sigma scaled by the window RMS.

    Returns
    -------
    Image
        Image with dims ``LOOP_DIMS + ([coil,] z, y, x)``, per-slice geometry
        and ``meta['scale']`` noting the orthonormal FFT convention.
    """
    if tuple(ks.dims[:len(LOOP_DIMS)]) != LOOP_DIMS:
        raise ValueError("reconstruct_cartesian expects k-space in KSPACE_DIMS layout")
    data = ks.data
    coil_dim = ks.dim("coil")

    if drift_baseline > 0:
        data = drift_correction(
            data, time_dim=ks.dim("repetition"),
            average_dims=(ks.dim("kx"), ks.dim("kz"), coil_dim), n_baseline=drift_baseline)

    _warn_unvalidated_orientation(ks)
    im = mirror_about_centre(ifftc(data, dim=(-3, -2, -1)), dims=(-2, -1))      # scanner orientation (D34)

    if combine in ("ci4", "optimal", "linear") and ks.noise is None:
        raise ValueError(f"combine={combine!r} needs a noise scan (KSpace.noise is None); "
                         "convert with siemens_to_ismrmrd(noise=True) or use combine='sos'")
    if combine not in ("ci4", "optimal", "sos", "espirit", "linear", "none"):
        raise ValueError(f"Unknown combine option {combine!r}")

    # Crop to the recon matrix (x: readout oversampling; y: phase oversampling unless kept; z: slice oversampling).
    # MATLAB combines on the oversampled image and crops afterwards. The single-echo 'ci4' path (virtual-coil
    # combine) smooths in-plane with a kernel tied to the matrix size, so the crop is not interchangeable with it:
    # crop after the combine, except where the coil images are needed (no combine, ESPIRiT, per-coil window).
    info = encoding_info(ks.header) if ks.header is not None else None
    ny_enc, nx_enc = im.shape[-2], im.shape[-1]
    ry, rx = ny_enc, nx_enc

    def _crop(x):
        if info is None:
            return x
        rx_, ry_, rz_ = info.recon_matrix
        ny_out = ry_ if crop_phase_oversampling else ny_enc
        nx_out = rx_ if crop_readout_oversampling else nx_enc
        return crop_to_size(x, (rz_ if x.shape[-3] > 1 else 1, ny_out, nx_out))

    def _window(x):
        params = window_params if window_params is not None else [None, 0.5, 0.5]
        return ifftc(apply_window(fftc(x), window, params))

    if info is not None:
        ry, rx = info.recon_matrix[1], info.recon_matrix[0]
    psi = None
    if combine in ("ci4", "optimal", "linear"):
        psi = imaging_noise_covariance(ks, noise_bandwidth_correction=noise_bandwidth_correction).to(im.device)
    if combine == "linear":
        units, maps = _linear_maps(im, ks, linear, psi, t_ave, info)          # from the unwindowed, uncropped image
    crop_first = combine in ("none", "espirit") or (window is not None and window_before_combine)
    if crop_first:
        im = _crop(im)
        if combine == "linear":
            maps = _crop(maps)
    if window is not None and window_before_combine:
        im = _window(im)

    if combine == "sos":
        im = sos(im, coil_dim=coil_dim).to(im.dtype)
    elif combine == "optimal":
        invcov = torch.linalg.inv(psi)
        im = optimal_combine(im, invcov, coil_dim=coil_dim)
    elif combine == "ci4":
        im = ci4_combine(
            im, psi, coil_dim=coil_dim,
            echo_dim=ks.dim("contrast"), time_dim=ks.dim("repetition"), t_ave=t_ave)
    elif combine == "espirit":
        im = _espirit_combine(im, ks, espirit or {})
    elif combine == "linear":
        lin = linear_combine(im, maps, psi, units=units, coil_dim=coil_dim)
        im = lin.image
        meta_linear = {"units": units, "scale": lin.scale, "sigma_rho": lin.sigma_rho}

    if not crop_first:
        im = _crop(im)
        if combine == "linear":
            meta_linear["scale"] = _crop(meta_linear["scale"])
            meta_linear["sigma_rho"] = _crop(meta_linear["sigma_rho"])
    if window is not None and not window_before_combine:
        im = _window(im)

    if matrix is not None:
        if combine == "linear":
            import warnings
            warnings.warn("reconstruct_cartesian: meta['linear'] scale/sigma_rho stay on the recon grid, not the "
                          "interpolated `matrix` grid", stacklevel=2)
        mx, my, mz = matrix
        k = fftc(im, norm="forward")
        im = ifftc(resize_center(k, (mz, my, mx)), norm="forward")

    out_matrix = (im.shape[-1], im.shape[-2], im.shape[-3])
    # in-plane size after the crop, before any `matrix` interpolation (which keeps the FOV)
    ny_c = min(ny_enc, ry) if (crop_phase_oversampling and info is not None) else ny_enc
    nx_c = min(nx_enc, rx) if (crop_readout_oversampling and info is not None) else nx_enc
    slice_geometry = {}
    for s_, g in ks.geometry.items():
        if info is not None:
            fx, fy = _grid_fov_xy((g.fov[0], g.fov[1]), (rx, ry), (nx_c, ny_c))
            g = g.with_fov((fx, fy, g.fov[2]))
        slice_geometry[s_] = g.with_matrix(out_matrix)
    dims = LOOP_DIMS + (("coil",) if combine == "none" else ()) + ("z", "y", "x")
    return Image(
        data=im, geometry=slice_geometry.get(0), dims=dims, header=ks.header,
        slice_geometry=slice_geometry,
        meta={"fft_norm": "ortho", **({"linear": meta_linear} if combine == "linear" else {})},
    )


def _grid_fov_xy(fov_xy: tuple[float, float], recon_xy: tuple[int, int], n_xy: tuple[int, int]) -> tuple[float, float]:
    """
    In-plane FOV (x, y) of an image grid of `n_xy` samples, given the header's recon FOV and matrix.

    An axis with more samples than the recon matrix (kept oversampling) extends the FOV at the recon spacing; one with
    fewer (e.g. phase resolution < 100 %, not zero-filled) covers the recon FOV at a coarser spacing. The output
    geometry of `reconstruct_cartesian` and the default voxel of ``combine='linear'`` both use this.
    """
    return tuple(f * n / r if n > r else f for f, r, n in zip(fov_xy, recon_xy, n_xy))  # type: ignore


def acquired_fraction(data: torch.Tensor) -> float:
    """Fraction of (kz, ky, kx) samples acquired (non-zero in any loop/coil index): partial-Fourier fill."""
    return float(acquired_mask(data).float().mean())


def _linear_maps(im: torch.Tensor, ks: KSpace, options: Optional[dict], psi: torch.Tensor, t_ave: tuple[int, int],
                 info) -> tuple[str, torch.Tensor]:
    """Units and (gauged) sensitivity maps for ``combine='linear'`` from the unwindowed, uncropped image `im`."""
    opts = dict(options or {})
    units = opts.pop("units", "rho")
    if units not in ("snr", "rho"):
        raise ValueError(f"linear['units'] must be 'snr' or 'rho', got {units!r}")
    supplied = opts.pop("maps", None)
    estimator = opts.pop("estimator", None)
    gauge = opts.pop("gauge", "a")
    widths = opts.pop("widths_mm", None)
    esp = dict(opts.pop("espirit", {}) or {})
    voxel = opts.pop("voxel_size", None)
    nvs = opts.pop("noise_var_scale", None)
    if opts:
        raise ValueError(f"unknown linear options {sorted(opts)}")
    if supplied is not None and estimator is not None:
        raise ValueError("give linear['maps'] or linear['estimator'], not both")
    if supplied is None:
        estimator = "vc" if estimator is None else estimator
        if estimator not in ("vc", "espirit"):
            raise ValueError(f"linear['estimator'] must be 'vc' or 'espirit', got {estimator!r}")
    if voxel is None:
        if info is None:
            raise ValueError("no header: give linear['voxel_size'] = (dy, dx) in mm")
        # the spacing the recon's output geometry assigns to the encoded grid (`_grid_fov_xy`); the encoded FOV /
        # matrix can disagree with it (e.g. y with phase oversampling)
        ny, nx = im.shape[-2], im.shape[-1]
        rx, ry = info.recon_matrix[0], info.recon_matrix[1]
        g0 = next(iter(ks.geometry.values()), None)                 # as the output geometry; else the header
        fov = (g0.fov[0], g0.fov[1]) if g0 is not None else (info.recon_fov[0], info.recon_fov[1])
        fx, fy = _grid_fov_xy(fov, (rx, ry), (nx, ny))
        voxel = (fy / ny, fx / nx)
    if nvs is None:                                     # the reference averages t_ave repetitions
        nvs = acquired_fraction(ks.data) / (t_ave[1] - t_ave[0])
    coil_dim = ks.dim("coil")

    # reference: first set/phase/contrast/average, mean of repetitions t_ave (echo 1 / baseline frames), per slice
    ref = im
    for name in ("set", "phase", "contrast", "average"):
        ref = ref.narrow(ks.dim(name), 0, 1)
    rd = ks.dim("repetition")
    ref = ref.narrow(rd, t_ave[0], t_ave[1] - t_ave[0]).mean(dim=rd, keepdim=True)

    if supplied is not None:
        maps = torch.as_tensor(supplied).to(im.device)
        maps = maps.reshape((1,) * (im.ndim - maps.ndim) + tuple(maps.shape))
        if tuple(maps.shape[-2:]) != tuple(im.shape[-2:]):
            raise ValueError(f"linear['maps'] must be on the encoded grid {tuple(im.shape[-2:])} (y, x), "
                             f"got {tuple(maps.shape[-2:])}")
    elif estimator == "vc":
        maps = vc_sensitivities(ref, widths, voxel, coil_dim=coil_dim)
    else:
        maps, _ = espirit_sensitivities(ref, psi, coil_dim=coil_dim, **esp)
    if gauge is not None:
        maps = apply_gauge(maps, ref, psi, gauge, widths_mm=widths, voxel_size=voxel, noise_var_scale=nvs,
                           coil_dim=coil_dim)
    return units, maps


def relative_noise_bandwidth(header) -> Optional[float]:
    """``acquisitionSystemInformation.relativeReceiverNoiseBandwidth`` of an ISMRMRD header, or None if absent."""
    info = getattr(header, "acquisitionSystemInformation", None) if header is not None else None
    value = getattr(info, "relativeReceiverNoiseBandwidth", None) if info is not None else None
    return float(value) if value else None


def imaging_noise_covariance(ks: KSpace, noise_bandwidth_correction: bool=True) -> torch.Tensor:
    """
    Coil noise covariance per k-space sample of the imaging readout.

    The noise scan's covariance (`noise_covariance`), rescaled from its dwell
    time to the imaging dwell time: thermal noise variance is proportional to
    the bandwidth, ``1 / dwell``. Siemens noise-adjust scans often use another
    dwell (e.g. 5 us vs 1.6-20 us for imaging). Unscaled if either dwell is
    unknown.

    With `noise_bandwidth_correction` (default), the covariance is also divided
    by the header's ``relativeReceiverNoiseBandwidth`` (rRNB): the noise scan
    covers the receiver's whole band including the anti-aliasing roll-off,
    whose mean noise power is rRNB times the passband level, while imaging
    voxels lie in the passband (Gadgetron ``NoiseAdjustGadget`` convention).
    This shrinks prewhitened images by ``sqrt(rRNB)`` (e.g. x0.89 for 0.793)
    relative to the noise sigma of `mritorch.mapping.noise.cartesian_noise_sigma`.
    If the header has no rRNB, a warning is issued and no correction is applied.
    ``noise_bandwidth_correction=False`` gives the dwell-only scaling.
    """
    if ks.noise is None:
        raise ValueError("KSpace has no noise scan")
    cov = noise_covariance(ks.noise)
    if ks.noise_sample_time_us and ks.sample_time_us:
        cov = cov * (float(ks.noise_sample_time_us) / float(ks.sample_time_us))
    if noise_bandwidth_correction:
        rrnb = relative_noise_bandwidth(ks.header)
        if rrnb is None:
            import warnings
            warnings.warn("imaging_noise_covariance: header has no relativeReceiverNoiseBandwidth; no noise-bandwidth "
                          "correction applied", stacklevel=2)
        else:
            cov = cov / rrnb
    return cov


def sort_slices(image: Image) -> Image:
    """
    Order the 'slice' axis by position along the slice normal (ascending).

    Siemens stores interleaved multi-slice data in acquisition order. Uses
    ``position . slice_dir`` of each slice's geometry; the permutation (new
    index -> original slice index) is stored in ``meta['slice_order']``.
    Assumes `slice_geometry` keys 0..n-1 match the slice axis (as returned by
    `reconstruct_cartesian`); other per-slice metadata is not permuted.
    """
    import numpy as np
    sd = image.dim("slice")
    n = image.data.shape[sd]
    proj = [float(np.dot(image.slice_geometry[i].position, image.slice_geometry[i].slice_dir)) for i in range(n)]
    order = [int(i) for i in np.argsort(proj, kind="stable")]
    data = image.data.index_select(sd, torch.tensor(order, device=image.data.device))
    geometry = {new: image.slice_geometry[old] for new, old in enumerate(order)}
    meta = {**image.meta, "slice_order": order}
    return Image(data=data, geometry=geometry.get(0), dims=image.dims, header=image.header,
                 slice_geometry=geometry, meta=meta)


def _warn_unvalidated_orientation(ks: KSpace) -> None:
    """The image orientation (D34) is validated for 2D head-first-supine data only."""
    import warnings
    if ks.data.shape[ks.dim("kz")] > 1:
        warnings.warn("reconstruct_cartesian: 3D data; the orientation of the partition axis has not been validated "
                      "against scanner images", stacklevel=3)
    info = getattr(ks.header, "measurementInformation", None) if ks.header is not None else None
    pp = getattr(info, "patientPosition", None) if info is not None else None
    if pp is not None:
        pp = pp.name if hasattr(pp, "name") else str(pp)
        if pp != "HFS":
            warnings.warn(f"reconstruct_cartesian: patient position {pp}; the image orientation is validated for HFS "
                          "only", stacklevel=3)


def _espirit_combine(im: torch.Tensor, ks: KSpace, options: dict) -> torch.Tensor:
    """ESPIRiT maps from the first set/phase/contrast/repetition/average of each slice; SENSE combine of everything.

    `im` has the dims of `ks` (slice, set, phase, contrast, repetition, average, coil, z, y, x); the coil axis is
    removed, as for the other combine modes.
    """
    opts = dict(calib_size=24, kernel_size=6, threshold=1e-3, crop=0.8, n_maps=1)
    reg = float(options.get("reg", 0.0))
    opts.update({k: v for k, v in options.items() if k != "reg"})
    slice_dim = ks.dims.index("slice")
    out = []
    for sl in range(im.shape[slice_dim]):
        sub = im.select(slice_dim, sl)                    # (set, phase, contrast, repetition, average, coil, z, y, x)
        n_loop = sub.ndim - 4
        ref = sub[(0,) * n_loop]                          # (coil, z, y, x)
        k_ref = fftc(ref, dim=(-3, -2, -1), norm="ortho")
        maps, _ = espirit_maps(k_ref, **opts)             # (n_maps, coil, z, y, x)
        m = maps[0].reshape((1,) * n_loop + tuple(maps.shape[1:]))
        out.append(sense_combine(sub, m, coil_dim=n_loop, reg=reg))
    return torch.stack(out, dim=slice_dim)
