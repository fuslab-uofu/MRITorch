"""
Slice-profile EPG T2 mapping for multi-echo spin-echo (CPMG) data.

Stimulated-echo compensation by dictionary matching (Lebel & Wilman, MRM
2010;64:1005-14): echo trains are simulated with the extended phase graph
over a slice profile of excitation/refocusing flip angles and matched over
(T1, B1+, T2). The slice-profile model and dictionary layout follow the MPME
repository's ``mpme/epg_t2_ref.py`` (commit be85c01); the EPG engine is
`mritorch.sim.epg.simulate_events`, which includes T1 recovery (the MPME
simulator only decays Z; identical at T1 = inf).

- `slice_profile`: flip-angle profile of a Hamming-windowed sinc pulse.
- `cpmg_dictionary`: atoms ``(n_t1, n_b1, n_t2, n_echo)``.
- `fit_t2_epg`: least-squares dictionary match (closed-form S0).
- `fit_t2_epg_ml`: non-central chi maximum likelihood around the
  least-squares match (S0 by the EM fixed point per atom).
"""
from __future__ import annotations
import math
from typing import Optional

import torch

from mritorch.mapping.noise import bessel_ratio, ncchi_logpdf


def slice_profile(
        n_partitions: int=51,
        z_lim: float=1.5,
        tbw: float=3.0,
        duration_ms: float=2.56,
        nominal_ex_deg: float=90.0,
        nominal_ref_deg: float=180.0,
        n_time_steps: int=256,
        dtype: torch.dtype=torch.float64,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Excitation/refocusing flip angles (deg) across the slice, and positions (slice thicknesses).

    Small-tip Fourier profile of a Hamming-windowed sinc pulse with
    time-bandwidth product `tbw`, sampled at `n_partitions` positions in
    ``[-z_lim, z_lim]`` and normalised to the nominal angles at the centre
    (copied from MPME ``simulate_slice_profile_flip_angles``). `duration_ms`
    is kept for interface compatibility; the normalised profile depends only
    on `tbw`.
    """
    z = torch.linspace(-float(z_lim), float(z_lim), int(n_partitions), dtype=dtype)
    if n_partitions == 1:
        return (torch.tensor([float(nominal_ex_deg)], dtype=dtype), torch.tensor([float(nominal_ref_deg)], dtype=dtype),
                torch.zeros(1, dtype=dtype))
    t = torch.linspace(-0.5, 0.5, int(n_time_steps), dtype=dtype)
    arg = float(tbw) * t
    sinc = torch.where(arg.abs() < 1e-12, torch.ones_like(arg), torch.sin(math.pi * arg) / (math.pi * arg))
    wf = sinc * (0.54 + 0.46 * torch.cos(2.0 * math.pi * t))
    wf = wf / wf.sum()
    env = (wf[None, :] * torch.cos(torch.outer(2.0 * math.pi * float(tbw) * z, t))).sum(-1).clamp_min(0.0)
    env = env / env[n_partitions // 2].clamp_min(1e-12)
    return float(nominal_ex_deg) * env, float(nominal_ref_deg) * env, z


def _cpmg_echoes(scale: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, esp_ms: float, n_echoes: int,
                 ex_deg: float, ref_deg: float) -> torch.Tensor:
    """|F0| at each echo of a CPMG train (90_x, then 180_y every ESP) for flip-angle scales `scale`."""
    from mritorch.sim.epg import simulate_events
    fa = [ex_deg] + [ref_deg, 0.0] * n_echoes
    ph = [0.0] + [90.0, 0.0] * n_echoes
    sv = [0] + [1, 0] * n_echoes
    fa, ph, sv = fa[:-1], ph[:-1], sv[:-1]
    out = simulate_events(fa, ph, [esp_ms / 2.0] * len(fa), [1] * len(fa), sv, B1=scale, T1=t1, T2=t2)
    return out[..., 0, 0, :]                                           # complex F+_0, (..., n_echo)


def cpmg_dictionary(
        t2: torch.Tensor,
        b1: torch.Tensor,
        t1: torch.Tensor,
        esp_ms: float,
        n_echoes: int,
        n_partitions: int=51,
        z_lim: float=1.5,
        tbw: float=3.0,
        rf_duration_ms: float=2.56,
        chunk: int=200_000,
        device: Optional[str | torch.device]=None,
        ) -> dict[str, torch.Tensor]:
    """
    Slice-averaged CPMG echo amplitudes over (T1, B1+, T2).

    The EPG runs in complex64 (`mritorch.sim.epg`; ~1e-7 accuracy against a
    Bloch isochromat simulation); atoms are returned as float64 on the CPU.
    `device` (e.g. 'cuda') runs the simulation there.

    Returns
    -------
    dict with ``atoms`` ``(n_t1, n_b1, n_t2, n_echoes)`` (float64, unit M0),
    and the grids ``t1``, ``b1``, ``t2``; ``esp_ms``.
    """
    t2 = torch.as_tensor(t2, dtype=torch.float64).reshape(-1)
    b1 = torch.as_tensor(b1, dtype=torch.float64).reshape(-1)
    t1 = torch.as_tensor(t1, dtype=torch.float64).reshape(-1)
    ex, ref, _ = slice_profile(n_partitions, z_lim, tbw, rf_duration_ms)
    prof = ex / 90.0                                                   # flip-angle scale per partition
    # every (t1, b1, t2, partition) combination; B1 and the profile both scale the flip angles
    T1, B1, T2, P = torch.meshgrid(t1, b1, t2, prof, indexing="ij")
    flat = [v.reshape(-1) for v in (T1, B1 * P, T2)]
    sig = torch.empty(flat[0].numel(), n_echoes, dtype=torch.complex128)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    with dev:                                                          # sim.epg allocates on the default device
        for c0 in range(0, flat[0].numel(), chunk):
            sl = slice(c0, c0 + chunk)
            sig[sl] = _cpmg_echoes(flat[1][sl].float().to(dev), flat[0][sl].float().to(dev),
                                   flat[2][sl].float().to(dev), float(esp_ms), int(n_echoes), 90.0,
                                   180.0).to(torch.complex128).cpu()
    sig = sig.reshape(t1.numel(), b1.numel(), t2.numel(), prof.numel(), n_echoes).mean(-2).abs()
    return {"atoms": sig, "t1": t1, "b1": b1, "t2": t2, "esp_ms": torch.tensor(float(esp_ms))}


def _slab(dictionary: dict, t1_index: Optional[torch.Tensor], n_vox: int, device) -> torch.Tensor:
    if t1_index is None:
        if dictionary["atoms"].shape[0] != 1:
            raise ValueError("dictionary has several T1 values; pass t1_index")
        return torch.zeros(n_vox, dtype=torch.long, device=device)
    return torch.as_tensor(t1_index, dtype=torch.long, device=device).reshape(-1)


def fit_t2_epg(
        mag: torch.Tensor,
        dictionary: dict,
        t1_index: Optional[torch.Tensor]=None,
        max_elements: int=100_000_000,
        ) -> dict[str, torch.Tensor]:
    """
    Least-squares dictionary match of echo magnitudes ``(..., n_echo)``.

    For each voxel, among the atoms of its T1 slab (`t1_index`, one per voxel;
    optional for a single-T1 dictionary) the atom maximising the normalised
    inner product is chosen and S0 is its least-squares scale. Voxels are
    grouped by T1 slab and matched with one matrix product per batch; a batch
    holds at most `max_elements` scores (voxels x B1 x T2).

    Returns
    -------
    dict with ``t2``, ``b1``, ``s0`` and the indices ``t2_index``, ``b1_index``.
    """
    lead = mag.shape[:-1]
    y = mag.abs().to(torch.float64).reshape(-1, mag.shape[-1])
    dev = y.device
    atoms = dictionary["atoms"].to(dev)
    n_t1, n_b1, n_t2, n_e = atoms.shape
    norms = torch.linalg.vector_norm(atoms, dim=-1)                                # (T1, B1, T2)
    unit = (atoms / norms[..., None]).reshape(n_t1, n_b1 * n_t2, n_e)
    slab = _slab(dictionary, t1_index, y.shape[0], dev)
    bi = torch.empty(y.shape[0], dtype=torch.long, device=dev)
    ti = torch.empty_like(bi)
    s0 = torch.empty(y.shape[0], dtype=torch.float64, device=dev)
    chunk = max(1, max_elements // (n_b1 * n_t2))
    for k in torch.unique(slab).tolist():
        vox = (slab == k).nonzero()[:, 0]
        for c0 in range(0, len(vox), chunk):
            v = vox[c0:c0 + chunk]
            score = y[v] @ unit[k].T                                               # (V, B1*T2)
            best = score.argmax(-1)
            b, t = best // n_t2, best % n_t2
            bi[v], ti[v] = b, t
            s0[v] = score.gather(1, best[:, None])[:, 0] / norms[k, b, t]
    t2, b1 = dictionary["t2"].to(dev), dictionary["b1"].to(dev)
    return {"t2": t2[ti].reshape(lead), "b1": b1[bi].reshape(lead), "s0": s0.reshape(lead),
            "t2_index": ti.reshape(lead), "b1_index": bi.reshape(lead)}


def _loglik(m, a, s0, s2, n_coils):
    """Sum over echoes of the chi log-density for S0 * atom; shapes broadcast over (V, B, W, E)."""
    return ncchi_logpdf(m, s0[..., None] * a, s2.sqrt(), n_coils).sum(-1)


def _solve_s0(m, a, s2, n_coils, max_iter, rtol):
    """Per-atom ML S0: 1-D Newton, falling back to the EM fixed point when Newton does not increase the likelihood."""
    nu = n_coils - 1
    aa = (a * a).sum(-1)
    s0 = ((a * m).sum(-1) / aa).clamp_min(1e-12)                                   # least-squares start
    ll = _loglik(m, a, s0, s2, n_coils)
    conv = torch.zeros_like(s0, dtype=torch.bool)
    for _ in range(max_iter):
        z = (s0[..., None] * a * m / s2).clamp_min(1e-300)
        r = bessel_ratio(nu, z)
        g = (a * (m * r - s0[..., None] * a)).sum(-1) / s2[..., 0]
        dr = 1.0 - r * r - (2 * nu + 1) * r / z                                     # d/dz I_(nu+1)/I_nu
        h = (a * a * (m * m * dr / s2 - 1.0)).sum(-1) / s2[..., 0]
        newton = torch.where(h < 0, s0 - g / h, s0).clamp_min(1e-12)
        em = ((a * m * r).sum(-1) / aa).clamp_min(1e-12)
        ll_n = _loglik(m, a, newton, s2, n_coils)
        use_newton = torch.isfinite(ll_n) & (ll_n >= ll) & (h < 0)
        cand = torch.where(use_newton, newton, em)
        ll_c = torch.where(use_newton, ll_n, _loglik(m, a, em, s2, n_coils))
        step_ok = torch.isfinite(ll_c) & (ll_c >= ll)
        new = torch.where(step_ok, cand, s0)
        conv = (new - s0).abs() <= rtol * s0.abs()
        s0, ll = new, torch.where(step_ok, ll_c, ll)
        if bool(conv.all()):
            break
    return s0, ll, conv


def _ml_window(y, s2, n_coils, atoms, slab, lo, hi, n_t2, max_iter, rtol):
    """Best (b1, t2) atom by chi likelihood with T2 index in [lo, hi] (per voxel)."""
    v = y.shape[0]
    dev = y.device
    width = int((hi - lo).max().item()) + 1
    offs = torch.arange(width, device=dev)
    raw = lo[:, None] + offs[None, :]
    valid = raw <= hi[:, None]
    tidx = raw.clamp(max=n_t2 - 1)                                                   # (V, W)
    n_b1 = atoms.shape[1]
    a = atoms[slab[:, None, None], torch.arange(n_b1, device=dev)[None, :, None], tidx[:, None, :]]   # (V, B, W, E)
    m = y[:, None, None, :]
    s0, ll, conv = _solve_s0(m, a, s2[:, None, None, None], n_coils, max_iter, rtol)
    ll = torch.where(valid[:, None, :], ll, torch.full_like(ll, -math.inf))
    flat = ll.reshape(v, -1).argmax(-1)
    b, w = flat // width, flat % width
    sel = torch.arange(v, device=dev)
    return b, tidx[sel, w], s0[sel, b, w], ll[sel, b, w], conv[sel, b, w]


def fit_t2_epg_ml(
        mag: torch.Tensor,
        dictionary: dict,
        sigma: float | torch.Tensor,
        n_coils: int,
        t1_index: Optional[torch.Tensor]=None,
        window: float=0.3,
        wide_window: float=1.0,
        init_t2_index: Optional[torch.Tensor]=None,
        max_iter: int=50,
        rtol: float=1e-6,
        max_elements: int=20_000_000,
        ) -> dict[str, torch.Tensor]:
    """
    Non-central chi maximum-likelihood dictionary fit around a least-squares match.

    The window centre is the least-squares match of the floor-corrected
    magnitudes ``sqrt(max(m^2 - 2 N sigma^2, 0))``. Every atom whose T2 lies
    within ``(1 +- window)`` times that T2 (all B1) is re-scored by its maximised log-likelihood; S0 per atom by
    1-D Newton, with an EM fixed-point step ``S0 = sum(a m R) / sum(a^2)``
    (R = I_N / I_(N-1)) whenever Newton would not increase the likelihood. If
    the optimum lies on that window's edge (inside the grid), the search is
    repeated once with ``(1 +- wide_window)``. ``edge_flag`` marks voxels whose
    optimum is still on the window edge or on a dictionary bound.

    Restrict `mag` to the voxels of interest (plan D26: phantom mask); every
    voxel passed is fitted.

    Parameters
    ----------
    sigma : float or torch.Tensor
        Noise sigma per real component (scalar or per voxel).
    n_coils : int
        Coils of the prewhitened root-sum-of-squares.
    init_t2_index : torch.Tensor, optional
        Override of the least-squares T2 index (for tests and diagnostics).
    max_iter, rtol : optional
        S0 iterations and relative S0 tolerance (plan D26: 50, 1e-6).
    max_elements : int, optional
        Working-set size (voxels x B1 x window x echoes) per batch.

    Returns
    -------
    dict with ``t2``, ``b1``, ``s0``, ``loglik``, ``edge_flag``, ``widened``
    (re-searched with the wide window) and ``converged`` (relative S0 change of
    the chosen atom below `rtol`; an S0 that no Newton or EM step can improve
    also counts as converged).
    """
    lead = mag.shape[:-1]
    y = mag.abs().to(torch.float64).reshape(-1, mag.shape[-1]).clamp_min(1e-300)
    n = y.shape[0]
    dev = y.device
    sig = torch.as_tensor(sigma, dtype=torch.float64, device=dev)
    sig = sig.expand(lead).reshape(-1) if sig.ndim else sig.expand(n)
    s2 = sig ** 2
    atoms = dictionary["atoms"].to(dev)
    t2g, b1g = dictionary["t2"].to(dev), dictionary["b1"].to(dev)
    n_t2, n_b1, n_e = t2g.numel(), atoms.shape[1], atoms.shape[-1]
    slab = _slab(dictionary, t1_index, n, dev)
    if init_t2_index is None:
        # window centre: least-squares match on floor-corrected magnitudes sqrt(max(m^2 - 2 N sigma^2, 0)) (the
        # non-central chi second moment is A^2 + 2 N sigma^2); on raw magnitudes, low-SNR short-T2 voxels match
        # the flat noise floor and start at the top of the grid (plan D26)
        corrected = torch.sqrt((y ** 2 - 2 * n_coils * s2[:, None]).clamp_min(0.0))
        init_t2_index = fit_t2_epg(corrected, dictionary, slab if t1_index is not None else None)["t2_index"]
        init_t2_index = init_t2_index.reshape(-1)
    t0 = t2g[torch.as_tensor(init_t2_index, device=dev).reshape(-1)]

    def bounds(frac):
        lo = torch.searchsorted(t2g, t0 * (1 - frac), right=False).clamp(0, n_t2 - 1)
        hi = (torch.searchsorted(t2g, t0 * (1 + frac), right=True) - 1).clamp(0, n_t2 - 1)
        return lo, torch.maximum(hi, lo)

    def run(idx, lo, hi):
        """Fit voxels `idx` with windows [lo, hi]; batches sized by window width."""
        res = [torch.empty(len(idx), dtype=torch.long, device=dev) for _ in range(2)] + \
              [torch.empty(len(idx), dtype=torch.float64, device=dev) for _ in range(2)] + \
              [torch.empty(len(idx), dtype=torch.bool, device=dev)]
        width = int((hi - lo).max().item()) + 1 if len(idx) else 1
        step = max(1, max_elements // (n_b1 * width * n_e))
        for c0 in range(0, len(idx), step):
            j = idx[c0:c0 + step]
            out = _ml_window(y[j], s2[j], n_coils, atoms, slab[j], lo[c0:c0 + step], hi[c0:c0 + step], n_t2,
                             max_iter, rtol)
            for r_, o in zip(res, out):
                r_[c0:c0 + step] = o
        return res

    def on_edge(t, lo, hi):
        return ((t == lo) & (lo > 0)) | ((t == hi) & (hi < n_t2 - 1))

    all_idx = torch.arange(n, device=dev)
    lo1, hi1 = bounds(window)
    b, t, s0, ll, conv = run(all_idx, lo1, hi1)
    widened = on_edge(t, lo1, hi1)
    edge = torch.zeros(n, dtype=torch.bool, device=dev)
    if bool(widened.any()):
        k = widened.nonzero()[:, 0]
        lo2, hi2 = bounds(wide_window)
        b2, t2_, s02, ll2, c2 = run(k, lo2[k], hi2[k])
        b[k], t[k], s0[k], ll[k], conv[k] = b2, t2_, s02, ll2, c2
        edge[k] = on_edge(t2_, lo2[k], hi2[k])
    edge |= (t == 0) | (t == n_t2 - 1)
    res = {"t2": t2g[t], "b1": b1g[b], "s0": s0, "loglik": ll, "edge_flag": edge, "widened": widened,
           "converged": conv}
    return {k: v.reshape(lead) for k, v in res.items()}
