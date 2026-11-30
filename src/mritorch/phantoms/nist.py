"""
NIST/ISMRM system phantom (CaliberMRI model 106): vial geometry, ROI placement and reference values.

The vial layout, `find_phantom_center`, `extract_geometric_nist_rois`, `sphere_values` and
`sphere_regression_metrics` are adapted from the MPME repository, ``src/mpme/nist_geometry.py`` (commit be85c01): the layout is converted from pixels of
1.6 mm to mm, ROIs accept an in-plane rotation, mirror and pixel size, `sphere_values` no longer drops
non-positive values unless asked, and the regression metrics raise instead of returning zeros for fewer than
two vials. New here:

- `fit_vial_pattern`: centre, in-plane rotation and mirror of the 14-vial pattern on a slice, by
  correlating the image's gradient magnitude with rings at the vial walls (contrast-independent).
- `rank_agreement`, `classify_plate`: vial labelling check and T1/T2 plate identification against the
  reference values.
- `sphere_rois`, `fit_sphere_centre`: ROIs on any grid from centres in patient mm; 3D refinement of a sphere
  centre and radius (for the susceptibility dipole fit).

Requires scipy (``[phantom]`` extra).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.ndimage as ndi
import torch

from mritorch.geometry import Geometry, voxel_coordinates
from mritorch.phantoms.nist_calibration import (DRIFTED_VIALS, MNCL2_3T, NICL2_3T, PHANTOM_SERIAL,  # noqa: F401
                                                TEMPERATURES_C, reference_values)

SPEC_PIXEL_MM = 1.6                    # pixel size of the MPME repository's layout (1.6 mm coronal reconstructions)
SPHERE_ROI_RADIUS_MM = 2.8 * SPEC_PIXEL_MM   # ~4.5 mm: avoids the acrylic wall and partial voluming

# (angle_deg, radius_mm) of vials 1-14 about the plate centre, ordered by decreasing reference value;
# angle measured from +column towards +row of the MPME repository's images. Vials 1-8 outer ring, 9-14 inner.
SPHERE_POLAR_SPECS_MM: List[Tuple[float, float]] = [(a, r * SPEC_PIXEL_MM) for a, r in [
    (310.3, 38.7), (357.9, 41.1), (32.2, 42.8), (75.1, 43.0), (122.4, 42.2), (167.8, 40.2), (205.6, 38.5),
    (255.1, 37.5),
    (287.6, 13.4), (355.0, 15.1), (46.8, 17.4), (95.3, 17.3), (148.5, 15.3), (211.3, 13.3),
]]


def find_phantom_center(mask: np.ndarray) -> Tuple[float, float]:
    """Centre of mass (row, col) of a 2D phantom mask."""
    cy, cx = ndi.center_of_mass(np.asarray(mask, dtype=float))
    return float(cy), float(cx)


def vial_centres_px(
        center: Tuple[float, float],
        angle_deg: float=0.0,
        mirror: bool=False,
        pixel_mm: Tuple[float, float]=(SPEC_PIXEL_MM, SPEC_PIXEL_MM),
        scale: float=1.0,
        ) -> np.ndarray:
    """
    Pixel centres (row, col) of vials 1-14.

    The layout is mirrored first (row axis, i.e. angle -> -angle), then rotated by `angle_deg` (from +col towards
    +row) and scaled by `scale`, about `center`. `pixel_mm` = (row, col) pixel size.
    """
    out = np.empty((len(SPHERE_POLAR_SPECS_MM), 2))
    for i, (a, r) in enumerate(SPHERE_POLAR_SPECS_MM):
        phi = math.radians((-a if mirror else a) + angle_deg)
        out[i] = (center[0] + scale * r * math.sin(phi) / pixel_mm[0],
                  center[1] + scale * r * math.cos(phi) / pixel_mm[1])
    return out


def extract_geometric_nist_rois(
        center: Tuple[float, float],
        shape: Tuple[int, int]=(160, 160),
        radius_mm: float=SPHERE_ROI_RADIUS_MM,
        angle_deg: float=0.0,
        mirror: bool=False,
        pixel_mm: Tuple[float, float]=(SPEC_PIXEL_MM, SPEC_PIXEL_MM),
        scale: float=1.0,
        ) -> List[np.ndarray]:
    """14 boolean 2D masks (vials 1-14): discs of `radius_mm` about `vial_centres_px`."""
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return [((yy - y) * pixel_mm[0]) ** 2 + ((xx - x) * pixel_mm[1]) ** 2 <= radius_mm ** 2
            for y, x in vial_centres_px(center, angle_deg, mirror, pixel_mm, scale)]


def sphere_values(data_map: np.ndarray, rois: Sequence[np.ndarray], positive: bool=False) -> List[np.ndarray]:
    """Finite values of `data_map` in each ROI (and only values > 0 if `positive`)."""
    data_map = np.asarray(data_map)
    out = []
    for roi in rois:
        v = data_map[np.asarray(roi, dtype=bool)]
        keep = np.isfinite(v) & (v > 0) if positive else np.isfinite(v)
        out.append(v[keep])
    return out


def sphere_regression_metrics(
        est_medians: Sequence[float],
        ref_medians: Sequence[float],
        min_ref: float=0.0,
        max_ref: float=5000.0,
        ) -> Dict[str, Any]:
    """Linear fit est = slope * ref + intercept, R^2 and median |relative error| (%) over the valid vials."""
    x, y = np.asarray(ref_medians, dtype=float), np.asarray(est_medians, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x > min_ref) & (x <= max_ref) & (y > 0)
    if valid.sum() < 2:
        raise ValueError(f"need at least 2 valid vials, got {int(valid.sum())}")
    x, y = x[valid], y[valid]
    slope, intercept = np.polyfit(x, y, 1)
    corr = np.corrcoef(x, y)[0, 1]
    return {"R2": float(corr ** 2) if np.isfinite(corr) else 0.0, "slope": float(slope),
            "intercept": float(intercept), "median_pct_err": float(np.median(np.abs(y - x) / x * 100.0)),
            "n_vials": int(valid.sum())}


@dataclass(frozen=True)
class VialFit:
    """One candidate placement of the vial pattern (see `fit_vial_pattern`)."""
    centre: Tuple[float, float]          # (row, col) pixel
    angle_deg: float
    mirror: bool
    scale: float
    ring_radius_mm: float
    score: float


def _gradient_magnitude(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float64)
    gy, gx = np.gradient(img / max(float(np.percentile(np.abs(img), 99)), 1e-30))
    return np.hypot(gy, gx)


def _ring_kernel_f(shape, pixel_mm, ring_mm, sigma_mm):
    """FFT of one Gaussian ring of radius `ring_mm` centred at pixel (0, 0) (wrapped)."""
    H, W = shape
    ky = torch.arange(H, dtype=torch.float64)
    kx = torch.arange(W, dtype=torch.float64)
    ky = torch.where(ky > H // 2, ky - H, ky)[:, None] * pixel_mm[0]
    kx = torch.where(kx > W // 2, kx - W, kx)[None, :] * pixel_mm[1]
    return torch.fft.fft2(torch.exp(-0.5 * ((torch.sqrt(ky ** 2 + kx ** 2) - ring_mm) / sigma_mm) ** 2))


def _splat(shape, centres):
    """(B, H, W) bilinear deltas at sub-pixel centres (B, n, 2)."""
    B, n, _ = centres.shape
    H, W = shape
    D = torch.zeros(B, H * W, dtype=torch.float64)
    y0, x0 = centres[..., 0].floor(), centres[..., 1].floor()
    fy, fx = centres[..., 0] - y0, centres[..., 1] - x0
    for dy, dx, w in ((0, 0, (1 - fy) * (1 - fx)), (1, 0, fy * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 1, fy * fx)):
        idx = ((y0.long() + dy) % H) * W + (x0.long() + dx) % W
        D.scatter_add_(1, idx, w)
    return D.reshape(B, H, W)


def _correlate(G_f, T_f, search_px):
    """Best shift (row, col) within +-search_px and its normalised correlation, per template (given its FFT)."""
    H, W = T_f.shape[-2:]
    c = torch.fft.ifft2(G_f * torch.conj(T_f)).real                  # c[k] = sum_p G(p + k) T(p)
    c = c / (T_f.flatten(1).abs().norm(dim=1) / math.sqrt(H * W))[:, None, None]   # Parseval: ||T||
    ky = torch.arange(H)
    kx = torch.arange(W)
    ky = torch.where(ky > H // 2, ky - H, ky)
    kx = torch.where(kx > W // 2, kx - W, kx)
    ok = (ky.abs() <= search_px)[:, None] & (kx.abs() <= search_px)[None, :]
    c = torch.where(ok, c, torch.tensor(-math.inf, dtype=c.dtype))
    flat = c.flatten(1).argmax(1)
    iy, ix = flat // W, flat % W

    def sub(cm, c0, cp):                                             # parabolic sub-pixel peak
        den = cm - 2 * c0 + cp                                       # neighbour outside the window: no step
        ok = (den < 0) & torch.isfinite(cm) & torch.isfinite(cp)
        return torch.where(ok, 0.5 * (cm - cp) / torch.where(ok, den, -1.0), torch.zeros_like(den)).clamp(-0.5, 0.5)

    b = torch.arange(c.shape[0])
    c0 = c[b, iy, ix]
    dy = sub(c[b, (iy - 1) % H, ix], c0, c[b, (iy + 1) % H, ix])
    dx = sub(c[b, iy, (ix - 1) % W], c0, c[b, iy, (ix + 1) % W])
    return ky[iy].double() + dy, kx[ix].double() + dx, c0


def fit_vial_pattern(
        image: np.ndarray,
        mask: np.ndarray,
        pixel_mm: Tuple[float, float],
        ring_radii_mm: Sequence[float]=tuple(range(6, 15)),
        scales: Sequence[float]=(0.95, 1.0, 1.05),
        angle_step: float=1.0,
        search_px: int=12,
        n_candidates: int=4,
        min_separation_deg: float=10.0,
        ) -> List[VialFit]:
    """
    Fit the 14-vial pattern to a 2D slice: centre, in-plane rotation, mirror, scale and vial wall radius.

    The image's gradient magnitude inside `mask` (the plate interior, excluding its outer edge) is correlated
    with Gaussian rings at the vial walls, so the fit does not depend on the vial contrast. Every angle
    (`angle_step`), mirror, scale and ring radius is tried, the centre by FFT cross-correlation within
    `search_px` of the mask centroid; the best angles are refined to `angle_step` / 10.

    Returns
    -------
    list of VialFit
        Up to `n_candidates` distinct placements (local maxima over angle per mirror, at least
        `min_separation_deg` apart), best first. Nearly equal scores mean the geometry alone is ambiguous;
        decide with the vial values (`rank_agreement`).
    """
    G = _gradient_magnitude(image) * np.asarray(mask, dtype=bool)
    G = torch.from_numpy(G / max(np.linalg.norm(G), 1e-30))
    G_f = torch.fft.fft2(G)
    c0 = find_phantom_center(mask)
    sigma = 0.8 * float(np.mean(pixel_mm))
    angles = np.arange(0.0, 360.0, angle_step)

    kernels = {}

    def evaluate(params):
        """params: list of (angle, mirror, scale, ring) -> list of VialFit."""
        out = []
        for i in range(0, len(params), 256):
            chunk = params[i:i + 256]
            cen = torch.from_numpy(np.stack([vial_centres_px(c0, a, m, pixel_mm, s) for a, m, s, _ in chunk]))
            for r in {p[3] for p in chunk}:
                if r not in kernels:
                    kernels[r] = _ring_kernel_f(G.shape, pixel_mm, r, sigma)
            K = torch.stack([kernels[p[3]] for p in chunk])
            T_f = K * torch.fft.fft2(_splat(G.shape, cen))
            dy, dx, sc = _correlate(G_f, T_f, search_px)
            out += [VialFit((c0[0] + float(dy[j]), c0[1] + float(dx[j])), float(a % 360), bool(m), float(s),
                            float(r), float(sc[j])) for j, (a, m, s, r) in enumerate(chunk)]
        return out

    coarse = evaluate([(a, m, s, r) for m in (False, True) for s in scales for r in ring_radii_mm for a in angles])
    best = {}                                                        # (mirror, angle) -> best over scale, radius
    for f in coarse:
        k = (f.mirror, f.angle_deg)
        if k not in best or f.score > best[k].score:
            best[k] = f
    peaks = []
    for m in (False, True):
        s = np.array([best[(m, float(a % 360))].score for a in angles])
        w = max(1, int(round(min_separation_deg / angle_step)))
        for i in range(len(angles)):
            nb = s[[(i + k) % len(angles) for k in range(-w, w + 1)]]
            if s[i] == nb.max():
                peaks.append(best[(m, float(angles[i] % 360))])
    peaks.sort(key=lambda f: f.score, reverse=True)
    out = []
    for p in peaks:
        if any(p.mirror == q.mirror and abs((p.angle_deg - q.angle_deg + 180) % 360 - 180) < min_separation_deg
               for q in out):
            continue
        fine = np.arange(-angle_step, angle_step + 1e-9, angle_step / 10)
        refined = evaluate([(p.angle_deg + d, p.mirror, s, r) for d in fine
                            for s in np.linspace(p.scale - 0.02, p.scale + 0.02, 5)
                            for r in (p.ring_radius_mm - 0.5, p.ring_radius_mm, p.ring_radius_mm + 0.5)])
        out.append(max(refined, key=lambda f: f.score))
        if len(out) == n_candidates:
            break
    return sorted(out, key=lambda f: f.score, reverse=True)


def vial_centres_mm(fit: VialFit, geometry: Geometry) -> torch.Tensor:
    """Patient-coordinate (mm) centres ``(14, 3)`` of a `fit_vial_pattern` result on the 2D slice `geometry`."""
    res = geometry.resolution
    px = vial_centres_px(fit.centre, fit.angle_deg, fit.mirror, (res[1], res[0]), fit.scale)
    idx = torch.tensor(np.c_[px[:, 1], px[:, 0], np.zeros(len(px)), np.ones(len(px))], dtype=torch.float64)
    return (idx @ geometry.affine.T)[:, :3]


def rank_agreement(values: Sequence[float], reference: Sequence[float]) -> float:
    """Spearman rank correlation of vial values with the reference values (finite pairs only)."""
    from scipy.stats import spearmanr
    v, r = np.asarray(values, dtype=float), np.asarray(reference, dtype=float)
    ok = np.isfinite(v) & np.isfinite(r)
    return float(spearmanr(v[ok], r[ok]).statistic)


def classify_plate(
        t1_ms: Sequence[float],
        t2_ms: Sequence[float],
        temperature_c: float=20.0,
        min_ref_t1_ms: float=100.0,
        max_log_error: float=0.5,
        ) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Which plate ('T1' = NiCl2, 'T2' = MnCl2) measured vial T1/T2 medians (vials 1-14) belong to.

    Error per plate = median |log(measured / reference)| over the T1 and T2 values of the vials with reference
    T1 >= `min_ref_t1_ms` (short-T1 vials are poorly resolved by typical inversion times) and not drifted.
    Returns (plate or None if the best error exceeds `max_log_error`, {plate: error}).
    """
    t1, t2 = np.asarray(t1_ms, dtype=float), np.asarray(t2_ms, dtype=float)
    err = {}
    for plate in ("T1", "T2"):
        r1, r2 = np.array(reference_values(plate, "T1", temperature_c)), np.array(reference_values(plate, "T2",
                                                                                                    temperature_c))
        use = r1 >= min_ref_t1_ms
        for v in DRIFTED_VIALS.get(plate, ()):
            use[v - 1] = False
        e = np.concatenate([np.log(t1[use] / r1[use]), np.log(t2[use] / r2[use])])
        e = np.abs(e[np.isfinite(e)])
        err[plate] = float(np.median(e)) if e.size else math.inf
    plate = min(err, key=err.get)
    return (plate if err[plate] <= max_log_error else None), err


def sphere_rois(geometry: Geometry, centres_mm: torch.Tensor, radius_mm: float) -> torch.Tensor:
    """
    Boolean masks ``(n, z, y, x)`` of the voxels of `geometry` within `radius_mm` (3D distance) of each centre
    (patient mm, ``(n, 3)``). On a 2D slice this is the sphere's cross-section, so a slice off a centre gets a
    smaller disc.
    """
    pos = voxel_coordinates(geometry)
    c = torch.as_tensor(centres_mm, dtype=torch.float64).reshape(-1, 3)
    return torch.stack([(pos - ci).norm(dim=-1) <= radius_mm for ci in c])


def fit_sphere_centre(
        image: torch.Tensor,
        positions: torch.Tensor,
        centre: torch.Tensor,
        radius: float,
        search_mm: float=4.0,
        radius_range: Tuple[float, float]=(0.8, 1.2),
        ) -> Tuple[torch.Tensor, float, float]:
    """
    Refine a sphere's centre and radius in a 3D image: maximise the normalised correlation of the image's
    gradient magnitude with a Gaussian shell at the sphere surface (contrast-independent).

    Coarse grid (1 mm, radius steps of 5 %) within `search_mm` of `centre` and `radius_range` of `radius`, then a
    fine grid (0.25 mm, 0.1 mm). `positions` = patient mm of every voxel, ``(z, y, x, 3)``.

    Returns (centre (3,), radius, score).
    """
    img = image.to(torch.float64)
    pos = positions.to(torch.float64)
    c0 = torch.as_tensor(centre, dtype=torch.float64)
    steps = [float((pos[1, 0, 0] - pos[0, 0, 0]).norm()), float((pos[0, 1, 0] - pos[0, 0, 0]).norm()),
             float((pos[0, 0, 1] - pos[0, 0, 0]).norm())]                      # (z, y, x) voxel size, mm
    g = torch.stack(torch.gradient(img, spacing=steps), 0).norm(dim=0)          # per mm (anisotropic voxels)
    sigma = 0.6 * min(steps)
    box = (pos - c0).norm(dim=-1) <= radius * radius_range[1] * 1.5 + search_mm
    p, gb = pos[box], g[box]
    gb = gb / gb.norm()

    def search(cen, offsets, radii):
        best = (-math.inf, cen, radii[0])
        for r in radii:
            for i in range(0, len(offsets), 256):
                c = cen + offsets[i:i + 256]                                     # (k, 3)
                d = (p[None] - c[:, None]).norm(dim=-1)                          # (k, n)
                t = torch.exp(-0.5 * ((d - r) / sigma) ** 2)
                s = (t @ gb) / t.norm(dim=1)
                j = int(s.argmax())
                if s[j] > best[0]:
                    best = (float(s[j]), c[j], float(r))
        return best

    def grid(half, step):
        a = torch.arange(-half, half + 1e-9, step, dtype=torch.float64)
        return torch.cartesian_prod(a, a, a)

    s, c, r = search(c0, grid(search_mm, 1.0),
                     radius * np.arange(radius_range[0], radius_range[1] + 1e-9, 0.05))
    s, c, r = search(c, grid(1.0, 0.25), np.arange(r - 0.5, r + 0.5 + 1e-9, 0.1))
    return c, r, s
