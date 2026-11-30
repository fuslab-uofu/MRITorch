"""
Image geometry from ISMRMRD headers.

ISMRMRD stores, per acquisition or image, the FOV-center `position` and unit
vectors `read_dir`, `phase_dir`, `slice_dir` in the patient coordinate system
(DICOM LPS, mm). `Geometry` bundles these with the field of view and matrix
size and provides the voxel-index -> patient-mm affine. This replaces the
MATLAB `calc_coords_RAW`/`calc_coords_MPME`/`affine_from_meshgrid` helpers.

Index convention: tensors are stored as ``(..., z, y, x)``. Affines act on
column vectors ``(i_x, i_y, i_z, 1)`` (x fastest), like NIfTI. The FOV
center is placed at index ``N // 2`` along each axis, the `fftshift` origin.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Sequence, Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Geometry:
    """
    Geometry of a 3D image grid in the patient coordinate system (LPS, mm).

    Attributes
    ----------
    position : tuple of 3 float
        Patient-coordinate position (mm) of the FOV center.
    read_dir, phase_dir, slice_dir : tuple of 3 float
        Unit vectors of the x (readout), y (phase) and z (slice) axes.
    fov : tuple of 3 float
        Field of view (x, y, z) in mm. For 2D slices, z is the slice
        thickness.
    matrix : tuple of 3 int
        Matrix size (x, y, z).
    """
    position: tuple[float, float, float]
    read_dir: tuple[float, float, float]
    phase_dir: tuple[float, float, float]
    slice_dir: tuple[float, float, float]
    fov: tuple[float, float, float]
    matrix: tuple[int, int, int]

    @property
    def resolution(self) -> tuple[float, float, float]:
        """Voxel size (x, y, z) in mm."""
        return tuple(f / m for f, m in zip(self.fov, self.matrix))  # type: ignore

    @property
    def affine(self) -> torch.Tensor:
        """4x4 float64 affine mapping ``(i_x, i_y, i_z, 1)`` to LPS mm."""
        R = torch.tensor([self.read_dir, self.phase_dir, self.slice_dir], dtype=torch.float64).T
        A = torch.eye(4, dtype=torch.float64)
        A[:3, :3] = R * torch.tensor(self.resolution, dtype=torch.float64)
        center = torch.tensor([m // 2 for m in self.matrix], dtype=torch.float64)
        A[:3, 3] = torch.tensor(self.position, dtype=torch.float64) - A[:3, :3] @ center
        return A

    def with_matrix(self, matrix: Sequence[int]) -> "Geometry":
        """Same FOV on a different matrix (e.g. after zero-filled interpolation)."""
        return replace(self, matrix=tuple(int(m) for m in matrix))  # type: ignore

    def with_fov(self, fov: Sequence[float], matrix: Optional[Sequence[int]]=None) -> "Geometry":
        """Same center and orientation with a new FOV (e.g. after cropping)."""
        m = self.matrix if matrix is None else tuple(int(v) for v in matrix)
        return replace(self, fov=tuple(float(f) for f in fov), matrix=m)  # type: ignore

    @classmethod
    def from_header(cls, hdr, fov: Sequence[float], matrix: Sequence[int]) -> "Geometry":
        """
        Build from an `ismrmrd.AcquisitionHeader` or `ismrmrd.ImageHeader`.

        Parameters
        ----------
        hdr : ismrmrd.AcquisitionHeader, ismrmrd.ImageHeader, or numpy record
            Any object with `position`, `read_dir`, `phase_dir`, `slice_dir`
            attributes or fields.
        fov : sequence of 3 float
            Field of view (x, y, z) in mm.
        matrix : sequence of 3 int
            Matrix size (x, y, z).
        """
        return cls(
            position=_vec(hdr, "position"), read_dir=_vec(hdr, "read_dir"),
            phase_dir=_vec(hdr, "phase_dir"), slice_dir=_vec(hdr, "slice_dir"),
            fov=tuple(float(f) for f in fov), matrix=tuple(int(m) for m in matrix),  # type: ignore
        )

    @classmethod
    def from_mpme_header(cls, hdr, fov: Sequence[float], matrix: Sequence[int]) -> "Geometry":
        """
        Geometry of `mritorch.recon.reconstruct_mpme` images from an MPME acquisition header.

        `reconstruct_mpme` returns ``(x, N1, N2, ...)`` in the layout of the
        MATLAB ``im_MPME_*.mat`` files; as an `Image` (``..., z, y, x``) the
        axes are x = readout, y = N1 (phase encode), z = N2 (partition). Their
        relation to the acquisition's ``read_dir``/``phase_dir``/``slice_dir``
        is fixed by the radial reconstruction:

        - readout: reversed, centred at index ``Nx // 2``;
        - phase encode: reversed, centred at index ``Ny // 2 - 1``;
        - partition: as acquired, centred at ``Nz // 2``.

        This reproduces MATLAB ``calc_coords_MPME`` (FUSLab_SA) for the
        sagittal slab with A>P phase encoding (slice_dir = +x, phase_dir =
        +y, read_dir = +z in patient coordinates), the only branch that
        function marks as tested (checked against ``geomInfo.AffineDCS`` of
        MID 364, 2026-11-13). Any other direction vectors, including sign
        variants and oblique slabs, follow from the vectors but are not
        validated against MATLAB and warn. MATLAB centres the slice axis at
        ``-dSag``; this uses the header position, so the two differ when the
        slab is offset along the slice normal (warned).

        The Ny//2 - 1 phase centre is folded into ``position``. Resampling the
        grid with `with_matrix`/`with_fov` (e.g. after zero-filled
        interpolation) therefore keeps a one-original-voxel phase shift at the
        new voxel size; rebuild the geometry with this method for a new matrix
        instead.

        Parameters
        ----------
        hdr : ismrmrd.AcquisitionHeader, numpy record or dict
            First imaging acquisition of the MPME scan.
        fov : sequence of 3 float
            Reconstructed FOV (x = readout, y = N1, z = N2) in mm.
        matrix : sequence of 3 int
            Reconstructed matrix (x, y, z).
        """
        p = np.array(_vec(hdr, "position"))
        rd, pd, sd = (np.array(_vec(hdr, n)) for n in ("read_dir", "phase_dir", "slice_dir"))
        dp = float(fov[1]) / int(matrix[1])
        import warnings
        sag_ap = sd[0] > 0.999 and pd[1] > 0.999 and rd[2] > 0.999
        if not sag_ap:
            warnings.warn("MPME geometry for this slab orientation is not validated against MATLAB "
                          "calc_coords_MPME (only sagittal, phase A>P is)", stacklevel=2)
        if abs(float(np.dot(p, sd))) > 1e-3:
            warnings.warn("MPME slab is offset along the slice normal; MATLAB calc_coords_MPME centres this axis "
                          "at -dSag, this geometry at the header position (they differ)", stacklevel=2)
        return cls(
            position=tuple(float(v) for v in p - dp * pd),       # phase axis centred at Ny//2 - 1
            read_dir=tuple(float(v) for v in -rd), phase_dir=tuple(float(v) for v in -pd),
            slice_dir=tuple(float(v) for v in sd),
            fov=tuple(float(f) for f in fov), matrix=tuple(int(m) for m in matrix),  # type: ignore
        )


def _vec(hdr, name: str) -> tuple[float, float, float]:
    if isinstance(hdr, dict):
        v = hdr[name]
    elif isinstance(hdr, np.void):
        v = hdr[name]
    else:
        v = getattr(hdr, name)
    return tuple(float(a) for a in v)  # type: ignore


def voxel_coordinates(geom: Geometry, dtype: torch.dtype=torch.float64) -> torch.Tensor:
    """
    Patient-coordinate (LPS, mm) position of every voxel center.

    Equivalent to the MATLAB `PosPCS` meshgrid.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(z, y, x, 3)``.
    """
    nx, ny, nz = geom.matrix
    iz, iy, ix = torch.meshgrid(
        torch.arange(nz, dtype=torch.float64),
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij")
    idx = torch.stack([ix, iy, iz, torch.ones_like(ix)], dim=-1)
    return (idx @ geom.affine.T)[..., :3].to(dtype)


def lps_to_ras(affine: torch.Tensor) -> torch.Tensor:
    """Convert an LPS affine (ISMRMRD/DICOM) to RAS (NIfTI)."""
    flip = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=affine.dtype))
    return flip @ affine


# Lab device coordinate system (DCS): the Siemens patient coordinate system
# (PCS, LPH+) of a head-first-prone patient, as in MedImgeReslicer
# `calc_coords_RAW` / `getImageVoxelLocationsDCS`. Per patient position, the
# PCS axes that flip sign to give DCS:
_PCS_TO_DCS = {
    "HFP": (1.0, 1.0, 1.0),
    "HFS": (-1.0, -1.0, 1.0),
    "FFP": (-1.0, 1.0, -1.0),
    "FFS": (1.0, -1.0, -1.0),
}


def _dcs_signs(patient_position: str, dtype, device=None) -> torch.Tensor:
    key = patient_position.strip().upper()
    if key not in _PCS_TO_DCS:
        raise ValueError(f"unsupported patient position {patient_position!r}; expected one of {sorted(_PCS_TO_DCS)}")
    return torch.tensor(_PCS_TO_DCS[key], dtype=dtype, device=device)


def pcs_to_dcs(points: torch.Tensor, patient_position: str) -> torch.Tensor:
    """
    Convert patient (PCS, LPH+) coordinates to the lab device coordinates (DCS).

    The lab DCS is the PCS of a head-first-prone (HFP) patient, matching the
    ``PosDCS`` of MedImgeReslicer's `calc_coords_RAW`: HFP is unchanged, HFS
    flips x and y, FFP flips x and z, FFS flips y and z. The map is its own
    inverse, so it also converts DCS back to PCS.

    Parameters
    ----------
    points : torch.Tensor
        Coordinates in mm, shape ``(..., 3)``.
    patient_position : str
        ISMRMRD/DICOM patient position: 'HFP', 'HFS', 'FFP' or 'FFS'.
    """
    return points * _dcs_signs(patient_position, points.dtype, points.device)


def pcs_to_dcs_affine(affine: torch.Tensor, patient_position: str) -> torch.Tensor:
    """Apply `pcs_to_dcs` to a 4x4 voxel-to-PCS affine, giving voxel-to-DCS."""
    flip = torch.diag(torch.cat([_dcs_signs(patient_position, affine.dtype, affine.device),
                                 torch.ones(1, dtype=affine.dtype, device=affine.device)]))
    return flip @ affine


def resample(
        image: torch.Tensor,
        source: Geometry,
        target: Geometry,
        mode: str="bilinear",
        padding_mode: str="zeros",
        fill_value: Optional[float]=None,
        ) -> torch.Tensor:
    """
    Resample an image from one grid onto another.

    Port of MATLAB `coregister_images(..., 'fast_linear')`: no registration is
    estimated, the scanner geometry is trusted. Complex images are resampled
    as real and imaginary parts.

    Parameters
    ----------
    image : torch.Tensor
        Tensor of shape ``(..., z, y, x)`` on the `source` grid.
    source, target : Geometry
        Source and target grids.
    mode : str, optional
        'bilinear' (trilinear in 3D) or 'nearest'. Defaults to 'bilinear'.
    padding_mode : str, optional
        Passed to `torch.nn.functional.grid_sample`. Defaults to 'zeros'.
    fill_value : float, optional
        If given (e.g. NaN), target voxels outside the source FOV (more than
        half a voxel beyond the outer voxel centres, as `fov_intersection_mask`)
        get this value, and those within the FOV but beyond the outer centres
        get the edge value (border padding; `padding_mode` is ignored).
        Defaults to None (`padding_mode` decides). NaN inside the source
        spreads to every target voxel whose interpolation stencil touches
        it (linear mode), e.g. about one voxel around a masked map's edge.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(..., z', y', x')`` on the `target` grid.
    """
    if torch.is_complex(image):
        return torch.complex(
            resample(image.real, source, target, mode, padding_mode, fill_value),
            resample(image.imag, source, target, mode, padding_mode, fill_value))

    lead = image.shape[:-3]
    vol = image.reshape(1, -1, *image.shape[-3:])  # (1, C, z, y, x)

    # target voxel -> source fractional index (x, y, z)
    M = torch.linalg.solve(source.affine, target.affine)
    nx, ny, nz = target.matrix
    iz, iy, ix = torch.meshgrid(
        torch.arange(nz, dtype=torch.float64),
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij")
    idx = torch.stack([ix, iy, iz, torch.ones_like(ix)], dim=-1) @ M.T
    # normalize to [-1, 1] with align_corners=True
    size = torch.tensor(source.matrix, dtype=torch.float64)
    denom = torch.clamp(size - 1, min=1)
    grid = (2 * idx[..., :3] / denom - 1).to(dtype=image.dtype, device=image.device)[None]

    pad = "border" if fill_value is not None else padding_mode
    out = F.grid_sample(vol, grid, mode=mode, padding_mode=pad, align_corners=True)
    out = out.reshape(*lead, nz, ny, nx)

    if fill_value is not None:
        tol = 1e-3
        inside = ((idx[..., :3] >= -0.5 - tol) & (idx[..., :3] <= size - 0.5 + tol)).all(dim=-1)
        return out.masked_fill(~inside.to(out.device), fill_value)

    # grid_sample maps every point onto a singleton axis; keep only target
    # voxels within half a voxel of it (e.g. a 2D slice resampled into 3D)
    singleton = size == 1
    if singleton.any() and padding_mode == "zeros":
        inside = (idx[..., :3].abs() <= 0.5)[..., singleton].all(dim=-1)
        out = out * inside.to(dtype=out.dtype, device=out.device)
    return out


def fov_intersection_mask(image_geom: Geometry, other: Geometry, tol: float=1e-3) -> torch.Tensor:
    """
    Boolean ``(z, y, x)`` mask of `image_geom` voxels inside `other`'s FOV.

    Replaces the MATLAB `PosDCSIntersectMasks` helper.
    """
    coords = voxel_coordinates(image_geom)
    hom = torch.cat([coords, torch.ones_like(coords[..., :1])], dim=-1)
    idx = (hom @ torch.linalg.inv(other.affine).T)[..., :3]
    size = torch.tensor(other.matrix, dtype=torch.float64)
    return ((idx >= -0.5 - tol) & (idx <= size - 0.5 + tol)).all(dim=-1)


def phase_correlation_shift(
        ref: torch.Tensor | np.ndarray,
        img: torch.Tensor | np.ndarray,
        gradient: bool=False,
        upsample: int=50,
        ) -> tuple[tuple[float, float], float]:
    """
    Translation between two 2D images on the same grid by phase correlation, to sub-voxel precision.

    Parameters
    ----------
    ref, img : torch.Tensor or numpy.ndarray
        Real ``(y, x)`` images (e.g. magnitudes) on the same grid.
    gradient : bool, optional
        Correlate gradient-magnitude images (each scaled by its 99th percentile) instead of intensities, which
        makes the estimate insensitive to contrast differences between the two images (plan check 4(b)).
    upsample : int, optional
        Sub-voxel resolution of the refinement (default 50: 0.02 voxel).

    Returns
    -------
    shift : tuple of 2 float
        ``(dy, dx)`` in voxels such that ``ref(r) ~ img(r - shift)``, i.e. `img` moved by `shift` lines up with
        `ref`. Refined to 1/`upsample` voxel by evaluating the correlation surface exactly on a fine grid around
        the integer peak (matrix-multiply DFT; Guizar-Sicairos et al., Opt. Lett. 2008;33:156).
    peak : float
        Height of the (Hann-weighted) phase-correlation peak: 1 for identical images up to an integer shift,
        values near 0 mean no reliable match.
    """
    a = np.asarray(ref.detach().cpu() if isinstance(ref, torch.Tensor) else ref, dtype=np.float64)
    b = np.asarray(img.detach().cpu() if isinstance(img, torch.Tensor) else img, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"need two 2D images of the same shape, got {a.shape} and {b.shape}")
    if gradient:
        def grad(x):
            gy, gx = np.gradient(x / max(float(np.percentile(np.abs(x), 99)), 1e-30))
            return np.hypot(gy, gx)
        a, b = grad(a), grad(b)
    cross = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    cross = cross / np.maximum(np.abs(cross), 1e-30)                  # phase correlation (whitened)
    # Hann low-pass on the whitened spectrum: high frequencies carry the least reliable sub-voxel phase
    # (sampled edges); without it the estimate is biased by up to ~0.1 voxel
    wy, wx = (np.hanning(m + 1)[:-1] for m in cross.shape)
    weight = np.outer(wy, wx)
    cross = cross * np.fft.ifftshift(weight) / weight.mean()          # peak 1 for identical images
    c = np.real(np.fft.ifft2(cross))
    p = np.array(np.unravel_index(int(np.argmax(c)), c.shape), dtype=np.float64)
    n = np.array(c.shape)
    p[p > n / 2] -= n[p > n / 2]                                       # signed integer peak
    # correlation at fine offsets around the peak: c(r) = (1/N) sum_k R(k) exp(+2 pi i k.r / N)
    fine = np.arange(-1.5, 1.5 + 1e-9, 1.0 / upsample)
    ky, kx = (np.fft.fftfreq(m) * m for m in c.shape)
    ey = np.exp(2j * np.pi * np.outer(p[0] + fine, ky) / c.shape[0])   # (fine_y, Ny)
    ex = np.exp(2j * np.pi * np.outer(kx, p[1] + fine) / c.shape[1])   # (Nx, fine_x)
    local = np.real(ey @ cross @ ex) / cross.size
    iy, ix = np.unravel_index(int(np.argmax(local)), local.shape)
    return (float(p[0] + fine[iy]), float(p[1] + fine[ix])), float(local.max())
