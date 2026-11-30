"""
Enhanced MR DICOM images (multi-frame, one file per series) and the Siemens tfl B1 map.

Needs the optional ``[dicom]`` extra (pydicom). Each frame becomes one slice of an `Image` with dims
``("slice", "z", "y", "x")`` and its own `Geometry` in `slice_geometry` (patient LPS mm, the DICOM
coordinate system): x is the column index along the first ImageOrientationPatient vector, y the row index
along the second, and the slice normal is their cross product. Frames keep the file order; sort them with
`mritorch.recon.sort_slices`.

Siemens DICOM positions are measured from the landmark origin, while raw data (and so `siemens_to_ismrmrd`
output) is measured from the current table position. They differ by the Siemens private RelTablePosition
(creator 'SIEMENS MR SDS 01', element xx05 inside the private sequence xxFE of the shared functional group;
DICOM = raw + RelTablePosition). ``read_enhanced_mr(..., reference='raw')`` removes it so DICOM images line up
with images reconstructed from the raw data. The tag name comes from the dicm2nii dictionary; its meaning was
verified on a Siemens Vida (XA50) for head-first supine scans only.
"""
from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mritorch.data import Image
from mritorch.geometry import Geometry

ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"


def _dataset(path: str | Path):
    """The single DICOM file at `path`, or the only ``*.dcm`` file in directory `path`."""
    import pydicom
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.dcm"))
        if len(files) != 1:
            raise ValueError(f"expected one Enhanced MR file in {p}, found {len(files)} .dcm files")
        p = files[0]
    return pydicom.dcmread(p)


def _group(ds, frame, keyword: str):
    """Functional-group item `keyword` of a frame, falling back to the shared groups."""
    if keyword in frame:
        return frame[keyword].value[0]
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None
    if shared is not None and keyword in shared:
        return shared[keyword].value[0]
    raise ValueError(f"{keyword} missing from per-frame and shared functional groups")


def _frame_geometry(ds, frame) -> Geometry:
    ipp = np.asarray(_group(ds, frame, "PlanePositionSequence").ImagePositionPatient, dtype=float)
    iop = np.asarray(_group(ds, frame, "PlaneOrientationSequence").ImageOrientationPatient, dtype=float)
    pm = _group(ds, frame, "PixelMeasuresSequence")
    d_row, d_col = (float(v) for v in pm.PixelSpacing)            # spacing between rows, between columns
    thickness = float(pm.SliceThickness)
    row_dir, col_dir = iop[:3], iop[3:]
    n_x, n_y = int(ds.Columns), int(ds.Rows)
    centre = ipp + (n_x // 2) * d_col * row_dir + (n_y // 2) * d_row * col_dir   # index N // 2 (Geometry)
    return Geometry(position=tuple(centre), read_dir=tuple(row_dir), phase_dir=tuple(col_dir),
                    slice_dir=tuple(np.cross(row_dir, col_dir)), fov=(n_x * d_col, n_y * d_row, thickness),
                    matrix=(n_x, n_y, 1))


def _siemens_private(item, creator: str, offset: int):
    """Value of Siemens private element ``(0021, xx<offset>)`` in the xxFE sequence item of `item`, or None."""
    try:
        outer = item.private_block(0x0021, creator)
        if 0xFE not in outer:
            return None
        inner = outer[0xFE].value[0].private_block(0x0021, creator)
        return inner[offset].value if offset in inner else None
    except (KeyError, IndexError):
        return None


def _rel_table_position(ds, strict: bool) -> list[float] | None:
    """Siemens RelTablePosition (mm); checked against every per-frame copy (SIEMENS MR SDI 02, xx59).

    A disagreement raises if `strict` (the value is about to be used), otherwise warns."""
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None
    value = _siemens_private(shared, "SIEMENS MR SDS 01", 0x05) if shared is not None else None
    if value is None:
        return None
    rel = np.atleast_1d(np.asarray(value, dtype=np.float64)).tolist()
    for f, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
        copy = _siemens_private(frame, "SIEMENS MR SDI 02", 0x59)
        if copy is not None and not np.allclose([float(v) for v in copy], rel):
            msg = f"RelTablePosition {rel} differs from frame {f}'s copy {list(copy)}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=3)
            return None
    return rel


def _flip_angle(ds) -> float:
    for source in (ds.get("SharedFunctionalGroupsSequence"), ds.get("PerFrameFunctionalGroupsSequence")):
        if source and "MRTimingAndRelatedParametersSequence" in source[0]:
            fa = source[0].MRTimingAndRelatedParametersSequence[0].get("FlipAngle")
            if fa is not None:
                return float(fa)
    if "FlipAngle" in ds:
        return float(ds.FlipAngle)
    raise ValueError("no FlipAngle in the DICOM header")


def read_enhanced_mr(path: str | Path, reference: str="dicom") -> Image:
    """
    Read an Enhanced MR Image Storage file (or a directory holding exactly one) as an `Image`.

    Parameters
    ----------
    path : str or Path
        The ``.dcm`` file, or its series directory.
    reference : {'dicom', 'raw'}, optional
        'dicom' (default) keeps the file's patient coordinates; 'raw' subtracts the Siemens
        RelTablePosition so positions match the raw data of the same session (error if the tag is
        missing; warns unless the patient position is HFS, the only case verified).

    Returns
    -------
    Image
        ``(slice, z=1, y=rows, x=columns)`` float32, per-frame rescale slope/intercept applied, one
        `Geometry` per frame in `slice_geometry`. `meta` holds ``image_type``, ``flip_angle`` (deg),
        ``series_description``, ``patient_position``, ``source_file``, ``rel_table_position`` (mm or
        None) and ``reference``.
    """
    if reference not in ("dicom", "raw"):
        raise ValueError(f"reference must be 'dicom' or 'raw', got {reference!r}")
    ds = _dataset(path)
    if str(ds.SOPClassUID) != ENHANCED_MR_STORAGE:
        raise ValueError(f"{path}: not an Enhanced MR Image ({ds.SOPClassUID})")
    px = np.asarray(ds.pixel_array, dtype=np.float64)
    n_frames = int(ds.get("NumberOfFrames", 1))
    px = px.reshape(n_frames, int(ds.Rows), int(ds.Columns))
    frames = ds.PerFrameFunctionalGroupsSequence
    geometry: dict[int, Geometry] = {}
    for f, frame in enumerate(frames):
        try:
            t = _group(ds, frame, "PixelValueTransformationSequence")
            px[f] = px[f] * float(t.RescaleSlope) + float(t.RescaleIntercept)
        except (ValueError, AttributeError):
            pass                                                      # no (complete) rescale: stored values
        geometry[f] = _frame_geometry(ds, frame)
    rel = _rel_table_position(ds, strict=reference == "raw")
    patient_position = str(ds.get("PatientPosition", ""))
    if reference == "raw":
        if rel is None:
            raise ValueError(f"{path}: no Siemens RelTablePosition; cannot convert to the raw-data frame")
        if patient_position != "HFS":
            warnings.warn(f"RelTablePosition handling is verified for HFS only (patient position "
                          f"{patient_position!r})", stacklevel=2)
        geometry = {f: replace(g, position=tuple(float(v) for v in np.subtract(g.position, rel)))
                    for f, g in geometry.items()}
    meta: dict[str, Any] = dict(image_type=[str(v) for v in ds.ImageType], flip_angle=_flip_angle(ds),
                                series_description=str(ds.get("SeriesDescription", "")),
                                patient_position=patient_position, source_file=str(Path(ds.filename)),
                                rel_table_position=rel, reference=reference)
    data = torch.from_numpy(px.astype(np.float32))[:, None]           # (slice, z, y, x)
    return Image(data=data, geometry=geometry[0], dims=("slice", "z", "y", "x"), slice_geometry=geometry,
                 meta=meta)


def read_tfl_b1(path: str | Path, reference: str="dicom") -> Image:
    """
    Relative B1+ from a Siemens tfl_b1map flip-angle map: B1 = pixel / (10 * nominal flip angle).

    The scanner stores the measured flip angle in units of 0.1 deg, for the nominal preparation flip angle in
    the header (plan D11). Pixels the scanner set to 0 (no signal) stay 0.

    Parameters
    ----------
    path : str or Path
        Enhanced MR file (or its directory) with ImageType 'FLIP ANGLE MAP'.
    reference : {'dicom', 'raw'}, optional
        Coordinate frame, as in `read_enhanced_mr`.
    """
    im = read_enhanced_mr(path, reference=reference)
    if "FLIP ANGLE MAP" not in im.meta["image_type"]:
        raise ValueError(f"{path}: ImageType {im.meta['image_type']} is not a FLIP ANGLE MAP")
    fa = im.meta["flip_angle"]
    meta = {**im.meta, "units": "ratio", "nominal_flip_angle": fa, "description": "B1+ = pixel / (10 * FA) (D11)"}
    return Image(data=im.data / (10.0 * fa), geometry=im.geometry, dims=im.dims, slice_geometry=im.slice_geometry,
                 meta=meta)
