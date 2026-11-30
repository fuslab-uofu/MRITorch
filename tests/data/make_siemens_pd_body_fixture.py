"""
Build tests/data/siemens_pd_body_slice.npz: one slice of a real Siemens Cartesian scan and the scanner's own
DICOM image of it, for the image-orientation regression test (test_cartesian_orientation.py).

Source (2026-11-13 NIST phantom session, MAGNETOM Vida XA50, HFS): se_PD_Body, raw MID 402 (body coil, 2
channels) converted with siemens_to_ismrmrd, and DICOM series s000036 (Enhanced MR). Slice at patient y = 15.2
mm. The DICOM geometry is stored in the raw-data frame (read_enhanced_mr(reference='raw')). Not run by the tests;
kept for provenance:  python make_siemens_pd_body_fixture.py <session dir>  (expects
<session>/Analysis/Python_Recon/MID00402.h5 and <session>/DicomData/s000036 */*.dcm).
"""
import glob
import sys
from pathlib import Path

import numpy as np

from mritorch.io import encoding_info, read_enhanced_mr, read_kspace

Y_MM = 15.2


def geometry_fields(prefix, g):
    return {f"{prefix}_{k}": np.asarray(getattr(g, k), dtype=np.float64)
            for k in ("position", "read_dir", "phase_dir", "slice_dir", "fov", "matrix")}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    session = Path(sys.argv[1])
    ks = read_kspace(session / "Analysis/Python_Recon/MID00402.h5")
    s = next(i for i, g in ks.geometry.items() if abs(g.position[1] - Y_MM) < 0.1)
    k = ks.data[s].reshape(ks.data.shape[ks.dim("coil")], *ks.data.shape[-2:])        # (coil, ky, kx)
    info = encoding_info(ks.header)
    (dcm_file,) = glob.glob(str(session / "DicomData/s000036 */*.dcm"))
    dcm = read_enhanced_mr(dcm_file, reference="raw")
    f = next(i for i, g in dcm.slice_geometry.items() if abs(g.position[1] - Y_MM) < 0.1)
    np.savez_compressed(
        Path(__file__).with_name("siemens_pd_body_slice.npz"),
        kspace=k.numpy().astype(np.complex64),
        encoded_matrix=np.asarray(info.encoded_matrix), encoded_fov=np.asarray(info.encoded_fov),
        recon_matrix=np.asarray(info.recon_matrix), recon_fov=np.asarray(info.recon_fov),
        dicom=dcm.data[f, 0].numpy().astype(np.float32),
        **geometry_fields("raw", ks.geometry[s]), **geometry_fields("dicom", dcm.slice_geometry[f]),
    )


if __name__ == "__main__":
    main()
