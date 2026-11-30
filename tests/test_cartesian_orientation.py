"""
Cartesian image orientation against the scanner (plan D34): a real Siemens slice reconstructed by
`reconstruct_cartesian` must line up with the scanner's own DICOM image of the same raw data.

The orientation convention cannot be derived from a synthetic phantom (it is fixed by the scanner's k-space
sign convention), so the reference is the scanner's reconstruction. Fixture: tests/data/siemens_pd_body_slice.npz,
built by tests/data/make_siemens_pd_body_fixture.py (se_PD_Body, body coil, one slice; DICOM geometry already in
the raw-data frame, see `mritorch.io.read_enhanced_mr(reference='raw')`).
"""
import unittest
from pathlib import Path

import numpy as np
import torch

from mritorch.data import KSpace
from mritorch.geometry import Geometry, phase_correlation_shift, resample

try:
    import ismrmrd  # noqa: F401
    from mritorch.io import make_header
    from mritorch.recon import reconstruct_cartesian
    HAS_IO = True
except ImportError:                                                   # optional [ismrmrd] extra
    HAS_IO = False

FIXTURE = Path(__file__).parent / "data" / "siemens_pd_body_slice.npz"


def _geometry(d, prefix):
    g = {k: tuple(float(v) for v in d[f"{prefix}_{k}"]) for k in ("position", "read_dir", "phase_dir", "slice_dir",
                                                                    "fov")}
    return Geometry(matrix=tuple(int(v) for v in d[f"{prefix}_matrix"]), **g)


def _ncc(ref, img):
    """Peak normalised circular cross-correlation (orientation comparison; insensitive to small shifts)."""
    a, b = (ref - ref.mean()) / ref.std(), (img - img.mean()) / img.std()
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))).max() / a.size


@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestCartesianOrientationVsScanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = np.load(FIXTURE)
        k = torch.from_numpy(d["kspace"])                                          # (coil, ky, kx)
        header = make_header(encoded_matrix=tuple(int(v) for v in d["encoded_matrix"]),
                             encoded_fov=tuple(float(v) for v in d["encoded_fov"]),
                             recon_matrix=tuple(int(v) for v in d["recon_matrix"]),
                             recon_fov=tuple(float(v) for v in d["recon_fov"]))
        ks = KSpace(data=k.reshape(1, 1, 1, 1, 1, 1, k.shape[0], 1, *k.shape[1:]), header=header,
                    geometry={0: _geometry(d, "raw")})
        im = reconstruct_cartesian(ks, combine="sos")
        cls.image = im.data.abs().reshape(1, *im.data.shape[-2:]).float()           # (z, y, x)
        cls.geometry = im.slice_geometry[0]
        cls.dicom = d["dicom"]
        cls.dicom_geometry = _geometry(d, "dicom")

    def _on_dicom_grid(self, img):
        return resample(img, self.geometry, self.dicom_geometry)[0].numpy()

    def test_matches_scanner_dicom(self):
        ours = self._on_dicom_grid(self.image)
        self.assertGreater(_ncc(self.dicom, ours), 0.95)
        shift, peak = phase_correlation_shift(self.dicom, ours, gradient=True)
        self.assertGreater(peak, 0.3)
        self.assertTrue(np.all(np.abs(shift) < 0.2), f"shift vs scanner DICOM {shift} voxel")

    def test_no_flip_variant_fits_better(self):
        # a 180 degree rotation (both axes reversed) is what a wrong k-space sign convention produces
        base = _ncc(self.dicom, self._on_dicom_grid(self.image))
        for dims in ((-1,), (-2,), (-2, -1)):
            flipped = _ncc(self.dicom, self._on_dicom_grid(self.image.flip(dims)))
            self.assertGreater(base, flipped + 0.02, dims)



@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestUnvalidatedOrientationWarnings(unittest.TestCase):
    """D34: the orientation is validated for 2D head-first-supine data only; other cases warn."""

    def _ks(self, nz=1, patient_position=None):
        import ismrmrd.xsd as x
        header = make_header(encoded_matrix=(16, 8, nz), encoded_fov=(160.0, 80.0, 10.0 * nz))
        if patient_position is not None:
            header.measurementInformation = x.measurementInformationType(patientPosition=patient_position)
        g = torch.Generator().manual_seed(0)
        data = torch.randn(1, 1, 1, 1, 1, 1, 2, nz, 8, 16, dtype=torch.complex64, generator=g)
        geom = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 1.0, 0.0),
                        slice_dir=(0.0, 0.0, 1.0), fov=(160.0, 80.0, 10.0 * nz), matrix=(16, 8, nz))
        return KSpace(data=data, header=header, geometry={0: geom})

    def test_2d_hfs_and_unknown_are_silent(self):
        import warnings
        for pp in (None, "HFS"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                reconstruct_cartesian(self._ks(patient_position=pp), combine="sos")

    def test_3d_and_other_positions_warn(self):
        with self.assertWarnsRegex(UserWarning, "partition"):
            reconstruct_cartesian(self._ks(nz=4), combine="sos")
        with self.assertWarnsRegex(UserWarning, "FFS"):
            reconstruct_cartesian(self._ks(patient_position="FFS"), combine="sos")


if __name__ == "__main__":
    unittest.main()
