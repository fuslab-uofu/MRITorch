import unittest
import numpy as np

import torch

from mritorch.geometry import Geometry, voxel_coordinates, resample, fov_intersection_mask, lps_to_ras


def _geom(position=(10.0, -5.0, 3.0), matrix=(8, 6, 4), fov=(80.0, 60.0, 20.0)):
    return Geometry(position=position, read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 1.0, 0.0),
                    slice_dir=(0.0, 0.0, 1.0), fov=fov, matrix=matrix)


class TestGeometry(unittest.TestCase):
    def test_center_voxel_at_position(self):
        g = _geom()
        center = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64)
        self.assertTrue(torch.allclose((g.affine @ center)[:3], torch.tensor(g.position, dtype=torch.float64)))

    def test_resolution_and_coords(self):
        g = _geom()
        self.assertEqual(g.resolution, (10.0, 10.0, 5.0))
        c = voxel_coordinates(g)
        self.assertEqual(c.shape, (4, 6, 8, 3))
        self.assertTrue(torch.allclose(c[0, 0, 1] - c[0, 0, 0], torch.tensor([10.0, 0, 0], dtype=torch.float64)))
        self.assertTrue(torch.allclose(c[1, 0, 0] - c[0, 0, 0], torch.tensor([0, 0, 5.0], dtype=torch.float64)))

    def test_oblique_axes(self):
        s = 2 ** -0.5
        g = Geometry(position=(0, 0, 0), read_dir=(s, s, 0), phase_dir=(-s, s, 0), slice_dir=(0, 0, 1),
                     fov=(40, 40, 4), matrix=(4, 4, 1))
        c = voxel_coordinates(g)
        step = c[0, 0, 1] - c[0, 0, 0]
        self.assertTrue(torch.allclose(step, torch.tensor([10 * s, 10 * s, 0], dtype=torch.float64)))

    def test_lps_to_ras(self):
        A = lps_to_ras(_geom().affine)
        self.assertEqual(float(A[0, 3]), -_geom().affine[0, 3].item())

    def test_resample_identity(self):
        g = _geom()
        im = torch.randn(2, 4, 6, 8)
        self.assertTrue(torch.allclose(resample(im, g, g), im, atol=1e-5))

    def test_resample_shift(self):
        src = _geom()
        tgt = _geom(position=(20.0, -5.0, 3.0))  # shifted one voxel in +x
        im = torch.arange(8, dtype=torch.float32).expand(4, 6, 8).clone()
        out = resample(im, src, tgt)
        self.assertTrue(torch.allclose(out[..., :-1], im[..., 1:]))
        self.assertTrue(torch.allclose(out[..., -1], torch.zeros(()), atol=1e-5))

    def test_resample_complex_and_upsample(self):
        src = _geom()
        tgt = _geom(matrix=(16, 12, 8))
        im = torch.ones(4, 6, 8, dtype=torch.cfloat) * (1 + 2j)
        out = resample(im, src, tgt)
        self.assertEqual(out.shape, (8, 12, 16))
        inner = out[2:-2, 2:-2, 2:-2]
        self.assertTrue(torch.allclose(inner, torch.full_like(inner, 1 + 2j), atol=1e-5))

    def test_resample_2d_slice_into_3d(self):
        src = _geom(matrix=(8, 6, 1), fov=(80.0, 60.0, 5.0))
        tgt = _geom(matrix=(8, 6, 4), fov=(80.0, 60.0, 20.0))
        out = resample(torch.ones(1, 6, 8), src, tgt)
        # source slice is centered at z index 2 of the target
        self.assertTrue(torch.all(out[2] == 1))
        self.assertTrue(torch.all(out[0] == 0))

    def test_resample_fill_value_outside_fov(self):
        src = _geom()
        tgt = _geom(position=(25.0, -5.0, 3.0))  # shifted 1.5 voxels in +x
        im = torch.arange(8, dtype=torch.float32).expand(4, 6, 8).clone()
        out = resample(im, src, tgt, fill_value=float("nan"))
        # target x index i samples source index i + 1.5; source FOV spans [-0.5, 7.5]
        self.assertTrue(torch.allclose(out[..., :6], im[..., :6] + 1.5))
        self.assertTrue(torch.allclose(out[..., 6], torch.tensor(7.0)))     # inside the FOV edge: edge value
        self.assertTrue(torch.isnan(out[..., 7]).all())                     # outside the FOV
        self.assertTrue(torch.equal(torch.isnan(out), ~fov_intersection_mask(tgt, src)))

    def test_resample_fill_value_rotated_3d_nearest(self):
        src = _geom()
        tgt = Geometry(position=(15.0, -5.0, 3.0), read_dir=(0.0, 1.0, 0.0), phase_dir=(-1.0, 0.0, 0.0),
                       slice_dir=(0.0, 0.0, 1.0), fov=(60.0, 80.0, 20.0), matrix=(6, 8, 4))   # 90 deg, offset 0.5 vox
        im = torch.randn(4, 6, 8)
        for mode in ("bilinear", "nearest"):
            out = resample(im, src, tgt, mode=mode, fill_value=-1.0)
            outside = ~fov_intersection_mask(tgt, src)
            self.assertTrue(outside.any() and (~outside).any())
            self.assertTrue(torch.all(out[outside] == -1.0), mode)
            self.assertTrue(torch.allclose(out[~outside], resample(im, src, tgt, mode=mode, padding_mode="border")[~outside]))
        # nearest: an in-FOV target voxel takes the value of the source voxel holding its centre
        ijk = torch.linalg.solve(src.affine, tgt.affine @ torch.tensor([2.0, 3.0, 1.0, 1.0], dtype=torch.float64))[:3]
        ix, iy, iz = [int(torch.round(v)) for v in ijk]
        out = resample(im, src, tgt, mode="nearest", fill_value=float("nan"))
        self.assertEqual(float(out[1, 3, 2]), float(im[iz, iy, ix]))

    def test_resample_fill_value_2d_slice_and_complex(self):
        src = _geom(matrix=(8, 6, 1), fov=(80.0, 60.0, 5.0))
        tgt = _geom(matrix=(8, 6, 4), fov=(80.0, 60.0, 20.0))
        out = resample(torch.ones(1, 6, 8, dtype=torch.cfloat) * 2j, src, tgt, fill_value=float("nan"))
        self.assertTrue(torch.all(out[2] == 2j))
        self.assertTrue(torch.isnan(out[0].real).all() and torch.isnan(out[0].imag).all())

    def test_fov_intersection(self):
        a = _geom()
        b = _geom(position=(40.0, -5.0, 3.0))  # shifted 3 voxels in +x
        mask = fov_intersection_mask(a, b)
        self.assertEqual(mask.shape, (4, 6, 8))
        self.assertTrue(torch.all(mask[..., 3:]))
        self.assertFalse(torch.any(mask[..., :3]))


class TestPcsToDcs(unittest.TestCase):
    """Lab DCS = Siemens PCS (LPH+) of a head-first-prone patient (MedImgeReslicer calc_coords_RAW)."""

    def test_flips_per_patient_position(self):
        from mritorch.geometry import pcs_to_dcs
        p = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
        expect = {"HFP": (1, 2, 3), "HFS": (-1, -2, 3), "FFP": (-1, 2, -3), "FFS": (1, -2, -3)}
        for pos, e in expect.items():
            self.assertTrue(torch.equal(pcs_to_dcs(p, pos), torch.tensor([e], dtype=torch.float64)), pos)

    def test_involution_and_shapes(self):
        from mritorch.geometry import pcs_to_dcs
        p = torch.randn(4, 5, 3, dtype=torch.float64)
        for pos in ("HFP", "HFS", "FFP", "FFS"):
            self.assertTrue(torch.allclose(pcs_to_dcs(pcs_to_dcs(p, pos), pos), p))

    def test_affine_input(self):
        from mritorch.geometry import pcs_to_dcs_affine
        A = torch.eye(4, dtype=torch.float64)
        A[:3, 3] = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        D = pcs_to_dcs_affine(A, "HFS")
        self.assertTrue(torch.equal(D[:3, 3], torch.tensor([-1.0, -2.0, 3.0], dtype=torch.float64)))
        self.assertTrue(torch.equal(torch.diag(D[:3, :3]), torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)))

    def test_unknown_position(self):
        from mritorch.geometry import pcs_to_dcs
        with self.assertRaises(ValueError):
            pcs_to_dcs(torch.zeros(1, 3), "HFDL")


class TestMpmeGeometry(unittest.TestCase):
    """`Geometry.from_mpme_header` against MATLAB calc_coords_MPME (sagittal slab, PE A>P)."""

    def _head(self):
        # first acquisition of MID 364 (2026-11-13 NIST session, HFS)
        return {"position": (0.0, 20.0, 0.0), "read_dir": (0.0, 0.0, 1.0),
                "phase_dir": (0.0, 1.0, 0.0), "slice_dir": (1.0, 0.0, 0.0)}

    def test_matches_matlab_affine_dcs(self):
        from mritorch.geometry import pcs_to_dcs_affine
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")       # validated orientation: no warning
            g = Geometry.from_mpme_header(self._head(), fov=(256.0, 256.0, 256.0), matrix=(160, 160, 160))
        A = pcs_to_dcs_affine(g.affine, "HFS")
        # geomInfo.AffineDCS of Analysis/Matlab_Recon/im_MPME_MID00364.mat (0-based (read, N1, N2) indices)
        matlab = torch.tensor([[0.0, 0.0, -1.6, 128.0],
                               [0.0, 1.6, 0.0, -146.4],
                               [-1.6, 0.0, 0.0, 128.0],
                               [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
        self.assertTrue(torch.allclose(A, matlab, atol=0.1), A)

    def test_corner_voxels(self):
        from mritorch.geometry import pcs_to_dcs
        g = Geometry.from_mpme_header(self._head(), fov=(256.0, 256.0, 256.0), matrix=(160, 160, 160))
        pts = voxel_coordinates(g)                 # (z, y, x, 3) LPS
        dcs = pcs_to_dcs(pts, "HFS")
        # MATLAB PosDCS(i+1, j+1, k+1, 1:3) for (read i, N1 j, N2 k); voxel_coordinates is (z=N2, y=N1, x=read)
        expect = {(0, 0, 0): (128.0, -146.4, 128.0), (159, 0, 0): (128.0, -146.4, -126.4),
                  (0, 159, 0): (128.0, 108.0, 128.0), (0, 0, 159): (-126.4, -146.4, 128.0),
                  (80, 80, 80): (0.0, -18.4, 0.0)}
        for (i, j, k), e in expect.items():
            self.assertTrue(torch.allclose(dcs[k, j, i], torch.tensor(e, dtype=dcs.dtype), atol=0.1), (i, j, k))

    def test_sign_variant_warns(self):
        head = {**self._head(), "phase_dir": (0.0, -1.0, 0.0)}
        with self.assertWarns(UserWarning):
            Geometry.from_mpme_header(head, fov=(256.0, 256.0, 256.0), matrix=(160, 160, 160))

    def test_slice_offset_warns(self):
        head = {**self._head(), "position": (5.0, 20.0, 0.0)}
        with self.assertWarns(UserWarning):
            Geometry.from_mpme_header(head, fov=(256.0, 256.0, 256.0), matrix=(160, 160, 160))

    def test_other_orientation_warns(self):
        head = {"position": (0.0, 0.0, 0.0), "read_dir": (1.0, 0.0, 0.0),
                "phase_dir": (0.0, 1.0, 0.0), "slice_dir": (0.0, 0.0, 1.0)}
        with self.assertWarns(UserWarning):
            Geometry.from_mpme_header(head, fov=(256.0, 256.0, 256.0), matrix=(160, 160, 160))



class TestPhaseCorrelationShift(unittest.TestCase):
    """Translation between two images of the same grid (plan check 4(b), D34 scanner-orientation check)."""

    def _blob(self, dy, dx, n=96):
        y, x = torch.meshgrid(torch.arange(n, dtype=torch.float64), torch.arange(n, dtype=torch.float64),
                              indexing="ij")
        img = torch.zeros(n, n, dtype=torch.float64)
        for cy, cx, r in ((40, 50, 14), (60, 30, 8), (30, 25, 5)):           # asymmetric pattern
            img = img + 1.0 / (1 + torch.exp(((y - cy - dy) ** 2 + (x - cx - dx) ** 2).sqrt() - r))
        return img

    def test_recovers_subvoxel_shift(self):
        from mritorch.geometry import phase_correlation_shift
        ref = self._blob(0.0, 0.0)
        for dy, dx in ((0.0, 0.0), (1.0, -2.0), (0.3, -0.6), (-3.5, 2.25)):
            shift, peak = phase_correlation_shift(ref, self._blob(dy, dx))
            self.assertLess(float(np.abs(np.asarray(shift) - (-dy, -dx)).max()), 0.05, (dy, dx, shift))
            self.assertGreater(peak, 0.1)

    def test_gradient_option_is_contrast_robust(self):
        from mritorch.geometry import phase_correlation_shift
        ref = self._blob(0.0, 0.0)
        inverted = 2.0 - 1.5 * self._blob(1.0, 2.0)                              # contrast reversed, shifted
        shift, _ = phase_correlation_shift(ref, inverted, gradient=True)
        self.assertLess(float(np.abs(np.asarray(shift) - (-1.0, -2.0)).max()), 0.05, shift)


if __name__ == "__main__":
    unittest.main()
