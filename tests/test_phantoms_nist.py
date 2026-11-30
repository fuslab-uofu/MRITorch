"""
NIST/ISMRM system phantom: CaliberMRI reference values, vial ROI geometry and the generalised vial-pattern fit
(centre, in-plane rotation, mirror) used to place ROIs on any session's slices (plan Step 9, D36).
"""
import math
import unittest

import numpy as np
import torch

try:
    import scipy  # noqa: F401
    HAS_SCIPY = True
except ImportError:                                                   # optional [phantom] extra
    HAS_SCIPY = False
if HAS_SCIPY:
    from mritorch.phantoms import nist

from mritorch.geometry import Geometry, voxel_coordinates


def _render(shape, centres, pixel_mm, wall_mm=8.0, values=None, plate_radius_px=60.0, centre=None, seed=0,
            mask_offset=(0.0, 0.0)):
    """Synthetic plate: disk of fluid (1.0), vials with a dark 1 mm wall and their own contents, blur + noise."""
    import scipy.ndimage as ndi
    H, W = shape
    cy, cx = centre if centre is not None else ((H - 1) / 2, (W - 1) / 2)
    yy, xx = np.mgrid[:H, :W].astype(float)
    img = (np.hypot((yy - cy) * pixel_mm[0], (xx - cx) * pixel_mm[1]) <= plate_radius_px * pixel_mm[0]).astype(float)
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0.2, 1.8, len(centres)) if values is None else values
    for (y, x), v in zip(centres, vals):
        r = np.hypot((yy - y) * pixel_mm[0], (xx - x) * pixel_mm[1])
        img[r <= wall_mm] = 0.1
        img[r <= wall_mm - 1.0] = v
    img = ndi.gaussian_filter(img, 0.7) + 0.02 * rng.standard_normal(shape)
    my, mx = cy + mask_offset[0], cx + mask_offset[1]                 # mask centroid off the pattern centre
    return img, (np.hypot((yy - my) * pixel_mm[0], (xx - mx) * pixel_mm[1]) <= (plate_radius_px - 8) * pixel_mm[0])


@unittest.skipUnless(HAS_SCIPY, "requires scipy ([phantom] extra)")
class TestCalibration(unittest.TestCase):
    def test_reference_values_at_table_temperature(self):
        self.assertEqual(nist.reference_values("T1", "T1", 20.0)[0], 1884)
        self.assertEqual(nist.reference_values("T2", "T2", 20.0)[13], 5.1)

    def test_interpolates_and_rejects_out_of_range(self):
        self.assertAlmostEqual(nist.reference_values("T1", "T1", 21.0)[0], (1884 + 1937.3) / 2)
        with self.assertRaises(ValueError):
            nist.reference_values("T1", "T1", 30.0)

    def test_drifted_vial_listed(self):
        self.assertEqual(nist.DRIFTED_VIALS, {"T2": (2,)})


@unittest.skipUnless(HAS_SCIPY, "requires scipy ([phantom] extra)")
class TestGeometricRois(unittest.TestCase):
    """Copied from the MPME repository (tests/test_nist_geometry.py, commit be85c01) and extended to mm / rotation /
    mirror; its centre-separation test is kept as test_roi_centres_separation."""

    def setUp(self):
        self.shape = (160, 160)
        self.center = (78.5, 79.5)
        y, x = np.ogrid[:160, :160]
        self.mask = np.hypot(y - self.center[0], x - self.center[1]) <= 55.0

    def test_find_phantom_center(self):
        cy, cx = nist.find_phantom_center(self.mask)
        self.assertAlmostEqual(cy, self.center[0], delta=0.5)
        self.assertAlmostEqual(cx, self.center[1], delta=0.5)

    def test_rois_count_disjoint_inside(self):
        rois = nist.extract_geometric_nist_rois(self.center, self.shape)
        self.assertEqual(len(rois), 14)
        acc = np.zeros(self.shape, dtype=int)
        for roi in rois:
            self.assertEqual(roi.dtype, bool)
            self.assertGreater(roi.sum(), 0)
            self.assertTrue(np.all(self.mask[roi]))
            acc += roi
        self.assertEqual(acc.max(), 1)

    def test_roi_centres_separation(self):
        rois = nist.extract_geometric_nist_rois(self.center, self.shape)
        centres = [np.argwhere(r).mean(0) for r in rois]
        for i in range(14):
            for j in range(i + 1, 14):
                self.assertGreater(np.hypot(*(centres[i] - centres[j])), 10.0, (i + 1, j + 1))

    def test_default_matches_mpme_pixel_layout(self):
        # 1.6 mm pixels, no rotation: the original MPME pixel specification
        c = nist.vial_centres_px(self.center, angle_deg=0.0, mirror=False, pixel_mm=(1.6, 1.6))
        ang, rad = nist.SPHERE_POLAR_SPECS_MM[0]
        self.assertAlmostEqual(c[0, 0], self.center[0] + rad / 1.6 * math.sin(math.radians(ang)), places=9)
        self.assertAlmostEqual(c[0, 1], self.center[1] + rad / 1.6 * math.cos(math.radians(ang)), places=9)

    def test_rotation_and_mirror(self):
        c0 = nist.vial_centres_px((0.0, 0.0), 0.0, False, (1.0, 1.0))
        c90 = nist.vial_centres_px((0.0, 0.0), 90.0, False, (1.0, 1.0))
        np.testing.assert_allclose(c90[:, 1], -c0[:, 0], atol=1e-9)        # x' = -y
        np.testing.assert_allclose(c90[:, 0], c0[:, 1], atol=1e-9)         # y' = x
        cm = nist.vial_centres_px((0.0, 0.0), 0.0, True, (1.0, 1.0))
        np.testing.assert_allclose(cm, c0 * [-1, 1], atol=1e-9)            # mirror: y -> -y

    def test_anisotropic_pixels(self):
        c = nist.vial_centres_px((0.0, 0.0), 0.0, False, (2.0, 1.0))
        c1 = nist.vial_centres_px((0.0, 0.0), 0.0, False, (1.0, 1.0))
        np.testing.assert_allclose(c, c1 * [0.5, 1.0], atol=1e-9)

    def test_sphere_values_keeps_negative(self):
        rois = nist.extract_geometric_nist_rois(self.center, self.shape)
        data = np.zeros(self.shape)
        for i, roi in enumerate(rois):
            data[roi] = -10.0 * (i + 1)
        data[rois[0].nonzero()[0][0], rois[0].nonzero()[1][0]] = np.nan
        vals = nist.sphere_values(data, rois)
        for i, v in enumerate(vals):
            self.assertTrue(np.all(np.isfinite(v)))
            self.assertAlmostEqual(np.median(v), -10.0 * (i + 1))
        self.assertTrue(all(len(v) == 0 for v in nist.sphere_values(data, rois, positive=True)))

    def test_regression_metrics(self):
        ref = np.array(nist.reference_values("T1", "T1"))
        m = nist.sphere_regression_metrics(1.1 * ref, ref)
        self.assertAlmostEqual(m["slope"], 1.1)
        self.assertAlmostEqual(m["R2"], 1.0)
        self.assertAlmostEqual(m["median_pct_err"], 10.0)
        with self.assertRaises(ValueError):
            nist.sphere_regression_metrics([1.0, np.nan], [1.0, 2.0])


@unittest.skipUnless(HAS_SCIPY, "requires scipy ([phantom] extra)")
class TestVialPatternFit(unittest.TestCase):
    def test_peak_on_search_boundary_is_finite(self):
        img, mask, _ = self._case(0.0, False, (1.6, 1.6), mask_offset=(9.0, 0.0))   # true shift -9 px
        best = nist.fit_vial_pattern(img, mask, (1.6, 1.6), ring_radii_mm=(8.0,), search_px=3, n_candidates=1)[0]
        self.assertTrue(all(math.isfinite(v) for v in best.centre), best)

    def _case(self, angle, mirror, pixel_mm, shift=(3.3, -2.6), shape=(140, 160), seed=0, scale=1.0,
              mask_offset=(0.0, 0.0)):
        centre = ((shape[0] - 1) / 2 + shift[0], (shape[1] - 1) / 2 + shift[1])
        c = nist.vial_centres_px(centre, angle, mirror, pixel_mm, scale)
        img, mask = _render(shape, c, pixel_mm, centre=centre, seed=seed, mask_offset=mask_offset)
        return img, mask, centre

    def test_recovers_rotation_mirror_centre(self):
        # the mask centroid (search start) is several pixels off the pattern centre, so the correlation shift is tested
        for angle, mirror, px, scale, off in ((37.0, False, (1.6, 1.6), 1.0, (4.6, -5.3)),
                                              (-121.5, True, (1.6, 1.6), 1.04, (-3.2, 2.7)),
                                              (200.0, True, (1.5, 1.6), 0.97, (5.4, 3.9))):
            img, mask, centre = self._case(angle, mirror, px, scale=scale, mask_offset=off)
            best = nist.fit_vial_pattern(img, mask, px, ring_radii_mm=(7.0, 8.0, 9.0))[0]
            self.assertAlmostEqual(best.scale, scale, delta=0.011, msg=(angle, best))
            self.assertEqual(best.mirror, mirror, (angle, mirror))
            d = (best.angle_deg - angle + 180) % 360 - 180
            self.assertLess(abs(d), 1.0, (angle, mirror, best))
            self.assertLess(math.hypot(best.centre[0] - centre[0], best.centre[1] - centre[1]), 0.2, best)

    def test_candidates_are_distinct_and_sorted(self):
        img, mask, _ = self._case(10.0, False, (1.6, 1.6))
        cands = nist.fit_vial_pattern(img, mask, (1.6, 1.6), ring_radii_mm=(7.0, 8.0, 9.0), n_candidates=4)
        self.assertEqual(len(cands), 4)
        scores = [c.score for c in cands]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for i in range(4):
            for j in range(i + 1, 4):
                same_m = cands[i].mirror == cands[j].mirror
                d = abs((cands[i].angle_deg - cands[j].angle_deg + 180) % 360 - 180)
                self.assertTrue(not same_m or d >= 10.0, (cands[i], cands[j]))
        self.assertGreater(scores[0] - scores[1], 0.02)              # synthetic: true placement first, by a margin

    def test_rank_agreement_detects_relabelling(self):
        ref = nist.reference_values("T1", "T1")
        self.assertAlmostEqual(nist.rank_agreement(ref, ref), 1.0)
        self.assertLess(nist.rank_agreement(np.roll(ref, 1), ref), 0.9)


@unittest.skipUnless(HAS_SCIPY, "requires scipy ([phantom] extra)")
class TestClassifyPlate(unittest.TestCase):
    def test_tells_plates_apart(self):
        rng = np.random.default_rng(1)
        for plate in ("T1", "T2"):
            t1 = np.array(nist.reference_values(plate, "T1")) * rng.uniform(0.9, 1.1, 14)
            t2 = np.array(nist.reference_values(plate, "T2")) * rng.uniform(0.9, 1.1, 14)
            t1[-3:] = 25.0                                            # unresolved short-T1 tail must not matter
            got, err = nist.classify_plate(t1, t2)
            self.assertEqual(got, plate, err)

    def test_returns_none_for_unrelated_values(self):
        got, _ = nist.classify_plate(np.full(14, 1000.0), np.full(14, 100.0))
        self.assertIsNone(got)


@unittest.skipUnless(HAS_SCIPY, "requires scipy ([phantom] extra)")
class TestSphereRoisAndCentre(unittest.TestCase):
    def test_sphere_rois_on_other_grid(self):
        g = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 0.0, -1.0),
                     slice_dir=(0.0, 1.0, 0.0), fov=(150.0, 120.0, 2.0), matrix=(300, 240, 1))    # 0.5 mm
        centres = torch.tensor([[10.0, 0.0, 5.0], [-20.0, 0.0, -15.0], [0.0, 3.0, 0.0]])
        rois = nist.sphere_rois(g, centres, 4.5)
        self.assertEqual(tuple(rois.shape), (3, 1, 240, 300))
        pos = voxel_coordinates(g)
        for k in range(2):
            p = pos[rois[k]]
            np.testing.assert_allclose(p.mean(0).numpy(), centres[k].numpy(), atol=0.1)
            self.assertAlmostEqual(rois[k].sum().item() * 0.5 ** 2, math.pi * 4.5 ** 2, delta=0.05 * math.pi * 4.5 ** 2)
        # 3 mm off the slice plane: disc radius sqrt(4.5^2 - 3^2)
        self.assertAlmostEqual(rois[2].sum().item() * 0.5 ** 2, math.pi * (4.5 ** 2 - 9), delta=0.1 * math.pi * 11.25)

    def test_vial_centres_mm_round_trip(self):
        g = Geometry(position=(5.0, -15.2, 2.0), read_dir=(0.0, 0.0, 1.0), phase_dir=(-1.0, 0.0, 0.0),
                     slice_dir=(0.0, 1.0, 0.0), fov=(256.0, 140.0, 1.6), matrix=(160, 140, 1))    # x 1.6, y 1.0 mm
        fit = nist.VialFit(centre=(70.3, 81.2), angle_deg=33.0, mirror=True, scale=1.0, ring_radius_mm=10.0, score=1.0)
        px = nist.vial_centres_px(fit.centre, fit.angle_deg, fit.mirror, (1.0, 1.6), fit.scale)   # (row, col) mm
        rois = nist.sphere_rois(g, nist.vial_centres_mm(fit, g), 4.5)[:, 0]
        for k in range(14):
            yy, xx = rois[k].nonzero(as_tuple=True)
            # disc centroid vs pattern centre in mm (discretisation of a 4.5 mm disc on 1.6 mm columns < 0.5 mm;
            # swapped row/col pixel sizes would put the vials several mm off)
            self.assertLess(math.hypot((yy.double().mean() - px[k, 0]) * 1.0, (xx.double().mean() - px[k, 1]) * 1.6), 0.5)

    def test_fit_sphere_centre_3d(self):
        g = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 1.0, 0.0),
                     slice_dir=(0.0, 0.0, 1.0), fov=(64.0, 64.0, 64.0), matrix=(40, 40, 32))       # 1.6/1.6/2 mm
        pos = voxel_coordinates(g)
        true_c, true_r = torch.tensor([2.3, -1.7, 3.1], dtype=torch.float64), 7.5
        r = (pos - true_c).norm(dim=-1)
        img = torch.where(r <= true_r, 0.4, 1.0) + 0.02 * torch.randn(r.shape, generator=torch.Generator().manual_seed(0),
                                                                       dtype=torch.float64)
        c, rad, score = nist.fit_sphere_centre(img, pos, torch.zeros(3, dtype=torch.float64), radius=7.0)
        self.assertLess((c - true_c).norm().item(), 0.4)
        self.assertAlmostEqual(rad, true_r, delta=0.5)
        self.assertGreater(score, 0.3)


if __name__ == "__main__":
    unittest.main()
