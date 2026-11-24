"""MPME-derived maps: echo-time table, T2*, B0 (plan Step 5)."""
import math
import unittest

import torch

from mritorch.mapping.te import mpme_te_table
from mritorch.mapping.t2star import fit_t2star
from mritorch.mapping.b0 import b0_from_echoes, fit_sphere_dipole, compare_b0_slope, GAMMA_HZ_PER_T

PWY4 = (1, 0, -1, -2)


class TestTeTable(unittest.TestCase):
    def test_reproduces_vida_flyback_table(self):
        # Vida 1.6 mm protocol (recon.m TE table): +1/0/-1/-2 at 2.007/2.839/3.671/4.503 ms, +6.44 ms per echo
        te = mpme_te_table(PWY4, n_echo=3, n_x=160, dwell_ns=2600.0, oversampling=2.0,
                           adc_start_ms=1.591, gap_ms=3.112)
        expect = torch.tensor([[2.007, 8.447, 14.887], [2.839, 9.279, 15.719],
                               [3.671, 10.111, 16.551], [4.503, 10.943, 17.383]], dtype=torch.float64)
        self.assertTrue(torch.allclose(te, expect, atol=1e-3))

    def test_bipolar_reverses_even_windows(self):
        # MID 365: 3 pathways, 2.496 ms window, 0.384 ms gap -> 2.88 ms window spacing
        te = mpme_te_table((1, 0, -1), n_echo=3, n_x=160, dwell_ns=2600.0, oversampling=2.0,
                           adc_start_ms=0.0, gap_ms=0.384, bipolar=True)
        seg = 0.832
        d = te[:, 1] - te[:, 0]                                         # within-pathway spacing, echo 1 -> 2
        # pathway n sits in segment n on echo 1 and in segment (N - 1 - n) on the reversed echo 2
        self.assertTrue(torch.allclose(d, torch.tensor([2.88 + 2 * seg, 2.88, 2.88 - 2 * seg],
                                                       dtype=torch.float64), atol=1e-9))
        self.assertTrue(torch.allclose(te[:, 2] - te[:, 0], torch.full((3,), 5.76, dtype=torch.float64), atol=1e-9))


class TestT2star(unittest.TestCase):
    def test_per_pathway_te(self):
        te = mpme_te_table(PWY4, 3, 160, 2600.0, 2.0, 1.591, 3.112)
        t2s = torch.tensor([20.0, 35.0, 50.0, 80.0], dtype=torch.float64)
        mag = 2.0 * torch.exp(-te / t2s[:, None])                       # (pathway, echo)
        mag = mag[:, :, None, None].expand(4, 3, 2, 5)                  # (pathway, echo, y, x)
        out = fit_t2star(mag, te)
        self.assertTrue(torch.allclose(out, t2s[:, None, None].expand(4, 2, 5), rtol=1e-9))


class TestB0(unittest.TestCase):
    def test_known_offset_sign_and_units(self):
        te = mpme_te_table(PWY4, 3, 160, 2600.0, 2.0, 1.591, 3.112)
        df = torch.tensor([[12.0, -30.0], [55.0, 0.0]], dtype=torch.float64)       # Hz, (y, x)
        im = torch.exp(2j * math.pi * df[None, None] * te[:, :, None, None] * 1e-3)   # +f -> phase grows with TE
        hz, tesla = b0_from_echoes(im, te, pairs=[(0, 1), (1, 2)])
        self.assertTrue(torch.allclose(hz, df, atol=1e-9))
        self.assertTrue(torch.allclose(tesla, df / GAMMA_HZ_PER_T, atol=1e-15))

    def test_same_polarity_pairs_for_bipolar(self):
        te = mpme_te_table((1, 0, -1), 3, 160, 2600.0, 2.0, 0.0, 0.384, bipolar=True)
        df = torch.tensor([20.0], dtype=torch.float64)
        im = torch.exp(2j * math.pi * df * te[..., None] * 1e-3)
        im[:, 1] = im[:, 1] * torch.exp(torch.tensor(0.7j))            # polarity-dependent phase on echo 2
        hz, _ = b0_from_echoes(im, te, pairs=[(0, 2)])
        self.assertTrue(torch.allclose(hz, df, atol=1e-9))
        hz_bad, _ = b0_from_echoes(im, te, pairs=[(0, 1)])              # opposite-polarity pair: biased
        self.assertFalse(torch.allclose(hz_bad, df, atol=1.0))

    def test_dipole_sign(self):
        n = 48
        ax = torch.arange(n, dtype=torch.float64) - n / 2
        zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
        pos = torch.stack([xx, yy, zz], -1)                             # (z, y, x, 3) in mm, B0 along +z
        centre, radius = torch.zeros(3, dtype=torch.float64), 5.0
        r = pos.norm(dim=-1).clamp_min(1e-9)
        cos = zz / r
        for dchi in (1.0, -1.0):
            field = dchi / 3 * (radius / r) ** 3 * (3 * cos ** 2 - 1) + 0.3 + 0.02 * xx   # dipole + background
            g = torch.Generator().manual_seed(0)
            field = field + 0.002 * torch.randn(field.shape, generator=g, dtype=torch.float64)
            out = fit_sphere_dipole(field, pos, centre, radius, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
            self.assertEqual(math.copysign(1, out["k"]), dchi)
            self.assertGreater(out["snr"], 3)


class TestB0Slope(unittest.TestCase):
    def test_deming_unbiased_where_ols_is_not(self):
        g = torch.Generator().manual_seed(0)
        truth = torch.linspace(-20, 20, 20000, dtype=torch.float64)
        a = truth + 5.0 * torch.randn(truth.shape, generator=g, dtype=torch.float64)
        b = 3.0 + truth + 5.0 * torch.randn(truth.shape, generator=g, dtype=torch.float64)
        out = compare_b0_slope(a, b, torch.ones_like(a, dtype=torch.bool))
        ols = ((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()) ** 2).sum()
        self.assertLess(ols.item(), 0.9)
        self.assertAlmostEqual(out["slope"], 1.0, delta=0.03)
        self.assertAlmostEqual(out["intercept"], 3.0, delta=0.2)
        self.assertTrue(out["testable"])

    def test_small_spread_not_testable(self):
        a = torch.linspace(-2, 2, 100, dtype=torch.float64)
        out = compare_b0_slope(a, a, torch.ones_like(a, dtype=torch.bool), min_spread_hz=10.0)
        self.assertFalse(out["testable"])


class TestB0SlopeWrap(unittest.TestCase):
    def test_drift_aware_limit_excludes_wrapped_voxels(self):
        # scan b has a +20 Hz drift and wraps at +-86.8 Hz (dTE 5.76 ms): voxels with a near +70 Hz wrap in b
        g = torch.Generator().manual_seed(0)
        a = (torch.rand(50000, generator=g, dtype=torch.float64) * 140 - 70)
        b = a + 20.0 + 1.0 * torch.randn(a.shape, generator=g, dtype=torch.float64)
        nyq = 1e3 / (2 * 5.76)
        b = torch.remainder(b + nyq, 2 * nyq) - nyq
        m = torch.ones_like(a, dtype=torch.bool)
        self.assertGreater(abs(compare_b0_slope(a, b, m)["slope"] - 1), 0.05)             # wrapped voxels bias it
        out = compare_b0_slope(a, b, m, wrap_b_hz=nyq)
        self.assertAlmostEqual(out["slope"], 1.0, delta=0.01)
        self.assertAlmostEqual(out["drift_hz"], 20.0, delta=0.5)
        self.assertAlmostEqual(out["intercept"], 20.0, delta=0.5)

    def test_negative_drift_and_noisy_reference(self):
        # drift -25 Hz, noise on both scans (selection on a noisy b0_a truncates the fit range slightly)
        g = torch.Generator().manual_seed(1)
        truth = torch.rand(80000, generator=g, dtype=torch.float64) * 140 - 70
        a = truth + 1.0 * torch.randn(truth.shape, generator=g, dtype=torch.float64)
        nyq = 1e3 / (2 * 5.76)
        b = truth - 25.0 + 1.0 * torch.randn(truth.shape, generator=g, dtype=torch.float64)
        b = torch.remainder(b + nyq, 2 * nyq) - nyq
        out = compare_b0_slope(a, b, torch.ones_like(a, dtype=torch.bool), wrap_b_hz=nyq)
        self.assertAlmostEqual(out["drift_hz"], -25.0, delta=0.5)
        self.assertAlmostEqual(out["slope"], 1.0, delta=0.01)


class TestB0SlopeDegenerate(unittest.TestCase):
    def test_empty_and_constant(self):
        a = torch.full((50,), 200.0, dtype=torch.float64)                 # all outside |f| < 70 Hz
        self.assertFalse(compare_b0_slope(a, a, torch.ones_like(a, dtype=torch.bool))["testable"])
        c = torch.zeros(50, dtype=torch.float64)
        out = compare_b0_slope(c, c, torch.ones_like(c, dtype=torch.bool))
        self.assertFalse(out["testable"])
        self.assertTrue(math.isnan(out["slope"]))


if __name__ == "__main__":
    unittest.main()
