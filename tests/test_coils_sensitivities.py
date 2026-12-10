"""Sensitivity-map estimators and phase gauges for the linear combine (lab coil-combine plan, Step 3: criteria 3, 3g)."""
import unittest

import numpy as np
import torch

from mritorch.coils import linear_combine, snr_efficiency
from mritorch.coils.sensitivities import (apply_gauge, espirit_sensitivities, legacy_vc_widths, lowpass, object_mask,
                                          phase_residues, vc_sensitivities, virtual_coil_weights)

NC = 8
N = 64
VOX = (1.6, 1.6)                      # mm
WIDTHS = (12.8, 12.8)                 # mm: 8 voxels, i.e. FOV / 8 like the legacy x filter (nx // 24 on 2x oversampling)
GAUGES = ("a", "b", "c")


def _wrap(p):
    return torch.remainder(p + np.pi, 2 * np.pi) - np.pi


def _psi(seed=1):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(NC, NC, dtype=torch.float64, generator=g)
    b = torch.randn(NC, NC, dtype=torch.float64, generator=g)
    A = torch.eye(NC, dtype=torch.cdouble) + 0.3 * (a + 1j * b) / NC ** 0.5
    return A @ A.conj().T, A


def _grid():
    y, x = torch.meshgrid(torch.linspace(-1, 1, N, dtype=torch.float64), torch.linspace(-1, 1, N, dtype=torch.float64),
                          indexing="ij")
    return y, x


def _maps(opposed: bool, seed=2):
    """
    Smooth maps (coil, 1, y, x). Non-degenerate: modest phase variation, so a constant-weight virtual coil does not
    vanish. Opposed (Parker Fig. 2-like): coils in pairs ~180 deg apart with strong opposite phase gradients, so
    constant-weight sums cancel inside the object.
    """
    g = torch.Generator().manual_seed(seed)
    y, x = _grid()
    out = []
    for c in range(NC):
        ang = 2 * np.pi * c / NC
        mag = torch.exp(-((x - 1.2 * np.cos(ang)) ** 2 + (y - 1.2 * np.sin(ang)) ** 2) / 1.5)
        off = float(torch.rand(1, generator=g)) * 0.6
        if opposed:
            ph = off + np.pi * (c % 2) + 2.5 * (x * np.cos(ang) + y * np.sin(ang))
        else:
            ph = off + 0.4 * (x * np.cos(ang) + y * np.sin(ang))
        out.append(mag * torch.exp(1j * ph))
    return torch.stack(out).unsqueeze(1)


def _object(phase_seed=0):
    """Sharp-edged object (1, y, x) with internal structure and high-resolution phase; returns (m, theta, mask)."""
    y, x = _grid()
    inside = (x ** 2 + y ** 2) < 0.7 ** 2
    mag = 1.0 + 0.6 * (((x - 0.25) ** 2 + y ** 2) < 0.2 ** 2) - 0.4 * (((x + 0.3) ** 2 + (y - 0.2) ** 2) < 0.15 ** 2)
    g = torch.Generator().manual_seed(100 + phase_seed)
    kx, ky, ph0 = (float(v) for v in torch.rand(3, generator=g))
    theta = 0.8 * torch.sin(2 * np.pi * (4 + 3 * kx) * x + 2 * np.pi * (3 + 3 * ky) * y) + 0.5 * x + 2 * np.pi * ph0
    m = 1000 * inside * mag * torch.exp(1j * theta)                  # noise-free: far above the mask threshold
    return m.unsqueeze(0), theta.unsqueeze(0), inside.unsqueeze(0)


def _combine(p, maps, psi, gauge, ref=None):
    ref = p if ref is None else ref
    gm = apply_gauge(maps, ref, psi, gauge, widths_mm=WIDTHS, voxel_size=VOX, coil_dim=0)
    return linear_combine(p, gm, psi, units="snr", coil_dim=0)


def _gauge_ok(y1, y2, m1, m2, gauge, mask, tol=0.1):
    """
    Criterion 3g from two object phases on the same maps: D = (angle y1 - theta1) - (angle y2 - theta2) is ~0 for (c),
    a spatial constant for (b), angle(LP m2) - angle(LP m1) for (a); no phase residues inside the object.
    """
    d = _wrap(torch.angle(y1 * m1.conj()) - torch.angle(y2 * m2.conj()))[mask]
    if gauge == "a":
        ref = _wrap(torch.angle(lowpass(m2, WIDTHS[0], VOX)) - torch.angle(lowpass(m1, WIDTHS[0], VOX)))[mask]
        err = _wrap(d - ref)
    elif gauge == "b":                                                 # theta - theta_R: D = theta_R2 - theta_R1
        exp_b = float(torch.angle(m2[mask].sum()) - torch.angle(m1[mask].sum()))
        err = _wrap(d - exp_b)
    else:
        err = d
    n_res = phase_residues(torch.angle(y1), mask) + phase_residues(torch.angle(y2), mask)
    return float(err.abs().max()) < tol and n_res == 0, float(err.abs().max()), n_res


class TestHelpers(unittest.TestCase):
    def test_phase_residues(self):
        y, x = _grid()
        mask = torch.ones(N, N, dtype=torch.bool)
        self.assertEqual(phase_residues(3 * x + 2 * y, mask), 0)
        vortex = torch.atan2(y - 0.013, x - 0.017)                  # one 2 pi residue
        self.assertEqual(phase_residues(vortex, mask), 1)
        far = (x.abs() > 0.5) | (y.abs() > 0.5)                       # residue's loop outside the mask
        self.assertEqual(phase_residues(vortex, far), 0)

    def test_lowpass_needs_two_voxel_sizes(self):
        with self.assertRaises(ValueError):
            lowpass(torch.ones(1, 8, 8, dtype=torch.cdouble), 4.0, (2.0, 1.0, 1.0))

    def test_lowpass_width_in_mm_is_grid_independent(self):
        # the same physical image on a 2x finer grid gives the same smoothed profile
        x1 = torch.arange(64, dtype=torch.float64) * 2.0
        x2 = torch.arange(128, dtype=torch.float64) * 1.0
        def bump(x):                                                   # smooth, so sampling does not matter
            return torch.exp(-((x - 64) / 6) ** 2).to(torch.cdouble)
        f1 = bump(x1).reshape(1, 1, 64).expand(1, 4, 64)
        f2 = bump(x2).reshape(1, 1, 128).expand(1, 4, 128)
        s1 = lowpass(f1, 16.0, (2.0, 2.0))[0, 0].real
        s2 = lowpass(f2, 16.0, (1.0, 1.0))[0, 0, ::2].real
        self.assertLess(float((s1 - s2).abs().max()), 1e-3 * float(s1.abs().max()))
        self.assertLess(float(s1.max()), 0.8)                         # it did smooth

    def test_object_mask_with_noise(self):
        psi, A = _psi()
        b = _maps(False)
        m, _, inside = _object()
        g = torch.Generator().manual_seed(3)
        noise = torch.einsum("jk,k...->j...", A, torch.randn(b.shape, dtype=torch.cdouble, generator=g))
        var_scale = 0.75                                               # e.g. partial-Fourier fill
        ref = 0.04 * b * m + var_scale ** 0.5 * noise
        mask = object_mask(ref, psi, noise_var_scale=var_scale, coil_dim=0)
        self.assertEqual(mask.shape, inside.shape)
        self.assertLess(float(mask[~inside].float().mean()), 0.01)
        self.assertGreater(float(mask[inside].float().mean()), 0.95)


class TestLegacyWidths(unittest.TestCase):
    """Default VC widths follow vcCombinePH's grid rule (D27): Hann half-widths fix(nx/24) and 12 k-space samples."""

    def test_rule(self):
        w_phase, w_product = legacy_vc_widths(320, 1.6)                  # MID 383: 2x-oversampled readout, 512 mm
        self.assertAlmostEqual(w_phase, 512 / 13)                         # fix(320 / 24) = 13
        self.assertAlmostEqual(w_product, 512 / 12)
        self.assertEqual(legacy_vc_widths(256, 1.0), (256 / 10, 256 / 12))
        with self.assertRaises(ValueError):
            legacy_vc_widths(23, 1.0)                                     # fix(nx / 24) = 0: no legacy filter

    def test_matches_dlpsmooth_cutoff(self):
        # passband width only: dlpsmooth's Hann window of half-width xsz samples has cutoff xsz / FOV, i.e. width
        # FOV / xsz (its one-sample offset from DC is not ported; see legacy_vc_widths)
        nx, dx = 96, 2.0
        w_phase, _ = legacy_vc_widths(nx, dx)
        xsz = nx // 24
        f = torch.fft.fftfreq(nx, d=dx, dtype=torch.float64)
        self.assertEqual(int((f.abs() < 1 / w_phase).sum()), 2 * xsz - 1)   # nonzero taps (ends of the Hann are 0)

    def test_defaults_in_estimator_and_gauge(self):
        psi, _ = _psi()
        m, _, _ = _object()
        p = _maps(False) * m
        widths = legacy_vc_widths(N, VOX[1])
        self.assertTrue(torch.equal(vc_sensitivities(p, None, VOX, coil_dim=0),
                                    vc_sensitivities(p, widths, VOX, coil_dim=0)))
        self.assertTrue(torch.equal(vc_sensitivities(p, voxel_size=VOX, coil_dim=0),
                                    vc_sensitivities(p, widths, VOX, coil_dim=0)))
        self.assertTrue(torch.equal(virtual_coil_weights(p, psi, "a", voxel_size=VOX, coil_dim=0),
                                    virtual_coil_weights(p, psi, "a", widths_mm=widths, voxel_size=VOX, coil_dim=0)))
        with self.assertRaises(ValueError):
            vc_sensitivities(p, widths, coil_dim=0)                       # voxel size still required
        with self.assertRaises(ValueError):
            virtual_coil_weights(p, psi, "a", coil_dim=0)


class TestEstimators(unittest.TestCase):
    def _efficiency(self, est, maps):
        psi, _ = _psi()
        m, _, inside = _object()
        p = maps * m
        if est == "vc":
            bh = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0)
        else:
            bh, _ = espirit_sensitivities(p, psi, coil_dim=0)
        w = linear_combine(p, bh, psi, units="snr", coil_dim=0).weights
        return snr_efficiency(w, maps, psi, coil_dim=0)[inside]

    def test_criterion3_estimated_maps(self):
        # noise-free: SNR efficiency >= 0.98 at every object voxel, both estimators, both map families
        for est in ("vc", "espirit"):
            for opposed in (False, True):
                eff = self._efficiency(est, _maps(opposed))
                self.assertGreaterEqual(float(eff.min()), 0.98, (est, opposed, float(eff.min()), float(eff.median())))

    def test_vc_maps_equivariant_to_global_phase(self):
        m, _, _ = _object()
        p = _maps(True) * m
        a = np.exp(0.9j)
        b1 = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0)
        b2 = vc_sensitivities(a * p, WIDTHS, VOX, coil_dim=0)
        self.assertTrue(torch.allclose(b2, a * b1, atol=1e-10))

    def test_espirit_handles_leading_dims(self):
        psi, _ = _psi()
        m, _, _ = _object()
        p = _maps(False) * m
        one, ev = espirit_sensitivities(p, psi, coil_dim=0)
        two, ev2 = espirit_sensitivities(torch.stack([p, 2 * p]), psi, coil_dim=1)
        self.assertEqual(two.shape, (2,) + p.shape)
        self.assertEqual(ev2.shape, (2,) + p.shape[1:])
        r = (two[0] * one.conj()).sum(0)                                # same maps up to a per-voxel phase
        self.assertTrue(torch.allclose(r.abs(), (one.abs() ** 2).sum(0), atol=1e-8))


class TestGauges(unittest.TestCase):
    def _pair(self, opposed):
        psi, _ = _psi()
        b = _maps(opposed)
        (m1, _, inside), (m2, _, _) = _object(0), _object(1)
        return psi, b, m1, m2, inside

    def test_criterion3g_gauges_on_nondegenerate_maps(self):
        psi, b, m1, m2, inside = self._pair(False)
        for est in ("vc", "espirit"):
            for gauge in GAUGES:
                ys = []
                for m in (m1, m2):
                    p = b * m
                    maps = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0) if est == "vc" else \
                        espirit_sensitivities(p, psi, coil_dim=0)[0]
                    ys.append(_combine(p, maps, psi, gauge).image)
                ok, err, n_res = _gauge_ok(ys[0], ys[1], m1, m2, gauge, inside[0:1])
                self.assertTrue(ok, (est, gauge, err, n_res))

    def test_criterion3g_phase_adding_gauge_fails(self):
        # the 2026-12-07 sign error: the virtual coil adds the coil (and data) phases instead of cancelling them, so the
        # data's phase enters the output twice. Emulated by rotating the maps to conj(c) instead of c. For (a) and (b),
        # whose c depends on the data phase, a global data phase e^{i k} then changes the output by e^{2 i k} instead of
        # leaving it unchanged, and criterion 3g's phase check fails (for (b) through its expected constant). (c)'s c does not depend on the data phase; its sign
        # is checked by test_gauge_c_recovers_body_coil_gains.
        psi, b, m1, m2, inside = self._pair(False)
        k = np.exp(1.1j)

        def bad_combine(p, gauge):
            maps = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0)
            c = virtual_coil_weights(p, psi, gauge, widths_mm=WIDTHS, voxel_size=VOX, coil_dim=0).conj()
            s_ = (c * maps).sum(0, keepdim=True)
            return linear_combine(p, maps * s_.conj() / s_.abs(), psi, units="snr", coil_dim=0).image

        for gauge in ("a", "b"):
            y1, y2 = bad_combine(b * m1, gauge), bad_combine(k * b * m1, gauge)
            self.assertTrue(torch.allclose(y2[inside], k ** 2 * y1[inside], atol=1e-6 * float(y1.abs().max())), gauge)
            ok, err, n_res = _gauge_ok(bad_combine(b * m1, gauge), bad_combine(b * m2, gauge), m1, m2, gauge,
                                       inside[0:1])
            self.assertFalse(ok, (gauge, err, n_res))

    def test_gauge_c_recovers_body_coil_gains(self):
        # channels with one spatial profile and constant complex gains g0 (a body coil through several receive paths):
        # gauge (c)'s virtual coil is the SNR-optimal constant combine g0^H Psi^-1 p, coherent over all channels
        psi, _ = _psi()
        g = torch.Generator().manual_seed(12)
        g0 = torch.randn(NC, dtype=torch.cdouble, generator=g)
        m, _, inside = _object()
        y, x = _grid()
        p = g0.reshape(NC, 1, 1, 1) * (torch.exp(-(x ** 2 + y ** 2)) * m)
        c = virtual_coil_weights(p, psi, "c", coil_dim=0).reshape(NC)
        opt = torch.linalg.solve(psi, g0).conj()                       # v = g0^H Psi^-1 p
        cos = (c.conj() @ opt).abs() / (c.norm() * opt.norm())
        self.assertAlmostEqual(float(cos), 1.0, places=10)
        self.assertGreater(float(cos), float((c @ opt).abs() / (c.norm() * opt.norm())) + 0.05)   # not conj(c)
        g_est = psi @ c.conj()                                          # c = conj(Psi^-1 g)
        self.assertLess(abs(float(torch.angle(g_est[0]))), 1e-10)       # first gain real and positive
        self.assertGreater(float(g_est[0].real), 0)

    def test_global_phase_behaviour_after_gauging(self):
        # data and reference both rotated by e^{i alpha}: (a), (b) leave the output unchanged; (c) rotates it
        psi, b, m1, _, inside = self._pair(True)
        p = b * m1
        a = np.exp(1.1j)
        for gauge in GAUGES:
            y1 = _combine(p, vc_sensitivities(p, WIDTHS, VOX, coil_dim=0), psi, gauge).image
            y2 = _combine(a * p, vc_sensitivities(a * p, WIDTHS, VOX, coil_dim=0), psi, gauge).image
            expect = a * y1 if gauge == "c" else y1
            self.assertTrue(torch.allclose(y2[inside], expect[inside], atol=1e-8), gauge)

    def test_gauge_weights_and_real_positive_virtual_coil(self):
        # each gauge is a virtual coil v = sum_j c_j p_j; gauged maps make sum_j c_j b_j real and positive. (b) and (c)
        # use one constant c for the whole volume (no slice-to-slice jumps); (a) varies per voxel
        psi, b, m1, m2, _ = self._pair(False)
        p = torch.cat([b * m1, b * m2], dim=1)                         # (coil, 2 slices, y, x)
        maps = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0)
        for gauge in GAUGES:
            c = virtual_coil_weights(p, psi, gauge, widths_mm=WIDTHS, voxel_size=VOX, coil_dim=0)
            if gauge == "a":
                self.assertEqual(c.shape, p.shape)
            else:
                self.assertEqual(c.shape, (NC, 1, 1, 1))
            gm = apply_gauge(maps, p, psi, gauge, widths_mm=WIDTHS, voxel_size=VOX, coil_dim=0)
            s_ = (c * gm).sum(0)
            ok = s_.abs() > 1e-12
            self.assertLess(float((s_[ok].imag / s_[ok].abs()).abs().max()), 1e-10, gauge)
            self.assertTrue(bool((s_[ok].real > 0).all()), gauge)

    def test_unknown_gauge(self):
        psi, b, m1, _, _ = self._pair(False)
        with self.assertRaises(ValueError):
            apply_gauge(b, b * m1, psi, "d", coil_dim=0)

    def test_parker_fig2_case_report(self):
        # two opposed coils (Parker Fig. 2-like): equal magnitudes along y = 0 and opposite phases at x = 0, +-pi/3, so a
        # constant-weight virtual coil vanishes at points inside the object. Criterion 3g: residue counts per gauge are a
        # comparison, not pass/fail; the fixture must make (b) and (c) singular for the comparison to mean anything
        y, x = _grid()
        b = torch.stack([torch.exp(y) * torch.exp(3j * x), -torch.exp(-y) * torch.exp(-3j * x)]).unsqueeze(1)
        psi = torch.tensor([[1.0, 0.3j], [-0.3j, 1.0]], dtype=torch.cdouble)
        m, _, inside = _object()
        p = b * m
        maps = vc_sensitivities(p, WIDTHS, VOX, coil_dim=0)
        counts = {g: phase_residues(torch.angle(_combine(p, maps, psi, g).image), inside) for g in GAUGES}
        print("opposed-coil phase residues inside the object:", counts)
        self.assertGreater(counts["b"] + counts["c"], 0, counts)

if __name__ == "__main__":
    unittest.main()
