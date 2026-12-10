"""Linear coil combine with fixed sensitivity maps (lab coil-combine plan, Step 2: criteria 1-3, D6, D7, D11)."""
import unittest
import warnings

import numpy as np
import torch

from mritorch.coils import linear_combine, snr_efficiency

try:
    import ismrmrd  # noqa: F401
    HAS_IO = True
except ImportError:
    HAS_IO = False

NC = 8


def _psi(n_coil=NC, seed=1, imag=0.6):
    """Hermitian positive-definite covariance with large imaginary off-diagonals."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n_coil, n_coil, dtype=torch.float64, generator=g)
    b = torch.randn(n_coil, n_coil, dtype=torch.float64, generator=g)
    A = torch.eye(n_coil, dtype=torch.cdouble) + 0.4 * (a + 1j * imag / 0.4 * b) / n_coil ** 0.5
    return A @ A.conj().T, A


def _maps(n_coil=NC, shape=(1, 12, 12), seed=2):
    """Smooth complex maps (coil, z, y, x) with large inter-coil phase offsets."""
    g = torch.Generator().manual_seed(seed)
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n, dtype=torch.float64) for n in shape], indexing="ij")
    out = []
    for c in range(n_coil):
        ang = 2 * np.pi * c / n_coil
        mag = torch.exp(-((x - np.cos(ang)) ** 2 + (y - np.sin(ang)) ** 2))
        ph = float(torch.rand(1, generator=g)) * 2 * np.pi + 0.8 * x * np.cos(ang) + 0.5 * y
        out.append(mag * torch.exp(1j * ph))
    return torch.stack(out)


def _max_imag_rho(psi):
    d = psi.diagonal().real.sqrt()
    rho = psi / torch.outer(d, d)
    return float(rho.imag.abs().max())


class TestLinearCombine(unittest.TestCase):
    def test_units_default_rho_and_validated(self):
        psi, _ = _psi()
        b = _maps()
        default = linear_combine(b, b, psi, coil_dim=0)                    # D27: rho by default
        rho = linear_combine(b, b, psi, units="rho", coil_dim=0)
        self.assertTrue(torch.equal(default.image, rho.image))
        with self.assertRaises(ValueError):
            linear_combine(b, b, psi, units="magnitude", coil_dim=0)

    def test_linearity(self):
        # criterion 1: combine(a x + c z) = a combine(x) + c combine(z) for fixed maps
        psi, _ = _psi()
        b = _maps()
        g = torch.Generator().manual_seed(3)
        x = torch.randn(b.shape, dtype=torch.cdouble, generator=g)
        z = torch.randn(b.shape, dtype=torch.cdouble, generator=g)
        a, c = 0.7 - 1.3j, -2.1 + 0.4j
        for units in ("snr", "rho"):
            lhs = linear_combine(a * x + c * z, b, psi, units=units, coil_dim=0).image
            rhs = a * linear_combine(x, b, psi, units=units, coil_dim=0).image \
                + c * linear_combine(z, b, psi, units=units, coil_dim=0).image
            self.assertTrue(torch.allclose(lhs, rhs, atol=1e-12), units)

    def test_image_is_weights_applied_to_data(self):
        psi, _ = _psi()
        b = _maps()
        x = torch.randn(b.shape, dtype=torch.cdouble, generator=torch.Generator().manual_seed(4))
        for units in ("snr", "rho"):
            out = linear_combine(x, b, psi, units=units, coil_dim=0)
            self.assertEqual(out.weights.shape, b.shape)
            self.assertTrue(torch.allclose(out.image, (out.weights.conj() * x).sum(0), atol=1e-12))

    def test_snr_unit_weights_have_unit_noise_variance(self):
        # criterion 2, analytic: w^H Psi w = 1 per voxel
        psi, _ = _psi()
        self.assertGreater(_max_imag_rho(psi), 0.2)
        w = linear_combine(_maps(), _maps(), psi, units="snr", coil_dim=0).weights
        var = torch.einsum("j...,jk,k...->...", w.conj(), psi, w).real
        self.assertTrue(torch.allclose(var, torch.ones_like(var), atol=1e-12))

    def test_noise_monte_carlo(self):
        # criterion 2, Monte Carlo: Re and Im variances 0.5, uncorrelated, chi^2_2000 per voxel
        from scipy import stats
        psi, A = _psi()
        b = _maps(shape=(1, 16, 16))
        n_rep = 2000
        g = torch.Generator().manual_seed(5)
        white = torch.randn((n_rep,) + b.shape, dtype=torch.cdouble, generator=g)      # E|z|^2 = 1
        noise = torch.einsum("jk,rk...->rj...", A, white)                               # covariance A A^H = psi
        y = linear_combine(noise, b.unsqueeze(0), psi, units="snr", coil_dim=1).image.reshape(n_rep, -1)
        n_vox = y.shape[1]
        var_re = (y.real ** 2).mean(0)
        var_im = (y.imag ** 2).mean(0)
        corr = (y.real * y.imag).mean(0) / 0.5
        se = (2 * 0.25 / n_rep) ** 0.5 / n_vox ** 0.5          # SE of a pooled variance of N(0, 0.5)
        self.assertLess(abs(float(var_re.mean()) - 0.5), 5 * se)
        self.assertLess(abs(float(var_im.mean()) - 0.5), 5 * se)
        self.assertLess(abs(float(corr.mean())), 5 / (n_rep * n_vox) ** 0.5)
        for v in (var_re, var_im):
            p = stats.kstest((v * n_rep / 0.5).numpy(), stats.chi2(n_rep).cdf).pvalue
            self.assertGreater(p, 0.01)

    def test_efficiency_true_maps_and_negative_control(self):
        # criterion 3: true maps -> efficiency 1; conj(Psi^-1) weight order loses > 5 %
        psi, _ = _psi()
        b = _maps()
        out = linear_combine(b, b, psi, units="snr", coil_dim=0)
        eff = snr_efficiency(out.weights, b, psi, coil_dim=0)
        self.assertTrue(torch.allclose(eff, torch.ones_like(eff), atol=1e-12))
        w_bad = torch.einsum("jk,k...->j...", torch.linalg.inv(psi.conj()), b)
        eff_bad = snr_efficiency(w_bad, b, psi, coil_dim=0)
        self.assertLess(float(eff_bad.median()), 0.95)
        self.assertTrue(bool((eff_bad <= 1 + 1e-12).all()))

    def test_rho_units(self):
        # D7: maps normalized to sum |b|^2 = 1, so rho = m * root-sum-of-squares receive profile; rho = snr / scale
        psi, _ = _psi()
        b = _maps()
        m = torch.exp(1j * torch.linspace(0, 3, 144, dtype=torch.float64)).reshape(1, 12, 12) * 2.5
        p = b * m
        rss = b.abs().pow(2).sum(0).sqrt()
        for scale_maps in (1.0, 3.7):                          # map scale does not matter: normalized inside
            rho = linear_combine(p, scale_maps * b, psi, units="rho", coil_dim=0)
            self.assertTrue(torch.allclose(rho.image, m * rss, atol=1e-12))
        snr = linear_combine(p, b, psi, units="snr", coil_dim=0)
        self.assertTrue(torch.allclose(rho.image, snr.image / snr.scale, atol=1e-12))
        bn = b / rss
        q = torch.einsum("j...,jk,k...->...", bn.conj(), torch.linalg.inv(psi), bn).real
        self.assertTrue(torch.allclose(snr.scale, q.sqrt(), atol=1e-12))
        self.assertTrue(torch.allclose(snr.sigma_rho, 1 / q.sqrt(), atol=1e-12))

    def test_maps_broadcast_over_echoes(self):
        # D8: maps estimated once, applied to every echo
        psi, _ = _psi()
        b = _maps()
        x = torch.randn((5,) + b.shape, dtype=torch.cdouble, generator=torch.Generator().manual_seed(6))
        out = linear_combine(x, b.unsqueeze(0), psi, units="snr", coil_dim=1).image
        for e in range(5):
            self.assertTrue(torch.allclose(out[e], linear_combine(x[e], b, psi, units="snr", coil_dim=0).image))

    def test_zero_maps_give_zero_without_nan(self):
        psi, _ = _psi()
        b = _maps()
        b[:, :, :3] = 0
        x = torch.randn(b.shape, dtype=torch.cdouble, generator=torch.Generator().manual_seed(7))
        for units in ("snr", "rho"):
            out = linear_combine(x, b, psi, units=units, coil_dim=0)
            for t in (out.image, out.weights, out.scale):
                self.assertFalse(bool(torch.isnan(t).any()))
            self.assertTrue(bool((out.image[:, :3] == 0).all()))
            self.assertTrue(bool(torch.isinf(out.sigma_rho[:, :3]).all()))

    def test_coil_axis_mismatch_is_an_error(self):
        psi, _ = _psi()
        b = _maps()
        with self.assertRaises(ValueError):
            linear_combine(b.unsqueeze(0), b, psi, units="snr", coil_dim=1)      # maps' axis 1 is z, not coil

    def test_complex64_input(self):
        psi, _ = _psi()
        b = _maps().to(torch.cfloat)
        out = linear_combine(b, b, psi, units="snr", coil_dim=0)
        self.assertEqual(out.image.dtype, torch.cfloat)


@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestNoiseBandwidthCorrection(unittest.TestCase):
    """D11: Psi_corr = Psi_pre * (dwell_noise / dwell_acq) / relativeReceiverNoiseBandwidth, on by default."""

    @staticmethod
    def _ks(noise, rrnb=None, data=None, noise_dt=5.0, dt=1.6):
        import ismrmrd.xsd as xsd
        from mritorch.data import KSpace
        from mritorch.io import make_header
        header = make_header(encoded_matrix=(32, 16, 1), encoded_fov=(320.0, 160.0, 1.6))
        if rrnb is not None:
            header.acquisitionSystemInformation = xsd.acquisitionSystemInformationType(
                relativeReceiverNoiseBandwidth=rrnb)
        if data is None:
            data = torch.zeros((1, 1, 1, 1, 1, 1, noise.shape[0], 1, 16, 32), dtype=torch.cfloat)
        return KSpace(data=data, header=header, noise=noise, sample_time_us=dt, noise_sample_time_us=noise_dt)

    def test_correction_scales_by_inverse_rrnb_and_off_is_old_rule(self):
        from mritorch.coils import noise_covariance
        from mritorch.recon.cartesian import imaging_noise_covariance
        noise = torch.randn(4, 5000, dtype=torch.cfloat, generator=torch.Generator().manual_seed(8))
        ks = self._ks(noise, rrnb=0.8)
        old = noise_covariance(noise) * (5.0 / 1.6)
        self.assertTrue(torch.equal(imaging_noise_covariance(ks, noise_bandwidth_correction=False), old))
        self.assertTrue(torch.equal(imaging_noise_covariance(ks), old / 0.8))     # on by default, exact

    def test_missing_rrnb_warns_and_uses_factor_one(self):
        from mritorch.recon.cartesian import imaging_noise_covariance
        noise = torch.randn(4, 5000, dtype=torch.cfloat, generator=torch.Generator().manual_seed(9))
        ks = self._ks(noise)
        with self.assertWarns(UserWarning):
            cov = imaging_noise_covariance(ks)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            off = imaging_noise_covariance(ks, noise_bandwidth_correction=False)   # no warning when off
        self.assertTrue(torch.equal(cov, off))

    def test_correction_restores_unit_prewhitened_variance_through_a_filter(self):
        # prescan through an anti-aliasing filter |H|^2 (passband 1): its variance is v * mean|H|^2 = v * rRNB,
        # while imaging samples in the passband have variance v; the correction recovers v
        from mritorch.coils import prewhiten
        from mritorch.recon.cartesian import imaging_noise_covariance
        g = torch.Generator().manual_seed(10)
        n_coil, n_read, n_lines = 4, 256, 400
        f = torch.linspace(-1, 1, n_read, dtype=torch.float64)
        h2 = torch.where(f.abs() < 0.6, torch.ones_like(f), torch.cos((f.abs() - 0.6) / 0.4 * np.pi / 2) ** 2)
        rrnb = float(h2.mean())
        _, A = _psi(n_coil, seed=11)
        A = A.to(torch.cfloat)
        spec = torch.randn(n_coil, n_lines, n_read, dtype=torch.cfloat, generator=g) * h2.sqrt().to(torch.cfloat)
        noise = A @ torch.fft.ifft(spec, dim=-1, norm="ortho").reshape(n_coil, -1)
        img = torch.einsum("jk,k...->j...", A, torch.randn(n_coil, 64, 128, dtype=torch.cfloat, generator=g))
        ks = self._ks(noise, rrnb=rrnb, noise_dt=1.6, dt=1.6)
        for corr, expect in ((True, 1.0), (False, 1 / rrnb)):
            psi = imaging_noise_covariance(ks, noise_bandwidth_correction=corr)
            power = float((prewhiten(img, psi, coil_dim=0).abs() ** 2).mean())
            self.assertAlmostEqual(power, expect, delta=0.03)


if __name__ == "__main__":
    unittest.main()
