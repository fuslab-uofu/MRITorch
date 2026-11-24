"""Magnitude noise model (non-central chi) and sigma helpers in mritorch.mapping.noise."""
import unittest

import numpy as np
import torch

from mritorch.mapping.noise import log_bessel_i, bessel_ratio, ncchi_logpdf, background_sigma

try:
    import scipy.special as sp
    import scipy.stats as st
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@unittest.skipUnless(HAS_SCIPY, "requires scipy")
class TestBessel(unittest.TestCase):
    def test_log_bessel_matches_scipy(self):
        z = np.logspace(-4, 5, 400)
        for nu in (0, 1, 2, 5, 19, 20, 39):
            ref = np.log(sp.ive(nu, z)) + z
            got = log_bessel_i(nu, torch.from_numpy(z)).numpy()
            ok = np.isfinite(ref)
            self.assertTrue(np.allclose(got[ok], ref[ok], rtol=1e-9, atol=1e-9), (nu, np.abs(got - ref)[ok].max()))

    def test_ratio_matches_scipy(self):
        z = np.logspace(-4, 5, 400)
        for nu in (0, 1, 19):
            ref = sp.ive(nu + 1, z) / sp.ive(nu, z)
            got = bessel_ratio(nu, torch.from_numpy(z)).numpy()
            self.assertTrue(np.allclose(got, ref, rtol=1e-9, atol=1e-12), nu)

    def test_gradient_is_finite_and_correct(self):
        z = torch.tensor([1e-3, 0.5, 7.0, 300.0, 4e4], dtype=torch.float64, requires_grad=True)
        log_bessel_i(19, z).sum().backward()
        ref = sp.ive(20, z.detach().numpy()) / sp.ive(19, z.detach().numpy()) + 19 / z.detach().numpy()
        self.assertTrue(np.allclose(z.grad.numpy(), ref, rtol=1e-8))


@unittest.skipUnless(HAS_SCIPY, "requires scipy")
class TestNcChi(unittest.TestCase):
    def test_matches_scipy_ncx2_change_of_variables(self):
        # m = sqrt(sum |z_c|^2), z_c complex Gaussian, per-component variance sigma^2, total signal energy A^2:
        # (m / sigma)^2 ~ ncx2(df = 2N, nc = (A / sigma)^2)  =>  p(m) = ncx2.pdf(m^2/s^2) * 2 m / s^2
        sigma = 0.7
        for n in (1, 2, 20):
            for a in (0.0, 0.3, 2.0, 15.0):
                m = np.linspace(0.05, a + 12 * sigma + 3 * np.sqrt(n), 50)
                ref = st.ncx2.logpdf(m ** 2 / sigma ** 2, 2 * n, (a / sigma) ** 2) + np.log(2 * m / sigma ** 2) \
                    if a > 0 else st.chi2.logpdf(m ** 2 / sigma ** 2, 2 * n) + np.log(2 * m / sigma ** 2)
                got = ncchi_logpdf(torch.from_numpy(m), torch.tensor(a, dtype=torch.float64), sigma, n).numpy()
                ok = np.isfinite(ref)
                self.assertTrue(np.allclose(got[ok], ref[ok], rtol=1e-7, atol=1e-7), (n, a))

    def test_n1_is_rice(self):
        m = np.linspace(0.01, 6, 40)
        got = ncchi_logpdf(torch.from_numpy(m), torch.tensor(1.5, dtype=torch.float64), 0.8, 1).numpy()
        self.assertTrue(np.allclose(got, st.rice.logpdf(m, 1.5 / 0.8, scale=0.8), rtol=1e-8))

    def test_normalised(self):
        m = torch.linspace(1e-6, 40, 200001, dtype=torch.float64)
        for a in (0.0, 1.0, 8.0):
            p = ncchi_logpdf(m, torch.tensor(a, dtype=torch.float64), 1.0, 20).exp()
            self.assertAlmostEqual(torch.trapezoid(p, m).item(), 1.0, places=6)


class TestBackgroundSigma(unittest.TestCase):
    def test_unbiased_on_central_chi(self):
        g = torch.Generator().manual_seed(0)
        sigma = 0.37
        for n in (1, 20):
            z = sigma * torch.randn(200000, n, 2, generator=g, dtype=torch.float64)
            m = z.pow(2).sum((-1, -2)).sqrt()
            est = background_sigma(m, torch.ones_like(m, dtype=torch.bool), n_coils=n)
            self.assertAlmostEqual(est / sigma, 1.0, delta=0.005)



class TestCartesianSigma(unittest.TestCase):
    """sigma of self-referenced CI4 images vs Monte Carlo through reconstruct_cartesian (plan Step 5)."""

    def _ks(self, n_lines_missing=4, seed=0, n_rep=6):
        from mritorch.data import KSpace
        from mritorch.geometry import Geometry
        from mritorch.io import make_header
        nc = 8
        g = torch.Generator().manual_seed(seed)
        A = torch.eye(nc, dtype=torch.cfloat) + 0.3 * torch.randn(nc, nc, dtype=torch.cfloat, generator=g)
        shape = (n_rep, 1, 1, 3, 1, 1, nc, 1, 16, 32)
        data = (torch.randn(shape, dtype=torch.cfloat, generator=g).movedim(6, -1) @ A.T).movedim(-1, 6)
        data[..., :n_lines_missing, :] = 0                                # partial Fourier: lines never acquired
        noise = 2.0 * (A @ torch.randn(nc, 40000, dtype=torch.cfloat, generator=g))   # dwell 1 vs imaging 4
        header = make_header(encoded_matrix=(32, 16, 1), encoded_fov=(320.0, 160.0, 1.6),
                             recon_matrix=(16, 16, 1), recon_fov=(160.0, 160.0, 1.6))
        geom = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 0.0, 1.0),
                        slice_dir=(0.0, -1.0, 0.0), fov=(160.0, 160.0, 1.6), matrix=(16, 16, 1))
        return KSpace(data=data, header=header, noise=noise, geometry={i: geom for i in range(n_rep)},
                      sample_time_us=4.0, noise_sample_time_us=1.0), nc

    def _check(self, **kw):
        from mritorch.recon import reconstruct_cartesian
        from mritorch.mapping.noise import cartesian_noise_sigma
        ks, nc = self._ks()
        im = reconstruct_cartesian(ks, combine="ci4", **kw)
        kw = dict(kw)
        sigma = cartesian_noise_sigma(ks, window_before_combine=kw.pop("window_before_combine", False), **kw)
        power = (abs(im.data.to(torch.complex128)) ** 2).mean().item()        # central chi: E m^2 = 2 N sigma^2
        self.assertAlmostEqual(power / (2 * nc * sigma ** 2), 1.0, delta=0.04)
        return sigma

    def test_partial_fourier_no_window(self):
        s = self._check()
        self.assertAlmostEqual(s, (0.5 * 12 / 16) ** 0.5, places=6)

    def test_partial_fourier_per_coil_window(self):
        s = self._check(window="tukey", window_params=[None, 1.0, 1.0], window_before_combine=True)
        self.assertLess(s, (0.5 * 12 / 16) ** 0.5)

    def test_post_combine_window_is_rejected(self):
        from mritorch.mapping.noise import cartesian_noise_sigma
        ks, _ = self._ks()
        with self.assertRaises(ValueError):
            cartesian_noise_sigma(ks, window="tukey", window_params=[None, 1.0, 1.0], window_before_combine=False)


class TestNoiseEdgeCases(unittest.TestCase):
    def test_window_flag_is_required(self):
        from mritorch.mapping.noise import cartesian_noise_sigma
        ks, _ = TestCartesianSigma()._ks()
        with self.assertRaises(TypeError):
            cartesian_noise_sigma(ks, window="tukey", window_params=[None, 1.0, 1.0])

    def test_zero_magnitude_is_finite(self):
        out = ncchi_logpdf(torch.tensor([0.0, 1.0], dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64), 1.0, 20)
        self.assertTrue(torch.isfinite(out).all())

    def test_phase_oversampling_crop_branch(self):
        """Full ky sampling, 20 encoded lines cropped to 16: Monte Carlo vs predicted sigma."""
        from mritorch.recon import reconstruct_cartesian
        from mritorch.mapping.noise import cartesian_noise_sigma
        from mritorch.data import KSpace
        from mritorch.io import make_header
        from mritorch.geometry import Geometry
        nc = 8
        g = torch.Generator().manual_seed(5)
        data = torch.randn(6, 1, 1, 3, 1, 1, nc, 1, 20, 32, dtype=torch.cfloat, generator=g)
        noise = 2.0 * torch.randn(nc, 40000, dtype=torch.cfloat, generator=g)
        header = make_header(encoded_matrix=(32, 20, 1), encoded_fov=(320.0, 200.0, 1.6),
                             recon_matrix=(16, 16, 1), recon_fov=(160.0, 160.0, 1.6))
        geom = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 0.0, 1.0),
                        slice_dir=(0.0, -1.0, 0.0), fov=(160.0, 160.0, 1.6), matrix=(16, 16, 1))
        ks = KSpace(data=data, header=header, noise=noise, geometry={i: geom for i in range(6)},
                    sample_time_us=4.0, noise_sample_time_us=1.0)
        win = dict(window="tukey", window_params=[None, 1.0, 1.0])
        im = reconstruct_cartesian(ks, combine="ci4", window_before_combine=True, **win)
        self.assertEqual(im.data.shape[-2], 16)
        sigma = cartesian_noise_sigma(ks, window_before_combine=True, **win)
        power = (abs(im.data.to(torch.complex128)) ** 2).mean().item()
        self.assertAlmostEqual(power / (2 * nc * sigma ** 2), 1.0, delta=0.04)


if __name__ == "__main__":
    unittest.main()
