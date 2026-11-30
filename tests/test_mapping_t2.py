"""Mono-exponential T2 fits: least squares (MATLAB 'exp1' replacement) and non-central-chi maximum likelihood."""
import unittest

import numpy as np
import torch

from mritorch.mapping import fit_monoexp, fit_monoexp_ml

TE = torch.arange(1, 33, dtype=torch.float64) * 8.2          # ME-SE, ESP 8.2 ms


def _chi_magnitude(a, sigma, n, gen):
    """Magnitudes of N-coil prewhitened RSS: signal a on one coil-direction, complex noise sigma per component."""
    z = sigma * torch.randn(*a.shape, n, 2, generator=gen, dtype=torch.float64)
    z[..., 0, 0] += a
    return z.pow(2).sum((-1, -2)).sqrt()


class TestMonoexpLsq(unittest.TestCase):
    def test_noiseless_recovery_and_include(self):
        t2 = torch.tensor([10.0, 60.0, 250.0, 1500.0], dtype=torch.float64)
        s = 3.0 * torch.exp(-TE[None] / t2[:, None])
        out = fit_monoexp(s, TE, include=slice(1, None))
        self.assertTrue(torch.allclose(out["t2"], t2, rtol=1e-6))
        self.assertTrue(torch.allclose(out["s0"], torch.full_like(t2, 3.0), rtol=1e-6))
        self.assertTrue(torch.all(out["err"] < 1e-8))

    def test_rmse_definition(self):
        g = torch.Generator().manual_seed(0)
        s = 2.0 * torch.exp(-TE / 80.0) + 0.01 * torch.randn(32, generator=g, dtype=torch.float64)
        out = fit_monoexp(s[None], TE, include=slice(1, None))
        model = out["s0"][0] * torch.exp(-TE[1:] / out["t2"][0])
        rmse = torch.sqrt(((s[1:] - model) ** 2).sum() / (31 - 2))
        self.assertAlmostEqual(out["err"][0].item(), rmse.item(), places=10)
        # Gauss-Newton optimum: no better point nearby
        for d in (0.999, 1.001):
            m2 = out["s0"][0] * torch.exp(-TE[1:] / (out["t2"][0] * d))
            self.assertGreaterEqual(((s[1:] - m2) ** 2).sum().item(), ((s[1:] - model) ** 2).sum().item())


class TestMonoexpMl(unittest.TestCase):
    def test_removes_noise_floor_bias(self):
        g = torch.Generator().manual_seed(1)
        n, sigma, t2 = 20, 1.0, 60.0
        a = 40.0 * torch.exp(-TE / t2)                          # late echoes far below the chi_40 floor (~6.3 sigma)
        m = _chi_magnitude(a.expand(400, -1), sigma, n, g)
        lsq = fit_monoexp(m, TE, include=slice(1, None))["t2"].median().item()
        ml = fit_monoexp_ml(m, TE, sigma=sigma, n_coils=n, include=slice(1, None))["t2"].median().item()
        self.assertGreater(abs(lsq / t2 - 1), 0.05)
        self.assertLess(abs(ml / t2 - 1), 0.02)

    def test_high_snr_limit_equals_lsq(self):
        g = torch.Generator().manual_seed(2)
        a = 1e4 * torch.exp(-TE / 120.0)
        m = _chi_magnitude(a.expand(50, -1), 1.0, 20, g)
        ml = fit_monoexp_ml(m, TE, sigma=1.0, n_coils=20, include=slice(1, None))["t2"]
        lsq = fit_monoexp(m, TE, include=slice(1, None))["t2"]
        self.assertTrue(torch.allclose(ml, lsq, rtol=2e-3))

    def test_rician_case(self):
        g = torch.Generator().manual_seed(3)
        a = 15.0 * torch.exp(-TE / 50.0)
        m = _chi_magnitude(a.expand(400, -1), 1.0, 1, g)
        ml = fit_monoexp_ml(m, TE, sigma=1.0, n_coils=1, include=slice(1, None))["t2"].median().item()
        self.assertLess(abs(ml / 50.0 - 1), 0.03)


class TestEndToEndRecon(unittest.TestCase):
    """Synthetic coil k-space -> reconstruct_cartesian (recon_cw order) -> sigma -> ML T2 (plan Step 5, D26)."""

    def _ks(self, seed=0):
        from mritorch.data import KSpace
        from mritorch.fft import ifftc
        from mritorch.geometry import Geometry
        from mritorch.io import make_header
        g = torch.Generator().manual_seed(seed)
        nc, ny, nx, os_, ne, ns = 20, 32, 32, 2, 16, 4
        te = torch.arange(1, ne + 1, dtype=torch.float64) * 8.2
        y, x = torch.meshgrid(torch.linspace(-1, 1, ny), torch.linspace(-os_, os_, nx * os_), indexing="ij")
        obj = ((x ** 2 + y ** 2) < 0.45).double()
        sens = torch.stack([torch.exp(-0.5 * ((x - np.cos(a)) ** 2 + (y - np.sin(a)) ** 2)) * torch.exp(1j * (0.4 * c + 0.3 * x))
                            for c, a in enumerate(np.linspace(0, 2 * np.pi, nc, endpoint=False))]).to(torch.complex128)
        A = (torch.eye(nc, dtype=torch.complex128) + 0.2 * torch.randn(nc, nc, dtype=torch.complex128, generator=g))
        decay = 3.0 * torch.exp(-te / 60.0)                                     # late echoes below the floor
        img = sens[None] * obj * decay[:, None, None, None]                     # (echo, coil, y, x)
        # scanner convention (D34): the image is the forward FFT of k-space
        k = ifftc(img[:, :, None].to(torch.complex64), dim=(-2, -1)).to(torch.complex128)    # (echo, coil, 1, y, x)
        shape = (ns, 1, 1, ne, 1, 1, nc, 1, ny, nx * os_)
        w = torch.randn(ns, ne, ny, nx * os_, nc, dtype=torch.complex128, generator=g)
        noise = (w @ A.T).permute(0, 1, 4, 2, 3).reshape(shape)                 # coil-correlated: n = A w
        data = (k.reshape(1, 1, 1, ne, 1, 1, nc, 1, ny, nx * os_) + noise).to(torch.complex64)
        nscan = (A @ torch.randn(nc, 30000, dtype=torch.complex128, generator=g)).to(torch.complex64)
        header = make_header(encoded_matrix=(nx * os_, ny, 1), encoded_fov=(400.0, 200.0, 5.0),
                             recon_matrix=(nx, ny, 1), recon_fov=(200.0, 200.0, 5.0))
        geom = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 1.0, 0.0),
                        slice_dir=(0.0, 0.0, 1.0), fov=(200.0, 200.0, 5.0), matrix=(nx, ny, 1))
        ks = KSpace(data=data, header=header, noise=nscan, geometry={i: geom for i in range(ns)},
                    sample_time_us=4.0, noise_sample_time_us=4.0)
        inner = ((x ** 2 + y ** 2) < 0.2)[:, nx * os_ // 2 - nx // 2: nx * os_ // 2 + nx // 2]
        outer = ((x ** 2 + y ** 2) > 1.2)[:, nx * os_ // 2 - nx // 2: nx * os_ // 2 + nx // 2]
        return ks, te, nc, inner, outer

    def test_ml_on_per_coil_window_recon(self):
        from mritorch.recon import reconstruct_cartesian
        from mritorch.mapping.noise import cartesian_noise_sigma, background_sigma
        ks, te, nc, inner, outer = self._ks()
        win = dict(window="tukey", window_params=[None, 1.0, 1.0])
        cw = reconstruct_cartesian(ks, combine="ci4", window_before_combine=True, **win)
        sigma = cartesian_noise_sigma(ks, window_before_combine=True, **win)
        mag = abs(cw.data[:, 0, 0, :, 0, 0, 0]).to(torch.float64).movedim(1, -1)   # (slice, y, x, echo)
        ml = fit_monoexp_ml(mag[:, inner], te, sigma=sigma, n_coils=nc)
        self.assertTrue(bool(ml["converged"].all()))
        self.assertLess(abs(ml["t2"].median().item() / 60.0 - 1), 0.02)
        lsq = fit_monoexp(mag[:, inner], te)["t2"].median().item()
        self.assertGreater(abs(lsq / 60.0 - 1), 0.05)                          # the bias the correction removes
        bg = background_sigma(mag[:, outer], torch.ones_like(mag[:, outer], dtype=torch.bool), nc)
        self.assertAlmostEqual(bg / sigma, 1.0, delta=0.1)
        # window after the combine (MATLAB order): inside the object the CI4 phase is smooth, so the window keeps
        # the noise-floor mean but shrinks its spread; the chi model with sigma no longer fits and ML T2 is biased.
        # (In the background the CI4 phase is random and the floor averages down, so a background check cannot
        # detect this.)
        post = reconstruct_cartesian(ks, combine="ci4", window_before_combine=False, **win)
        pmag = abs(post.data[:, 0, 0, :, 0, 0, 0]).to(torch.float64).movedim(1, -1)
        t2_post = fit_monoexp_ml(pmag[:, inner], te, sigma=sigma, n_coils=nc)["t2"].median().item()
        self.assertGreater(abs(t2_post / 60.0 - 1), 0.10)

if __name__ == "__main__":
    unittest.main()
