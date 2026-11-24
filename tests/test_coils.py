import unittest

import numpy as np
import torch

from mritorch.coils import noise_covariance, prewhiten, sos, optimal_combine, ci4_combine, virtual_coil_combine
from mritorch.recon.corrections import drift_correction


def _correlated_noise(n_coil=4, n=200000, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n_coil, n_coil, dtype=torch.cdouble, generator=g) * 0.3 + torch.eye(n_coil)
    white = torch.randn(n_coil, n, dtype=torch.cdouble, generator=g)
    return A @ white, A @ A.conj().T * 1.0  # complex normal has E|z|^2 = 1


def _coil_images(n_coil=4, shape=(1, 32, 32), seed=0):
    g = torch.Generator().manual_seed(seed)
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    obj = ((x ** 2 + y ** 2) < 0.6).to(torch.cfloat) * torch.exp(1j * 0.5 * x)
    sens = []
    for c in range(n_coil):
        ang = 2 * np.pi * c / n_coil
        cx, cy = np.cos(ang), np.sin(ang)
        mag = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2))
        sens.append(mag * torch.exp(1j * (c + 0.3 * y)))
    sens = torch.stack(sens)  # (coil, z, y, x)
    return sens * obj, obj, sens


class TestNoise(unittest.TestCase):
    def test_covariance(self):
        noise, cov = _correlated_noise()
        est = noise_covariance(noise)
        self.assertTrue(torch.allclose(est, cov, atol=0.05))
        # matches numpy (rows are variables)
        self.assertTrue(np.allclose(est.numpy(), np.cov(noise.numpy())))

    def test_prewhiten(self):
        noise, _ = _correlated_noise()
        cov = noise_covariance(noise)
        white = prewhiten(noise, cov, coil_dim=0)
        self.assertTrue(torch.allclose(noise_covariance(white), torch.eye(4, dtype=cov.dtype), atol=1e-6))


class TestCombine(unittest.TestCase):
    def test_sos(self):
        im = torch.randn(3, 2, 4, 5, dtype=torch.cfloat)
        self.assertTrue(torch.allclose(sos(im), torch.sqrt((abs(im) ** 2).sum(-4))))

    def test_optimal_identity_cov_is_sos(self):
        coil_im, _, _ = _coil_images()
        out = optimal_combine(coil_im, torch.eye(4))
        self.assertTrue(torch.allclose(abs(out), sos(coil_im), atol=1e-5))

    def test_ci4_multi_echo_phase(self):
        coil_im, obj, _ = _coil_images()
        dphi = 0.7
        echoes = torch.stack([coil_im, coil_im * np.exp(1j * dphi)])  # (echo, coil, z, y, x)
        cov = torch.eye(4) + 0.1
        out = ci4_combine(echoes, cov, coil_dim=1, echo_dim=0)
        mask = abs(obj) > 0
        # echo 1 is phase-referenced to itself (zero phase); echo 2 carries dphi
        self.assertTrue(torch.allclose(torch.angle(out[0])[mask], torch.zeros(()), atol=1e-4))
        self.assertTrue(torch.allclose(torch.angle(out[1])[mask], torch.tensor(dphi), atol=1e-4))
        self.assertTrue(torch.allclose(abs(out[0]), abs(out[1]), atol=1e-5))

    def test_ci4_dynamic_phase(self):
        coil_im, obj, _ = _coil_images()
        phases = torch.tensor([0.0, 0.2, -0.4])
        dyn = coil_im[None] * torch.exp(1j * phases)[:, None, None, None, None]
        out = ci4_combine(dyn, torch.eye(4), coil_dim=1, time_dim=0)
        mask = abs(obj[0]) > 0
        for t, p in enumerate(phases):
            self.assertTrue(torch.allclose(torch.angle(out[t, 0])[mask], p, atol=1e-4))

    def test_virtual_coil_magnitude(self):
        coil_im, obj, _ = _coil_images(shape=(1, 48, 48))
        out = virtual_coil_combine(coil_im, torch.eye(4, dtype=torch.cfloat))
        mask = abs(obj) > 0
        self.assertGreater(float(np.corrcoef(abs(out[mask]), sos(coil_im)[mask])[0, 1]), 0.99)

    def test_virtual_coil_removes_smooth_phase(self):
        # vcCombinePH references phase to smoothed images, so a global phase
        # (or any slowly varying phase) does not reach the output
        coil_im, _, _ = _coil_images(shape=(1, 48, 48))
        cov = torch.eye(4, dtype=torch.cfloat)
        a = virtual_coil_combine(coil_im, cov)
        b = virtual_coil_combine(coil_im * np.exp(1j * 1.2), cov)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_virtual_coil_single_frame_dispatch(self):
        coil_im, _, _ = _coil_images()
        a = ci4_combine(coil_im, torch.eye(4, dtype=torch.cfloat))
        b = virtual_coil_combine(coil_im, torch.eye(4, dtype=torch.cfloat))
        self.assertTrue(torch.allclose(a, b))


class TestDrift(unittest.TestCase):
    def test_removes_global_phase(self):
        ks = torch.randn(1, 4, 8, 16, dtype=torch.cfloat).expand(10, 4, 8, 16).clone()  # (rep, coil, ky, kx)
        drift = torch.linspace(0, 1, 10)
        drifted = ks * torch.exp(1j * drift)[:, None, None, None]
        out = drift_correction(drifted, time_dim=0, average_dims=(1, 2, 3), n_baseline=1)
        self.assertTrue(torch.allclose(out, ks, atol=1e-5))


class TestFixedWeightCombine(unittest.TestCase):
    """Coherent combine with spatially constant weights (body coil read out on two receive paths)."""

    def test_recovers_object_and_weights(self):
        from mritorch.coils import fixed_weight_combine
        g = torch.Generator().manual_seed(0)
        y, x = torch.meshgrid(torch.linspace(-1, 1, 40), torch.linspace(-1, 1, 40), indexing="ij")
        obj = torch.exp(-((x ** 2 + y ** 2) / 0.5)) * torch.exp(1j * 0.4 * x)
        gain = torch.tensor([0.78, 1.0 * torch.exp(torch.tensor(-2.5j)).item()], dtype=torch.cfloat)
        psi = torch.tensor([[1.0, 0.05], [0.05, 1.5]], dtype=torch.cfloat)
        L = torch.linalg.cholesky(psi)
        noise = 0.01 * (L @ torch.randn(2, 40 * 40, dtype=torch.cfloat, generator=g)).reshape(2, 40, 40)
        coils = gain[:, None, None] * obj + noise
        mask = obj.abs() > 0.3
        b, w = fixed_weight_combine(coils, psi, mask, coil_dim=0)
        # combined image proportional to the object (up to a global complex constant)
        ratio = b[mask] / obj[mask]
        self.assertLess((ratio.abs().std() / ratio.abs().mean()).item(), 0.02)
        # weights collinear with Psi^-1 g
        wo = torch.linalg.solve(psi, gain)
        cos = abs(torch.vdot(w, wo)) / (torch.linalg.vector_norm(w) * torch.linalg.vector_norm(wo))
        self.assertGreater(cos.item(), 0.999)

    def test_noise_normalised(self):
        from mritorch.coils import fixed_weight_combine
        g = torch.Generator().manual_seed(1)
        psi = torch.tensor([[2.0, 0.3], [0.3, 1.0]], dtype=torch.cfloat)
        L = torch.linalg.cholesky(psi)
        pure = (L @ torch.randn(2, 200000, dtype=torch.cfloat, generator=g)).reshape(2, 400, 500)
        signal = torch.ones(2, 400, 500, dtype=torch.cfloat) * torch.tensor([1.0, 0.5j])[:, None, None]
        _, w = fixed_weight_combine(signal + 1e-6, psi, torch.ones(400, 500, dtype=torch.bool), coil_dim=0)
        out = torch.einsum("c,c...->...", w.conj(), pure)
        self.assertAlmostEqual((abs(out) ** 2).mean().item(), 1.0, delta=0.02)   # unit complex noise variance

    def test_complex_covariance_default_coil_dim_and_broadcast_mask(self):
        from mritorch.coils import fixed_weight_combine
        g = torch.Generator().manual_seed(2)
        psi = torch.tensor([[1.0, 0.3 + 0.4j], [0.3 - 0.4j, 2.0]], dtype=torch.cfloat)
        gain = torch.tensor([1.0, 0.6 * torch.exp(torch.tensor(1.2j)).item()], dtype=torch.cfloat)
        obj = torch.rand(3, 1, 30, 30, generator=g) + 0.5                  # (slice, z, y, x)
        L = torch.linalg.cholesky(psi)
        noise = 1e-3 * (L @ torch.randn(2, 3 * 30 * 30, dtype=torch.cfloat, generator=g)).reshape(2, 3, 1, 30, 30)
        coils = (gain[:, None, None, None, None] * obj + noise).movedim(0, 1)          # (slice, coil, z, y, x)
        mask = torch.ones(1, 30, 30, dtype=torch.bool)                     # broadcasts over slices
        _, w = fixed_weight_combine(coils.movedim(1, -4), psi, mask)      # default coil_dim=-4
        wo = torch.linalg.solve(psi, gain)
        cos = abs(torch.vdot(w, wo)) / (torch.linalg.vector_norm(w) * torch.linalg.vector_norm(wo))
        self.assertGreater(cos.item(), 0.9999)
        wt = torch.linalg.solve(psi.T, gain)                               # transposed-Psi mistake differs
        cos_t = abs(torch.vdot(wo, wt)) / (torch.linalg.vector_norm(wo) * torch.linalg.vector_norm(wt))
        self.assertLess(cos_t.item(), 0.99)

    def test_empty_mask_raises(self):
        from mritorch.coils import fixed_weight_combine
        with self.assertRaises(ValueError):
            fixed_weight_combine(torch.ones(2, 4, 4, dtype=torch.cfloat), torch.eye(2, dtype=torch.cfloat),
                                 torch.zeros(4, 4, dtype=torch.bool), coil_dim=0)


if __name__ == "__main__":
    unittest.main()
