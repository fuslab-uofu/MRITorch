"""Slice-profile EPG CPMG T2 dictionary fits (copied/adapted from MPME `epg_t2_ref`, engine = mritorch.sim.epg)."""
import math
import sys
import unittest
from pathlib import Path

import torch

from mritorch.mapping.epg_t2 import slice_profile, cpmg_dictionary, fit_t2_epg, fit_t2_epg_ml

MPME_SRC = Path("/ceph/hifu/users/sadams/2026/MPME/src")
try:
    sys.path.insert(0, str(MPME_SRC))
    from mpme.epg_t2_ref import epg_cpmg_signal, simulate_slice_profile_flip_angles
    HAS_MPME = True
except Exception:                                                     # noqa: BLE001
    HAS_MPME = False
finally:
    if str(MPME_SRC) in sys.path:
        sys.path.remove(str(MPME_SRC))

ESP, NE = 8.2, 32


def _chi(a, sigma, n, gen):
    z = sigma * torch.randn(*a.shape, n, 2, generator=gen, dtype=torch.float64)
    z[..., 0, 0] += a
    return z.pow(2).sum((-1, -2)).sqrt()


@unittest.skipUnless(HAS_MPME, "MPME repository not available")
class TestAgainstMpme(unittest.TestCase):
    def test_slice_profile_matches(self):
        ex, ref, z = slice_profile()
        ex_m, ref_m, z_m = simulate_slice_profile_flip_angles()
        for a, b in ((ex, ex_m), (ref, ref_m), (z, z_m)):
            self.assertTrue(torch.allclose(a, b, atol=1e-10))

    def test_atoms_match_mpme_for_ideal_pulses(self):
        # the MPME CPMG simulator truncates high coherence orders, so it agrees only for exact 180 deg refocusing
        t2 = torch.tensor([20.0, 80.0, 400.0], dtype=torch.float64)
        d = cpmg_dictionary(t2, torch.tensor([1.0]), torch.tensor([math.inf]), esp_ms=ESP, n_echoes=NE, n_partitions=1)
        ref = epg_cpmg_signal(t2, torch.ones(3, dtype=torch.float64), t1_ms=1e12, esp_ms=ESP, n_echoes=NE,
                              n_partitions=1)
        self.assertTrue(torch.allclose(d["atoms"][0, 0], ref, atol=2e-6))


def _bloch_cpmg(t2, b1, esp=ESP, ne=NE, n_iso=4000, t1=math.inf, complex_out=False):
    """Brute-force isochromat CPMG (90_x, 180_y), dephasing spread over a full cycle per half echo spacing."""
    import numpy as np

    def rot(axis_phase, a):
        ux, uy = math.cos(axis_phase), math.sin(axis_phase)
        k = np.array([[0, 0, uy], [0, 0, -ux], [-uy, ux, 0]])
        return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k

    phi = np.linspace(0, 2 * np.pi, n_iso, endpoint=False)
    m = np.zeros((n_iso, 3))
    m[:, 2] = 1
    m = m @ rot(0.0, b1 * np.pi / 2).T
    e2 = math.exp(-esp / 2 / t2)
    e1 = math.exp(-esp / 2 / t1)

    def free(m):
        c, s = np.cos(phi), np.sin(phi)
        return np.stack([(m[:, 0] * c - m[:, 1] * s) * e2, (m[:, 0] * s + m[:, 1] * c) * e2,
                         1 + (m[:, 2] - 1) * e1], 1)                    # T1 recovery towards M0 = 1
    out = []
    for _ in range(ne):
        m = free(free(m) @ rot(np.pi / 2, b1 * np.pi).T)                 # tau/2, refocus about y, tau/2
        out.append(m[:, 0].mean() + 1j * m[:, 1].mean())
    out = torch.tensor(out, dtype=torch.complex128)
    return out if complex_out else out.abs()


class TestAgainstBloch(unittest.TestCase):
    def test_t1_recovery(self):
        d = cpmg_dictionary(torch.tensor([80.0]), torch.tensor([0.8]), torch.tensor([60.0]), esp_ms=ESP,
                            n_echoes=NE, n_partitions=1)
        self.assertTrue(torch.allclose(d["atoms"][0, 0, 0], _bloch_cpmg(80.0, 0.8, t1=60.0), atol=1e-5))

    def test_slice_profile_average(self):
        n_part = 5
        d = cpmg_dictionary(torch.tensor([80.0]), torch.tensor([1.0]), torch.tensor([500.0]), esp_ms=ESP,
                            n_echoes=NE, n_partitions=n_part)
        ex, _, _ = slice_profile(n_part)
        ref = torch.stack([_bloch_cpmg(80.0, (e / 90.0).item(), t1=500.0, complex_out=True) for e in ex]).mean(0).abs()
        self.assertTrue(torch.allclose(d["atoms"][0, 0, 0], ref, atol=1e-5))

    def test_imperfect_refocusing_matches_isochromat_simulation(self):
        b1 = torch.tensor([0.7, 1.0, 1.3], dtype=torch.float64)
        d = cpmg_dictionary(torch.tensor([80.0]), b1, torch.tensor([math.inf]), esp_ms=ESP, n_echoes=NE,
                            n_partitions=1)
        for i in range(3):
            self.assertTrue(torch.allclose(d["atoms"][0, i, 0], _bloch_cpmg(80.0, b1[i].item()), atol=1e-5), i)


class TestEpgFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t2 = torch.logspace(math.log10(5.0), math.log10(2000.0), 150, dtype=torch.float64)
        b1 = torch.linspace(0.6, 1.4, 17, dtype=torch.float64)
        cls.d = cpmg_dictionary(t2, b1, torch.tensor([1000.0]), esp_ms=ESP, n_echoes=NE, n_partitions=1)

    def test_noiseless_on_grid(self):
        atoms = self.d["atoms"][0]
        sel = [(3, 40), (8, 90), (12, 130)]
        mag = torch.stack([5.0 * atoms[b, t] for b, t in sel]).to(torch.float64)
        out = fit_t2_epg(mag, self.d)
        for k, (b, t) in enumerate(sel):
            self.assertAlmostEqual(out["t2"][k].item(), self.d["t2"][t].item(), places=6)
            self.assertAlmostEqual(out["b1"][k].item(), self.d["b1"][b].item(), places=6)
            self.assertAlmostEqual(out["s0"][k].item(), 5.0, places=4)

    def test_t1_index_selects_slab(self):
        d = cpmg_dictionary(self.d["t2"][::10], self.d["b1"][::4], torch.tensor([50.0, 3000.0]),
                            esp_ms=ESP, n_echoes=NE, n_partitions=1)
        mag = 2.0 * d["atoms"][0, 2, 7][None].to(torch.float64)
        out = fit_t2_epg(mag, d, t1_index=torch.tensor([0]))
        self.assertAlmostEqual(out["t2"][0].item(), d["t2"][7].item(), places=6)

    def test_ml_removes_noise_floor_bias(self):
        g = torch.Generator().manual_seed(0)
        b, t = 8, 70                                                     # B1 = 1.0, T2 ~ 60 ms
        a = 40.0 * self.d["atoms"][0, b, t].to(torch.float64)
        m = _chi(a.expand(300, -1), 1.0, 20, g)
        gauss = fit_t2_epg(m, self.d)["t2"].median().item()
        ml = fit_t2_epg_ml(m, self.d, sigma=1.0, n_coils=20)["t2"].median().item()
        true = self.d["t2"][t].item()
        self.assertGreater(abs(gauss / true - 1), 0.05)
        self.assertLess(abs(ml / true - 1), 0.02)

    def test_ml_rician_removes_noise_floor_bias(self):
        # one complex channel (a linear coil combine): Rician magnitudes, n_coils=1 (sub-plan P21). Echo-1 SNR 16 on
        # a ~1 % T2 grid (measured: Gaussian +12.7 %, ML -1.0 %, one grid step); at SNR 12 the ML median keeps ~-3 %
        # (as with n_coils=20), a finite-SNR ML bias
        t2 = torch.logspace(math.log10(30.0), math.log10(120.0), 140, dtype=torch.float64)
        d = cpmg_dictionary(t2, self.d["b1"], torch.tensor([1000.0]), esp_ms=ESP, n_echoes=NE, n_partitions=1)
        g = torch.Generator().manual_seed(1)
        b, t = 8, 70                                                     # B1 = 1.0, T2 ~ 60 ms
        a = 16.0 * d["atoms"][0, b, t].to(torch.float64)
        m = _chi(a.expand(300, -1), 1.0, 1, g)
        gauss = fit_t2_epg(m, d)["t2"].median().item()
        ml = fit_t2_epg_ml(m, d, sigma=1.0, n_coils=1)["t2"].median().item()
        true = d["t2"][t].item()
        self.assertGreater(abs(gauss / true - 1), 0.05)
        self.assertLess(abs(ml / true - 1), 0.02)

    def test_ml_far_from_init_and_widened_search(self):
        atoms, t2 = self.d["atoms"][0], self.d["t2"]
        m = (30.0 * atoms[8, 60])[None].to(torch.float64)
        # init 5 grid steps away: found inside the +-30 % window
        out = fit_t2_epg_ml(m, self.d, sigma=1e-3, n_coils=20, init_t2_index=torch.tensor([66]))
        self.assertAlmostEqual(out["t2"][0].item(), t2[60].item(), places=6)
        self.assertFalse(bool(out["edge_flag"][0]))
        # init > 30 % but < 100 % away: found by the widened search
        out = fit_t2_epg_ml(m, self.d, sigma=1e-3, n_coils=20, init_t2_index=torch.tensor([85]))
        self.assertAlmostEqual(out["t2"][0].item(), t2[60].item(), places=6)
        self.assertFalse(bool(out["edge_flag"][0]))
        # true T2 more than 2x the init: still on the widened window's edge -> flagged
        out = fit_t2_epg_ml(m, self.d, sigma=1e-3, n_coils=20, init_t2_index=torch.tensor([30]))
        self.assertTrue(bool(out["edge_flag"][0]))

    def test_edge_flag_at_dictionary_bound(self):
        d = cpmg_dictionary(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), self.d["b1"][8:9],
                            torch.tensor([1000.0]), esp_ms=ESP, n_echoes=NE, n_partitions=1)
        m = (10.0 * self.d["atoms"][0, 8, 0])[None].to(torch.float64)   # T2 = 5 ms, above the grid (1-3 ms)
        out = fit_t2_epg_ml(m, d, sigma=1e-3, n_coils=20)
        self.assertTrue(bool(out["edge_flag"][0]))


class TestEpgPortedAndRange(unittest.TestCase):
    """Behaviour tests ported from MPME tests/test_epg_t2_ref.py, plus range/flag checks."""

    @classmethod
    def setUpClass(cls):
        cls.t2 = torch.logspace(math.log10(5.0), math.log10(500.0), 200, dtype=torch.float64)
        cls.b1 = torch.linspace(0.6, 1.4, 33, dtype=torch.float64)
        cls.d = cpmg_dictionary(cls.t2, cls.b1, torch.tensor([1000.0]), esp_ms=ESP, n_echoes=NE, n_partitions=25)

    def test_meiboom_gill_stimulated_echo_bounce(self):
        d = cpmg_dictionary(torch.tensor([75.0]), torch.tensor([0.75, 1.0]), torch.tensor([1000.0]), esp_ms=ESP,
                            n_echoes=NE, n_partitions=51)
        sig = d["atoms"][0, 0, 0]
        self.assertGreater((sig[1] / sig[0]).item(), math.exp(-ESP / 75.0))
        ideal = cpmg_dictionary(torch.tensor([75.0]), torch.tensor([1.0]), torch.tensor([1000.0]), esp_ms=ESP,
                                n_echoes=NE, n_partitions=1)["atoms"][0, 0, 0]
        te = torch.arange(1, NE + 1, dtype=torch.float64) * ESP
        self.assertTrue(torch.allclose(ideal, torch.exp(-te / 75.0), atol=1e-5))

    def test_joint_recovery_off_grid(self):
        import numpy as np
        t2_true = torch.tensor([45.0, 70.0, 110.0, 220.0], dtype=torch.float64)
        b1_true = torch.tensor([0.75, 0.85, 1.15, 0.72], dtype=torch.float64)
        s0_true = torch.tensor([120.0, 250.0, 180.0, 310.0], dtype=torch.float64)
        sig = torch.stack([cpmg_dictionary(t2_true[i:i + 1], b1_true[i:i + 1], torch.tensor([1000.0]), esp_ms=ESP,
                                           n_echoes=NE, n_partitions=25)["atoms"][0, 0, 0] for i in range(4)])
        y = s0_true[:, None] * sig
        te = np.arange(1, NE + 1) * ESP
        mono = torch.tensor([-1.0 / np.polyfit(te, np.log(y[i].numpy()), 1)[0] for i in range(4)])
        self.assertGreater((abs(mono - t2_true) / t2_true).mean().item(), 0.10)
        out = fit_t2_epg(y, self.d)
        self.assertLess((abs(out["t2"] - t2_true) / t2_true).max().item(), 0.02)
        self.assertTrue(torch.allclose(out["s0"], s0_true, rtol=0.05))

    def test_long_t2_recovery(self):
        d = cpmg_dictionary(torch.logspace(math.log10(5.0), math.log10(2000.0), 150, dtype=torch.float64),
                            torch.tensor([0.9, 1.0, 1.1]), torch.tensor([3000.0]), esp_ms=ESP, n_echoes=NE,
                            n_partitions=1)
        t = int(torch.argmin(abs(d["t2"] - 1500.0)))
        out = fit_t2_epg((7.0 * d["atoms"][0, 1, t])[None], d)
        self.assertAlmostEqual(out["t2"][0].item(), d["t2"][t].item(), places=6)
        self.assertGreater(out["t2"][0].item(), 1400.0)

    def test_ml_equals_lsq_at_high_snr(self):
        g = torch.Generator().manual_seed(4)
        a = 1e4 * self.d["atoms"][0, 16, 120].to(torch.float64)
        m = _chi(a.expand(40, -1), 1.0, 20, g)
        lsq = fit_t2_epg(m, self.d)["t2"]
        ml = fit_t2_epg_ml(m, self.d, sigma=1.0, n_coils=20)
        self.assertTrue(torch.equal(ml["t2"], lsq))
        self.assertTrue(bool(ml["converged"].all()))

    def test_short_t2_start_and_wide_search(self):
        # T2 ~ 8 ms (ESP 8.2 ms) at low SNR: on raw magnitudes the least-squares match fits the noise floor and
        # starts at the top of the grid; the floor-corrected start does not, and the wide re-search triggers
        g = torch.Generator().manual_seed(6)
        t = int(torch.argmin(abs(self.t2 - 8.0)))
        a = 60.0 * self.d["atoms"][0, 16, t].to(torch.float64)
        m = _chi(a.expand(60, -1), 1.0, 20, g)
        self.assertGreater(fit_t2_epg(m, self.d)["t2"].median().item(), 100.0)
        low = fit_t2_epg_ml(m, self.d, sigma=1.0, n_coils=20)
        self.assertLess(low["t2"].median().item(), 50.0)
        self.assertTrue(bool(low["widened"].any()))
        # at moderate SNR the short T2 is recovered: within 10 % on this coarse test dictionary (200 T2 points,
        # 33 B1, 25 partitions; 8.8 % observed); exact with the production-size dictionary in the Step 5 GPU
        # experiment (300 x 70 x 51)
        m = _chi((200.0 * self.d["atoms"][0, 16, t].to(torch.float64)).expand(60, -1), 1.0, 20, g)
        high = fit_t2_epg_ml(m, self.d, sigma=1.0, n_coils=20)
        self.assertLess(abs(high["t2"].median().item() / self.t2[t].item() - 1), 0.10)


if __name__ == "__main__":
    unittest.main()
