"""RD-NLS-PR inversion-recovery T1 fit (port of FUSLab_SA/hodeen/IRfun rdNlsPr via fitT1_IR 'Magnitude')."""
import unittest

import numpy as np
import torch

from mritorch.mapping import fit_t1_rdnls_pr

TI = np.array([25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 3000.0])


def rdnlspr_reference(data, ti, t1_grid=np.arange(1.0, 5001.0), zoom_len=21):
    """Direct per-voxel NumPy transcription of MATLAB rdNlsPr (grid, nbrOfZoom = 2)."""
    order = np.argsort(ti, kind="stable")
    t = ti[order]
    d = np.asarray(data, float)[order]
    n = len(t)
    the_exp = np.exp(-t[:, None] / t1_grid[None, :])
    rho_norm = (the_exp ** 2).sum(0) - (the_exp.sum(0) ** 2) / n
    min_ind = int(np.argmin(d)) + 1                                        # MATLAB 1-based
    out = []
    for ii in (1, 2):
        k = min_ind if ii == 1 else min_ind - 1
        dt = d * np.concatenate([-np.ones(k), np.ones(n - k)])
        ysum = dt.sum()
        rho_ty = dt @ the_exp - the_exp.sum(0) * ysum / n
        ind = int(np.argmax(np.abs(rho_ty) ** 2 / rho_norm))
        grid = t1_grid
        if 0 < ind < len(grid) - 1:
            grid = np.linspace(grid[ind - 1], grid[ind + 1], zoom_len)
        elif ind == 0:
            grid = np.linspace(grid[0], grid[2], zoom_len)
        else:
            grid = np.linspace(grid[-3], grid[-1], zoom_len)
        e = np.exp(-t[:, None] / grid[None, :])
        rn = (e ** 2).sum(0) - (e.sum(0) ** 2) / n
        rt = dt @ e - e.sum(0) * ysum / n
        ind = int(np.argmax(np.abs(rt) ** 2 / rn))
        b = rt[ind] / rn[ind]
        a = (ysum - b * e[:, ind].sum()) / n
        model = a + b * np.exp(-t / grid[ind])
        res = np.linalg.norm(1 - model / dt) / np.sqrt(n)
        out.append((grid[ind], b, a, res, k))
    j = int(np.argmin([o[3] for o in out]))
    return out[j]


def ir_signal(t1, a=1.0, b=-2.0, ti=TI):
    return np.abs(a + b * np.exp(-ti[None, :] / np.asarray(t1, float)[:, None]))


class TestRdNlsPr(unittest.TestCase):
    def test_matches_reference_transcription(self):
        rng = np.random.default_rng(3)
        t1 = rng.uniform(20, 4000, 60)
        data = ir_signal(t1, a=rng.uniform(0.5, 2, 60)[:, None], b=-rng.uniform(1.2, 2.0, 60)[:, None])
        data = np.abs(data + 0.02 * rng.standard_normal(data.shape))
        data[0] = ir_signal([4900.0])[0]                                    # edge of the grid
        data[1] = ir_signal([30.0])[0]                                      # minimum at the first TI
        out = fit_t1_rdnls_pr(torch.from_numpy(data), torch.from_numpy(TI))
        for v in range(len(data)):
            t1r, br, ar, resr, kr = rdnlspr_reference(data[v], TI)
            self.assertAlmostEqual(out["t1"][v].item(), t1r, places=9, msg=v)
            self.assertAlmostEqual(out["b"][v].item(), br, places=6, msg=v)
            self.assertAlmostEqual(out["a"][v].item(), ar, places=6, msg=v)
            self.assertAlmostEqual(out["res"][v].item(), resr, places=9, msg=v)
            self.assertEqual(int(out["idx"][v]), kr, msg=v)

    def test_noiseless_recovery(self):
        t1 = np.array([50.0, 137.5, 400.0, 812.3, 1500.0, 3000.0])
        out = fit_t1_rdnls_pr(torch.from_numpy(ir_signal(t1)), torch.from_numpy(TI))
        rel = np.abs(out["t1"].numpy() - t1) / t1
        self.assertLess(rel.max(), 2e-3)

    def test_noisy_recovery_snr100(self):
        rng = np.random.default_rng(0)
        for t1 in (50.0, 300.0, 1000.0, 3000.0):
            data = ir_signal(np.full(400, t1))
            data = np.abs(data + 0.01 * rng.standard_normal(data.shape))     # SNR 100 relative to M0 = 1
            est = fit_t1_rdnls_pr(torch.from_numpy(data), torch.from_numpy(TI))["t1"].numpy()
            self.assertLess(abs(np.median(est) / t1 - 1), 0.01, t1)

    def test_shape_and_unsorted_ti(self):
        data = ir_signal(np.array([300.0, 900.0])).reshape(2, 1, 8)
        perm = np.array([7, 0, 3, 1, 6, 2, 5, 4])
        out = fit_t1_rdnls_pr(torch.from_numpy(data[..., perm]), torch.from_numpy(TI[perm]))
        self.assertEqual(tuple(out["t1"].shape), (2, 1))
        self.assertTrue(np.allclose(out["t1"].numpy().ravel(), [300.0, 900.0], rtol=2e-3))

    def test_chunking_does_not_change_results(self):
        rng = np.random.default_rng(1)
        data = np.abs(ir_signal(rng.uniform(50, 3000, 37)) + 0.05 * rng.standard_normal((37, 8)))
        a = fit_t1_rdnls_pr(torch.from_numpy(data), torch.from_numpy(TI), chunk=5)
        b = fit_t1_rdnls_pr(torch.from_numpy(data), torch.from_numpy(TI), chunk=1000)
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)


if __name__ == "__main__":
    unittest.main()
