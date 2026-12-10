"""reconstruct_cartesian(combine='linear') and its noise model (lab coil-combine plan, Step 4; D8, D11-D15, D23)."""
import unittest

import numpy as np
import torch

from mritorch.fft import fftc, ifftc
from mritorch.utils.array import crop_to_size, mirror_about_centre

try:
    import ismrmrd  # noqa: F401
    HAS_IO = True
except ImportError:
    HAS_IO = False

if HAS_IO:
    import ismrmrd.xsd as xsd
    from mritorch.coils import apply_gauge, linear_combine, vc_sensitivities
    from mritorch.coils.sensitivities import legacy_vc_widths
    from mritorch.data import KSpace
    from mritorch.filters import apply_window
    from mritorch.geometry import Geometry
    from mritorch.io import make_header
    from mritorch.mapping.noise import cartesian_noise_sigma
    from mritorch.recon import reconstruct_cartesian
    from mritorch.recon.cartesian import imaging_noise_covariance

NC = 6
NX, NY = 32, 16                                  # encoded: 2x readout oversampling, recon 16 x 16
VOX = (10.0, 10.0)                               # mm (encoded FOV 320 x 160)
WIDTHS = (40.0, 40.0)
WIN = dict(window="tukey", window_params=[None, 1.0, 1.0])


def _geom():
    return Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 0.0, 1.0),
                    slice_dir=(0.0, -1.0, 0.0), fov=(160.0, 160.0, 1.6), matrix=(16, 16, 1))


def _psi_A(seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.eye(NC, dtype=torch.cfloat) + 0.3 * torch.randn(NC, NC, dtype=torch.cfloat, generator=g)
    return A


def _ks(data, noise, rrnb=0.8, n_slice=1):
    header = make_header(encoded_matrix=(NX, NY, 1), encoded_fov=(320.0, 160.0, 1.6),
                         recon_matrix=(16, 16, 1), recon_fov=(160.0, 160.0, 1.6))
    if rrnb is not None:
        header.acquisitionSystemInformation = xsd.acquisitionSystemInformationType(relativeReceiverNoiseBandwidth=rrnb)
    return KSpace(data=data, header=header, noise=noise, geometry={i: _geom() for i in range(n_slice)},
                  sample_time_us=4.0, noise_sample_time_us=4.0)


def _coil_images(n_echo=3, seed=1):
    """Noise-free coil images (slice, set, phase, contrast, rep, avg, coil, z, y, x) on the encoded grid."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.linspace(-1, 1, NY), torch.linspace(-1, 1, NX), indexing="ij")
    obj = ((x / 0.45) ** 2 + (y / 0.8) ** 2 < 1).to(torch.cfloat) * torch.exp(1j * 2.0 * x * y)
    maps = []
    for c in range(NC):
        a = 2 * np.pi * c / NC
        maps.append(torch.exp(-((x - np.cos(a)) ** 2 + (y - np.sin(a)) ** 2)) * torch.exp(1j * (c + 0.5 * x)))
    maps = torch.stack(maps).unsqueeze(1)                                   # (coil, z, y, x)
    decay = torch.exp(-torch.arange(n_echo, dtype=torch.float32) / 3).to(torch.cfloat)
    im = decay.reshape(n_echo, 1, 1, 1, 1) * (maps * obj)                    # (echo, coil, z, y, x)
    return im.reshape(1, 1, 1, n_echo, 1, 1, NC, 1, NY, NX) * 100, maps


def _to_kspace(im):
    """K-space whose `reconstruct_cartesian` image (mirrored ifftc) is `im`."""
    return fftc(mirror_about_centre(im, dims=(-2, -1)), dim=(-3, -2, -1))


def _noise(n_echo=3, seed=2, n_slice=1, fill_lines=None):
    g = torch.Generator().manual_seed(seed)
    A = _psi_A()
    w = torch.randn((n_slice, 1, 1, n_echo, 1, 1, NC, 1, NY, NX), dtype=torch.cfloat, generator=g)
    k = (w.movedim(6, -1) @ A.T).movedim(-1, 6)
    if fill_lines is not None:
        k[..., fill_lines:, :] = 0
    noise = A @ torch.randn(NC, 40000, dtype=torch.cfloat, generator=g) * 0.8 ** 0.5   # prescan: rRNB 0.8
    return k, noise


@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestLinearRecon(unittest.TestCase):
    def test_options_are_required(self):
        im, _ = _coil_images()
        k, noise = _noise()
        ks = _ks(_to_kspace(im) + k, noise)
        with self.assertRaises(ValueError):
            reconstruct_cartesian(ks, combine="linear", linear=dict(units="magnitude"))
        with self.assertRaises(ValueError):
            reconstruct_cartesian(ks, combine="linear", linear=dict(estimator="bart"))
        with self.assertRaises(ValueError):
            reconstruct_cartesian(_ks(_to_kspace(im), None), combine="linear",
                                  linear=dict(units="snr", estimator="vc", widths_mm=WIDTHS))         # no noise scan

    def test_defaults(self):
        # D26/D27: units "rho", estimator "vc", gauge "a", widths by the legacy grid rule on the encoded grid
        im, _ = _coil_images()
        k, noise = _noise()
        ks = _ks(_to_kspace(im) + k, noise)
        widths = legacy_vc_widths(NX, VOX[1])
        expect = reconstruct_cartesian(ks, combine="linear",
                                       linear=dict(units="rho", estimator="vc", gauge="a", widths_mm=widths))
        for opts in (None, {}):
            out = reconstruct_cartesian(ks, combine="linear", linear=opts)
            self.assertTrue(torch.equal(out.data, expect.data))
            self.assertEqual(out.meta["linear"]["units"], "rho")
        full = mirror_about_centre(ifftc(ks.data, dim=(-3, -2, -1)), dims=(-2, -1))
        psi = imaging_noise_covariance(ks)
        ref = full[:, :1, :1, :1, :1, :1]
        maps = apply_gauge(vc_sensitivities(ref, widths, VOX, coil_dim=6), ref, psi, "a", widths_mm=widths,
                           voxel_size=VOX, coil_dim=6)
        manual = crop_to_size(linear_combine(full, maps, psi, units="rho", coil_dim=6).image, (1, 16, 16))
        self.assertTrue(torch.allclose(expect.data, manual, atol=1e-4 * float(manual.abs().max())))

    def test_matches_manual_pipeline(self):
        # maps from echo 1 of the unwindowed, readout-oversampled image, gauge (c), combine every echo, then crop
        im, _ = _coil_images()
        k, noise = _noise()
        ks = _ks(_to_kspace(im) + k, noise)
        out = reconstruct_cartesian(ks, combine="linear",
                                    linear=dict(units="snr", estimator="vc", widths_mm=WIDTHS, gauge="c"))
        full = mirror_about_centre(ifftc(ks.data, dim=(-3, -2, -1)), dims=(-2, -1))
        psi = imaging_noise_covariance(ks)
        ref = full[:, :1, :1, :1, :1, :1]
        maps = vc_sensitivities(ref, WIDTHS, VOX, coil_dim=6)
        maps = apply_gauge(maps, ref, psi, "c", coil_dim=6)
        expect = crop_to_size(linear_combine(full, maps, psi, units="snr", coil_dim=6).image, (1, 16, 16))
        self.assertEqual(out.data.shape, expect.shape)
        self.assertTrue(torch.allclose(out.data, expect, atol=1e-4 * float(expect.abs().max())))
        self.assertEqual(out.meta["linear"]["units"], "snr")

    def test_maps_from_unwindowed_data_and_window_before_combine(self):
        im, _ = _coil_images()
        k, noise = _noise()
        ks = _ks(_to_kspace(im) + k, noise)
        opts = dict(units="snr", estimator="vc", widths_mm=WIDTHS, gauge="c")
        full = mirror_about_centre(ifftc(ks.data, dim=(-3, -2, -1)), dims=(-2, -1))
        psi = imaging_noise_covariance(ks)
        ref = full[:, :1, :1, :1, :1, :1]
        maps = apply_gauge(vc_sensitivities(ref, WIDTHS, VOX, coil_dim=6), ref, psi, "c", coil_dim=6)
        before = reconstruct_cartesian(ks, combine="linear", linear=opts, window_before_combine=True, **WIN)
        coils = crop_to_size(full, (1, 16, 16))
        coils = ifftc(apply_window(fftc(coils), "tukey", [None, 1.0, 1.0]))
        expect = linear_combine(coils, crop_to_size(maps, (1, 16, 16)), psi, units="snr", coil_dim=6).image
        self.assertTrue(torch.allclose(before.data, expect, atol=1e-4 * float(expect.abs().max())))
        after = reconstruct_cartesian(ks, combine="linear", linear=opts, **WIN)
        unwin = reconstruct_cartesian(ks, combine="linear", linear=opts)
        expect_after = ifftc(apply_window(fftc(unwin.data), "tukey", [None, 1.0, 1.0]))
        self.assertTrue(torch.allclose(after.data, expect_after, atol=1e-4 * float(expect_after.abs().max())))

    def test_supplied_maps_make_the_recon_linear_in_the_data(self):
        im, maps = _coil_images()
        k1, noise = _noise(seed=3)
        k2, _ = _noise(seed=4)
        opts = dict(units="rho", maps=maps, gauge=None)
        a, c = 0.6 - 1.2j, 2.0 + 0.3j
        r1 = reconstruct_cartesian(_ks(k1, noise), combine="linear", linear=opts).data
        r2 = reconstruct_cartesian(_ks(k2, noise), combine="linear", linear=opts).data
        r12 = reconstruct_cartesian(_ks(a * k1 + c * k2, noise), combine="linear", linear=opts).data
        self.assertTrue(torch.allclose(r12, a * r1 + c * r2, atol=1e-4 * float(r12.abs().max())))

    def test_rho_units_and_meta(self):
        im, maps = _coil_images(n_echo=1)
        _, noise = _noise(n_echo=1)
        out = reconstruct_cartesian(_ks(_to_kspace(im), noise), combine="linear",
                                    linear=dict(units="rho", maps=maps, gauge=None))
        rss = maps.abs().pow(2).sum(0).sqrt()
        obj = im[0, 0, 0, 0, 0, 0] / maps                                    # true object x 100 (where maps > 0)
        expect = crop_to_size((obj[0] * rss).reshape(1, 1, NY, NX), (1, 16, 16))[0]
        self.assertTrue(torch.allclose(out.data.reshape(1, 16, 16), expect, atol=1e-3 * float(expect.abs().max())))
        meta = out.meta["linear"]
        self.assertEqual(meta["sigma_rho"].shape[-2:], (16, 16))
        self.assertTrue(torch.allclose(meta["sigma_rho"], 1 / meta["scale"]))

    def test_maps_and_estimator_together_is_an_error(self):
        im, maps = _coil_images()
        _, noise = _noise()
        with self.assertRaises(ValueError):
            reconstruct_cartesian(_ks(_to_kspace(im), noise), combine="linear",
                                  linear=dict(units="snr", maps=maps, estimator="vc", widths_mm=WIDTHS))
        with self.assertRaises(ValueError):                                   # maps on the cropped grid
            reconstruct_cartesian(_ks(_to_kspace(im), noise), combine="linear",
                                  linear=dict(units="snr", maps=maps[..., 8:24], gauge=None))

    def test_dynamic_baseline_mean_and_multislice_gauge(self):
        # maps from the mean of repetitions t_ave of each slice; gauge (c) pools one g over slices (D8, D10, D24)
        im, _ = _coil_images(n_echo=1)
        reps = torch.stack([im * (1 + 0.1 * r) * np.exp(0.2j * r) for r in range(4)], dim=4).squeeze(5)
        data = torch.cat([reps, 0.5 * reps], dim=0)                           # 2 slices, 4 repetitions
        k, noise = _noise(n_echo=1, n_slice=2)
        k = k.expand(-1, -1, -1, -1, 4, -1, -1, -1, -1, -1).clone() * 0.01
        ks = _ks(_to_kspace(data) + k, noise, n_slice=2)
        opts = dict(units="snr", estimator="vc", widths_mm=WIDTHS, gauge="c")
        out = reconstruct_cartesian(ks, combine="linear", linear=opts, t_ave=(1, 3))
        full = mirror_about_centre(ifftc(ks.data, dim=(-3, -2, -1)), dims=(-2, -1))
        psi = imaging_noise_covariance(ks)
        ref = full[:, :1, :1, :1, 1:3, :1].mean(dim=4, keepdim=True)
        maps = vc_sensitivities(ref, WIDTHS, VOX, coil_dim=6)
        maps = apply_gauge(maps, ref, psi, "c", coil_dim=6, noise_var_scale=1.0 / 2)
        expect = crop_to_size(linear_combine(full, maps, psi, units="snr", coil_dim=6).image, (1, 16, 16))
        self.assertEqual(tuple(out.data.shape[:5]), (2, 1, 1, 1, 4))
        self.assertTrue(torch.allclose(out.data, expect, atol=1e-4 * float(expect.abs().max())))

    def test_supplied_maps_are_gauged(self):
        im, maps = _coil_images(n_echo=1)
        _, noise = _noise(n_echo=1)
        ks = _ks(_to_kspace(im), noise)
        out = reconstruct_cartesian(ks, combine="linear", linear=dict(units="snr", maps=maps, gauge="c"))
        full = mirror_about_centre(ifftc(ks.data, dim=(-3, -2, -1)), dims=(-2, -1))
        psi = imaging_noise_covariance(ks)
        gm = apply_gauge(maps.reshape((1,) * 6 + tuple(maps.shape)), full, psi, "c", coil_dim=6)
        expect = crop_to_size(linear_combine(full, gm, psi, units="snr", coil_dim=6).image, (1, 16, 16))
        self.assertTrue(torch.allclose(out.data, expect, atol=1e-4 * float(expect.abs().max())))

    def test_estimator_espirit_runs(self):
        im, maps = _coil_images()
        k, noise = _noise()
        out = reconstruct_cartesian(_ks(_to_kspace(im) + 0.01 * k, noise), combine="linear",
                                    linear=dict(units="snr", estimator="espirit", gauge="a", widths_mm=WIDTHS,
                                                espirit=dict(calib_size=12, kernel_size=4)))
        self.assertEqual(tuple(out.data.shape[-2:]), (16, 16))
        self.assertFalse(bool(torch.isnan(out.data).any()))

    def test_keep_readout_oversampling(self):
        im, _ = _coil_images(n_echo=1)
        k, noise = _noise(n_echo=1)
        ks = _ks(_to_kspace(im) + k, noise)
        out = reconstruct_cartesian(ks, combine="linear", crop_readout_oversampling=False,
                                    linear=dict(units="snr", estimator="vc", widths_mm=WIDTHS))
        self.assertEqual(tuple(out.data.shape[-2:]), (16, 32))
        g = out.slice_geometry[0]
        self.assertEqual(g.matrix, (32, 16, 1))
        self.assertAlmostEqual(g.fov[0], 320.0)                               # voxel size unchanged
        sos = reconstruct_cartesian(ks, combine="sos", crop_readout_oversampling=False)
        self.assertEqual(tuple(sos.data.shape[-2:]), (16, 32))

    def test_noise_bandwidth_correction_passthrough(self):
        # ci4 magnitude is the prewhitened RSS: the default correction shrinks it by sqrt(rRNB)
        im, _ = _coil_images()
        k, noise = _noise()
        ks = _ks(_to_kspace(im) + k, noise, rrnb=0.8)
        on = reconstruct_cartesian(ks, combine="ci4").data
        off = reconstruct_cartesian(ks, combine="ci4", noise_bandwidth_correction=False).data
        self.assertTrue(torch.allclose(on.abs(), off.abs() * 0.8 ** 0.5, rtol=1e-4))
        _, maps = _coil_images()                                            # linear, SNR units: also x sqrt(rRNB)
        opts = dict(units="snr", maps=maps, gauge=None)
        on = reconstruct_cartesian(ks, combine="linear", linear=opts).data
        off = reconstruct_cartesian(ks, combine="linear", linear=opts, noise_bandwidth_correction=False).data
        self.assertTrue(torch.allclose(on, off * 0.8 ** 0.5, atol=1e-4 * float(on.abs().max())))


@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestLinearDefaultVoxel(unittest.TestCase):
    """Default voxel = the spacing the output geometry gives the encoded grid (`_grid_fov_xy`; sub-plan P16)."""

    def _ks(self, ny_enc, fov_y, nx_enc=NX, enc_fov_x=320.0, recon=(16, 16), recon_fov_x=160.0, nc=4):
        header = make_header(encoded_matrix=(nx_enc, ny_enc, 1), encoded_fov=(enc_fov_x, fov_y, 1.6),
                             recon_matrix=(recon[0], recon[1], 1), recon_fov=(recon_fov_x, fov_y, 1.6))
        header.acquisitionSystemInformation = xsd.acquisitionSystemInformationType(relativeReceiverNoiseBandwidth=0.8)
        geom = Geometry(position=(0.0, 0.0, 0.0), read_dir=(1.0, 0.0, 0.0), phase_dir=(0.0, 0.0, 1.0),
                        slice_dir=(0.0, -1.0, 0.0), fov=(recon_fov_x, fov_y, 1.6), matrix=(recon[0], recon[1], 1))
        g = torch.Generator().manual_seed(5)
        y, x = torch.meshgrid(torch.linspace(-1, 1, ny_enc), torch.linspace(-1, 1, nx_enc), indexing="ij")
        obj = ((x / 0.45) ** 2 + (y / 0.8) ** 2 < 1).to(torch.cfloat)
        coils = torch.stack([torch.exp(-((x - np.cos(a)) ** 2 + (y - np.sin(a)) ** 2) + 1j * (c + 2 * y))
                             for c, a in enumerate(2 * np.pi * np.arange(nc) / nc)]) * obj * 100
        data = _to_kspace(coils.reshape(1, 1, 1, 1, 1, 1, nc, 1, ny_enc, nx_enc))
        data = data + torch.randn(data.shape, dtype=torch.cfloat, generator=g)
        noise = torch.randn(nc, 4000, dtype=torch.cfloat, generator=g)
        return KSpace(data=data, header=header, noise=noise, geometry={0: geom},
                      sample_time_us=4.0, noise_sample_time_us=4.0)

    def _assert_maps_voxel_is_output_voxel(self, ks, expect_dy, expect_dx):
        # the encoded grid is the output grid when nothing is cropped: its geometry gives the maps' voxel
        full = reconstruct_cartesian(ks, combine="linear", crop_phase_oversampling=False,
                                     crop_readout_oversampling=False)
        res = full.slice_geometry[0].resolution
        self.assertAlmostEqual(res[1], expect_dy, places=4)
        self.assertAlmostEqual(res[0], expect_dx, places=4)
        explicit = reconstruct_cartesian(ks, combine="linear", crop_phase_oversampling=False,
                                         crop_readout_oversampling=False,
                                         linear=dict(voxel_size=(res[1], res[0])))
        self.assertTrue(torch.equal(full.data, explicit.data))

    def test_phase_oversampling_and_dx_ne_dy(self):
        ks = self._ks(ny_enc=20, fov_y=240.0)                       # (dy, dx) = (240/16, 160/16) = (15, 10)
        self._assert_maps_voxel_is_output_voxel(ks, 15.0, 10.0)
        default = reconstruct_cartesian(ks, combine="linear").data
        old_rule = reconstruct_cartesian(ks, combine="linear", linear=dict(voxel_size=(12.0, 10.0))).data
        swapped = reconstruct_cartesian(ks, combine="linear", linear=dict(voxel_size=(10.0, 15.0))).data
        self.assertFalse(torch.allclose(default, old_rule))           # encoded FOV / encoded lines = 240 / 20
        self.assertFalse(torch.allclose(default, swapped))

    def test_phase_resolution_below_100_percent(self):
        ks = self._ks(ny_enc=12, fov_y=240.0)                       # 12 lines over the 240 mm recon FOV: dy = 20
        self._assert_maps_voxel_is_output_voxel(ks, 20.0, 10.0)

    def test_mid373_and_mid383_headers(self):
        # MID 373: 140 encoded lines (phase oversampling) over 204.8 mm, recon 128; MID 383: 128 lines
        for ny_enc in (140, 128):
            ks = self._ks(ny_enc=ny_enc, fov_y=204.8, nx_enc=320, enc_fov_x=512.0, recon=(160, 128),
                          recon_fov_x=256.0, nc=2)
            self._assert_maps_voxel_is_output_voxel(ks, 1.6, 1.6)

    def test_output_geometry_spacing_for_every_crop_option(self):
        ks = self._ks(ny_enc=20, fov_y=240.0)
        for crop_y in (True, False):
            for crop_x in (True, False):
                out = reconstruct_cartesian(ks, combine="linear", crop_phase_oversampling=crop_y,
                                            crop_readout_oversampling=crop_x)
                res = out.slice_geometry[0].resolution
                self.assertAlmostEqual(res[0], 10.0, msg=(crop_y, crop_x))
                self.assertAlmostEqual(res[1], 15.0, msg=(crop_y, crop_x))


@unittest.skipUnless(HAS_IO, "requires ismrmrd")
class TestLinearNoiseSigma(unittest.TestCase):
    """cartesian_noise_sigma(combine='linear'): sigma per real component of the SNR-unit image (D12)."""

    def _power(self, **kw):
        _, maps = _coil_images()
        k, noise = _noise(n_echo=40, seed=5, fill_lines=12)                  # partial Fourier: 12 of 16 lines
        ks = _ks(k, noise)
        out = reconstruct_cartesian(ks, combine="linear", linear=dict(units="snr", maps=maps, gauge=None), **kw)
        power = float((out.data.abs() ** 2).mean())
        return ks, power

    def test_no_window(self):
        ks, power = self._power()
        sigma = cartesian_noise_sigma(ks, combine="linear", window_before_combine=False)
        self.assertAlmostEqual(sigma, (0.5 * 12 / 16) ** 0.5, places=6)
        self.assertAlmostEqual(power / (2 * sigma ** 2), 1.0, delta=0.04)

    def test_window_before_and_after(self):
        for before in (True, False):
            ks, power = self._power(window_before_combine=before, **WIN)
            sigma = cartesian_noise_sigma(ks, combine="linear", window_before_combine=before, **WIN)
            self.assertLess(sigma, (0.5 * 12 / 16) ** 0.5)
            self.assertAlmostEqual(power / (2 * sigma ** 2), 1.0, delta=0.05, msg=str(before))

    def test_keep_readout_oversampling(self):
        ks, power = self._power(crop_readout_oversampling=False, **WIN)
        sigma = cartesian_noise_sigma(ks, combine="linear", window_before_combine=False,
                                      crop_readout_oversampling=False, **WIN)
        self.assertNotAlmostEqual(sigma, cartesian_noise_sigma(ks, combine="linear", window_before_combine=False,
                                                               **WIN), places=4)
        self.assertAlmostEqual(power / (2 * sigma ** 2), 1.0, delta=0.05)

    def test_ci4_still_rejects_window_after(self):
        ks, _ = self._power()
        with self.assertRaises(ValueError):
            cartesian_noise_sigma(ks, window_before_combine=False, **WIN)


if __name__ == "__main__":
    unittest.main()
