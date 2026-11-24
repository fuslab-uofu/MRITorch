"""reconstruct_mpme(device=...) keeps k-space on the CPU and computes plane by plane on the device."""
import pytest
import torch

from test_mpme import _synthetic, N
from mritorch.recon.radial import reconstruct_mpme

pytestmark = pytest.mark.gpu


def test_device_matches_cpu_and_leaves_data_on_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    mk, _ = _synthetic()
    kw = dict(shape=(N, N), reg=1e-4, n_iter=40, backend="direct", espirit=dict(calib_size=8, kernel_size=3),
              calib_reduction=1)
    cpu = reconstruct_mpme(mk, **kw)
    gpu = reconstruct_mpme(mk, device="cuda", **kw)
    assert mk.data.device.type == "cpu" and gpu.device.type == "cpu"
    # each plane has an arbitrary global phase (ESPIRiT gauge): compare magnitudes. float32 CG on different
    # hardware: measured median relative difference 2e-5 and max 7e-4 inside the object, 1.06e-3 of the
    # maximum overall (low-signal voxels)
    c, g = cpu.abs(), gpu.abs()
    obj = c > 0.1 * c.max()
    rel = (c - g).abs()[obj] / c[obj]
    assert float(rel.median()) < 1e-4 and float(rel.max()) < 2e-3
    assert float((c - g).abs().max() / c.max()) < 3e-3


def test_device_kb_backend_and_return_maps_on_cpu():
    """Production NUFFT backend (torchkbnufft) on the device; images and maps come back on the CPU."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    mk, _ = _synthetic()
    kw = dict(shape=(N, N), reg=1e-4, n_iter=40, espirit=dict(calib_size=8, kernel_size=3), calib_reduction=1,
              return_maps=True)
    im_c, maps_c = reconstruct_mpme(mk, **kw)
    im_g, maps_g = reconstruct_mpme(mk, device="cuda", **kw)
    assert im_g.device.type == "cpu" and maps_g.device.type == "cpu"
    assert maps_g.shape == maps_c.shape
    c, g = im_c.abs(), im_g.abs()
    obj = c > 0.1 * c.max()
    assert float(((c - g).abs()[obj] / c[obj]).median()) < 1e-4
    assert torch.allclose(maps_c.abs(), maps_g.abs(), atol=1e-3)
