"""GPU dictionary build matches the CPU build (plan D32)."""
import math

import pytest
import torch

from mritorch.mapping.epg_t2 import cpmg_dictionary

pytestmark = pytest.mark.gpu


def test_cuda_dictionary_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    args = (torch.tensor([20.0, 300.0]), torch.tensor([0.7, 1.2]), torch.tensor([100.0, math.inf]), 8.2, 32)
    cpu = cpmg_dictionary(*args, n_partitions=5)
    gpu = cpmg_dictionary(*args, n_partitions=5, device="cuda")
    assert gpu["atoms"].device.type == "cpu"
    assert torch.allclose(cpu["atoms"], gpu["atoms"], atol=1e-5)
