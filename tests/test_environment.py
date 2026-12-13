"""Environment smoke tests: import, seeding, and a CUDA mixed-precision step when available."""

import random

import numpy as np
import pytest
import torch

import brainsight
from brainsight.reproducibility import seed_everything


def test_package_imports_with_version():
    assert brainsight.__version__ == "0.1.0"


def test_seed_everything_reproduces_all_generators():
    def draw():
        return random.random(), float(np.random.rand()), torch.rand(3).tolist()  # noqa: NPY002

    seed_everything(123)
    first = draw()
    seed_everything(123)
    assert draw() == first
    seed_everything(124)
    assert draw() != first


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_cuda_autocast_forward_backward():
    layer = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    x = torch.rand(2, 3, 64, 64, device="cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        loss = layer(x).float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())
