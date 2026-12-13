"""Seed control shared by scripts, notebooks and tests (strategy: docs/EXPERIMENTAL_PROTOCOL.md)."""

import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices).

    deterministic=True selects deterministic cuDNN kernels. On the reference RTX 3060
    this cost 1-3% step time in the M0 benchmark, so it is the default.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global RNG is still used by libraries
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive Python/NumPy seeds from the worker's torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002
    random.seed(worker_seed)
