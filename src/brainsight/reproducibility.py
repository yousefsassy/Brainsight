"""Seed control shared by scripts, notebooks and tests (strategy: docs/EXPERIMENTAL_PROTOCOL.md)."""

import os
import platform
import random
import sys
from importlib.metadata import PackageNotFoundError, version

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


PACKAGES = ["brainsight", "torch", "numpy", "pandas", "pillow", "matplotlib", "tqdm", "kagglehub"]


def environment_report() -> dict:
    """Python, PyTorch, CUDA and GPU versions, recorded with every run (scripts/check_env.py)."""
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_logical_cores": os.cpu_count(),
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "packages": {},
    }
    for name in PACKAGES:
        try:
            info["packages"][name] = version(name)
        except PackageNotFoundError:
            info["packages"][name] = None
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_gib": round(props.total_memory / 2**30, 2),
            "bf16_native": torch.cuda.is_bf16_supported(including_emulation=False),
        }
    return info
