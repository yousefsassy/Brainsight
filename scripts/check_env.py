"""Report the compute environment (Python, PyTorch, CUDA, GPU) for reproducibility records.

Usage:  uv run python scripts/check_env.py [--json PATH]
"""

import argparse
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

import torch

PACKAGES = ["brainsight", "torch", "numpy", "pandas", "pillow", "matplotlib", "tqdm", "kagglehub"]


def collect() -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="also write the report to this JSON file")
    args = parser.parse_args()
    info = collect()
    text = json.dumps(info, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if not info["cuda_available"]:
        print("WARNING: no CUDA GPU visible; training will be very slow on CPU.", file=sys.stderr)


if __name__ == "__main__":
    main()
