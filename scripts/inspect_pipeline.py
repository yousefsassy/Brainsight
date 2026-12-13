"""M1: preprocessing figure and DataLoader throughput/memory benchmark (Windows-aware).

    uv run python scripts/inspect_pipeline.py --figure data/cache/m1_preprocessing.png \
        --json docs/evidence/m1_loader_benchmark.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from brainsight.data import PreprocessConfig, build_datasets, build_loaders, load_cache  # noqa: E402
from brainsight.reproducibility import seed_everything  # noqa: E402


def mem_gib() -> dict:
    """System-wide used RAM (Windows only; worker processes are separate, so measure globally)."""
    if platform.system() != "Windows":
        return {}

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in ["tot", "avail", "totpf", "availpf", "totvirt", "availvirt", "availext"]
        ]

    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return {"system_used": round((ms.tot - ms.avail) / 2**30, 2)}


def figure(arrays: dict, out: Path) -> None:
    """Validation slices (small/median/large abnormality, empty) and train augmentation draws."""
    seed_everything(0)
    ds = build_datasets(PreprocessConfig(), arrays)
    raw = build_datasets(PreprocessConfig(normalization="unit"), arrays)
    val, train = raw["validation"], ds["train"]
    fg = val.masks.flatten(1).sum(1).numpy()
    pos = np.flatnonzero(fg > 0)
    order = pos[np.argsort(fg[pos])]
    picks = [order[len(order) // 10], order[len(order) // 2], order[-1], np.flatnonzero(fg == 0)[0]]
    cols = ["FLAIR (ch 1)", "RGB (pre/FLAIR/post)", "mask", "overlay", "z-scored FLAIR"]
    fig, axes = plt.subplots(len(picks) + 2, len(cols), figsize=(12, 2.4 * (len(picks) + 2)))
    for r, i in enumerate(picks):
        s, z = val[i], ds["validation"][i]
        rgb = s["image"].permute(1, 2, 0).numpy()
        m = s["mask"][0].numpy()
        title = f"{s['patient_id'][5:]} #{s['slice_index']} fg={int(fg[i])}px"
        panels = [s["image"][1], rgb, m, None, z["image"][1]]
        for c, p in enumerate(panels):
            ax = axes[r, c]
            if c == 3:
                ax.imshow(s["image"][1], cmap="gray")
                ax.contour(m, levels=[0.5], colors="r", linewidths=0.8)
            else:
                ax.imshow(p, cmap=None if c == 1 else "gray")
            ax.set_title(f"{cols[c]}\n{title}" if c == 0 else cols[c], fontsize=7)
    j = int(np.flatnonzero(train.masks.flatten(1).sum(1).numpy() > 2000)[0])
    for r in (len(picks), len(picks) + 1):  # augmented draws of one train slice
        for c in range(len(cols)):
            s = train[j]
            axes[r, c].imshow(s["image"][1], cmap="gray")
            axes[r, c].contour(s["mask"][0], levels=[0.5], colors="r", linewidths=0.8)
            axes[r, c].set_title(f"train aug draw, label={int(s['label'])}", fontsize=7)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)


def benchmark(arrays: dict, batch_sizes, workers) -> list:
    results = []
    for bs in batch_sizes:
        for nw in workers:
            seed_everything(0)
            m0 = mem_gib()
            t0 = time.perf_counter()
            loader = build_loaders(build_datasets(PreprocessConfig(), arrays), bs, nw)["train"]
            it = iter(loader)
            next(it)
            first = time.perf_counter() - t0
            t1, n = time.perf_counter(), 0
            for batch in it:
                n += len(batch["image"])
            dt = time.perf_counter() - t1
            m1 = mem_gib()
            results.append(
                {
                    "batch_size": bs,
                    "num_workers": nw,
                    "first_batch_s": round(first, 2),
                    "train_epoch_s_excl_first": round(dt, 2),
                    "samples_per_s": round(n / dt, 1),
                    "system_ram_delta_gib": round(
                        m1.get("system_used", 0) - m0.get("system_used", 0), 2
                    ),
                }
            )
            print(results[-1], flush=True)
            del it, loader
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--figure", default="data/cache/m1_preprocessing.png")
    p.add_argument("--json", default="docs/evidence/m1_loader_benchmark.json")
    args = p.parse_args()

    m_before = mem_gib()
    t0 = time.perf_counter()
    arrays = load_cache()
    load_s = time.perf_counter() - t0
    m_after = mem_gib()
    print(f"cache load {load_s:.1f}s, mem {m_before} -> {m_after}")
    figure(arrays, Path(args.figure))

    seed_everything(0)
    eval_ds = build_datasets(PreprocessConfig(), arrays)["validation"]
    t0 = time.perf_counter()
    for i in range(len(eval_ds)):
        eval_ds[i]
    eval_rate = len(eval_ds) / (time.perf_counter() - t0)

    report = {
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "cache_load_s": round(load_s, 2),
        "memory_gib_before_after_cache_load": [m_before, m_after],
        "eval_samples_per_s_single_process": round(eval_rate, 1),
        "train_loader": benchmark(arrays, [16, 32], [0, 2, 4]),
    }
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("saved", args.json, args.figure)


if __name__ == "__main__":
    main()
