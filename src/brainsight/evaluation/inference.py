"""Run frozen checkpoints over one subset and keep per-slice records (no metric logic here).

Inference reproduces the training validation pass exactly: the checkpoint's own preprocessing,
batch 16 in manifest order, bf16 autocast on CUDA as in ``training.engine.evaluate``, and
``sigmoid(logits) > threshold`` computed in float32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brainsight.data import LGGSliceDataset, PreprocessConfig, build_loaders
from brainsight.evaluation.metrics import slice_record
from brainsight.experiments import discover_runs
from brainsight.training import TrainConfig, load_checkpoint

ARCHS = ("A1", "A2", "A3", "A4", "A5")
SEEDS = (42, 43, 44)


def select_runs(root: Path | None = None) -> list[dict]:
    """The 15 completed M5 main runs (A1–A5 × seeds 42–44), sorted by architecture then seed."""
    rows = [
        r
        for r in discover_runs(root)
        if r["variant"] == "main" and r["status"] == "completed" and r["has_best"]
    ]
    rows.sort(key=lambda r: (r["arch"], r["seed"]))
    found = [(r["arch"], r["seed"]) for r in rows]
    expected = [(a, s) for a in ARCHS for s in SEEDS]
    if found != expected:
        raise RuntimeError(f"expected the 15 completed main runs {expected}, found {found}")
    return rows


def autocast(device: torch.device, precision: str):
    """Same rule as the training engine: bf16 autocast only on CUDA."""
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=precision == "bf16" and device.type == "cuda"
    )


def load(path: str | Path, device: torch.device):
    """``(model in eval mode, checkpoint, TrainConfig, PreprocessConfig)`` for a best.pt."""
    model, ckpt = load_checkpoint(path, device)
    cfg = TrainConfig.from_dict(ckpt["train_config"])
    pre = PreprocessConfig(**ckpt["preprocess"])
    return model, ckpt, cfg, pre


def batches(model, dataset, cfg: TrainConfig, device: torch.device, attention: bool = False):
    """Yield ``(batch, probabilities (B, H, W) float32, head probabilities or None, output)``."""
    loader = build_loaders({"eval": dataset}, cfg.batch_size, num_workers=0, seed=cfg.seed)["eval"]
    with torch.inference_mode():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with autocast(device, cfg.precision):
                out = model(x, return_attention=attention)
            prob = torch.sigmoid(out.seg_logits.float())[:, 0]
            cls = None
            if out.cls_logits is not None:
                cls = torch.sigmoid(out.cls_logits.float()).flatten().cpu().numpy()
            yield batch, prob, cls, out


def subset_records(
    model,
    cfg: TrainConfig,
    pre: PreprocessConfig,
    arrays: dict,
    subset: str,
    device: torch.device,
    secondary: float | None = None,
    grid: tuple[float, ...] = (),
    keep_masks: bool = False,
):
    """Per-slice records of one checkpoint on ``subset``.

    Returns ``(records DataFrame, packed predicted masks or None, grid counts (N, T, 4) or None)``.
    ``grid`` counts serve threshold selection on validation only.
    """
    dataset = LGGSliceDataset(arrays, subset, pre)
    rows, masks, grid_counts = [], [], []
    thresholds = torch.tensor(grid, device=device) if grid else None
    for batch, prob, cls, _ in batches(model, dataset, cfg, device):
        truth = batch["mask"][:, 0].to(device) > 0.5
        if thresholds is not None:
            pred = prob[:, None] > thresholds[None, :, None, None]  # (B, T, H, W)
            t = truth[:, None]
            tp = (pred & t).sum((2, 3))
            fp, fn = pred.sum((2, 3)) - tp, t.sum((2, 3)) - tp
            tn = prob[0].numel() - tp - fp - fn
            grid_counts.append(torch.stack([tp, fp, fn, tn], -1).cpu())
        prob_np, truth_np = prob.cpu().numpy(), truth.cpu().numpy()
        for i in range(len(prob_np)):
            rec = slice_record(prob_np[i], truth_np[i], secondary, cfg.threshold)
            rec["patient_id"] = batch["patient_id"][i]
            rec["slice_index"] = int(batch["slice_index"][i])
            rec["cls_prob"] = float(cls[i]) if cls is not None else np.nan
            rows.append(rec)
        if keep_masks:
            masks.append(np.packbits(prob_np > cfg.threshold, axis=-1))
    df = pd.DataFrame(rows)
    front = ["patient_id", "slice_index"]
    df = df[front + [c for c in df.columns if c not in front]]
    packed = np.concatenate(masks) if keep_masks else None
    counts = torch.cat(grid_counts).numpy() if grid_counts else None
    return df, packed, counts
