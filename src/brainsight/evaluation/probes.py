"""Mechanistic probes on frozen checkpoints, validation and training data only (never test).

- ``transformer_contribution``: size of the scaled Transformer branch γ·proj_out(t) relative to
  the CNN bottleneck c, and validation patient Dice with the branch removed (γ = 0 at inference).
- ``attention_localization``: attention coefficients inside vs outside the annotation (A2/A4/A5).
- ``gradient_conflict``: cosine between segmentation and λ·classification gradients on the shared
  encoder/bottleneck of A5 (negative transfer probe, no retraining).
- ``latency``: batch-1 forward time, median after warm-up (§5.8).
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from brainsight.data import LGGSliceDataset, PreprocessConfig
from brainsight.evaluation.inference import autocast, batches
from brainsight.training import TrainConfig, confusion_counts, segmentation_metrics, training_loss

SHARED = ("enc1", "enc2", "enc3", "enc4", "bottleneck", "transformer")  # read by the A5 head


def _validation_dice(model, cfg, dataset, device) -> float:
    counts, patients = [], []
    for batch, _, _, out in batches(model, dataset, cfg, device):
        counts.append(
            confusion_counts(out.seg_logits, batch["mask"].to(device), cfg.threshold).cpu()
        )
        patients += list(batch["patient_id"])
    return segmentation_metrics(torch.cat(counts).numpy(), patients)["patient_dice"]


def transformer_contribution(
    model, cfg: TrainConfig, pre: PreprocessConfig, arrays, device
) -> dict:
    """‖z − c‖ / ‖c‖ per validation slice, where z = c + γ·proj_out(t); then the γ = 0 ablation."""
    dataset = LGGSliceDataset(arrays, "validation", pre)
    ratios = []

    def hook(_module, inputs, output):
        c = inputs[0].float().flatten(1)
        ratios.append(((output.float().flatten(1) - c).norm(dim=1) / c.norm(dim=1)).cpu())

    handle = model.transformer.register_forward_hook(hook)
    try:
        with_branch = _validation_dice(model, cfg, dataset, device)
    finally:
        handle.remove()
    gamma = float(model.transformer.gamma.detach())
    saved = model.transformer.gamma.data.clone()
    model.transformer.gamma.data.zero_()
    try:
        without = _validation_dice(model, cfg, dataset, device)
    finally:
        model.transformer.gamma.data.copy_(saved)
    r = torch.cat(ratios).numpy()
    return {
        "gamma": gamma,
        "relative_contribution_mean": float(r.mean()),
        "relative_contribution_median": float(np.median(r)),
        "relative_contribution_p95": float(np.percentile(r, 95)),
        # ‖proj_out(t)‖ / ‖c‖: the unscaled branch, to separate γ from the feature magnitude
        "unscaled_branch_ratio_median": float(np.median(r) / abs(gamma)) if gamma else None,
        "validation_patient_dice": with_branch,
        "validation_patient_dice_gamma0": without,
        "ablation_delta": without - with_branch,
        "slices": len(r),
    }


def attention_localization(model, cfg: TrainConfig, pre: PreprocessConfig, arrays, device) -> dict:
    """Per gate level: mean α inside the annotation and in the rest of the brain (FLAIR > 0),
    over validation slices with annotation; ratio > 1 means attention concentrates on it."""
    dataset = LGGSliceDataset(arrays, "validation", pre)
    sums = {}
    offset = 0
    for batch, _, _, out in batches(model, dataset, cfg, device, attention=True):
        b = len(batch["mask"])
        mask = batch["mask"].to(device).float()
        brain = (dataset.images[offset : offset + b, 1:2] > 0).to(device).float()
        offset += b
        keep = mask.flatten(1).amax(1) > 0
        if not keep.any():
            continue
        for level, alpha in enumerate(out.attention):
            size = alpha.shape[-2:]
            m = F.adaptive_avg_pool2d(mask, size)[keep] > 0.5
            br = F.adaptive_avg_pool2d(brain, size)[keep] > 0.5
            a = alpha.float()[keep]
            inside, outside = m, br & ~m
            s = sums.setdefault(level, {"in": [], "out": []})
            s["in"].append(
                ((a * inside).flatten(1).sum(1) / inside.flatten(1).sum(1).clamp_min(1)).cpu()
            )
            s["out"].append(
                ((a * outside).flatten(1).sum(1) / outside.flatten(1).sum(1).clamp_min(1)).cpu()
            )
    result = {}
    for level, s in sums.items():
        inside, outside = torch.cat(s["in"]).numpy(), torch.cat(s["out"]).numpy()
        result[f"level{level}_{256 >> level}px"] = {
            "alpha_inside_mean": float(inside.mean()),
            "alpha_outside_mean": float(outside.mean()),
            "ratio_of_means": float(inside.mean() / outside.mean()),
            "slices": len(inside),
        }
    return result


def gradient_conflict(
    model,
    cfg: TrainConfig,
    pre: PreprocessConfig,
    arrays,
    device,
    n_batches: int = 40,
    seed: int = 0,
) -> dict:
    """Cosine(∇L_seg, ∇λL_cls) on the shared parameters, training slices without augmentation,
    train mode as in training. Negative cosine = the auxiliary task pulls against segmentation."""
    dataset = LGGSliceDataset(arrays, "train", pre)  # train=False: no augmentation
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset))[: n_batches * cfg.batch_size]
    params = [p for n, p in model.named_parameters() if n.split(".")[0] in SHARED]
    torch.manual_seed(seed)
    model.train()
    cos, ratio = [], []
    try:
        for i in range(n_batches):
            items = [dataset[int(j)] for j in order[i * cfg.batch_size : (i + 1) * cfg.batch_size]]
            x = torch.stack([it["image"] for it in items]).to(device)
            mask = torch.stack([it["mask"] for it in items]).to(device)
            label = torch.stack([it["label"] for it in items]).to(device)
            with autocast(device, cfg.precision):
                out = model(x)
            _, parts = training_loss(
                out.seg_logits,
                mask,
                out.cls_logits,
                label,
                dice_mode=cfg.dice_mode,
                dice_smooth=cfg.dice_smooth,
                bce_weight=cfg.bce_weight,
                dice_weight=cfg.dice_weight,
                cls_weight=cfg.cls_weight,
            )
            g_seg = torch.autograd.grad(parts["seg"], params, retain_graph=True)
            g_cls = torch.autograd.grad(cfg.cls_weight * parts["cls"], params)
            a = torch.cat([g.flatten() for g in g_seg])
            b = torch.cat([g.flatten() for g in g_cls])
            cos.append(float(F.cosine_similarity(a, b, dim=0)))
            ratio.append(float(b.norm() / a.norm()))
    finally:
        model.eval()
    cos, ratio = np.array(cos), np.array(ratio)
    return {
        "cosine_mean": float(cos.mean()),
        "cosine_sd": float(cos.std(ddof=1)),
        "fraction_negative": float((cos < 0).mean()),
        "cls_to_seg_grad_norm_median": float(np.median(ratio)),
        "batches": n_batches,
        "batch_size": cfg.batch_size,
        "parameters": "shared encoder, bottleneck and Transformer (" + ", ".join(SHARED) + ")",
    }


def latency(
    model, cfg: TrainConfig, x: torch.Tensor, device, runs: int = 100, warmup: int = 10
) -> float:
    """Median batch-1 forward time in ms (bf16 autocast on CUDA as in evaluation; fp32 on CPU)."""
    model, x = model.to(device).eval(), x.to(device)
    times = []
    with torch.inference_mode():
        for i in range(warmup + runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with autocast(device, cfg.precision):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))
