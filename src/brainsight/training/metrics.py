"""Training-critical validation metrics (EXPERIMENTAL_PROTOCOL.md §5.1, §5.5) at a fixed threshold.

Per-slice TP/FP/FN/TN counts are accumulated on the device, then aggregated on the CPU.
Empty conventions: both empty → Dice = IoU = precision = recall = 1; empty prediction with
foreground → 0; false positives on empty truth → Dice = IoU = precision = 0, recall = 1.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch


def _ratio(num: float, den: float, empty: float) -> float:
    return float(num / den) if den else float(empty)


def dice(tp, fp, fn) -> float:
    return _ratio(2 * tp, 2 * tp + fp + fn, 1.0)


def confusion_counts(seg_logits: torch.Tensor, mask: torch.Tensor, threshold: float = 0.5):
    """Per-slice ``(B, 4)`` int64 counts ``[tp, fp, fn, tn]`` of ``sigmoid(logits) > threshold``."""
    pred = (torch.sigmoid(seg_logits.float()) > threshold).flatten(1)
    truth = mask.flatten(1) > 0.5
    tp = (pred & truth).sum(1)
    fp = (pred & ~truth).sum(1)
    fn = (~pred & truth).sum(1)
    tn = pred.shape[1] - tp - fp - fn
    return torch.stack([tp, fp, fn, tn], 1)


def segmentation_metrics(counts: np.ndarray, patient_ids: list[str]) -> dict:
    """Aggregate per-slice counts ``(N, 4)``. Patient macro-Dice pools counts per patient first."""
    counts = np.asarray(counts, dtype=np.int64)
    tp, fp, fn, tn = counts.sum(0).tolist()
    per_patient: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4, np.int64))
    for pid, row in zip(patient_ids, counts, strict=True):
        per_patient[pid] += row
    patient_dice = {pid: dice(*c[:3]) for pid, c in sorted(per_patient.items())}
    positive = counts[:, 0] + counts[:, 2] > 0
    slice_dice = [dice(*c[:3]) for c in counts[positive]]
    empty_fp = counts[~positive, 1] > 0
    return {
        "patient_dice": float(np.mean(list(patient_dice.values()))),  # primary (D-006)
        "global_dice": dice(tp, fp, fn),
        "iou": _ratio(tp, tp + fp + fn, 1.0),
        "precision": _ratio(tp, tp + fp, 1.0 if fn == 0 else 0.0),
        "recall": _ratio(tp, tp + fn, 1.0),
        "specificity": _ratio(tn, tn + fp, 1.0),
        "positive_slice_dice": float(np.mean(slice_dice)) if slice_dice else float("nan"),
        "empty_slice_fp_rate": float(empty_fp.mean()) if empty_fp.size else float("nan"),
        "slices": len(counts),
        "positive_slices": int(positive.sum()),
        "patients": len(patient_dice),
        "per_patient_dice": patient_dice,
    }


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based (Mann–Whitney) AUROC with average ranks for ties; NaN if one class is absent."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = pd.Series(np.asarray(scores, dtype=np.float64)).rank(method="average").to_numpy()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def classification_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    """Slice-presence metrics for the A5 head (basic set; calibration comes later, §5.7)."""
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(probs) > threshold
    tp, fp = int((pred & labels).sum()), int((pred & ~labels).sum())
    fn, tn = int((~pred & labels).sum()), int((~pred & ~labels).sum())
    precision, recall = _ratio(tp, tp + fp, 0.0), _ratio(tp, tp + fn, 0.0)
    return {
        "accuracy": _ratio(tp + tn, len(labels), 0.0),
        "precision": precision,
        "recall": recall,
        "specificity": _ratio(tn, tn + fp, 0.0),
        "f1": _ratio(2 * precision * recall, precision + recall, 0.0),
        "auroc": auroc(probs, labels),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
