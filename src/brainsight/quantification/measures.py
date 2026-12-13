"""Deterministic geometry of binary masks, in pixels only.

The LGG TIFFs carry no pixel spacing and no verified orientation, so every length is in px, every
area in px², and coordinates are array indices: origin at the top-left pixel, x = column (rightward
in the array), y = row (downward). Nothing here maps to anatomy or physical size.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from brainsight.training.metrics import dice

CONNECTIVITY = 8  # two foreground pixels touching at an edge or corner belong to one region
UNITS = {
    "area": "px²",
    "length": "px",
    "percent": "% of image pixels",
    "coordinates": "pixel indices; origin top-left; x = column, y = row; not anatomical",
}
_NEIGHBOURS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
# Benkrid & Crookes boundary weights, as skimage.measure.perimeter(neighborhood=4)
_PERIMETER_WEIGHTS = np.zeros(50)
_PERIMETER_WEIGHTS[[5, 7, 15, 17, 25, 27]] = 1.0
_PERIMETER_WEIGHTS[[21, 33]] = math.sqrt(2)
_PERIMETER_WEIGHTS[[13, 23]] = (1 + math.sqrt(2)) / 2


def as_mask(mask: np.ndarray) -> np.ndarray:
    """Validated 2-D boolean copy of a {0, 1} / bool mask."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {mask.shape}")
    if mask.dtype != bool and not np.isin(mask, (0, 1)).all():
        raise ValueError("mask values must be 0/1 or boolean")
    return mask.astype(bool)


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected labels (int32, 0 = background, 1..n in raster order of first pixel), n."""
    mask = as_mask(mask)
    labels = np.zeros(mask.shape, np.int32)
    h, w = mask.shape
    n = 0
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if labels[y0, x0]:
            continue
        n += 1
        labels[y0, x0] = n
        queue = deque([(y0, x0)])
        while queue:
            y, x = queue.popleft()
            for dy, dx in _NEIGHBOURS:
                v, u = y + dy, x + dx
                if 0 <= v < h and 0 <= u < w and mask[v, u] and not labels[v, u]:
                    labels[v, u] = n
                    queue.append((v, u))
    return labels, n


def erode4(mask: np.ndarray) -> np.ndarray:
    """Erosion by the 4-neighbour cross; pixels outside the image count as background."""
    p = np.pad(as_mask(mask), 1)
    return p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def boundary(mask: np.ndarray) -> np.ndarray:
    """Foreground pixels with a background (or out-of-image) 4-neighbour."""
    mask = as_mask(mask)
    return mask & ~erode4(mask)


def perimeter(mask: np.ndarray) -> float:
    """Contour length in px through boundary pixel centres (skimage-equivalent estimator).

    A single isolated pixel has perimeter 0 under this estimator.
    """
    border = np.pad(boundary(mask).astype(np.int64), 1)
    kernel = ((10, 2, 10), (2, 1, 2), (10, 2, 10))
    h, w = border.shape[0] - 2, border.shape[1] - 2
    code = sum(kernel[i][j] * border[i : i + h, j : j + w] for i in range(3) for j in range(3))
    return float(_PERIMETER_WEIGHTS[code].sum())


def region_measures(mask: np.ndarray) -> dict:
    """Area, position, extent and shape of all foreground pixels of ``mask`` taken together."""
    mask = as_mask(mask)
    area = int(mask.sum())
    if not area:
        return {
            "area_px": 0,
            "percent_of_image": 0.0,
            "centroid": None,
            "bounding_box": None,
            "perimeter_px": 0.0,
            "equivalent_diameter_px": 0.0,
            "circularity": None,
            "touches_image_border": False,
        }
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    h, w = mask.shape
    p = perimeter(mask)
    return {
        "area_px": area,
        "percent_of_image": 100.0 * area / mask.size,
        "centroid": {"x": float(xs.mean()), "y": float(ys.mean())},
        # inclusive pixel indices; width/height count pixels
        "bounding_box": {
            "x_min": x0,
            "y_min": y0,
            "x_max": x1,
            "y_max": y1,
            "width": x1 - x0 + 1,
            "height": y1 - y0 + 1,
        },
        "perimeter_px": p,
        "equivalent_diameter_px": math.sqrt(4 * area / math.pi),
        # 4πA/P²: ≈1 for a disk, lower for elongated/irregular shapes; may exceed 1 on tiny regions
        "circularity": 4 * math.pi * area / p**2 if p > 0 else None,
        "touches_image_border": bool(x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1),
    }


def measure_mask(mask: np.ndarray) -> dict:
    """Whole-mask measures plus every 8-connected component, largest first."""
    mask = as_mask(mask)
    labels, n = label_components(mask)
    components = [{"label": i, **region_measures(labels == i)} for i in range(1, n + 1)]
    components.sort(key=lambda c: (-c["area_px"], c["label"]))
    whole = region_measures(mask)
    if n > 1:
        whole["circularity"] = None  # shape of a union of separate regions is not meaningful
    return {
        "image_height": mask.shape[0],
        "image_width": mask.shape[1],
        "connectivity": CONNECTIVITY,
        "units": UNITS,
        "foreground": whole,
        "n_components": n,
        "largest_component": components[0] if components else None,
        "components": components,
    }


def compare_masks(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Agreement between a predicted and a reference mask (same empty conventions as training)."""
    pred, truth = as_mask(pred), as_mask(truth)
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {truth.shape}")
    tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
    p, t = measure_mask(pred), measure_mask(truth)
    pc, tc = p["foreground"]["centroid"], t["foreground"]["centroid"]
    return {
        "dice": dice(tp, fp, fn),
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "area_pred_px": p["foreground"]["area_px"],
        "area_truth_px": t["foreground"]["area_px"],
        "area_difference_px": p["foreground"]["area_px"] - t["foreground"]["area_px"],
        "centroid_distance_px": math.dist((pc["x"], pc["y"]), (tc["x"], tc["y"]))
        if pc and tc
        else None,
        "n_components_pred": p["n_components"],
        "n_components_truth": t["n_components"],
    }


def prediction_agreement(
    mask_present: bool, cls_probability: float | None, cls_threshold: float = 0.5
) -> dict:
    """A5 slice classifier vs segmentation. Informational only: the mask is never suppressed."""
    if cls_probability is None:
        return {
            "state": "classification_unavailable",
            "segmentation_positive": bool(mask_present),
            "classification_positive": None,
            "classification_probability": None,
            "classification_threshold": None,
        }
    cls_positive = cls_probability > cls_threshold  # same rule as training classification metrics
    if cls_positive != mask_present:
        state = "disagreement"
    else:
        state = "positive_agreement" if mask_present else "negative_agreement"
    return {
        "state": state,
        "segmentation_positive": bool(mask_present),
        "classification_positive": bool(cls_positive),
        "classification_probability": float(cls_probability),
        "classification_threshold": cls_threshold,
    }
