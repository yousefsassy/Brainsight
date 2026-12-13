"""RGB uint8 renderings (H, W, 3) for display or export, plus one summary figure.

Attention maps show where the gates weighted features; they are not evidence that the model
reasoned correctly. Heatmaps show raw, uncalibrated probabilities.
"""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from brainsight.inference.predictor import FLAIR
from brainsight.quantification.measures import as_mask, boundary

RED = (230, 40, 40)
YELLOW = (255, 210, 0)
CYAN = (0, 200, 255)


def flair(image: np.ndarray) -> np.ndarray:
    """FLAIR channel of a uint8 (H, W, 3) slice as a gray RGB image."""
    return np.repeat(image[..., FLAIR : FLAIR + 1], 3, axis=-1)


def mask_image(mask: np.ndarray) -> np.ndarray:
    return np.repeat(as_mask(mask)[..., None] * np.uint8(255), 3, axis=-1)


def overlay(image: np.ndarray, mask: np.ndarray, color=RED, alpha: float = 0.45) -> np.ndarray:
    out = flair(image).astype(np.float32)
    m = as_mask(mask)
    out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return out.round().astype(np.uint8)


def agreement_overlay(
    image: np.ndarray, pred: np.ndarray, truth: np.ndarray, colors=(CYAN, RED, YELLOW), alpha=0.6
) -> np.ndarray:
    """FLAIR with true positive, false positive and false negative pixels of ``pred``."""
    out = flair(image).astype(np.float32)
    p, t = as_mask(pred), as_mask(truth)
    for m, color in zip((p & t, p & ~t, ~p & t), colors, strict=True):
        out[m] = (1 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return out.round().astype(np.uint8)


def contour(image: np.ndarray, mask: np.ndarray, color=YELLOW) -> np.ndarray:
    out = flair(image)
    out[boundary(mask)] = color
    return out


def boxes_and_centroids(image: np.ndarray, measurements: dict, color=CYAN) -> np.ndarray:
    """Contour plus each component's bounding box and centroid cross (from ``measure_mask``)."""
    out = flair(image)
    h, w = out.shape[:2]
    for comp in measurements["components"]:
        b = comp["bounding_box"]
        out[b["y_min"], b["x_min"] : b["x_max"] + 1] = color
        out[b["y_max"], b["x_min"] : b["x_max"] + 1] = color
        out[b["y_min"] : b["y_max"] + 1, b["x_min"]] = color
        out[b["y_min"] : b["y_max"] + 1, b["x_max"]] = color
        cy, cx = round(comp["centroid"]["y"]), round(comp["centroid"]["x"])
        out[max(cy - 3, 0) : min(cy + 4, h), cx] = YELLOW
        out[cy, max(cx - 3, 0) : min(cx + 4, w)] = YELLOW
    return out


def heatmap(values: np.ndarray, cmap: str = "inferno", vmax: float | None = 1.0) -> np.ndarray:
    """Colour-mapped [0, vmax] array (vmax None = the array's own maximum)."""
    top = float(values.max()) if vmax is None else vmax
    scaled = np.clip(values / top, 0, 1) if top > 0 else np.zeros_like(values)
    return (matplotlib.colormaps[cmap](scaled)[..., :3] * 255).round().astype(np.uint8)


def attention_overlay(image: np.ndarray, alpha_map: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """One gate's α map, nearest-upsampled to the image size and blended over FLAIR."""
    k = image.shape[0] // alpha_map.shape[0]
    up = np.kron(alpha_map, np.ones((k, k), np.float32))
    blend = (1 - weight) * flair(image) + weight * heatmap(up, "viridis")
    return blend.round().astype(np.uint8)


def summary_figure(prediction, measurements: dict) -> Figure:
    """FLAIR, probability, overlay, contour + boxes, and attention (if any) in one figure."""
    panels = [
        ("FLAIR (input channel 2)", flair(prediction.image)),
        ("Probability (raw, uncalibrated)", heatmap(prediction.probability)),
        (
            f"Mask overlay (p > {prediction.threshold:g})",
            overlay(prediction.image, prediction.mask),
        ),
        ("Contour, boxes, centroids", boxes_and_centroids(prediction.image, measurements)),
    ]
    if prediction.attention:
        a = prediction.attention[0]
        panels.append(
            (f"Attention gate α ({a.shape[0]} px)", attention_overlay(prediction.image, a))
        )
    fig = Figure(figsize=(3.2 * len(panels), 3.6), layout="constrained")
    for ax, (title, img) in zip(fig.subplots(1, len(panels)), panels, strict=True):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    return fig
