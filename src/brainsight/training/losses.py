"""Training losses (EXPERIMENTAL_PROTOCOL.md §3, D-011). Inputs are raw logits; math in float32."""

from __future__ import annotations

import torch
import torch.nn.functional as F

DICE_MODES = ("batch", "slice")


def soft_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, mode: str = "batch", smooth: float = 1.0
) -> torch.Tensor:
    """``1 − soft Dice`` on sigmoid probabilities.

    ``"slice"``: Dice per slice, then the mean (Deliverable 2). On an empty slice the term is
    ``1 − 1/(Σp + 1)`` and only vanishes when Σp ≪ 1 (W-04).
    ``"batch"``: intersection and sums pooled over the whole batch, then one Dice.
    """
    if mode not in DICE_MODES:
        raise ValueError(f"unknown Dice mode {mode!r}; expected one of {DICE_MODES}")
    p = torch.sigmoid(logits.float()).flatten(1)
    t = target.float().flatten(1)
    if mode == "batch":
        p, t = p.reshape(1, -1), t.reshape(1, -1)
    dice = (2 * (p * t).sum(1) + smooth) / (p.sum(1) + t.sum(1) + smooth)
    return 1 - dice.mean()


def training_loss(
    seg_logits: torch.Tensor,
    mask: torch.Tensor,
    cls_logits: torch.Tensor | None = None,
    label: torch.Tensor | None = None,
    *,
    dice_mode: str = "batch",
    dice_smooth: float = 1.0,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    cls_weight: float = 0.3,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``L_seg = w_bce·BCEWithLogits + w_dice·Dice``; A5 adds ``cls_weight·BCEWithLogits(cls)``.

    The classification term is only added: it never gates or rescales the segmentation term.
    """
    logits = seg_logits.float()  # BCEWithLogits applies the sigmoid itself: no sigmoid before it
    bce = F.binary_cross_entropy_with_logits(logits, mask.float())
    dice = soft_dice_loss(logits, mask, dice_mode, dice_smooth)
    seg = bce_weight * bce + dice_weight * dice
    parts = {"bce": bce, "dice": dice, "seg": seg}
    if cls_logits is None:
        return seg, parts
    cls = F.binary_cross_entropy_with_logits(cls_logits.float(), label.float())
    parts["cls"] = cls
    return seg + cls_weight * cls, parts
