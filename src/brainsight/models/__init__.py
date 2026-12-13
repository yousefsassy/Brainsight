"""A1–A5 segmentation models (M2–M3). Typical use::

from brainsight.models import build_model
model = build_model("A4")            # or "hybrid_unet", or ModelConfig / saved config dict
out = model(images)                  # images (B, 3, 256, 256) float
out.seg_logits                       # (B, 1, 256, 256) raw logits; out.cls_logits (B, 1) on A5
"""

from brainsight.models.network import (
    ARCHITECTURES,
    BrainSightUNet,
    ModelConfig,
    ModelOutput,
    build_model,
    count_parameters,
    resolve_arch,
)

__all__ = [
    "ARCHITECTURES",
    "BrainSightUNet",
    "ModelConfig",
    "ModelOutput",
    "build_model",
    "count_parameters",
    "resolve_arch",
]
