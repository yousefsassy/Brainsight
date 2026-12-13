"""Single-slice inference on trusted local checkpoints (M6/M7). Typical use::

from brainsight.inference import list_checkpoints, load_model, read_mri_tiff, predict
loaded = load_model(list_checkpoints()[0]["path"])        # CPU, eval mode, provenance attached
pred = predict(loaded, read_mri_tiff("slice.tif"), attention=True)
pred.probability, pred.mask, pred.cls_probability, pred.attention
"""

from brainsight.inference.predictor import (
    CHANNELS,
    DEFAULT_THRESHOLD,
    FLAIR,
    LoadedModel,
    Prediction,
    UnsupportedImageError,
    input_warnings,
    list_checkpoints,
    load_model,
    predict,
    preprocess,
    read_mri_tiff,
    validate_image,
)

__all__ = [
    "CHANNELS",
    "DEFAULT_THRESHOLD",
    "FLAIR",
    "LoadedModel",
    "Prediction",
    "UnsupportedImageError",
    "input_warnings",
    "list_checkpoints",
    "load_model",
    "predict",
    "preprocess",
    "read_mri_tiff",
    "validate_image",
]
