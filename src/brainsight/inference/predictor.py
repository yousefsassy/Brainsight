"""Checkpoint loading, validated LGG input, and single-slice prediction (CPU by default).

Input contract (docs/DATASET_SPECIFICATION.md §8): one LGG TIFF slice, uint8 (256, 256, 3), channels
[pre-contrast, FLAIR, post-contrast]. Preprocessing is the training-time code itself, not a copy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from brainsight.data import LGGSliceDataset, PreprocessConfig
from brainsight.data.index import file_sha256
from brainsight.models import BrainSightUNet
from brainsight.training import load_checkpoint, runs_dir

SIZE = 256
CHANNELS = ("pre-contrast", "FLAIR", "post-contrast")
FLAIR = 1
DEFAULT_THRESHOLD = 0.5


class UnsupportedImageError(ValueError):
    """The input is not a three-sequence 256 × 256 LGG slice in the dataset's format."""


@dataclass(frozen=True)
class LoadedModel:
    model: BrainSightUNet  # eval mode
    preprocess: PreprocessConfig  # exactly as saved with the checkpoint
    provenance: dict
    device: torch.device


@dataclass
class Prediction:
    image: np.ndarray  # uint8 (256, 256, 3) validated input
    probability: np.ndarray  # float32 (256, 256) sigmoid of the segmentation logits (uncalibrated)
    mask: np.ndarray  # bool (256, 256): probability > threshold (same rule as training metrics)
    threshold: float
    cls_probability: float | None  # A5 slice-level sigmoid, else None
    attention: tuple[np.ndarray, ...] | None  # α maps at 256, 128, 64, 32 px (A2, A4, A5)
    provenance: dict
    warnings: list[str] = field(default_factory=list)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> LoadedModel:
    """Load a trusted local ``best.pt``/``last.pt`` (``weights_only=True``) with its provenance."""
    path = Path(path)
    model, ckpt = load_checkpoint(path, device)
    missing = {"train_config", "preprocess", "model_config", "epoch", "git"} - set(ckpt)
    if missing:
        raise ValueError(f"{path} is not a BrainSight training checkpoint (missing {missing})")
    tc, spec = ckpt["train_config"], model.config.spec
    metrics = ckpt.get("metrics") or {}
    provenance = {
        "checkpoint_file": path.name,
        "checkpoint_sha256": file_sha256(path),
        "experiment": ckpt.get("experiment"),
        "arch": model.config.arch,
        "arch_name": spec.name,
        "seed": tc["seed"],
        "variant": tc["variant"],
        "epoch": ckpt["epoch"],
        "checkpoint_kind": ckpt.get("kind"),
        "git_commit": ckpt["git"].get("commit"),
        "git_dirty": ckpt["git"].get("dirty"),
        "split_id": (ckpt.get("data") or {}).get("split_id"),
        "validation_patient_dice": metrics.get("patient_dice"),
        # only the frozen M5 configuration ("main") yields models meant for reporting
        "development_checkpoint": tc["variant"] != "main",
        "has_classifier": spec.classification,
        "has_attention": spec.attention_gates,
    }
    device = torch.device(device)
    return LoadedModel(model, PreprocessConfig(**ckpt["preprocess"]), provenance, device)


def list_checkpoints(root: str | Path | None = None) -> list[dict]:
    """Finished runs that have a ``best.pt`` (reads only their JSON files, not the weights)."""
    rows = []
    for best in sorted(Path(root or runs_dir()).glob("**/best.pt")):
        run = best.parent
        if not (run / "summary.json").exists():
            continue  # still training: its best.pt may change
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        tc = config["train_config"]
        rows.append(
            {
                "path": str(best),
                "experiment": config["experiment"],
                "arch": tc["arch"],
                "seed": tc["seed"],
                "variant": tc["variant"],
                "status": summary["status"],
                "best_epoch": summary["best_epoch"],
                "validation_patient_dice": summary["best_patient_dice"],
                "development_checkpoint": tc["variant"] != "main",
            }
        )
    return rows


def validate_image(image: np.ndarray) -> np.ndarray:
    """Return ``image`` if it has the LGG slice format, else raise ``UnsupportedImageError``.

    Pixel values cannot prove which MRI sequence a channel holds; this rejects only what is
    certainly not a slice (wrong size/type). Identical channels are a warning, not an error: the
    dataset's FLAIR-only patients have FLAIR copied into all three channels (D-026).
    """
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.shape != (SIZE, SIZE, 3):
        raise UnsupportedImageError(
            f"expected uint8 (256, 256, 3) [pre-contrast, FLAIR, post-contrast], "
            f"got {image.dtype} {image.shape}"
        )
    return image


def input_warnings(image: np.ndarray) -> list[str]:
    """Soft checks against the dataset's appearance (near-black background around the head)."""
    warnings = []
    if (image[..., 0] == image[..., 1]).all() and (image[..., 1] == image[..., 2]).all():
        warnings.append(
            "all three channels are identical: either a FLAIR-only slice (missing sequences "
            "replaced by FLAIR, as for 6 dataset patients) or a grayscale image that is not MRI"
        )
    dark = float((image[..., 1] <= 5).mean())  # FLAIR channel; pre/post backgrounds can be bright
    if dark < 0.05:  # D-030: every train/validation slice has >= 9.2 % near-black FLAIR pixels
        warnings.append(
            f"only {dark:.1%} of FLAIR pixels are near-black (<= 5); every training and validation "
            "slice has at least 9 %, so this input may not match the training data"
        )
    return warnings


def read_mri_tiff(path: str | Path) -> np.ndarray:
    """Read one LGG-format TIFF slice (other file formats are rejected, not converted)."""
    with Image.open(path) as im:
        if im.format != "TIFF":
            raise UnsupportedImageError(f"expected an LGG TIFF slice, got {im.format}")
        if im.mode != "RGB":
            raise UnsupportedImageError(f"expected a 3-channel TIFF, got mode {im.mode}")
        return validate_image(np.asarray(im))


def preprocess(image: np.ndarray, config: PreprocessConfig) -> torch.Tensor:
    """``(1, 3, 256, 256)`` float32 normalized exactly as ``LGGSliceDataset`` (evaluation mode)."""
    x = torch.from_numpy(np.ascontiguousarray(validate_image(image).transpose(2, 0, 1))).float()
    # shortcut: calls the dataset's own method (it reads only self.config) so the frozen data
    # pipeline stays untouched during M5; move it to a module function after M5 (D-022).
    return LGGSliceDataset._normalize(SimpleNamespace(config=config), x)[None]


def predict(
    loaded: LoadedModel,
    image: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    attention: bool = False,
) -> Prediction:
    """Run one validated slice through the model without gradients."""
    if loaded.model.training:
        raise RuntimeError("model must be in eval mode")
    x = preprocess(image, loaded.preprocess).to(loaded.device)
    with torch.inference_mode():
        out = loaded.model(x, return_attention=attention)
    probability = torch.sigmoid(out.seg_logits.float())[0, 0].cpu().numpy()
    cls = None if out.cls_logits is None else float(torch.sigmoid(out.cls_logits.float())[0, 0])
    maps = None
    if out.attention is not None:
        maps = tuple(a[0, 0].float().cpu().numpy() for a in out.attention)
    warnings = input_warnings(image)
    if loaded.provenance["development_checkpoint"]:
        warnings.append(
            f"development checkpoint ({loaded.provenance['variant']}): not a trained result"
        )
    return Prediction(
        image=image,
        probability=probability,
        mask=probability > threshold,
        threshold=threshold,
        cls_probability=cls,
        attention=maps,
        provenance=loaded.provenance,
        warnings=warnings,
    )
