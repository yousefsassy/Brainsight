"""RAM-cached slice arrays, synchronized augmentation, PyTorch Dataset and DataLoaders.

Sample contract (docs/DATASET_SPECIFICATION.md §8):
    image  float32 (3, 256, 256)   channels [pre-contrast, FLAIR, post-contrast]
    mask   float32 (1, 256, 256)   values {0, 1} (FLAIR abnormality)
    label  float32 (1,)            1 if the *transformed* mask has any foreground
    patient_id str, slice_index int   for evaluation only, never a model input
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from brainsight.data import index
from brainsight.reproducibility import seed_worker

SIZE = 256


@dataclass(frozen=True)
class PreprocessConfig:
    """Geometry defaults reproduce Deliverable 2; normalization differs (D-015, spec §8)."""

    normalization: str = (
        "slice_zscore"  # per-slice, per-channel z on nonzero pixels | "unit": x/255 (D2)
    )
    hflip_p: float = 0.5
    rotate_deg: float = 10.0  # uniform in [-rotate_deg, rotate_deg]
    scale_range: float = 0.0  # zoom uniform in [1 - s, 1 + s]; 0 = off (D2)
    intensity_jitter: float = 0.0  # per-channel gain/bias uniform in ±j; 0 = off (D2)


def load_tiff_pair(image_path: str, mask_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read and validate one pair: image (256,256,3) uint8, mask (256,256) values {0,255}."""
    image = np.asarray(Image.open(image_path))
    mask = np.asarray(Image.open(mask_path))
    if image.shape != (SIZE, SIZE, 3) or image.dtype != np.uint8:
        raise ValueError(f"unexpected image {image.shape} {image.dtype}: {image_path}")
    if mask.shape != (SIZE, SIZE) or mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
        raise ValueError(f"unexpected mask {mask.shape} {mask.dtype}: {mask_path}")
    return image, mask


def build_cache(base: Path | None = None) -> Path:
    """Discover, deduplicate, verify the fingerprint, then save all slices as one ``.npz``."""
    base = base or index.data_dir()
    manifest = index.load_split()
    unique, _ = index.deduplicate(index.discover_pairs(index.kagglehub_root(base)))
    fp = index.fingerprint(unique)
    if fp != manifest["dataset_sha256"]:
        raise ValueError(f"dataset fingerprint {fp} != manifest {manifest['dataset_sha256']}")
    df = index.assign_subsets(unique, manifest)
    pairs = [load_tiff_pair(i, m) for i, m in zip(df["image_path"], df["mask_path"], strict=True)]
    path = cache_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        images=np.stack([p[0] for p in pairs]).transpose(0, 3, 1, 2),  # N,3,H,W
        masks=np.stack([p[1] for p in pairs]) // 255,  # N,H,W in {0,1}
        patient_id=df["patient_id"].to_numpy(str),
        slice_index=df["slice_index"].to_numpy(np.int64),
        subset=df["subset"].to_numpy(str),
        fingerprint=np.array(fp),
    )
    return path


def cache_path(base: Path | None = None) -> Path:
    return (base or index.data_dir()) / "cache" / f"lgg_v{index.DATASET_VERSION}_slices.npz"


def load_cache(base: Path | None = None) -> dict:
    """Load the verified cache, building it on first use. Arrays stay uint8 (~1 GB)."""
    path = cache_path(base)
    if not path.exists():
        build_cache(base)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    # shortcut: trusts the cache built after fingerprint verification; delete it if raw data change.
    if str(arrays["fingerprint"]) != index.load_split()["dataset_sha256"]:
        raise ValueError(f"cache {path} was built from a different dataset; delete it")
    return arrays


def _affine(image: torch.Tensor, mask: torch.Tensor, angle: float, scale: float, flip: bool):
    """One shared geometry: bilinear image, nearest mask, zero fill (as D2)."""
    a = math.radians(angle)
    cos, sin = math.cos(a) / scale, math.sin(a) / scale
    sx = -1.0 if flip else 1.0  # flip in output space, applied before rotation of the sampling grid
    theta = torch.tensor([[cos * sx, -sin, 0.0], [sin * sx, cos, 0.0]], dtype=torch.float32)
    grid = F.affine_grid(theta[None], [1, 1, SIZE, SIZE], align_corners=False)
    image = F.grid_sample(image[None], grid, "bilinear", "zeros", align_corners=False)[0]
    mask = F.grid_sample(mask[None], grid, "nearest", "zeros", align_corners=False)[0]
    return image, mask


class LGGSliceDataset(Dataset):
    """Slices of one subset. ``train=True`` enables augmentation; otherwise fully deterministic."""

    def __init__(self, arrays: dict, subset: str, config: PreprocessConfig, train: bool = False):
        keep = arrays["subset"] == subset
        if not keep.any():
            raise ValueError(f"no slices for subset {subset!r}")
        # torch tensors are shared (not copied) with spawned DataLoader workers
        self.images = torch.from_numpy(np.ascontiguousarray(arrays["images"][keep]))
        self.masks = torch.from_numpy(np.ascontiguousarray(arrays["masks"][keep]))
        self.patient_id = arrays["patient_id"][keep].tolist()
        self.slice_index = arrays["slice_index"][keep].tolist()
        self.config, self.train = config, train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> dict:
        cfg = self.config
        image = self.images[i].float()
        mask = self.masks[i][None].float()
        if self.train:
            u = torch.rand(5).tolist()  # torch RNG: seeded per worker by the DataLoader generator
            flip = u[0] < cfg.hflip_p
            angle = (2 * u[1] - 1) * cfg.rotate_deg
            scale = 1 + (2 * u[2] - 1) * cfg.scale_range
            if flip or angle or scale != 1:
                image, mask = _affine(image, mask, angle, scale, flip)
        image = self._normalize(image)
        if self.train and cfg.intensity_jitter:
            gain, bias = (torch.rand(2, 3, 1, 1) * 2 - 1) * cfg.intensity_jitter
            image = image * (1 + gain) + bias
        return {
            "image": image,
            "mask": mask,
            "label": mask.amax().reshape(1),  # recomputed after geometry: matches the target
            "patient_id": self.patient_id[i],
            "slice_index": self.slice_index[i],
        }

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        if self.config.normalization == "unit":
            return image / 255.0
        if self.config.normalization == "slice_zscore":
            # statistics from this slice's own nonzero pixels only: no cross-sample information
            fg = image > 0
            n = fg.sum((1, 2), keepdim=True).clamp_min(1)
            mean = (image * fg).sum((1, 2), keepdim=True) / n
            var = (((image - mean) * fg) ** 2).sum((1, 2), keepdim=True) / n
            # applied to all pixels so zero fill from augmentation matches the natural background
            return (image - mean) / var.sqrt().clamp_min(1.0)
        raise ValueError(f"unknown normalization {self.config.normalization!r}")


def build_datasets(config: PreprocessConfig | None = None, arrays: dict | None = None) -> dict:
    """``{"train", "validation", "test"}`` datasets; augmentation on train only."""
    config = config or PreprocessConfig()
    arrays = arrays if arrays is not None else load_cache()
    return {s: LGGSliceDataset(arrays, s, config, train=s == "train") for s in index.SUBSETS}


def build_loaders(
    datasets: dict,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = True,
) -> dict:
    """Seeded loaders: train shuffles, validation/test keep manifest order.

    ``num_workers`` applies to train only: deterministic eval preprocessing is fast in-process, and
    each spawned Windows worker costs ~5 s startup (docs/evidence/m1_loader_benchmark.json).
    """
    loaders = {}
    for name, ds in datasets.items():
        train = name == "train"
        workers = num_workers if train else 0
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=train,
            drop_last=False,
            num_workers=workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            persistent_workers=workers > 0,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders


def slice_table(arrays: dict) -> pd.DataFrame:
    """One row per slice with mask-derived quantities (pixels, % of image)."""
    fg = arrays["masks"].reshape(len(arrays["masks"]), -1).sum(1)
    return pd.DataFrame(
        {
            "patient_id": arrays["patient_id"],
            "slice_index": arrays["slice_index"],
            "subset": arrays["subset"],
            "fg_pixels": fg,
            "fg_percent": fg / SIZE**2 * 100,
        }
    )
