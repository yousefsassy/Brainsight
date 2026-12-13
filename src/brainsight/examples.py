"""Validation slices of the frozen split for demonstration. The test subset is never listed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from brainsight.data import index
from brainsight.data.dataset import load_tiff_pair


def validation_slices(root: Path | None = None) -> pd.DataFrame:
    """``patient_id, slice_index, image_path, mask_path, annotated_px`` per validation slice."""
    pairs = index.discover_pairs(root or index.kagglehub_root())
    # M1 verified that copies of one (patient, slice) are byte-identical: keep the first copy
    unique = pairs.drop_duplicates(index.KEY, keep="first")
    df = index.assign_subsets(unique, index.load_split())
    df = df[df["subset"] == "validation"].reset_index(drop=True)
    areas = []
    for path in df["mask_path"]:
        with Image.open(path) as im:
            areas.append(int(np.count_nonzero(np.asarray(im))))
    df["annotated_px"] = areas
    return df[["patient_id", "slice_index", "image_path", "mask_path", "annotated_px"]]


def load_example(image_path: str, mask_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Validated image uint8 (256, 256, 3) and the annotated FLAIR abnormality as a bool mask."""
    image, mask = load_tiff_pair(image_path, mask_path)
    return image, mask > 0
