"""Dataset discovery, image-mask pairing, deduplication, fingerprint and frozen split loading.

Pairing, deduplication and the fingerprint reproduce Deliverable 2 (cells 13, 15, 26) exactly, so
the fingerprint in the frozen split manifest can be re-verified. See docs/DATASET_SPECIFICATION.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

DATASET_SLUG = "mateuszbuda/lgg-mri-segmentation"
DATASET_VERSION = "2"
DATASET_HANDLE = f"{DATASET_SLUG}/versions/{DATASET_VERSION}"
REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_PATH = REPO_ROOT / "configs" / "splits" / "lgg_patient_split_v1.json"
SUBSETS = ("train", "validation", "test")
KEY = ["patient_id", "slice_index"]


def data_dir() -> Path:
    """``$BRAINSIGHT_DATA_DIR`` (default ``<repo>/data``)."""
    return Path(os.environ.get("BRAINSIGHT_DATA_DIR", REPO_ROOT / "data")).resolve()


def kagglehub_root(base: Path | None = None) -> Path:
    """Where ``KAGGLEHUB_CACHE=<data>/raw`` puts the pinned version."""
    base = base or data_dir()
    return base / "raw" / "datasets" / DATASET_SLUG / "versions" / DATASET_VERSION


def download_dataset(base: Path | None = None) -> Path:
    """Download the pinned version into ``<data>/raw`` (reuses an existing copy)."""
    root = kagglehub_root(base)
    if root.is_dir():
        return root
    os.environ["KAGGLEHUB_CACHE"] = str((base or data_dir()) / "raw")
    import kagglehub  # imported late: it reads KAGGLEHUB_CACHE at import time

    return Path(kagglehub.dataset_download(DATASET_HANDLE)).resolve()


def discover_pairs(root: Path) -> pd.DataFrame:
    """Pair every ``*_mask.tif`` with its image in the same folder; raise on any naming issue."""
    rasters = [p for p in Path(root).rglob("*") if p.suffix.lower() in {".tif", ".tiff"}]
    masks = [p for p in rasters if p.stem.lower().endswith("_mask")]
    images = {(p.parent, p.stem): p for p in rasters if not p.stem.lower().endswith("_mask")}
    rows, issues, used = [], [], set()
    for mask_path in masks:
        image_path = images.get((mask_path.parent, mask_path.stem[:-5]))
        match = image_path and re.fullmatch(r"(.+)_(\d+)", image_path.stem)
        if not match or match.group(1) != image_path.parent.name:
            issues.append(f"no image or bad name for {mask_path}")
            continue
        used.add(image_path)
        rows.append(
            {
                "patient_id": match.group(1),
                "slice_index": int(match.group(2)),
                "image_path": str(image_path),
                "mask_path": str(mask_path),
            }
        )
    issues += [f"image without mask: {p}" for p in sorted(set(images.values()) - used)]
    if issues or not rows:
        raise ValueError(f"{len(issues)} pairing issues, e.g. {issues[:3]}; {len(rows)} pairs")
    return pd.DataFrame(rows).sort_values([*KEY, "image_path", "mask_path"], ignore_index=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def deduplicate(pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Hash files, collapse identical copies of a (patient, slice); raise on conflicting copies.

    Also checks that no image or mask content appears under two different (patient, slice) keys
    (W-09: identical images under different patient identities would leak across the split).
    """
    df = pairs.copy()
    df["image_sha256"] = [file_sha256(p) for p in df["image_path"]]
    df["mask_sha256"] = [file_sha256(p) for p in df["mask_path"]]
    groups = df.groupby(KEY)
    conflicts = int((groups[["image_sha256", "mask_sha256"]].nunique() > 1).any(axis=1).sum())
    if conflicts:
        raise ValueError(f"{conflicts} (patient, slice) keys have copies with different content")
    unique = df.drop_duplicates(KEY, keep="first").reset_index(drop=True)
    cross_patient_image = unique.groupby("image_sha256")["patient_id"].nunique().gt(1).sum()
    report = {
        "raw_pairs": len(df),
        "unique_pairs": len(unique),
        "copies_removed": len(df) - len(unique),
        "conflicting_keys": conflicts,
        "images_shared_by_keys": int(unique["image_sha256"].duplicated(keep=False).sum()),
        "images_shared_across_patients": int(cross_patient_image),
    }
    return unique, report


def fingerprint(unique: pd.DataFrame) -> str:
    """Content fingerprint exactly as Deliverable 2 cell 26 (identity + file hashes, no paths)."""
    rows = unique.sort_values(KEY)[[*KEY, "image_sha256", "mask_sha256"]]
    return hashlib.sha256(rows.to_json(orient="records").encode("utf-8")).hexdigest()


def load_split(path: Path = SPLIT_PATH) -> dict:
    """Frozen manifest; asserts the three subsets are disjoint."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    sets = [set(manifest["patients"][s]) for s in SUBSETS]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1 :]):
        raise ValueError("patient overlap between subsets in the split manifest")
    return manifest


def assign_subsets(unique: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Add a ``subset`` column; every slice must belong to exactly one listed patient."""
    owner = {pid: s for s in SUBSETS for pid in manifest["patients"][s]}
    df = unique.assign(subset=unique["patient_id"].map(owner))
    if df["subset"].isna().any() or set(owner) != set(df["patient_id"]):
        raise ValueError("dataset patients do not match the split manifest")
    return df
