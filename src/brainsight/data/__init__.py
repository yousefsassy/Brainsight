"""LGG dataset pipeline (M1). Typical use::

from brainsight.data import PreprocessConfig, build_datasets, build_loaders
loaders = build_loaders(build_datasets(PreprocessConfig()), batch_size=16)
"""

from brainsight.data.dataset import (
    LGGSliceDataset,
    PreprocessConfig,
    build_cache,
    build_datasets,
    build_loaders,
    load_cache,
    slice_table,
)
from brainsight.data.index import SUBSETS, data_dir, download_dataset, load_split

__all__ = [
    "SUBSETS",
    "LGGSliceDataset",
    "PreprocessConfig",
    "build_cache",
    "build_datasets",
    "build_loaders",
    "data_dir",
    "download_dataset",
    "load_cache",
    "load_split",
    "slice_table",
]
