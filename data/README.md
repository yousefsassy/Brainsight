# data/ (local only, git-ignored)

Dataset files never enter Git. Location is overridable with `BRAINSIGHT_DATA_DIR`.

Layout (created by `uv run python scripts/prepare_data.py`):

```
data/
├── raw/          # KaggleHub download of mateuszbuda/lgg-mri-segmentation, version 2 (~2.2 GB extracted)
└── cache/        # lgg_v2_slices.npz (verified uint8 arrays, 1.03 GB) + m1_preprocessing.png; safe to delete
```

The patient partition is **not** stored here: it is versioned in
`configs/splits/lgg_patient_split_v1.json`. See `docs/DATASET_SPECIFICATION.md`.
