# data/ (local only, git-ignored)

Dataset files never enter Git. Location is overridable with `BRAINSIGHT_DATA_DIR`.

Planned layout (created by the M1 acquisition step, not yet present):

```
data/
├── raw/          # KaggleHub download of mateuszbuda/lgg-mri-segmentation, version 2 (~714 MB archive)
└── cache/        # optional preprocessed arrays derived from raw/ (reproducible, safe to delete)
```

The patient partition is **not** stored here: it is versioned in
`configs/splits/lgg_patient_split_v1.json`. See `docs/DATASET_SPECIFICATION.md`.
