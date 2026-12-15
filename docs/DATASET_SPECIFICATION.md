# Dataset specification

Status labels: **VERIFIED** (recomputed from the raw files in M0/M1), **RECORDED** (Deliverable 2 outputs),
**UNVERIFIED** (believed, not yet checked), **OPEN** (decision pending).

## 1. Source

| Item | Value | Status |
|---|---|---|
| Dataset | LGG MRI Segmentation, Kaggle `mateuszbuda/lgg-mri-segmentation` | VERIFIED |
| Version | **2, pinned** in code (`brainsight.data.index.DATASET_HANDLE`); anonymous KaggleHub download | VERIFIED (M1) |
| Content fingerprint | `915dfeba…a17ccd2` recomputed from the raw files = manifest value | VERIFIED (M1) |
| Origin | TCIA images of 110 TCGA lower-grade glioma patients with a FLAIR sequence and genomic cluster data (dataset README) | RECORDED |
| Annotation | "Manual FLAIR abnormality segmentation masks" (README); radiologist approval per the dataset author's repository | RECORDED |
| Reference paper | Buda et al., *Computers in Biology and Medicine* 2019 (dataset author's study) | UNVERIFIED citation details |
| License / terms | **CC BY-NC-SA 4.0** (Kaggle API metadata `licenseNameNullable`, fetched 2026-12-13): attribution, non-commercial, share-alike. Academic use is permitted; any published derived image must credit the dataset and carry the same license. The public MRI pairs now ship with the dashboard, superseding D-016 for these files only. See [credits](../data/README.md) | VERIFIED (M1) |

## 2. Segmentation target (wording rule)

The masks delineate the **FLAIR hyperintense abnormality** visible on the FLAIR sequence. This is not a
delineation of tumor sub-regions (enhancing tumor, necrosis, edema) and may include non-tumoral or
infiltrative signal. In code, results and the app, call the target **"FLAIR abnormality"** or
"annotated abnormality". "Tumor" may appear only in the project title or with this qualification.

## 3. Files and encoding (VERIFIED in M1)

- 110 folders `TCGA_<site>_<id>_<YYYYMMDD>`; images `<folder>_<slice>.tif`, masks `<folder>_<slice>_mask.tif`.
- The archive contains the data twice (`kaggle_3m/` and `lgg-mri-segmentation/kaggle_3m/`): 15,716 TIFFs →
  7,858 pairs → **3,929 unique pairs** after SHA-256 verification (0 conflicts). No image content
  (file bytes or decoded pixels) appears under two (patient, slice) keys; no all-black images.
- Images: `(256, 256, 3)` uint8, range 0–255. Masks: `(256, 256)` uint8, values {0, 255}.
- `data.csv` (110 × 18): genomic clusters and clinical fields (grade, age, gender, race, ethnicity,
  death, coded laterality/location). **Not used** by any model; never shown in the app.

## 4. Channels

| Index | Sequence (README) |
|---|---|
| 0 | pre-contrast |
| 1 | FLAIR (present for every case; source of the annotation) |
| 2 | post-contrast |

Order confirmed by the dataset README ("pre-contrast, FLAIR, post-contrast (in this order of channels)").
Missing sequences were replaced with FLAIR. **Measured (M1, channel byte-equality on every slice):**
6 patients are FLAIR-only (channels 0 and 2 both equal FLAIR), 4 more lack only post-contrast, so
100 complete / 10 post missing / 6 pre missing. The README says 101 / 9 / 6; its 116 total double-counts
the 6 FLAIR-only cases, and one post-missing case differs (README error or a byte-identical copy).
Patient lists: `docs/evidence/m1_dataset_audit.json`. 8 further patients have post == FLAIR on 1–2
slices only (incidental). Channels are kept as provided; no sequence is synthesized.

## 5. Statistics (VERIFIED in M1: recomputed, identical to Deliverable 2)

Source: `docs/evidence/m1_dataset_audit.json` (`scripts/prepare_data.py`).

| Quantity | Value |
|---|---|
| Patients / unique slices | 110 / 3,929 |
| Slices per patient | 20–88 (median 33, mean 35.7) |
| Slices with annotated abnormality | 1,373 (34.95 %) |
| Empty-mask slices | 2,556 (65.05 %) |
| Foreground pixels (all slices) | 1.03 % |
| Abnormality area on positive slices (% of image) | P10 0.48 %, P50 2.33 %, P90 6.34 %; min 7 px (0.0107 %), max 12.10 % |
| Patients with no annotated slice | 0 |

## 6. Patient partition (VERIFIED, frozen)

`configs/splits/lgg_patient_split_v1.json` — byte-identical to the Deliverable 2 manifest
(SHA-256 `1ced0557…899df073`), protected by `tests/test_split_manifest.py`.

| Subset | Patients | Slices (VERIFIED M1) | Positive slices | Foreground pixels |
|---|---|---|---|---|
| train | 77 | 2,714 | 922 (33.97 %) | 0.968 % |
| validation | 17 | 643 | 247 (38.41 %) | 1.230 % |
| test | 16 | 572 | 204 (35.66 %) | 1.097 % |

Seed 42, target 70/15/15 by patient, largest-remainder allocation. 110 distinct patient prefixes, so no
person appears under two folder IDs (VERIFIED). Acquisition sites differ across subsets (HT: 26/6/2,
DU: 31/7/7, CS: 10/2/4, FG: 9/2/3, EZ: 1/0/0).

**Rule:** the partition never changes without a new manifest version, a decision record, and re-running
every experiment.

## 7. Semantics and limits

- An empty mask means **no annotated abnormality on that slice**. Every patient in the dataset has a
  lower-grade glioma; no slice or patient may be called "healthy".
- **No physical calibration (VERIFIED M1):** all 7,858 TIFFs carry the same 11 baseline tags with no
  XResolution/YResolution/ResolutionUnit and no spacing or thickness anywhere in the dataset. All measurements are in **pixels** and
  **% of image area**. No mm, mm², cm³ or volume claims.
- **No verified orientation:** do not report left/right or anatomical location. `data.csv` laterality is
  numerically coded without a codebook and is not used.
- Slices from one patient are correlated; all statistics that claim independence must aggregate by patient.

## 8. Preprocessing contract (M1, `brainsight.data`, configurable via `PreprocessConfig`)

1. Validate every pair on load (image `(256,256,3)` uint8, mask `(256,256)` {0,255}); fail otherwise.
   No resizing, skull stripping or contrast enhancement.
2. Training only, shared geometry from one draw: horizontal flip p = 0.5, rotation U(±10°)
   (D2 values), optional zoom (`scale_range`, default off); bilinear image, **nearest** mask, zero fill.
   Implemented with `affine_grid`/`grid_sample` instead of D2's PIL (D-010): same operations,
   slightly different interpolation numerics.
3. Normalization (default **`slice_zscore`**, D-015): per slice and channel, mean/std from the slice's
   own nonzero pixels, applied to every pixel. Uses no other sample and no label, so no statistic
   comes from validation or test data. `unit` (x/255, D2) stays available for comparison.
   Optional train-only intensity jitter (`intensity_jitter`, default off).
4. Mask → float32 `{0,1}` `(1,256,256)`; classification label = 1 if the **transformed** mask has any
   foreground (recomputed after augmentation, so it always matches the target). Empty slices are kept.
5. Validation/test: steps 1, 3, 4 only; deterministic.

Each sample: `image`, `mask`, `label` `(1,)`, `patient_id`, `slice_index` (identifiers are for
evaluation only, never model inputs). Mask-derived area: pixels and % of image (`slice_table`).

**Why `slice_zscore` (dataset evidence, no training).** The two validation patients D2 missed
entirely are the darkest and third-darkest FLAIR volumes in the dataset (mean nonzero FLAIR 6.1 and
12.5 on 0–255; every training patient is ≥ 13.6), while their lesion-to-brain contrast (3.5×, 3.3×)
and lesion size are at the training median. Two **test** patients are also darker than every training
patient. Fixed /255 scaling hands the model a global-brightness shift it never saw; per-slice
standardization removes it. Their sequences are complete (no channel substitution).

## 9. Storage convention

Raw download in `$BRAINSIGHT_DATA_DIR/raw/` (default `./data/raw/`, KaggleHub layout, ~2.2 GB on disk),
derived cache `$BRAINSIGHT_DATA_DIR/cache/lgg_v2_slices.npz` (1.03 GB, uint8, built by
`scripts/prepare_data.py` or on first `load_cache()` only after the fingerprint matches the manifest).
Nothing under `data/` is committed.
