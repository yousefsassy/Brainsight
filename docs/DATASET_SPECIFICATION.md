# Dataset specification

Status labels: **VERIFIED** (recomputed in M0), **RECORDED** (Deliverable 2 outputs; re-verify in M1),
**UNVERIFIED** (believed, not yet checked), **OPEN** (decision pending).

## 1. Source

| Item | Value | Status |
|---|---|---|
| Dataset | LGG MRI Segmentation, Kaggle `mateuszbuda/lgg-mri-segmentation` | RECORDED |
| Version | 2 (observed KaggleHub cache path; must be pinned in M1) | RECORDED |
| Origin | TCIA images of 110 TCGA lower-grade glioma patients with a FLAIR sequence and genomic cluster data (dataset README) | RECORDED |
| Annotation | "Manual FLAIR abnormality segmentation masks" (README); radiologist approval per the dataset author's repository | RECORDED |
| Reference paper | Buda et al., *Computers in Biology and Medicine* 2019 (dataset author's study) | UNVERIFIED citation details |
| License / terms | Not checked. Confirm on the Kaggle page before publishing any images beyond the notebook | OPEN (M1) |

## 2. Segmentation target (wording rule)

The masks delineate the **FLAIR hyperintense abnormality** visible on the FLAIR sequence. This is not a
delineation of tumor sub-regions (enhancing tumor, necrosis, edema) and may include non-tumoral or
infiltrative signal. In code, results and the app, call the target **"FLAIR abnormality"** or
"annotated abnormality". "Tumor" may appear only in the project title or with this qualification.

## 3. Files and encoding (RECORDED)

- 110 folders `TCGA_<site>_<id>_<YYYYMMDD>`; images `<folder>_<slice>.tif`, masks `<folder>_<slice>_mask.tif`.
- The archive contains the data twice (`kaggle_3m/` and `lgg-mri-segmentation/kaggle_3m/`): 15,716 TIFFs →
  7,858 pairs → **3,929 unique pairs** after SHA-256 verification (0 conflicts).
- Images: `(256, 256, 3)` uint8, range 0–255. Masks: `(256, 256)` uint8, values {0, 255}.
- `data.csv` (110 × 18): genomic clusters and clinical fields (grade, age, gender, race, ethnicity,
  death, coded laterality/location). **Not used** by any model; never shown in the app.

## 4. Channels

| Index | Sequence (README) |
|---|---|
| 0 | pre-contrast |
| 1 | FLAIR (present for every case; source of the annotation) |
| 2 | post-contrast |

Missing sequences were replaced with FLAIR. The README's availability counts (101 complete, 9 without
post-contrast, 6 without pre-contrast) sum to 116, not 110: **inconsistent source** (VERIFIED by
arithmetic). M1 check: infer replacement per patient by testing channel equality (channel 0 == 1 or
2 == 1), and report it.

## 5. Statistics (RECORDED)

| Quantity | Value |
|---|---|
| Patients / unique slices | 110 / 3,929 |
| Slices per patient | 20–88 (median 33, mean 35.7) |
| Slices with annotated abnormality | 1,373 (34.95 %) |
| Empty-mask slices | 2,556 (65.05 %) |
| Foreground pixels (all slices) | 1.03 % |
| Abnormality area on positive slices (% of image) | P10 0.48 %, P50 2.33 %, P90 6.34 %; min ≈ 7 px (0.0107 %), max 12.10 % |

## 6. Patient partition (VERIFIED, frozen)

`configs/splits/lgg_patient_split_v1.json` — byte-identical to the Deliverable 2 manifest
(SHA-256 `1ced0557…899df073`), protected by `tests/test_split_manifest.py`.

| Subset | Patients | Slices (RECORDED) | Positive slices | Foreground pixels |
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
- **No physical calibration:** slices were resampled to 256 × 256 and no pixel spacing or slice
  thickness is provided (M1: confirm TIFF tags carry no spacing). All measurements are in **pixels** and
  **% of image area**. No mm, mm², cm³ or volume claims.
- **No verified orientation:** do not report left/right or anatomical location. `data.csv` laterality is
  numerically coded without a codebook and is not used.
- Slices from one patient are correlated; all statistics that claim independence must aggregate by patient.

## 8. Current preprocessing contract (Deliverable 2; M1 may revise, see N-06)

1. Validate shape/dtype/labels; fail on anything unexpected.
2. Image → float32 `/255`, HWC → CHW `(3,256,256)`. Mask → `{0,1}` float32 `(1,256,256)`.
3. Training only: horizontal flip p = 0.5 and rotation in ±10° with shared geometry (bilinear image,
   nearest mask, zero fill). Validation/test: no augmentation.

## 9. Storage convention

Raw download in `$BRAINSIGHT_DATA_DIR/raw/` (default `./data/raw/`), derived caches in
`$BRAINSIGHT_DATA_DIR/cache/`. Nothing under `data/` is committed. The dataset is re-downloaded with
KaggleHub; its content fingerprint (`915dfeba…a17ccd2`) is checked after download.
