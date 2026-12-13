# Deliverable 2 notebook audit

**Audited file:** `references/deliverable2/BrainSight_AI_Deliverable_2-2.ipynb`
(SHA-256 `68a204b7…d2336c634`, unmodified). **Audit date:** 2026-12-13 (M0).
**Method:** every cell's source and stored outputs were read; key numbers were re-derived where possible
without the dataset (see "Verification performed"). Labels used below:
**VERIFIED** = confirmed from stored outputs or recomputed in M0; **RECORDED** = present in stored
outputs but not independently recomputable without the dataset (re-check in M1);
**OBSERVATION** = auditor's technical judgment.

## 1. Notebook identity and execution

| Item | Finding | Status |
|---|---|---|
| Format | nbformat 4.5; 59 cells (28 code, 31 markdown) | VERIFIED |
| Execution | Code cells ran once, top to bottom (execution counts 5…32, contiguous); 0 error outputs | VERIFIED |
| Runtime | Google Colab, Tesla T4, Python 3.13.16, torch 2.14.1+cu130 (CUDA 13.0), numpy 2.4.6, pandas 2.2.3, matplotlib 3.10.0, Pillow 11.3.0, tqdm 4.67.3, kagglehub 1.0.3 | VERIFIED (cell 4 output) |
| Metadata inconsistency | `language_info.version` says 3.11.0 but the run printed Python 3.13.16 (stale Colab metadata) | VERIFIED, harmless |
| Secrets | None. Only instruction text "use a Colab `KAGGLE_API_TOKEN` secret" | VERIFIED (pattern scan) |

## 2. Structure

| § | Cells | Content |
|---|---|---|
| 1–2 | 0–1 | Objectives; architectural plan (U-Net now, Attention U-Net and Hybrid Transformer Attention U-Net "Deliverable 3") |
| 3 | 2–4 | Environment: pip installs, imports, global seed 42, cuDNN deterministic, device report |
| 4 | 5–6 | KaggleHub download of `mateuszbuda/lgg-mri-segmentation` (version unpinned in code; observed version 2) |
| 5 | 7–21 | Inventory, README/CSV inspection, image–mask pairing, SHA-256 deduplication, structural checks, EDA |
| 6 | 22–24 | Annotation visualization (P10/P50/P90 area + one empty slice) |
| 7 | 25–28 | Patient-level 70/15/15 partition, manifest + fingerprints, subset composition |
| 8–9 | 29–37 | Preprocessing contract, augmentation, `Dataset`/`DataLoader`, input validation, augmentation preview |
| 10–13 | 38–49 | U-Net, BCE+Dice loss, metrics, 5-epoch training with checkpointing |
| 14–16 | 50–58 | Learning curves, selected-checkpoint metrics, prediction/error maps, conclusion, references |

## 3. Verified facts versus the project brief

| Brief claim | Notebook evidence | Status |
|---|---|---|
| 110 patients | 110 patient folders; `data.csv` has 110 rows | VERIFIED |
| 3,929 unique MRI–mask pairs | 15,716 TIFFs = 7,858 pairs = two identical archive roots (`kaggle_3m/` and `lgg-mri-segmentation/kaggle_3m/`); 3,929 duplicate groups, 0 hash conflicts, 3,929 copies removed | VERIFIED (outputs) |
| 256 × 256 resolution | All 3,929 images `(256,256,3)`, masks `(256,256)` | VERIFIED (outputs) |
| Three input channels | All images 3-channel uint8; README order: pre-contrast, FLAIR, post-contrast | VERIFIED (outputs) |
| Binary masks | Observed mask values `{0, 255}` across all pairs | VERIFIED (outputs) |
| Patient-level partitions | 77 / 17 / 16 patients; 2,714 / 643 / 572 slices; disjointness and exhaustiveness asserted | VERIFIED; manifest re-hashed in M0 |
| SHA-256 duplicate detection | Streamed SHA-256 of image and mask; duplicates keyed by (patient, slice) | VERIFIED (code + outputs) |
| Synchronized augmentation | Shared flip/rotation parameters for 3 channels + mask; train only (asserted) | VERIFIED (code + synthetic geometry test output) |
| Preliminary Standard U-Net | 7,763,041 trainable parameters; 5 epochs | VERIFIED (count recomputed in M0) |

## 4. Dataset statistics (RECORDED in outputs)

- Slices per patient: min 20, P25 23.25, median 33, mean 35.72, P75 39.5, max 88.
- Slices with annotated foreground: 1,373 / 3,929 (34.95 %); empty masks: 2,556.
- Foreground pixels: 1.03 % of all pixels.
- Foreground fraction in positive slices: mean 2.95 %, P10 0.48 %, median 2.33 %, P90 6.34 %,
  min 0.0107 % (~7 px), max 12.10 %.
- Subsets: train 922 positive / 1,792 empty (33.97 % positive, 0.968 % fg pixels);
  validation 247 / 396 (38.41 %, 1.230 %); test 204 / 368 (35.66 %, 1.097 %).
- Dataset content fingerprint `915dfeba…a17ccd2`; split-manifest SHA-256 `1ced0557…899df073`.

## 5. Pipeline details

**Preprocessing contract** (cell 30): fail on any shape/dtype other than `(256,256,3)` uint8 image and
`(256,256)` uint8 mask with values {0,255}; image `/255` to float32 [0,1] (fixed scaling, no per-patient
normalization); mask `>0` to {0,1} float32 `(1,256,256)`.

**Augmentation** (train only): horizontal flip p = 0.5; rotation uniform in ±10°, PIL bilinear for each
image channel and nearest for the mask, zero fill, canvas preserved. No intensity augmentation.

**Loaders:** batch 8, shuffle train only, `num_workers=0`, `drop_last=False`, seeded per-split generators
(`SEED + offset`), `seed_worker` reseeds the dataset's augmentation generator.

**Model** (cell 39): 2D U-Net, `DoubleConv` = 2 × (3×3 conv, no bias → BatchNorm → ReLU); encoder
32-64-128-256, bottleneck 512 at 16×16; `ConvTranspose2d(k=2,s=2)` upsampling; concatenation skips;
1×1 output conv → one logit per pixel. 7,763,041 parameters.

**Loss** (cell 41): `0.5·BCEWithLogits + 0.5·(1 − mean per-slice soft Dice)`, smoothing 1.0, computed in
float32.

**Metrics** (cell 43): threshold 0.5. Global Dice/IoU/precision/recall from epoch-summed TP/FP/FN;
positive-slice Dice (mean over slices with ground-truth foreground); patient Dice = per-patient Dice from
counts pooled over that patient's slices, then macro-averaged. Empty-case conventions: both empty → all
scores 1; empty prediction with foreground → 0; false positives on empty truth → Dice/IoU/precision 0,
recall 1.

**Training** (cells 45–49): AdamW lr 1e-4, weight decay 0.01, 5 epochs, autocast **bfloat16** (chosen
because `torch.cuda.is_bf16_supported()` returned True on the T4), no LR schedule, no early stopping.
Checkpoint = best **global validation Dice**; stored model state, config, split manifest, per-patient
validation table at `/content/BrainSight_UNet_best.pt` (ephemeral; not supplied).

## 6. Recorded results (validation only — the test set was never evaluated)

| Epoch | Train loss | Val loss | Train Dice | Val Dice | Val IoU | Val precision | Val recall |
|---|---|---|---|---|---|---|---|
| 1 | 0.6911 | 0.6645 | 0.2913 | 0.3022 | 0.1780 | 0.2240 | 0.4642 |
| 2 | 0.6179 | 0.5955 | 0.6421 | 0.5260 | 0.3568 | 0.4818 | 0.5791 |
| 3 | 0.5696 | 0.5512 | 0.6682 | 0.5963 | 0.4248 | 0.6998 | 0.5194 |
| **4 (selected)** | 0.5305 | 0.5166 | 0.7156 | **0.6461** | 0.4772 | 0.6774 | 0.6175 |
| 5 | 0.4987 | 0.4990 | 0.7301 | 0.5130 | 0.3450 | 0.4107 | 0.6831 |

Selected checkpoint (epoch 4): global Dice 0.6461, IoU 0.4772, precision 0.6774, recall 0.6175,
**positive-slice Dice 0.5422, patient macro-Dice 0.5989**, TP 320,152 / FP 152,466 / FN 198,296.

Per-patient validation (17 patients): Dice ranges 0.0000–0.8324. Two complete misses:
`TCGA_HT_A61A_20000127` (TP 0, FP 0, FN 54,950) and `TCGA_HT_A5RC_19990831` (TP 0, FP 354, FN 17,188).
One severe over-segmentation: `TCGA_CS_6665_20010817` (precision 0.18, FP 67,138).
Per-epoch wall time was recorded in `history_df` but never displayed, so **no training-time evidence
exists**.

Minor reporting issue: the auto-generated sentence under the learning curves (cell 51) says validation
Dice "increased between the first and final recorded epochs" (0.302 → 0.513). True, but it hides the
0.646 → 0.513 drop in the last epoch; future summaries should report the trajectory, not two endpoints.

## 7. Methodological weaknesses

| ID | Weakness | Consequence / recommendation |
|---|---|---|
| W-01 | 5 epochs, single seed, no schedule or early stopping | Results are an optimization check, not a baseline estimate. Retrain A1 under the M4 protocol. |
| W-02 | Validation Dice dropped 0.646 → 0.513 in one epoch | High variance with 17 validation patients; use multiple seeds and report spread. |
| W-03 | Model selection used global Dice; the brief prefers patient macro-Dice | Selection metric must be fixed before M5 (decision D-006). |
| W-04 | Per-slice soft Dice with smoothing 1 on empty slices (65 % of slices) | OBSERVATION: for an empty slice the Dice term is `1 − 1/(Σp + 1)`, so it only approaches 0 when the summed probability is ≪ 1 over 65,536 pixels. This strongly pushes logits negative and may favour under-segmentation (recall 0.62 < precision 0.68, two total misses). Hypothesis to test in M4 (batch Dice or Dice on positive slices only). |
| W-05 | bf16 autocast on a T4 | OBSERVATION: Turing GPUs have no native bf16 tensor cores; PyTorch's default `is_bf16_supported()` also counts emulation. Likely slower than fp16 + GradScaler on Colab T4. Not an issue on the local RTX 3060 (native bf16, verified). |
| W-06 | TIFF decode + PIL rotation per sample with `num_workers=0` | CPU-bound input pipeline. The whole cleaned dataset is ~1.03 GB as uint8 and fits in RAM (32 GB available). |
| W-07 | Dataset version not pinned in code (`DATASET_VERSION = None`) | Pin version 2 and verify the content fingerprint `915dfeba…` in M1. |
| W-08 | Split relies on NumPy's `Generator.permutation` stream, which NumPy does not guarantee across versions | Mitigated in M0: manifest frozen in `configs/splits/` and tested; NumPy 2.5.5 still re-derives it. |
| W-09 | Deduplication keyed by (patient, slice) only | Identical content under different patient IDs would go unnoticed. Add a global image-hash uniqueness check in M1 (cheap). |
| W-10 | Validation set used for both checkpoint selection and reported results | Optimistic bias (the notebook says so). Final claims must come from the untouched test set. |
| W-11 | Fixed `/255` scaling; source intensity normalization undocumented | Check per-patient intensity statistics in M1, especially for the two missed patients. |
| W-12 | No intensity augmentation; horizontal flip assumes left/right is irrelevant | Acceptable for segmentation; record the assumption. |
| W-13 | Checkpoint written to ephemeral Colab storage | No baseline weights survive; artifacts convention fixed in M0. |
| W-14 | Monolithic notebook implementation | Port to tested modules (M1, M2, M4). |

## 8. Data-leakage review

| Check | Result |
|---|---|
| Patient overlap between subsets | None: asserted in notebook; re-checked in M0 tests (disjoint, 110 total) |
| Same person under two folder IDs | None: the 110 folder IDs have 110 distinct `TCGA_<site>_<id>` prefixes (M0 check) |
| Duplicated archive copies across subsets | Removed before splitting; partition is by patient, so copies could not straddle subsets |
| Augmentation outside training | Prevented: `BrainMRIDataset` raises if `augment=True` on a non-train subset |
| Test-set use | Test loader iterated only for tensor-integrity checks (no model involved); never used for selection, threshold or reporting |
| Threshold tuning | Fixed at 0.5 a priori; no tuning |
| Cross-patient content duplicates | **Not checked** (W-09) |

No leakage found. Institution mix differs by subset (e.g. HT: 26 train / 6 validation / 2 test patients),
which is a robustness caveat, not leakage.

## 9. Reusable code (to port, with tests, into `src/brainsight/`)

| Notebook code | Target milestone | Notes |
|---|---|---|
| Pairing, SHA-256 dedup, structural checks (cells 13–17) | M1 data | Keep the fail-fast assertions |
| `allocate_patients` + manifest/fingerprints (cell 26) | M1 data | Frozen manifest is now the source of truth |
| `preprocess_pair`, `sample_spatial_parameters` (cell 30) | M1 data | Possibly move augmentation to tensors for speed (D-010) |
| `BrainMRIDataset`, `seed_worker`, `make_loaders` (cell 32) | M1 data | `seed_worker` core already in `brainsight.reproducibility` |
| Batch validation + phantom geometry test (cell 34) | M1 tests | Becomes pytest cases |
| `DoubleConv`, `UNet` (cell 39) | M2 models | Becomes A1 |
| `BCEDiceLoss` (cell 41) | M4 training | Revisit W-04 |
| `scores_from_counts`, `SegmentationMetrics` (cell 43) | M5 evaluation | Conventions kept; extend with HD95/ASSD etc. |
| `run_epoch`, checkpoint dict (cells 47–49) | M4 training | Add scheduler, early stopping, run directory |

## 10. Missing functionality

Attention U-Net (A2), Transformer bottleneck (A3/A4), multi-task head (A5); LR scheduling, early stopping,
multi-seed runs, timing/memory logging, GPU-aware batch sizing; HD95, ASSD, specificity, empty-slice
false-positive rate, size-stratified analysis; classification metrics; calibration; test evaluation;
statistical comparison; mask quantification; uncertainty; report generation; Streamlit app; configs and
CLI entry points; automated tests.

## Verification performed in M0

1. Extracted the printed split manifest from cell 26's output and re-hashed it:
   SHA-256 `1ced0557…899df073` equals the recorded value; saved byte-identical to
   `configs/splits/lgg_patient_split_v1.json` (`tests/test_split_manifest.py`).
2. Re-ran the notebook's allocation algorithm with NumPy 2.5.5 on the 110 IDs: identical split.
3. Re-instantiated the notebook U-Net (scratch, not committed): 7,763,041 parameters.
4. Not re-verifiable without the dataset (deferred to M1): file counts, dedup result, EDA statistics,
   dataset fingerprint `915dfeba…`, per-subset slice counts.
