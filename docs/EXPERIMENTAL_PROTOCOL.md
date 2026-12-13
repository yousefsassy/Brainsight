# Experimental protocol

Status: **PROPOSED** unless marked **FIXED**. Values here are starting proposals, not validated choices.
Everything marked PROPOSED must be confirmed (or changed with a decision record) before M5 training.
Nothing in this document is a result.

## 1. Data use (FIXED)

| Subset | Patients | Used for |
|---|---|---|
| train | 77 | fitting weights only |
| validation | 17 | early stopping, checkpoint selection, LR schedule, threshold, λ (A5), any tuning |
| test | 16 | **one** final evaluation of frozen configurations |

Partition: `configs/splits/lgg_patient_split_v1.json` (frozen). Augmentation on train only. No statistic
computed on validation or test may feed preprocessing, normalization or size-strata definitions.

## 2. Research questions → comparisons

| Question | Comparison |
|---|---|
| Do attention gates help? | A2 vs A1; A4 vs A3 |
| Does Transformer context help? | A3 vs A1; A4 vs A2 |
| Are they complementary? | interaction = (A4 − A3) − (A2 − A1) on patient Dice |
| Does auxiliary classification help segmentation? | A5 vs A4 |
| Is the A5 head better than presence derived from the mask? | A5 head vs "predicted area > 0" of A4/A5 |
| Small abnormalities? | size-stratified metrics (§5.4) |
| Robustness across patients? | per-patient distribution, worst patients, per-site breakdown (descriptive; n is small) |
| Measurement accuracy? | quantification metrics (§5.6) |
| Cost and reliability? | §5.7–5.8 |

Without A3 the 2 × 2 design is incomplete and the interaction cannot be estimated. A3 shares all code
with A4, so its marginal cost is GPU time only (≈ 17–42 min per seed, §8).

## 3. Controlled training configuration (FIXED for M5: D-020, `configs/train/m5_main.toml`)

Identical for every architecture: split, preprocessing, augmentation, loss, optimizer, schedule, epoch
budget, early-stopping rule, batch size, precision, seeds, selection rule.

| Setting | Proposal | Note |
|---|---|---|
| Initialization | PyTorch defaults (random), no pretrained weights | R-01 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 | as Deliverable 2 |
| Loss | 0.5 · BCEWithLogits + 0.5 · batch-pooled soft Dice (smooth 1), float32; A5 adds 0.3 · BCEWithLogits(cls) | D-011/D-020: A1 validation pilot; λ = 0.3 fixed a priori, no grid |
| Normalization | `slice_zscore` | D-015 confirmed by the same pilot |
| Schedule | ReduceLROnPlateau on validation patient Dice, factor 0.5, patience 5 | |
| Epochs | max 100, early stopping patience 15 on validation patient Dice | same budget for every run; no run shortened for poor early scores |
| Batch size | 16 | measured (M3): A1–A5 peak ≤ 1.73 GiB allocated, loader keeps up |
| Precision | bf16 autocast on RTX 3060 (native); fp16 + GradScaler on T4 | |
| Determinism | cuDNN deterministic on | measured cost 1–3 % |
| Seeds | 42, 43, 44 for every architecture in scope | report mean ± SD; pilots used 41 |
| Data loading | dataset cached in RAM (~1.03 GB uint8) | D-010 |

Seed strategy: one integer seed per run passed to `brainsight.reproducibility.seed_everything`, plus
seeded DataLoader generators and `seed_worker`. GPU kernels can still differ across hardware/driver
versions; runs are reproducible on the same machine and software, not bit-identical everywhere.

## 4. Model selection and thresholds

- **Primary selection metric (FIXED, D-006):** validation **patient macro-Dice** at threshold 0.5;
  ties → earlier epoch. (Deliverable 2 used global Dice.)
- **Primary reporting threshold:** 0.5, fixed a priori.
- **Secondary:** threshold tuned on validation (grid 0.05–0.95, step 0.05, maximizing validation patient
  Dice), applied once to test; reported separately, never replacing the 0.5 results.
- No post-processing (connected-component filtering, classifier gating) in primary results. Such options
  may be evaluated as secondary analyses with validation-chosen settings.

## 5. Metrics and conventions (PROPOSED; empty-mask conventions FIXED from Deliverable 2)

### 5.1 Overlap metrics
Computed from TP/FP/FN pixel counts at the threshold.

| Name | Aggregation |
|---|---|
| Patient macro-Dice (**primary**) | counts pooled over each patient's slices → Dice per patient → mean over patients |
| Global Dice, IoU, precision, recall | counts pooled over all slices of the subset |
| Positive-slice Dice | mean over slices with ground-truth foreground |
| Pixel specificity | TN / (TN + FP), pooled (reported; uninformative under 1 % prevalence) |
| Empty-slice FP rate | fraction of ground-truth-empty slices with ≥ 1 predicted pixel |

Empty conventions: both empty → Dice = IoU = precision = recall = 1; empty prediction with foreground →
all 0; false positives on empty truth → Dice = IoU = precision = 0, recall = 1.

### 5.2 Boundary distances
HD95 and ASSD in **pixels**, 2D per slice, only when ground truth and prediction are both non-empty.
Slices with foreground but an empty prediction are counted as **missed** (count reported) and excluded
from distance averages; ground-truth-empty slices are excluded. Aggregation: mean per patient, then mean
over patients. No 3D distances (slice spacing unknown).

### 5.3 Statistics
Per-patient patient-Dice is the unit of analysis. For each architecture pair: mean difference with a
95 % bootstrap CI (patients resampled, 10,000 draws) and a paired Wilcoxon signed-rank test on the 16 test
patients (per-patient Dice averaged over seeds). With 16 patients, power is low: report effect sizes and
intervals, and do not claim significance from p-values alone. Seed spread (SD over 3 seeds) is reported
alongside.

### 5.4 Size strata
Positive slices split by ground-truth area into small / medium / large at the 33rd and 67th percentiles
of **training-set** positive-slice areas (fixed before evaluation). Per stratum: positive-slice Dice and
detection rate (slices with TP > 0).

### 5.5 Classification (A5 head and mask-derived presence)
Slice label = any ground-truth foreground. Accuracy, precision, recall, specificity, F1, confusion matrix
at 0.5; AUROC and AUPRC (threshold-free).

### 5.6 Quantification (M6)
On predicted vs ground-truth masks: area MAE (pixels and % of image), relative area error on positive
slices (undefined when ground-truth area is 0; such slices reported separately), Bland–Altman agreement,
centroid distance in pixels when both masks are non-empty.

### 5.7 Reliability
Classification calibration: reliability diagram, ECE (15 bins), Brier score. Classification–segmentation
disagreement rate (head positive vs mask empty and the reverse). Optional: MC dropout (Transformer
dropout only, T = 20) and the relation of predictive uncertainty to error.

### 5.8 Computational cost
Trainable parameters; median epoch time; total GPU hours; inference latency (batch 1, 256², median of 100
runs after warm-up, GPU and CPU); peak GPU memory (`torch.cuda.max_memory_allocated`) at the training
batch size. Hardware and software versions recorded with every run (`scripts/check_env.py --json`).

## 6. Test-set rule (FIXED)

The test set is evaluated once, after all configurations, thresholds and λ are frozen and committed. The
evaluation script records the commit hash and timestamp. If a bug is found after test evaluation, it is
fixed, documented in DECISIONS.md, and **all** compared models are re-evaluated together.

## 7. Naming and run artifacts (IMPLEMENTED, M4)

- Experiment name: `<arch>-<code-name>__<variant>__s<seed>`, e.g. `a4-hybrid_unet__main__s42`
  (variants: `main` = M5, `p1`–`p3` = M4 pilots, `smoke`).
- Run directory: `runs/<YYYYMMDD-HHMMSS>_<experiment-name>/` (git-ignored) with `config.json`
  (resolved training, model and preprocessing config, dataset fingerprint, split id and hash),
  `env.json`, `git.txt` (commit + dirty flag at start and at every resume), `metrics.jsonl` (per epoch:
  lr, train losses, all validation metrics incl. per-patient Dice, γ for A3–A5, A5 classification
  metrics, train/validation/epoch seconds, peak GPU memory), `best.pt` (weights + metadata, best
  validation patient Dice), `last.pt` (full state: optimizer, scheduler, early stopping, RNG and
  loader-generator state), `summary.json` (status, stop reason, best epoch), `train.log`.
- Load for the notebook/app: `model, ckpt = brainsight.training.load_checkpoint(path)`;
  `ckpt["preprocess"]` gives the normalization to use at inference.
- Resume (`--resume` / queue relaunch) continues from `last.pt`; the config must be identical.
  Exact only with `num_workers=0` (tested). With persistent workers the augmentation stream and
  shuffle order after a resume differ from an uninterrupted run (same distribution, fresh worker
  seeds); `git.txt` records every resume.
- Published checkpoints: `checkpoints/<experiment-name>__best.pt`, registered below.

### Artifacts

| Checkpoint | SHA-256 | Commit | Notes |
|---|---|---|---|
| — | — | — | none yet |

## 8. Compute budget (ESTIMATED, assumptions explicit)

Basis (*measured* in M3, ARCHITECTURE.md §4.5): end-to-end training at batch 16 with the real loader runs
110–129 img/s, i.e. 21.1 s (A1), 23.1 s (A2), 22.5 s (A3), 24.6 s (A4/A5) per 2,714-slice epoch.
Assumptions (*estimated*): validation (643 slices, ≈ 1.6 s of forward passes plus preprocessing and
metrics) adds ≈ 2.5 s per epoch; early stopping ends runs at 40–100 epochs; runs are sequential.

| Item | Estimate |
|---|---|
| A1 run | 16–39 min |
| A4 / A5 run | 18–45 min |
| Minimum scope (A1, A2, A4 × 3 seeds = 9 runs) | ≈ 2.5–6.4 GPU h |
| Full scope (A1–A5 × 3 seeds = 15 runs) | ≈ 4.3–10.7 GPU h |
| Pilots (done: 3 A1 runs × 10 epochs, no λ grid) | 12 min measured (15:55–16:08) |

**Measured in M4** (`docs/evidence/m4_smoke.json`, `m4_pilots.json`, final engine): A1 23.0 s per epoch
incl. validation (2.0 s) at steady state, first epoch +≈ 6 s for worker start-up; ≤ 1.77 GiB peak
allocated (A4/A5). A2–A5 were measured only with the first engine version (31–33 s incl. the per-step
sync); M5 `metrics.jsonl` gives their final per-epoch times. M5 queue budget: 12 GPU h, stop after the
current run once exceeded.

Local training is feasible (overnight batches). Colab T4 is a fallback, roughly 2–3 × slower
(assumption, not measured), with session limits.

## 9. Final test evaluation (FROZEN before test inference, D-036)

Machine-readable values (checkpoint hashes, per-run secondary thresholds, strata edges, environment) are in
`configs/eval/m5_test_protocol.json`, written by `python -m brainsight.evaluation freeze` from validation and
training data only and committed before `python -m brainsight.evaluation test` runs. The `test` command
refuses a dirty working tree, a checkpoint whose SHA-256 differs from the protocol, or existing test output.

| Item | Rule |
|---|---|
| Models | the 15 M5 `best.pt` (validation-selected, D-006); no change of checkpoint, threshold or setting after test |
| Inference | CUDA, training validation pass: checkpoint preprocessing, batch 16, manifest order, bf16 autocast, `sigmoid > t` in float32; `freeze` stops unless every recomputed validation patient Dice equals the logged one |
| Primary | patient macro Dice at 0.5 |
| Secondary threshold | per run, max validation patient Dice on 0.05–0.95 (step 0.05), ties → closest to 0.5, then lower; overlap metrics only; separate tables |
| Boundary | 4-neighbour boundary pixels; HD95 = max(P95(A→B), P95(B→A)); ASSD = mean of pooled distances both ways; px; §5.2 aggregation; `missed`, `false_positive_on_empty`, `both_empty` slice counts always reported |
| Size strata | 33rd/67th percentiles of training positive-slice areas (edges in the protocol file) |
| Classification | label = any annotated pixel; mask score = max pixel probability (> 0.5 ⇔ area > 0); A5 head at 0.5; AUROC (ranks), AUPRC (step-wise AP), Brier and ECE (15 equal-width bins, A5 head only), head/mask disagreement |
| Quantification | §5.6; Bland–Altman on slices with annotated or predicted foreground; Pearson r on annotated slices |
| Statistics | per architecture, patient Dice averaged over the three seeds (n = 16 test patients); planned contrasts A2−A1, A3−A1, A4−A2, A4−A3, A5−A4 and (A4−A3)−(A2−A1); mean difference, 95 % percentile bootstrap CI (10,000 draws, seed 20261213), exact two-sided Wilcoxon signed-rank, Holm over the six; seed mean ± sample SD for every metric |
| Subgroups | channel availability from `m1_dataset_audit.json` (complete / post-contrast missing / FLAIR-only): descriptive only |
| Examples | deployment default (A2 s43, D-033) test slices at 0.5: 90th/50th/10th-percentile and worst positive slice by Dice, largest false positive on an empty slice, median FLAIR-only positive slice; each architecture shown with its best-validation seed |
| Probes | validation/training only: Transformer ‖γ·proj_out(t)‖/‖c‖ and γ = 0 ablation; attention α inside vs outside the annotation; A5 cosine(∇L_seg, ∇λL_cls) on the shared encoder; batch-1 latency (median of 100 after 10 warm-ups) |
| Artifacts | committed: protocol, `docs/evidence/m5_test_provenance.json`, `m5_probes.json`, `m5_final_evaluation.json` (aggregates, no identifiers), aggregate figures in `docs/figures/m5/`; git-ignored `data/evaluation/m5/`: per-slice records, per-patient tables, packed predicted masks, image figures |
