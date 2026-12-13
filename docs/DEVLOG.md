# Development log

Newest first. One entry per working session: what changed, evidence, open items. Results are never
written here before they exist in saved run outputs.

## 2026-12-14 — History rewrite (D-040)

Removed the AI `Co-Authored-By` lines from all commit messages and force-pushed `main` and
`app-development`. Tree hashes, authors and dates verified identical. Old → new IDs: `COMMIT_MAP.md`.
Teammates must re-clone.

## 2026-12-14 — M9 final notebook (Claude Code, Prompt #005A)

No retraining, no test inference, no change to checkpoints, thresholds, results or the default model (A2
s43). The notebook reads saved artifacts only (D-039).

**Deliverables.** `notebooks/BrainSight_AI_Final_Notebook.ipynb` and `.html` (public, committed), generated
by `scripts/build_notebook.py` from `notebooks/source/01_front.md`–`07_closing.md` (124 cells, 18 numbered
sections: abstract → references and reproducibility) with helpers in `notebooks/brainsight_nb.py`. Private
export with patient images: `data/notebook_private/BrainSight_AI_Final_Notebook_private.{ipynb,html}`
(git-ignored). New uv group `notebook`; lock gained packages only, `requirements.txt` unchanged.

**Content checks executed inside the notebook (all pass on a fresh kernel):** models built on CPU match the
committed parameter counts (A1 7,763,041 … A5 9,473,607) and the latency probe's counts; A3 with γ = 0 and
A1's backbone weights gives an output identical to A1; Holm adjustment recomputed with
`brainsight.evaluation.stats.holm` equals the saved values on both subsets; metric conventions demonstrated
with `segmentation_metrics` on synthetic masks (all-background predictor pixel accuracy 98.90 %; shifted
square HD95 2.00 px, ASSD 1.00 px); quantification worked example on synthetic masks (square area 36,
perimeter 20; disk area 1257 vs πr² 1257); the narrative validator accepts a faithful text and rejects an
invented one (14 errors). Final cell: the 16 input artifacts are byte-unchanged (SHA-256 at start and end),
quoted test means/SDs, the A5 − A4 contrast, the single Holm-significant contrast per subset, the rankings
and the deployment default match the evidence.

**Execution:** public build 10 s, 29 image outputs, 0 errors, 0 stderr, "patient-derived images shown: 0";
private export 12 s, 40 image outputs, 0 errors, 11 patient-derived images. Public `.ipynb`/`.html` scanned
for patient IDs (`TCGA_`), local paths and user names: no match. Rendered HTML inspected in a browser
(equations, tables, diagrams). `ruff check .` and `ruff format --check .` clean; `uv run --group app pytest`
160 passed.

**Correction:** the A5 − A4 test CI lower bound is −0.0505 → −0.050; entry #004 below printed −0.051
(fixed there, evidence unchanged).

**Open:** team review of the notebook; academic report waits for template G-2; ZIP and checkpoint release;
merge into `main` after acceptance.

## 2026-12-13 — M5 final test evaluation (Claude Code, Prompt #004)

No retraining; no change to checkpoints, thresholds or the default model after test inference. Numbers
below come from `docs/evidence/m5_final_evaluation.json`, `m5_probes.json`, `m5_test_provenance.json`.

**Protocol first (D-036).** New `brainsight.evaluation` (metrics, statistics, inference, probes, CLI) and
18 tests, committed `10f2444`. `freeze` (validation/training only) reproduced the logged validation patient
Dice of all 15 `best.pt` exactly, chose per-run secondary thresholds (0.05–0.75), fixed size strata from
922 training positive slices (≤ 893.8 / ≤ 2310.6 px) and wrote `configs/eval/m5_test_protocol.json`
(SHA-256 of every checkpoint), committed `e27cfde` (frozen 23:21:45). `test` ran once at `e27cfde` with a
clean tree, 23:22:04–23:22:47, 15/15 hashes verified, 572 slices × 15 runs.

**Test results (patient macro Dice at 0.5, mean ± sample SD over seeds 42/43/44; validation in brackets):**
A1 0.8650 ± 0.0198 [0.8398], A2 0.8588 ± 0.0105 [0.8477], A3 0.8434 ± 0.0076 [0.8479], A4 0.8373 ± 0.0132
[0.8443], A5 0.8082 ± 0.0312 [0.8182]. Global Dice 0.796–0.847, HD95 10.98–14.58 px, ASSD 2.85–3.83 px,
empty-slice FP rate 0.034 (A2) – 0.076 (A3); missed annotated slices per run 5.3 (A3) – 10.7 (A5) of 204.
Test ranking differs from validation (D-038); A2 stays the default.

**Planned contrasts (16 test patients, seed-averaged; 95 % bootstrap CI; exact Wilcoxon; Holm):**
A2−A1 −0.0061 [−0.023, +0.009] p 0.56; A3−A1 −0.0216 [−0.066, +0.012] p 0.025 (Holm 0.100); A4−A2
−0.0215 [−0.049, −0.005] p 0.016 (Holm 0.078); A4−A3 −0.0061 [−0.022, +0.009] p 0.46; **A5−A4 −0.0291
[−0.050, −0.011] p 0.0017 (Holm 0.010)** (lower bound corrected 2026-12-14 from −0.051, D-039); interaction 0.0000 [−0.021, +0.019] p 0.98. On validation only
A5−A4 survives Holm as well (−0.0260, Holm 0.0009). Conclusions: no evidence that attention gates or the
Transformer bottleneck improve patient Dice; a Transformer *disadvantage* is suggested on test but not
established after correction and not seen on validation; no attention × Transformer interaction; the
auxiliary classification task lowers segmentation Dice consistently (negative transfer, both subsets).

**Secondary threshold:** test Dice change −0.004 to +0.002 per architecture: no benefit.
**Size strata (test, 60/76/68 slices):** small-lesion Dice 0.633–0.689, detection 0.87–0.91; medium and
large 0.81–0.87 with detection ≥ 0.975. **Channel availability:** no channel-incomplete test patient
(D-037); on validation the 2 FLAIR-only patients score 0.62–0.74 vs 0.84–0.86 for complete ones (descriptive).
**A5 classification (test):** head AUROC 0.983 ± 0.008, AUPRC 0.964 ± 0.027, accuracy 0.952, F1 0.932, Brier
0.038, ECE 0.033; mask-derived presence (max pixel probability) of A5 AUROC 0.973, of A1–A4 0.985–0.986;
head/mask disagreement 3.3 % of slices. The head is marginally above A5's own mask score but not above
mask-derived presence from A1–A4 (no test of this difference).
**Quantification (test):** area MAE 161–238 px² (A1 best, A5 worst), median relative error +2.7 % to +8.2 %,
Pearson r 0.69–0.82, centroid distance 4.4–5.4 px; Bland–Altman limits of agreement about ±1,900–2,500 px².
**Failures:** the worst test patient (large lesions, complete sequences) scores 0.53–0.66 for A1–A4 and 0.49
for A5; the empty slice with the largest false positive (small bright oval near the vertex, no annotation)
is labelled almost entirely by the best-validation A3–A5 models; A5 misses the 10th-percentile example entirely.

**Probes (validation/training only):** |γ| 0.017–0.046, but the scaled branch is 4–11 % of the bottleneck
norm in A3/A4 (unscaled 1.7–4.9×) and 21–44 % in A5; removing it at inference changes validation Dice by
−0.002 to +0.002 (A3/A4) and −0.026 for A5 s44: the decoder barely depends on the Transformer in A3/A4.
Attention α inside vs outside the annotation: ratio > 1 at most levels (up to 16 at 32 px) for A2/A4; A5
s43/s44 coarse gates < 1. A5 gradient conflict (shared encoder, 40 training batches): cosine +0.13, +0.18,
−0.03 (30–55 % of batches negative), ‖λ∇cls‖/‖∇seg‖ 1.04, 2.80, 0.14: no consistent conflict; the
auxiliary gradient is as large as or larger than the segmentation one in 2 of 3 seeds. Not proof of a mechanism.
Latency batch 1 (rerun at `7681675`): GPU 3.6–6.5 ms, CPU 72–82 ms; parameters 7.76–9.47 M.

**Figures:** 14 aggregate PNGs in `docs/figures/m5/` (comparison, seeds, curves, distributions, contrasts,
strata, empty-slice FP, ROC/PR, confusion, calibration, area scatter, Bland–Altman, cost, Transformer);
3 image figures (examples, all architectures, attention) in git-ignored `data/evaluation/m5/figures/`.
Example slices follow the frozen rank rule; they are re-run inside their evaluation batch because bf16
outputs depend on batch composition (a batch-1 forward differed from the evaluated mask), and asserted equal.

**App:** Results page shows the test evaluation separately from validation (tables, contrasts, A5 head,
provenance); stale "not evaluated" text removed; verified in the browser (no overflow, no console errors).
**Tests:** 160 passed (`uv run --group app pytest`), ruff clean. **Open:** team acceptance of M5; final notebook.

## 2026-12-13 — M8 runtime verification, visual redesign, portability (Claude Code, Prompt #003D)

No retraining, no change to frozen configurations, test subset not loaded. Evidence:
`docs/evidence/m8_app_verification.json`. Screenshots of all five pages (patient-derived, 1600 px):
git-ignored `data/screenshots/m8/`, not committed.

**Tests:** `uv sync --group app` (Streamlit 1.68.0). First full run: 1 failure, `test_loader_workers_reproducible`
(AppTest leaves the app script in `sys.modules["__main__"]`; a spawned DataLoader worker re-imported it).
Fixed with an autouse fixture in `tests/test_app.py`. Final: 142 passed (`uv run --group app pytest`), ruff clean.

**Browser check (every page, real checkpoints, validation slices):** Analysis on a normal slice
(A2 s43, TCGA_HT_7879 slice 13: 2,081 vs 2,182 px² annotated, Dice 0.9477, CPU 74–79 ms) and the FLAIR-only
patient (TCGA_DU_7013 slice 20: A2 339 px², Dice 0.372, warning shown; A5 s44 on GPU: empty mask, classifier
p 0.001, "negative agreement", 8 ms); threshold, annotation toggle, attention maps (A2/A4/A5), measurements;
invalid 1-channel TIFF rejected, synthetic 3-channel TIFF accepted. Comparison of the five best-validation
seeds on HT_7879 slice 13: Dice A1 0.9440, A2 0.9477, A3 0.9514, A4 0.9408, A5 0.9342 (one slice, not a
ranking). Results page: 15/15 completed, curves, LR, γ. Report: template, real `qwen3:8b` narrative
(accepted, labelled), unreachable endpoint → template + reason; JSON/Markdown/PNG downloads served.

**Defects fixed:** real LLM narrative rejected for the count word "three" quoted from a warning; report page
hid the structured findings until a report existed; wrapped/truncated values and labels; Altair facet error;
an inaccurate A1 statement on Results.

**Design:** dense workstation layout: control rail + large hero viewport with outlines, tile grid,
measurement readouts, provenance strip; comparison shows the reference row before running; Results reads
the comparison honestly (no clear winner among A2/A3/A4, small Transformer effect, A5 lowest = negative
multi-task result); compact report typography.

**Decisions:** D-033 A2 default model (practical trade-off, all five selectable); D-034 inference bundle
(`scripts/export_models.py`, `MANIFEST.json` SHA-256, the app refuses mismatches, `scripts/start_app.bat`);
D-035 validator grounds px² areas and region counts in their own fields (other numbers: residual limit, K-10).

**Memory (private bytes):** app 1.57 GB after one model + CUDA, 1.69 GB after five-model comparison (cache 2),
1.78 GB after all pages; Ollama `qwen3:8b` adds 6.45 GB (free commit down to 2.7 GB). Bundle: 5 runs,
167.8 MiB, verify OK; CPU-only load reproduces 2,081 px²; a tampered byte is refused by verify, app and launcher.

**Open:** team screenshot review; CPU-only wheel install untested; merge to `main` after acceptance.

## 2026-12-13 — Post-training verification: M5 results, M6/M7 runtime checks, real LLM (Claude Code, Prompt #003C)

**Training (queue `finished` 21:08:38; no retraining)**
- `scripts/compare_m5.py` (torch-free): 15/15 main runs `completed`, `best.pt` + `last.pt` present,
  `metrics.jsonl` epochs 1..N continuous and equal to `summary.json` (best epoch and metrics), config
  identical to `configs/train/m5_main.toml`, one data fingerprint and split hash. Problems: 0.
- Recovered runs (D-025): A4 s42 resumed at epoch 30, A3 s42 at epoch 1; both completed (41 and 40
  epochs). `git.txt` records start commits b4d1ec4 (two with `dirty=True`: uncommitted M6/M7 files of that
  session) and resume/start commits af3f250, 187e340; `git diff b4d1ec4 HEAD -- src/brainsight/{training,
  models,data} configs/train/m5_main.toml configs/queue/m5_main.toml configs/splits` is empty.
- Test subset: not loaded by training (engine) nor by any verification script here.
- `scripts/verify_checkpoint.py` on all 15 `best.pt` (GPU): checkpoint epoch = summary best epoch and the
  recomputed validation patient Dice equals the logged value (max |diff| 0.0)
  (`docs/evidence/m5_checkpoint_reload.json`).

**Preliminary comparison (validation; `docs/evidence/m5_validation_comparison.json`, D-032)**
Mean ± sample SD of best-checkpoint validation patient macro Dice over seeds 42/43/44: A3 0.8479 ± 0.0043,
A2 0.8477 ± 0.0059, A4 0.8443 ± 0.0037, A1 0.8398 ± 0.0053, A5 0.8182 ± 0.0175. Differences among A2,
A3, A4 are below one SD; A5 is lowest and most variable. Transformer γ stays small (|γ| ≤ 0.047).

**M6/M7 runtime verification**
- New tests first run: 2 failures, both fixed: `template_narrative` formatted `None` for models without a
  classifier (eager dict of f-strings → `.format` on the chosen entry); the background warning fired on
  real validation slices (D-030). Full suite: 129 passed, 1 skipped (Streamlit not installed).
- `scripts/verify_m6_m7.py` (CPU, A1 s42 and A5 s42): TIFF reader = cache 1286/1286 files (the download
  holds two copies of each validation slice), preprocessing max |diff| 0.0 on 643 slices, recomputed CPU
  fp32 patient Dice 0.845097 vs 0.845034 saved (GPU bf16) for A1, 0.824257 vs 0.824327 for A5; A5
  classifier accuracy recomputed 0.96579 = saved; agreement states 233 positive, 396 negative, 14
  disagreement; ~0.11–0.13 s per slice on CPU (4 threads); end-to-end template report and figure
  inspected (`docs/evidence/m6_m7_integration*.json`).

**Real LLM (Ollama 0.34.1, qwen3:8b, local; `scripts/verify_llm_reports.py`, `docs/evidence/m7_llm_reports.json`)**
- First run: 4/6 real narratives validated; reading them found a false rejection (coordinate pairs read as
  thousands) and two ungrounded outputs that passed (wrong count word, omitted disagreement) → D-031.
- Final run: 5/6 validated (A5 positive, empty, disagreement, 3 px region; A1 positive, empty); the sixth
  said "confirmed" and fell back to the template. Unreachable endpoint, injected clinical claim, altered
  number and truncated JSON all fell back with the expected errors. 8–14 s per report.
- Narratives and reports stay in git-ignored `data/reports/llm_check/`.

**Open:** M8 app verification (INDEX checklist steps 5–7); test evaluation (needs authorization);
validator cannot check which quantity a number is attached to (D-031).

## 2026-12-13 — M8 Streamlit app, static implementation on `app-development` (Claude Code)

**Done (static only; M5 queue running: A3 s42 at epoch 18 at session start, 18.5 GiB RAM free, commit
20.7 / 31.9 GiB)**
- Branch `app-development` created at `af3f250` (no file switch) and pushed; frozen training, model and
  data code and configs verified identical to `b4d1ec4` (`git diff --stat b4d1ec4 -- src/brainsight/training
  src/brainsight/models src/brainsight/data configs` empty).
- `app/`: entry with hidden navigation and a sidebar system panel (queue state, current run, checkpoint
  count, device and LLM policy); five pages in `app/views/` (Overview, MRI Analysis, Architecture
  Comparison, Experimental Results, Reporting); `services.py` (all caching, bounded model cache, loopback
  LLM provider), `ui.py` + `theme.css` (PACS-style viewports, readouts, tables, chips; D-029).
- `brainsight.experiments` (torch-free run discovery: completed / running / interrupted / failed /
  incomplete / unreadable, tolerant metrics reader, queue lock check), `brainsight.examples`
  (validation slices of the frozen split only), `quantification.agreement_overlay` (TP/FP/FN) (D-027).
- **Defect found in M6:** `validate_image` rejected identical-channel slices, i.e. every slice of the 6
  FLAIR-only patients, 2 of them in validation. Now a warning (D-026); test updated.
- Streamlit declared in a non-default `app` group; `uv lock` added 19 packages (streamlit 1.68.0, altair
  6.4.0, …) and changed no existing pin; `requirements.txt` unchanged. Nothing installed.
- Tests written, **not run**: `tests/test_experiments.py`, `tests/test_app.py` (AppTest page smoke
  tests, partial-log tolerance, no checkpoint upload, loopback-only LLM, validation-only examples,
  end-to-end validation slice → report), plus additions to `test_inference.py` and
  `test_quantification.py`.
- Static checks run: `ruff check .` and `ruff format --check .` pass (the old `docs/INDEX.md` snippet
  finding is fixed); `py_compile` of all app files and new tests; an AST check that every
  `brainsight.*` name and every `ui.`/`services.` attribute used by the app exists (0 unresolved; it
  flagged both names planted to test it). UI references (3 images, not 4) inspected once.

**Not done / open**
- The app has never been launched, rendered or run with real inference; no screenshots exist.
- Post-training checklist: docs/INDEX.md. Decisions D-026–D-029 need review.

## 2026-12-13 — M6 quantification + M7 reporting, implemented; runtime checks deferred (Claude Code)

**Done (static only)**
- `brainsight.inference`: `load_model` (wraps `load_checkpoint`, adds provenance: arch, seed, epoch,
  checkpoint SHA-256, commit, split, validation pDice, development flag), `list_checkpoints` (finished
  runs only, JSON metadata), `read_mri_tiff`/`validate_image` (TIFF, RGB, uint8 256×256×3; rejects
  identical-channel grayscale), `preprocess` (training normalization reused, D-022), `predict`
  (inference mode, sigmoid, mask = p > 0.5 as in training metrics, A5 probability, attention maps).
- `brainsight.quantification`: area px², % of image, bbox, centroid, perimeter, equivalent diameter,
  circularity, 8-connected components (D-023), `compare_masks`, `prediction_agreement` (4 states; never
  suppresses the mask), RGB visualizations and `summary_figure`.
- `brainsight.reporting`: findings schema 1.0, deterministic Markdown report, OpenAI-compatible LLM
  client with de-identified payload, JSON output schema, number/term validation and template fallback
  (D-024). `scripts/verify_m6_m7.py` for the deferred real-data check.
- Static checks run: `ruff check .` passes; `ruff format --check` passes for all new files (one
  pre-existing finding in a Python block of `docs/INDEX.md`); `compileall` passes.
- Before the incident, one ad-hoc CPU check (command output, not a test): perimeter of a 20×20
  square = 76.0 (= 4·19), disk r = 40 → 263.8 vs 2πr = 251.3, circularity 0.908, area 5025 vs π·40² =
  5026.5; single pixel perimeter 0.

**Incident (D-025)**
- 17:13:28: running the new tests on CPU failed at `import torch` with WinError 1455 (no page file;
  commit limit = RAM). In the same second the M5 A4 run failed at epoch 31 in a DataLoader worker
  (WinError 1455); A3 then failed after 1 epoch and the queue aborted (two consecutive failures). The
  test process most likely pushed commit over the limit. Ollama's tray app held ~4.3 GB commit.
- 17:21:39: queue relaunched with `-RetryFailed` (user instruction); `train.log`: "resumed
  a4-hybrid_unet__main__s42 at epoch 30 (best 0.8407)"; epochs 31–34 then logged. A3 (last.pt at
  epoch 1) is queued for retry after A4. Runs started after this commit record it as their commit;
  `src/brainsight/training/` and `configs/` are unchanged since b4d1ec4.
  All earlier checkpoints, logs and configs untouched.

**Not verified yet**: every new test file (written, never executed), preprocessing parity on real data,
CPU reproduction of validation metrics, end-to-end report from a genuine checkpoint, A5 agreement on
real data, real LLM inference. Checklist in INDEX.md.

## 2026-12-13 — M4 training infrastructure, pilots, M5 launch (Claude Code)

**Done**
- M2/M3 accepted (D-018, D-019 approved). `brainsight.training`: BCE + soft Dice (per-slice or
  batch-pooled) in float32 from raw logits, A5 + λ·BCE(cls); validation metrics (patient macro-Dice
  pooled per patient, global Dice, IoU, precision, recall, specificity, positive-slice Dice, empty-slice
  FP rate, A5 accuracy/precision/recall/specificity/F1/AUROC); AdamW, ReduceLROnPlateau and early
  stopping on validation patient Dice; atomic `best.pt`/`last.pt`, resume with RNG and loader state;
  per-epoch JSONL (times, peak memory, γ); TOML configs; sequential queue + detached launcher (D-021).
- 17 new tests (75 total pass); real-data GPU smoke of A1–A5 incl. A1 stop/resume
  (`docs/evidence/m4_smoke.json`); all checkpoints reload and reproduce their logged validation
  patient Dice exactly (`docs/evidence/m4_checkpoint_reload.json`).
- Pilots P1–P3 (A1, seed 41, 10 epochs, validation only, 12 min): `slice_zscore` + batch Dice frozen
  (D-020; table in DECISIONS.md). Selection rule written before the results were read.
- M5 queue (15 runs, priority order in `configs/queue/m5_main.toml`, 12 h budget) launched detached
  from the commit that added this entry's code; progress via `python -m brainsight.training status`.

**Open**
- Team review of D-020/D-021. M5 validation summaries when runs finish; test evaluation only after
  explicit authorization with frozen checkpoints.

## 2026-12-13 — M2 + M3 models A1–A5 (Claude Code)

**Done**
- M1 review recorded: D-006, D-016 approved; D-015 provisionally approved (validation-only pilot in M4);
  D-017 approved as starting settings; D-008 approved subject to gradient check (now verified); D-013.
- `brainsight.models`: one configurable `BrainSightUNet` (notebook backbone and module names) with
  coarser-level additive attention gates, pre-norm Transformer bottleneck with γ-gated residual fusion,
  and the A5 slice head; `build_model`, `ModelConfig` (JSON round trip), `ModelOutput` contract.
- Parameters (measured, test-enforced): A1 7,763,041 (= notebook), A2 8,024,645, A3 9,146,210,
  A4 9,407,814, A5 9,473,607. Gates 261,604 vs ≈ 0.1 M estimated (2×2 θ_x; D-018).
- 36 new tests: shapes, counts, component isolation, gradients, γ = 0 ≡ A1/A2, token-vs-batch attention,
  gate range and alignment, head isolation, checkpoints, determinism, CUDA/bf16, real training batch.
- GPU profile (`scripts/profile_models.py`, batch 16, bf16): 124–145 ms/step, 110–129 img/s,
  ≤ 1.73 GiB; real loader within 1 % of synthetic. γ₀ = 0 trace on real batches: delayed onset
  (~1 epoch), no persistent starvation; γ₀ = 0.1 recorded as fallback.
- Pushed directly to `main` as instructed in Prompt #002B (D-012 had proposed PRs).

**Open**
- Team: review D-018, D-019. M4 needs authorization (Prompt #002C).

## 2026-12-13 — M1 data pipeline (Claude Code)

**Done**
- Downloaded pinned v2 anonymously with KaggleHub into `data/raw/`; recomputed the D2 content
  fingerprint `915dfeba…` exactly; every D2 count and statistic reproduced (DATASET_SPECIFICATION.md §5–6).
- License verified: CC BY-NC-SA 4.0 (Kaggle API metadata). Channel order confirmed from the README.
- Integrity: 0 conflicting copies, 0 identical images across keys/patients/subsets, 0 all-black images,
  masks strictly {0,255}, no spatial calibration tags, partition disjoint and exhaustive (77/17/16).
- Channel substitution measured: 6 FLAIR-only patients, 4 post-contrast missing.
- Missed validation patients: darkest FLAIR volumes, outside the training range; motivates D-015.
- `brainsight.data`: pairing, dedup, fingerprint, split loading, verified `.npz` RAM cache,
  `LGGSliceDataset` (synchronized flip/rotate/zoom, label recomputed after geometry), seeded loaders.
- 16 new tests (synthetic + real-data); loader benchmark and preprocessing figure (kept local, D-016).

**Open**
- Team: review D-015 (normalization default) and D-017 (loader defaults).
- Optional M4 pilot: A1 with `unit` vs `slice_zscore` on validation only.

## 2026-12-13 — M0 foundation (Claude Code)

**Done**
- Environment inspected: Windows 11 Pro, Ryzen 7 5700X (8C/16T), 31.9 GB RAM, RTX 3060 12 GB
  (driver 621.24, CUDA 13.5 capable, compute 8.6, native bf16), ~154 GB free on C:.
- Created uv environment: CPython 3.12.11, torch 2.14.1+cu130 (CUDA available, cuDNN 9.24).
- Audited the Deliverable 2 notebook (all 59 cells, stored outputs) and the professor notes.
- Froze the patient split from the notebook output; its SHA-256 matches the recorded manifest hash;
  NumPy 2.5.5 re-derives the same split.
- Re-counted the notebook U-Net: 7,763,041 parameters.
- Synthetic-tensor benchmark of A1 (not a result): ≈ 64 ms/step at batch 8 in bf16, ≈ 21 s GPU compute
  per training epoch; deterministic cuDNN costs 1–3 %.
- Repository: pyproject + uv.lock + requirements.txt, ruff, pytest (6 tests), seed module, env script,
  docs knowledge base, CLAUDE.md.

**Open**
- Team: confirm D-003 (private references), D-004, D-006, D-008; obtain report template and missing
  spec pages; ask the professor Q-1…Q-4.
- M1 checks listed in ROADMAP.md.
