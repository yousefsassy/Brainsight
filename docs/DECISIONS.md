# Decisions

Status: **APPROVED** (by the team's project brief), **IMPLEMENTED** (done in the repository; approval
pending unless also APPROVED), **PROPOSED** (awaiting review), **OPEN** (needs information or a choice),
**SUPERSEDED**. New decisions get the next number; never renumber.

| ID | Decision | Status | Milestone |
|---|---|---|---|
| D-001 | Keep the Deliverable 2 patient partition; freeze it as `configs/splits/lgg_patient_split_v1.json` (byte-identical, hash-tested) | APPROVED + IMPLEMENTED | M0 |
| D-002 | Environment: uv, Python 3.12 (supported 3.11–3.13), torch 2.14.1+cu130 locked; loose bounds in `pyproject.toml` for Colab | IMPLEMENTED | M0 |
| D-003 | Course spec screenshots, feedback table and meeting notes stay in git-ignored `references/private/`; content transcribed in REQUIREMENTS.md | IMPLEMENTED, needs team confirmation | M0 |
| D-004 | Architecture IDs A1–A5 (milestones stay M0–M9); code names in ARCHITECTURE.md §2 | PROPOSED + IMPLEMENTED (model factory) | M0 |
| D-005 | No empty placeholder packages; subpackages are created by the milestone that implements them | IMPLEMENTED | M0 |
| D-006 | Primary selection/reporting metric: validation/test **patient macro-Dice** at threshold 0.5 (D2 selected on global Dice) | APPROVED | M4 |
| D-007 | Experiment configs as TOML read with the standard-library `tomllib`; resolved configs saved as JSON | IMPLEMENTED (`configs/train/`, `configs/queue/`) | M4 |
| D-008 | Transformer bottleneck details: pre-norm layers, residual fusion with learnable γ initialized to 0 | APPROVED + IMPLEMENTED; gradient flow verified (M3) | M3 |
| D-009 | Original notebook stored unmodified in `references/deliverable2/` (SHA-256 recorded) | IMPLEMENTED | M0 |
| D-010 | Cache the cleaned dataset as one uint8 `.npz` (1.03 GB) loaded into RAM as torch tensors (shared, not copied, with spawned workers); augmentation with `affine_grid`/`grid_sample` (same operations as D2's PIL, slightly different interpolation numerics) | IMPLEMENTED | M1 |
| D-011 | Dice-loss formulation (per-slice with smoothing, as D2, vs batch-level) decided by a short A1 validation pilot | DECIDED: batch-pooled Dice (pilot inconclusive vs per-slice; pre-stated rule, D-020) | M4 |
| D-012 | First commit pushed directly to `main` because the remote was empty (no base branch for a PR); later milestones use branches + PRs unless the team prefers otherwise | IMPLEMENTED | M0 |
| D-013 | Attention-gate gating signal from the coarser decoder level (Oktay et al.) | APPROVED + IMPLEMENTED | M2 |
| D-014 | 3 seeds (42, 43, 44) per architecture in scope | APPROVED (Prompt #002C); pilots use seed 41 | M5 |
| D-015 | Default input normalization `slice_zscore` (per-slice, per-channel, stats from own nonzero pixels) instead of D2's fixed /255; `unit` kept as an option. Interprets professor note N-06 | CONFIRMED by M4 pilot (validation only, D-020) | M1 |
| D-016 | Preprocessing figure and any dataset-derived images stay local (`data/cache/`), not in the public repo; only aggregate statistics are committed | APPROVED + IMPLEMENTED | M1 |
| D-017 | Loader defaults for the RTX 3060 / Windows: batch 16, `num_workers=2` for train (persistent), 0 for validation/test | APPROVED as starting settings; confirmed by M3 GPU measurement | M1 |
| D-018 | Attention-gate details: θ_x = 2×2 stride-2 conv (paper's implementation) instead of 1×1 + subsampling; F_int = C/2; bilinear up-sampling of α; no BN and no output 1×1 conv + BN inside the gate | APPROVED + IMPLEMENTED | M2 |
| D-019 | One configurable `BrainSightUNet` for A1–A5 built by `build_model`; output `ModelOutput(seg_logits, cls_logits, attention)` with raw logits; fixed 3 × 256 × 256 input for all five; notebook module names kept | APPROVED + IMPLEMENTED | M2 |
| D-020 | Frozen M5 configuration `configs/train/m5_main.toml`: `slice_zscore`, 0.5·BCE + 0.5·batch soft Dice (smooth 1), A5 λ = 0.3 fixed a priori (no λ grid), AdamW 1e-4 / wd 0.01, batch 16, bf16, ReduceLROnPlateau(0.5, 5) and early stopping (15) on validation patient Dice, max 100 epochs | FROZEN (M4 pilots, validation only) | M4 |
| D-021 | Execution: sequential queue, one child process per run, detached via WMI `Win32_Process.Create`; OS lock against duplicate queues; `STOP`/`STOP_NOW` files; failed runs never auto-retried, 2 consecutive failures abort; idle sleep blocked while running; non-finite loss checked once per epoch on the device, before any checkpoint of that epoch | IMPLEMENTED | M4 |
| D-022 | Inference normalization calls `LGGSliceDataset._normalize` unchanged (through a stand-in `self` holding only `config`) instead of a copy, because the data pipeline is frozen while M5 runs; after M5, move it to a module-level function used by both | PROPOSED + IMPLEMENTED (`brainsight.inference.preprocess`) | M6 |
| D-023 | Mask geometry with NumPy only (no new dependency during M5): 8-connected components (BFS), perimeter = skimage-equivalent Benkrid–Crookes estimator through boundary-pixel centres (square of side n → 4(n−1); single pixel → 0; disks ≈ +5 %), circularity 4πA/P² (None when P = 0, may exceed 1 on tiny regions), all in px / px² with array coordinates (x = column, y = row, origin top-left) | PROPOSED + IMPLEMENTED (`brainsight.quantification`) | M6 |
| D-024 | LLM reporting through one OpenAI-compatible chat client configured by `BRAINSIGHT_LLM_*` (Ollama, LM Studio, llama.cpp, hosted APIs). The LLM only rewrites two narrative paragraphs as JSON from a de-identified payload; output is rejected (template fallback) on schema mismatch, presence contradiction, any number absent from the findings, or forbidden terms (diagnosis, grade, physical units, anatomy/sides, treatment, prognosis, other findings). Candidate model: `qwen3:8b` (Q4_K_M, 5.2 GB, already in the local Ollama), a general instruction model, because the task is constrained rephrasing, not medical reasoning; no model downloaded or run during M5 | PROPOSED + IMPLEMENTED; real `qwen3:8b` verified by script (#003C) and in the app (#003D) | M7 |
| D-025 | M6/M7 runtime tests, real-data verification and real LLM inference deferred until the M5 queue finishes: this PC has no page file (commit limit = RAM), and a CPU pytest run during training coincided with two runs failing with WinError 1455. Queue relaunched with `-RetryFailed` (A4 resumed at epoch 30) | IMPLEMENTED (user instruction, Prompt #003A-R1) | M6–M7 |
| D-026 | `validate_image` no longer rejects slices whose three channels are identical; `input_warnings` reports them instead. M1 measured 6 FLAIR-only patients (FLAIR copied into all channels), 2 of them in validation (`TCGA_DU_7013_19860523`, `TCGA_HT_8105_19980826`): the M6 rule rejected every one of their slices, so `verify_m6_m7.py` (all validation slices) and the app's validation picker would have failed. Cost: a grayscale image copied into RGB is now accepted with a warning, since pixel values cannot tell it from a FLAIR-only slice | IMPLEMENTED, needs review | M6 / M8 |
| D-027 | App packaging and data access. Streamlit in a non-default `app` dependency group (`uv sync --group app`): `uv lock` only added packages (no existing pin changed), `requirements.txt` is unchanged, and `uv run` never installs it into the training environment implicitly. `brainsight.experiments` reads runs without PyTorch (mirrors `training.engine.runs_dir`, since `training/` is frozen during M5) and adds `running` / `incomplete` / `unreadable` states that `inference.list_checkpoints` lacks; after M5, `training.queue.run_status` and `list_checkpoints` should delegate to it. `brainsight.examples` lists validation slices only | IMPLEMENTED, needs review | M8 |
| D-028 | App runtime policy: checkpoints load only from run directories discovered below `runs/` (no checkpoint upload; `weights_only=True`); running runs are not loadable; at most 2 models cached; CPU by default, GPU offered only when no training runs; the LLM is called only on an explicit click, only at a loopback address (default Ollama `qwen3:8b`), and never while training runs; threshold changes re-derive the mask from stored probabilities (no re-inference); the test subset is never listed | IMPLEMENTED | M8 |
| D-029 | App visual identity: PACS-style viewports (black canvas, coloured header strip, corner annotations), one colour meaning per role on every page (teal prediction, amber annotation, coral false positive, violet false negative), pixelated rendering so displayed pixels are the measured pixels, system fonts only (no external font requests), usage statistics disabled. Styles in `app/theme.css` | IMPLEMENTED | M8 |
| D-030 | `input_warnings` background check measured on train + validation (3 357 slices): the exact-zero rule (all channels 0, < 5 %) fired on 2 726 real slices (81 %), and a near-black rule on the channel maximum still fired on 81 (pre/post-contrast backgrounds can be bright). New rule: warn when < 5 % of **FLAIR** pixels are ≤ 5; every train/validation slice has ≥ 9.2 % (0 false warnings). Soft warning only; preprocessing unchanged | IMPLEMENTED (post-training verification, Prompt #003C) | M6 |
| D-031 | LLM narrative validator tightened after real qwen3:8b outputs: (1) comma-grouped numbers accept either reading, so a coordinate pair "(171,121)" is not read as 171121 (two valid narratives were rejected); (2) spelled-out counts two–twelve are checked like digits (a real output said "Two regions are smaller than 20 px²" where the findings had 1); (3) on classifier/segmentation disagreement the findings text must mention it (a real output omitted it); (4) certainty terms (confirmed, confidence, certain, definitive, conclusive) are rejected because probabilities are uncalibrated. Prompt rules added for (2)–(4). A5 agreement uses `p > 0.5`, the same rule as the training classification metrics (was `>=`). Limitation: the validator checks that every number exists in the findings, not which quantity it is attached to | IMPLEMENTED (Prompt #003C) | M7 |
| D-032 | Preliminary M5 architecture comparison (validation only, `docs/evidence/m5_validation_comparison.json`): ranking by mean validation patient macro Dice A3 ≥ A2 > A4 > A1 > A5, but A3, A2 and A4 lie within one sample SD of each other (n = 3 seeds); no architecture is declared superior before the single test evaluation and the planned statistics (EXPERIMENTAL_PROTOCOL). A5's auxiliary classification head did not improve segmentation | RECORDED (results, not a protocol change) | M5 |
| D-033 | App default model: **A2** (Attention U-Net), checkpoint = its seed with the highest validation patient Dice (s43, 0.8512). A3 has the highest mean validation patient Dice (0.8479 vs 0.8477, difference 0.0002, far below one SD), but A2 has fewer parameters (8.02 M vs 9.15 M), higher mean global Dice (0.8701 vs 0.8675) and a lower empty-slice false-positive rate (0.0244 vs 0.0446). A practical trade-off, **not** evidence that A2 is better; all five architectures stay selectable, Compare preselects every architecture's best validation seed, and the Results page states the negative A5 result and the small Transformer effect with computed differences | IMPLEMENTED (Prompt #003D, team instruction) | M8 |
| D-034 | Teammate distribution: `scripts/export_models.py export` writes an inference-only bundle to git-ignored `checkpoints/m5/` (per run `best.pt` — weights, preprocessing and provenance, no optimizer state — plus `config.json`, `summary.json`, `metrics.jsonl` without per-patient Dice) and `MANIFEST.json` with the SHA-256 and size of every file; default one best-validation seed per architecture (5 runs, 167.8 MiB), `--all-seeds` for all 15. `verify` re-hashes the bundle; the app refuses a `best.pt` whose hash differs from the manifest; `scripts/start_app.bat` uses `runs\` if present, otherwise the bundle (verified first). Bundles are shared by the team privately; nothing is published or committed | IMPLEMENTED | M8 |
| D-035 | LLM validator, field attribution (small, structured): a number written with px² must equal an `area_px` value (whole mask or a component) or a number from a warning, and "N regions/components" must equal `n_components` (or a warning count). Count words that appear verbatim in findings strings (e.g. "all three channels are identical") are now grounded: a real qwen3:8b narrative was rejected for repeating that warning. Remaining limitation: other numbers (probabilities, coordinates, lengths) are still checked only for existence, and wording such as "detected with probability 0.99" for the maximum pixel probability is not caught | IMPLEMENTED (Prompt #003D) | M7 / M8 |
| D-036 | Final test evaluation protocol frozen before test inference (`configs/eval/m5_test_protocol.json`, EXPERIMENTAL_PROTOCOL §9): all 15 validation-selected `best.pt` with SHA-256; evaluation on CUDA with the training validation pass (bf16 autocast, batch 16, manifest order), which must reproduce each logged validation patient Dice exactly; primary threshold 0.5; per-run secondary threshold from validation only (grid 0.05–0.95, ties → closest to 0.5), reported separately; training-derived size strata; HD95 = max of directed 95th percentiles, ASSD = pooled mean (4-neighbour boundaries, px), missed and FP-on-empty slices counted; mask-derived presence score = max pixel probability; six planned contrasts on seed-averaged patient Dice with 10,000-draw bootstrap CI, exact Wilcoxon and **Holm adjustment (added; §5.3 named no multiplicity rule)**; channel groups from the M1 audit; qualitative examples by a fixed rank rule; deployment default stays A2 s43 (D-033) whatever the test ranking | IMPLEMENTED (Prompt #004) | M5 |
| D-037 | Channel availability cannot be analysed on test: none of the 10 channel-incomplete patients (M1 audit: 6 FLAIR-only, 4 post-contrast missing) is in the test split (7 train, 3 validation). The subgroup table is reported for validation only (2 FLAIR-only, 1 post-missing; descriptive), and the protocol's FLAIR-only qualitative example is taken from validation by the same median rule, labelled as validation | IMPLEMENTED (Prompt #004) | M5 |
| D-038 | Test ranking A1 > A2 > A3 > A4 > A5 differs from validation (A3 ≈ A2 > A4 > A1 > A5). This is a research finding; checkpoints, thresholds and the app default (A2 s43, D-033) are **not** changed retrospectively. A1 − A2 on test (+0.0061, CI spans 0) is within seed SD | IMPLEMENTED (Prompt #004) | M5 |
| D-039 | Final notebook (`notebooks/BrainSight_AI_Final_Notebook.ipynb`) is generated, not hand-edited: Markdown sources in `notebooks/source/` + `scripts/build_notebook.py` (nbclient, fresh kernel, HTML via nbconvert); presentation helpers in `notebooks/brainsight_nb.py`, all computation imported from `brainsight`. Artifact-only: reads `docs/evidence/`, `configs/` and committed figures, builds models on CPU without weights, never trains, never runs test inference, and asserts at the end that the 16 input artifacts are byte-unchanged and the quoted results match the evidence. **Public build** (committed, with HTML) shows no patient-derived image; the **private export** (`--private`, env `BRAINSIGHT_NOTEBOOK_PRIVATE=1`) adds images from the local cache, `data/evaluation/m5/` and the M8 screenshots and is written to git-ignored `data/notebook_private/` (D-016). New non-default uv group `notebook` (ipykernel, nbclient, nbconvert, nbformat): the lock only gained packages, no existing pin changed, `requirements.txt` unchanged. Ruff E501 ignored for the generated `.ipynb` only (long caption strings). Correction found while checking quotes: the A5 − A4 test CI is [−0.0505, −0.0112] → **[−0.050, −0.011]**; DEVLOG #004 printed −0.051 (rounding slip; the evidence file is unchanged) | IMPLEMENTED (Prompt #005A) | M9 |
| D-040 | History rewritten once, at the team member's request, to remove the AI `Co-Authored-By` lines from all commits on `main` and `app-development` (one-time exception to the no-force-push rule). Trees, authors and dates unchanged; commit IDs changed, mapped in `COMMIT_MAP.md`. Evidence and earlier records keep the old IDs unedited (e.g. protocol freeze `e27cfde`). Later commits carry no AI co-author line | APPROVED + IMPLEMENTED | M9 |

## Rationale notes

**D-002.** `torch==2.14.*` is the version the Deliverable 2 notebook ran on in Colab, so local and Colab
match. `pyproject.toml` declares `torch>=2.4` so `pip install -e .` on Colab keeps the preinstalled
PyTorch; the exact pins live in `uv.lock` and `requirements.txt` (exported from the lock).

**D-003.** The GitHub repository is public. Instructor-authored course documents, grading feedback and
personal notes naming a staff member are not ours to publish. Reversible: remove the ignore rule.

**D-005.** The brief's suggested layout listed seven subpackages; creating them empty would add files
that look like functionality but are not. The target layout is documented in ARCHITECTURE.md §6.

**D-006.** The brief names patient macro-Dice as the preferred primary metric. It weights patients
equally, matching the per-patient unit of analysis in the statistics plan. Deliverable 2 selected on
global (pixel-pooled) Dice, which favours patients with large abnormalities.

**D-008.** Both are standard stabilizers for small-data Transformers. γ = 0 makes A3/A4 start as A1/A2,
so any change is learned, not imposed by initialization. Neither changes the approved architecture.

**D-008 verification (M3).** Measured on real training batches (ARCHITECTURE.md §4.2): with γ₀ = 0 the
branch's gradient is exactly zero at step 1 (by construction), nonzero from step 2, and its relative AdamW
updates reach 29–50 % of the CNN's by step 200 (≈ 1.2 epochs) for A3/A4: a delayed onset, not persistent
starvation, so γ₀ = 0 stays. γ₀ = 0.1 (`build_model(..., gamma_init=0.1)`) is the measured fallback
(branch active from step 1); switching needs a decision record. M4 must log γ per epoch so a run that
ends with |γ| ≈ 0 is reported as "Transformer branch unused", not hidden.

**D-011.** See NOTEBOOK_AUDIT.md W-04: per-slice Dice with smoothing 1 strongly penalizes any predicted
mass on empty slices (65 % of slices), which may cause under-segmentation. This is a hypothesis.

**D-015.** Evidence in DATASET_SPECIFICATION.md §8: the two validation patients D2 missed are the
darkest FLAIR volumes in the dataset, outside the training range, with normal lesion contrast; two test
patients are also below the training range. Per-slice standardization uses no cross-sample or label
information, so it is valid for validation/test and for single-slice inference in the app. It changes
D2's preprocessing, so D2 numbers are not directly comparable; all A1–A5 runs use the same setting.
Untested on a model: if time allows, an A1 validation pilot (`unit` vs `slice_zscore`) in M4 confirms it.

**D-016.** CC BY-NC-SA 4.0 permits publishing derived figures with attribution under the same license,
but keeping images out of the repository avoids mixing licenses with the code. Reversible.

**D-017.** Measured (`docs/evidence/m1_loader_benchmark.json`): train-epoch loading at 518 samples/s
with 2 workers vs 418 in-process, ~10 s one-time worker startup, ~0.35 GiB RAM per worker. The M0
synthetic A1 step ran ≈ 125 img/s, so 2 workers keep the GPU fed with headroom; 4 workers (912/s)
only matter if a model trains faster than ~400 img/s. Eval preprocessing runs ~2,100 samples/s in-process.

**D-017 (M3).** At batch 16 all five models peak at ≤ 1.73 GiB allocated (≤ 2.06 GiB reserved) on the
12 GB card, and real-loader steps are within 1 % of synthetic ones, so 2 workers keep the GPU fed.
Larger batches are possible but would change the optimization (fewer steps per epoch), so 16 stays.

**D-018.** The ≈ 0.1 M estimate for the gates assumed a 1×1 θ_x; the paper's strided 2×2 θ_x makes the
gates 261,604 parameters (+3.4 % over A1) and lets the gate see every skip pixel rather than one in four.
Omitting the output transform keeps A2 − A1 equal to the gates themselves.

**D-019.** A single class with flags guarantees that A1–A5 differ only in the intended components
(test-enforced through state-dict keys). The 256 × 256 input is fixed by the position embedding; applying
it to A1/A2 too keeps one input contract for training, evaluation and the app.

**D-020 selection rule (written 2026-12-13 before the pilot results were read).** Screening pilots
P1 (`unit` + batch Dice), P2 (`slice_zscore` + batch Dice), P3 (`slice_zscore` + per-slice Dice):
A1, seed 41, 10 epochs, validation only. Score = best-epoch validation patient macro-Dice; the mean of
the last three epochs is the stability check. Normalization (P1 vs P2): keep `slice_zscore` (D-015)
unless `unit` wins by ≥ 0.02 on both scores. Dice (P2 vs P3): the higher score wins if ahead by ≥ 0.02
on both; otherwise inconclusive and batch Dice is kept (W-04 rationale: per-slice Dice penalizes every
predicted pixel on the 65 % empty slices). Secondary metrics and the two D2-missed patients are reported,
not used to select. One seed and 10 epochs cannot separate small differences; this is a screen.

**D-020 result** (`docs/evidence/m4_pilots.json`, A1, seed 41, 10 epochs, validation, threshold 0.5):

| Pilot | Best patient Dice (epoch) | Mean last 3 | Global Dice | Positive-slice Dice | Empty-slice FP rate | Recall | D2-missed patients (A5RC, A61A) |
|---|---|---|---|---|---|---|---|
| P1 unit + batch | 0.5850 (8) | 0.5689 | 0.6534 | 0.5329 | 0.1136 | 0.6795 | 0.000, 0.000 |
| P2 z-score + batch | 0.7910 (10) | 0.7707 | 0.8095 | 0.7295 | 0.0177 | 0.8185 | 0.834, 0.882 |
| P3 z-score + per-slice | 0.7860 (8) | 0.7749 | 0.8262 | 0.7571 | 0.0808 | 0.7829 | 0.814, 0.918 |

(Secondary columns at each run's best epoch.) Normalization: `slice_zscore` ahead by ≈ 0.21 on both
scores → kept; with `unit` the two D2-missed patients again get Dice 0, consistent with D-015. Dice:
P2 vs P3 differ by 0.005 (best) and −0.004 (last 3), inside single-seed noise (P3 dipped to 0.46 at
epoch 7) → inconclusive → batch Dice kept by the pre-stated rule. P3 is ahead on global and
positive-slice Dice but has 4.6× the empty-slice false-positive rate, so the W-04 rationale is not
confirmed by this screen either. Pilot checkpoints are not reused.

**D-021.** Per-run child processes isolate CUDA state, so a crash cannot poison later runs. The queue
is started by the WMI service (`scripts/launch_queue.ps1`), outside the Claude/terminal process tree;
verified running in the interactive session with CUDA. Moving the non-finite check off the per-step
host sync cut A1's steady-state epoch from 29.7 s to 23.0 s (measured, `docs/evidence/m4_smoke.json`).
Resume is exact with `num_workers=0` (test); with persistent workers the post-resume augmentation and
shuffle streams differ (same distribution). Runs record the commit at start and at every resume.

**D-036.** Additions to §5 made before any test prediction existed, stated here as required: (1) Holm
adjustment over the six planned contrasts (the protocol named the Wilcoxon test but no family-wise rule;
with six contrasts on 16 patients, unadjusted p-values would overstate evidence); (2) exact Wilcoxon by
enumeration in NumPy (SciPy is not a dependency; tested against known exact values); (3) GPU bf16
evaluation, because that is the pass that selected the checkpoints (CPU fp32 differs in the 4th–5th decimal,
`m6_m7_integration.json`); (4) the max pixel probability as the threshold-free mask score, since thresholding
it at 0.5 is exactly "predicted area > 0"; (5) calibration (Brier, ECE) only for the A5 head: the max pixel
probability is a ranking score, not a calibrated slice probability. Committed artifacts hold aggregates only;
per-slice records, per-patient tables (identifiers), predicted masks and image figures stay in git-ignored
`data/evaluation/m5/` (D-016). Mechanistic probes (Transformer contribution and γ = 0 ablation, attention
localization, A5 gradient conflict) use validation or training slices only, never test.

## Disagreements with the brief (for review)

None that change the approved direction. Points raised for review: D-006 (selection metric differs from
D2), D-008 (two stabilizing details), D-011 (loss formulation), and the observation that A3 is needed
for the "complementarity" question, so it is cheap and valuable to keep in scope (EXPERIMENTAL_PROTOCOL
§2).
