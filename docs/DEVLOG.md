# Development log

Newest first. One entry per working session: what changed, evidence, open items. Results are never
written here before they exist in saved run outputs.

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
