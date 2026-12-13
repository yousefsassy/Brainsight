# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M5 final test evaluation done** (Prompt #004, D-036–D-038) on branch `app-development`: protocol frozen and committed (`e27cfde`) before the single test inference; 15/15 checkpoints hash-verified. M8 app runtime-verified (#003D), screenshot review pending. M0–M4 accepted. **M9 final notebook done** (Prompt #005A, D-039), awaiting review; not merged into `main`. |
| Last update | 2026-12-14 (M9 final notebook session, #005A) |
| Code | `brainsight.data`, `.models` (A1–A5), `.training`, `.inference`, `.quantification`, `.reporting`, `.evaluation` (final metrics, statistics, frozen-protocol CLI), `.experiments`, `.examples`, `.reproducibility`; `app/` (Streamlit, default A2: D-033); `scripts/m5_figures.py`; `scripts/export_models.py` + `scripts/start_app.bat`; 160 tests pass with `uv run --group app pytest` |
| Data | Verified dataset v2, cache `data/cache/lgg_v2_slices.npz`. Evidence: `docs/evidence/m1_*.json` |
| Models / results | 15 M5 runs in `runs/` (git-ignored). **Test (once, frozen protocol):** `docs/evidence/m5_final_evaluation.json` (validation and test aggregates, contrasts, probes; no identifiers), `m5_test_provenance.json` (commit, time, hashes), `m5_probes.json`; protocol `configs/eval/m5_test_protocol.json`; figures `docs/figures/m5/` (14). Test patient Dice mean ± SD: A1 0.8650 ± 0.0198, A2 0.8588 ± 0.0105, A3 0.8434 ± 0.0076, A4 0.8373 ± 0.0132, A5 0.8082 ± 0.0312; only A5 − A4 survives Holm (−0.029, p_Holm 0.010). Validation ranking differed (A3 ≈ A2 > A4 > A1 > A5). Private (git-ignored) `data/evaluation/m5/`: per-slice records, per-patient tables, packed masks, image figures. Earlier: `m5_validation_comparison.json`, `m5_checkpoint_reload.json`, M6/M7/M8 evidence. |
| Pending team decisions | Review D-020/D-021, D-022–D-026, D-030–D-038; D-004; M8 screenshot review; acceptance of the M5 final evaluation; review of the final notebook (D-039); academic report template (G-2) |
| Next step | Team reviews the final notebook (`notebooks/BrainSight_AI_Final_Notebook.html`; private export with patient images in local `data/notebook_private/`), the final evaluation and the M8 screenshots. Then: academic report once template G-2 arrives; ZIP and checkpoint release; merge `app-development` into `main` after acceptance. |

**Memory rule:** this PC has no page file (commit limit = RAM). Run one heavyweight process at a time
(training, pytest, inference, Ollama). Check free commit: `(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB` (GB).

### Post-training verification checklist (all steps done 2026-12-13, see DEVLOG)

1. `uv run pytest tests/test_inference.py tests/test_quantification.py tests/test_reporting.py`
   (CPU; then the full `uv run pytest`).
2. `uv run python scripts/verify_m6_m7.py --json docs/evidence/m6_m7_integration.json`: TIFF reader vs
   cache, preprocessing parity on every validation slice, CPU recomputation of the checkpoint's
   validation metrics, end-to-end report (outputs in git-ignored `data/reports/`). Re-run with
   `--checkpoint <A5 best.pt>` for a real classifier-agreement check.
3. Real LLM: set `BRAINSIGHT_LLM_BASE_URL=http://127.0.0.1:11434/v1`, `BRAINSIGHT_LLM_MODEL=qwen3:8b`
   in `.env`, then `uv run --env-file .env python scripts/verify_llm_reports.py --json
   docs/evidence/m7_llm_reports.json` (six real cases + four fallback cases).
4. Done: `input_warnings` now checks the FLAIR channel (D-030).
5. `uv sync --group app` (installs Streamlit 1.68 from the lock; first time only), then
   `uv run --group app pytest tests/test_experiments.py tests/test_app.py` and the full `uv run pytest`.
6. Launch `uv run --group app streamlit run app/streamlit_app.py` and check by hand: every page renders;
   Analysis on a validation slice of a FLAIR-only patient (`TCGA_DU_7013_19860523`) and a normal one, with
   A2/A4/A5 attention, threshold slider, annotation toggle; an uploaded TIFF; A5 agreement panel;
   Comparison of all five architectures (latency, parameters); Results with the finished queue
   (completed vs failed rows, curves, γ); Report template + downloads; Report with Ollama running and
   stopped (fallback notice). Record screenshots/evidence in `docs/evidence/m8_*`.
7. Check memory while the app has five models compared (bounded cache: 2) and GPU inference.

## M5 queue operations (PowerShell, repository root)

```powershell
.venv\Scripts\python.exe -m brainsight.training status            # queue state, current run, epoch
Get-Content runs\queue\m5_main.log -Tail 20                        # queue events (start/end/skip)
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv -l 5
New-Item runs\queue\STOP -ItemType File                            # stop after the current run
New-Item runs\queue\STOP_NOW -ItemType File                        # stop after the current epoch (last.pt saved)
powershell -ExecutionPolicy Bypass -File scripts\launch_queue.ps1 configs\queue\m5_main.toml   # start/resume
uv run python scripts/summarize_runs.py "*__main__s42"             # validation summary of finished runs
```
- Relaunching skips completed runs, resumes an interrupted/killed one from `last.pt`, and skips failed
  ones (`-RetryFailed` to retry). A second queue refuses to start while one holds `runs\queue\queue.lock`.
- Hard stop (loses ≤ 1 epoch): `taskkill /PID <pid from status> /T /F`, then relaunch to resume.
- Do not edit `src/brainsight/training/` or `configs/*/m5_main.toml` while the queue runs.

## App / notebook handoff (M8 Streamlit contract)

```python
from brainsight.inference import list_checkpoints, load_model, read_mri_tiff, predict
from brainsight.quantification import measure_mask, summary_figure, overlay, contour, heatmap
from brainsight.reporting import build_findings, generate_report, save_report, findings_json

rows = list_checkpoints()  # finished runs only: arch, seed, epoch, val pDice, dev flag
loaded = load_model(rows[0]["path"])  # CPU, eval mode, preprocessing + provenance from checkpoint
# uint8 (256, 256, 3) [pre, FLAIR, post]; else UnsupportedImageError
image = read_mri_tiff(uploaded_file)
pred = predict(loaded, image, attention=loaded.provenance["has_attention"])  # mask = p > 0.5
m = measure_mask(pred.mask)  # px² / px / % of image, bbox, centroid, components
# or overlay(image, pred.mask), contour(...), heatmap(pred.probability)
fig = summary_figure(pred, m)
# agreement: findings["agreement"]["state"]
findings = build_findings(pred, m, source_name=uploaded_name)
report = generate_report(findings)  # .mode "template" | "llm", .text Markdown, .fallback_reason
save_report(report, findings, out_dir)  # report.md + findings.json (patient-derived: never commit)
```
- `read_mri_tiff` accepts a path or file-like object (PIL). PNG/JPEG, single-channel and wrong sizes
  are rejected; identical channels (FLAIR-only slices) are accepted with a warning (D-026);
  `pred.warnings` carries soft warnings (non-MRI-like background, development checkpoint).
- Show `report.mode` prominently: an LLM narrative is labelled in the report itself; the template is
  the offline default. Outputs are not diagnoses; probabilities are raw and uncalibrated.
- `runs/m4_smoke/A1/best.pt` is a development checkpoint (flagged in provenance and report).

## M8 app (branch `app-development`)

`uv sync --group app` then `uv run --group app streamlit run app/streamlit_app.py`. Code:
`app/streamlit_app.py` (navigation, sidebar status), `app/views/*.py` (five pages), `app/services.py` (all caching, checkpoint
loading, LLM provider), `app/ui.py` + `app/theme.css` (components, palette). Shared logic stays in
`src/brainsight/` (`experiments`, `examples`, `quantification.agreement_overlay`). Runtime-verified in a
browser on real checkpoints (#003D, `docs/evidence/m8_app_verification.json`); the Results page shows the
final test evaluation separately from validation (#004).

## Final notebook (M9, D-039)

`notebooks/BrainSight_AI_Final_Notebook.ipynb` (+ `.html`) is generated from `notebooks/source/*.md`;
edit the sources, never the `.ipynb`. It reads saved artifacts only (no GPU, no Ollama, no training, no
test inference) and runs in about 10 s.

```powershell
uv sync --group app --group notebook
uv run --group app --group notebook python scripts/build_notebook.py             # public build (committed)
uv run --group app --group notebook python scripts/build_notebook.py --private   # + patient images, data/notebook_private/
```

## M5 final evaluation (frozen protocol, D-036)

```powershell
uv run python -m brainsight.evaluation freeze    # validation only → configs/eval/m5_test_protocol.json (done)
uv run python -m brainsight.evaluation test      # once; refuses a dirty tree, wrong hashes, existing output (done)
uv run python -m brainsight.evaluation probe     # validation/training probes + latency → m5_probes.json
uv run python -m brainsight.evaluation analyze   # → docs/evidence/m5_final_evaluation.json
uv run python scripts/m5_figures.py              # → docs/figures/m5/ + private image figures
```
Notebook inputs (no model needed): `m5_final_evaluation.json` (`subsets.{validation,test}.per_arch[A].metrics["overlap.patient_dice"]`
= mean/sd/values over seeds; `contrasts`; `per_run`; `probes`), the figures, and the git-ignored
`data/evaluation/m5/{validation,test}_records.csv.gz` (one row per slice and run) and `*_per_patient.csv`.
Re-running `test` requires deleting its outputs and a decision record (protocol §6: all models re-evaluated together).

## Reading order for a new session

1. `CLAUDE.md` (rules and commands) 2. this file 3. the document for the task at hand.

## Documents

| Document | Authority for |
|---|---|
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | Identity, team, scope, roles |
| [REQUIREMENTS.md](REQUIREMENTS.md) | Official requirements, professor revision and notes, gaps, traceability |
| [NOTEBOOK_AUDIT.md](NOTEBOOK_AUDIT.md) | What Deliverable 2 did and found; weaknesses W-01…W-14 |
| [DATASET_SPECIFICATION.md](DATASET_SPECIFICATION.md) | Dataset facts, target definition, split, units, storage |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Pipeline, A1–A5 definitions, tensor shapes, code layout |
| [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) | Training, selection, metrics, statistics, naming, budget |
| [ROADMAP.md](ROADMAP.md) | Milestones, acceptance evidence, scope tiers |
| [DECISIONS.md](DECISIONS.md) | Decision log with status |
| [COMMIT_MAP.md](COMMIT_MAP.md) | Old → new commit IDs after the history rewrite (D-040) |
| [RISKS_AND_LIMITATIONS.md](RISKS_AND_LIMITATIONS.md) | Risk register, limitations to state in the report |
| [DEVLOG.md](DEVLOG.md) | Chronological session log |

Each fact has one home; other documents link to it instead of repeating it. If two documents disagree,
the one listed as the authority wins and the other is corrected.
