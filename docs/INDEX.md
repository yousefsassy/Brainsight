# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M8 Streamlit app implemented (static checks only)** on branch `app-development` (Prompt #003B, D-026–D-029); M6 + M7 implemented; runtime verification of M6–M8 pending (D-025). M5 queue running. M0–M4 accepted. Test evaluation needs separate authorization. |
| Last update | 2026-12-13 (M8 session) |
| Code | `brainsight.data`, `.models` (A1–A5), `.training`, `.inference`, `.quantification`, `.reporting`, `.experiments` (torch-free run reader), `.examples` (validation slices), `.reproducibility`; `app/` (Streamlit); 75 tests pass (M4); M6/M7/M8 tests written, **not yet run** |
| Data | Verified dataset v2, cache `data/cache/lgg_v2_slices.npz`. Evidence: `docs/evidence/m1_*.json` |
| Models / results | Frozen M5 config D-020 (`configs/train/m5_main.toml`). Pilots (validation only): `docs/evidence/m4_pilots.json`. M5 runs in `runs/` (git-ignored); no test-set numbers exist. |
| Pending team decisions | Review D-020/D-021 (M4), D-022–D-025 (M6/M7); D-004 |
| Next step | After the M5 queue finishes: run the post-training verification checklist below (M6 → M7 → M8), then merge `app-development` into `main` once everything passes |

**Memory rule while training runs:** this PC has no page file (commit limit = RAM). Do not import
PyTorch, run pytest, run inference or start Ollama models while the queue runs (D-025). Check free
commit without torch: `(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB` (GB).

### Post-training verification checklist (M6, M7, M8; in order, once `runs\queue\m5_main_status.json` is not `running`)

1. `uv run pytest tests/test_inference.py tests/test_quantification.py tests/test_reporting.py`
   (CPU; then the full `uv run pytest`).
2. `uv run python scripts/verify_m6_m7.py --json docs/evidence/m6_m7_integration.json`: TIFF reader vs
   cache, preprocessing parity on every validation slice, CPU recomputation of the checkpoint's
   validation metrics, end-to-end report (outputs in git-ignored `data/reports/`). Re-run with
   `--checkpoint <A5 best.pt>` for a real classifier-agreement check.
3. Real LLM: set `BRAINSIGHT_LLM_BASE_URL=http://127.0.0.1:11434/v1`, `BRAINSIGHT_LLM_MODEL=qwen3:8b`
   in `.env`, then `uv run --env-file .env python scripts/verify_m6_m7.py --llm`; record `report_mode`
   and any `validation_errors`. Until then real LLM inference is **unverified**.
4. Adjust `input_warnings` (5 % zero-background threshold) if the validation statistics in step 2
   contradict it. Step 2 now also covers the FLAIR-only validation patients (D-026).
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
`src/brainsight/` (`experiments`, `examples`, `quantification.agreement_overlay`). Not launched or tested
yet: the app was written while M5 trained (no Streamlit installed, no PyTorch import allowed).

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
| [RISKS_AND_LIMITATIONS.md](RISKS_AND_LIMITATIONS.md) | Risk register, limitations to state in the report |
| [DEVLOG.md](DEVLOG.md) | Chronological session log |

Each fact has one home; other documents link to it instead of repeating it. If two documents disagree,
the one listed as the authority wins and the other is corrected.
