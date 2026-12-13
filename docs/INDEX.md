# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M4 complete — awaiting review; M5 training queue launched** (Prompt #002C). M0–M3 accepted. Test evaluation needs separate authorization. |
| Last update | 2026-12-13 |
| Code | `brainsight.data`, `brainsight.models` (A1–A5), `brainsight.training` (losses, metrics, engine, queue, CLI), `brainsight.reproducibility`; scripts `launch_queue.ps1`, `summarize_runs`, `verify_checkpoint`, `prepare_data`, `inspect_pipeline`, `profile_models`, `check_env`; 75 tests pass |
| Data | Verified dataset v2, cache `data/cache/lgg_v2_slices.npz`. Evidence: `docs/evidence/m1_*.json` |
| Models / results | Frozen M5 config D-020 (`configs/train/m5_main.toml`). Pilots (validation only): `docs/evidence/m4_pilots.json`. M5 runs in `runs/` (git-ignored); no test-set numbers exist. |
| Pending team decisions | Review D-020 (pilot selection), D-021 (execution); D-004 |
| Next step | App development in a separate session while M5 trains; then M5 evaluation (validation summaries), then authorized test evaluation |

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

## App / notebook handoff

```python
from brainsight.training import load_checkpoint
model, ckpt = load_checkpoint("runs/<dir>/best.pt", "cuda")  # eval mode, rebuilt from saved config
ckpt["preprocess"]       # PreprocessConfig fields (normalization "slice_zscore") for inference input
ckpt["metrics"]          # validation metrics of the selected epoch; ckpt["train_config"], ckpt["git"]
out = model(x)           # x (B, 3, 256, 256) normalized like LGGSliceDataset; out.seg_logits raw logits
```
- Use `LGGSliceDataset._normalize` logic (per-slice z-score on nonzero pixels) for app inputs; threshold
  0.5 on `sigmoid(seg_logits)`. A5 also returns `out.cls_logits`. Outputs are not diagnoses.
- Until M5 checkpoints exist, `runs/m4_smoke/A1/best.pt` (2 epochs) works for wiring tests only.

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
