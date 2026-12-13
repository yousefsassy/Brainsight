# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M1 complete — awaiting review.** Do not start M2 without explicit authorization. |
| Last update | 2026-12-13 |
| Code | `brainsight.data` (pipeline), `brainsight.reproducibility`, `scripts/prepare_data.py`, `scripts/inspect_pipeline.py`, `scripts/check_env.py`; 22 tests (all pass) |
| Data | Verified local dataset v2 (fingerprint matches manifest), cache `data/cache/lgg_v2_slices.npz`. Evidence: `docs/evidence/m1_*.json` |
| Models / results | None yet. No training has been run in this repository. |
| Pending team decisions | D-015 (z-score normalization default), D-017 (loader defaults), plus D-003, D-004, D-006, D-008 |
| Next step | M2: implement A1/A2 on top of `brainsight.data` (see handoff below) |

## M2 handoff (data pipeline usage)

```python
from brainsight.data import PreprocessConfig, build_datasets, build_loaders
from brainsight.reproducibility import seed_everything
seed_everything(42)
datasets = build_datasets(PreprocessConfig())          # loads/creates the verified RAM cache (~1 s)
loaders = build_loaders(datasets, batch_size=16, num_workers=2, seed=42)
batch = next(iter(loaders["train"]))  # image (B,3,256,256) f32, mask (B,1,256,256) {0,1},
                                      # label (B,1), patient_id list[str], slice_index (B,)
```
Fresh machine: `uv run python scripts/prepare_data.py` (anonymous download, ~1 min verify + cache).
Scripts that use `num_workers > 0` on Windows must run under `if __name__ == "__main__":`.
Patient-level metrics: group by `patient_id`; never feed identifiers to the model. Test loader: final
evaluation only.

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
