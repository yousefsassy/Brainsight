# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M0 complete — awaiting review.** Do not start M1 without explicit authorization. |
| Last update | 2026-12-13 |
| Code | `brainsight.reproducibility`, `scripts/check_env.py`, frozen split, 6 tests (all pass) |
| Data / models / results | None yet. No training has been run in this repository. |
| Pending team decisions | D-003, D-004, D-006, D-008 (DECISIONS.md); professor questions Q-1…Q-4 (REQUIREMENTS.md §4) |
| Missing inputs | Report template, spec §3–4, deadlines (REQUIREMENTS.md §6) |
| Next step | M1 data pipeline, per ROADMAP.md, once authorized |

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
