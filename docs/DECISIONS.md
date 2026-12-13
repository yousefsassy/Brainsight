# Decisions

Status: **APPROVED** (by the team's project brief), **IMPLEMENTED** (done in the repository; approval
pending unless also APPROVED), **PROPOSED** (awaiting review), **OPEN** (needs information or a choice),
**SUPERSEDED**. New decisions get the next number; never renumber.

| ID | Decision | Status | Milestone |
|---|---|---|---|
| D-001 | Keep the Deliverable 2 patient partition; freeze it as `configs/splits/lgg_patient_split_v1.json` (byte-identical, hash-tested) | APPROVED + IMPLEMENTED | M0 |
| D-002 | Environment: uv, Python 3.12 (supported 3.11–3.13), torch 2.14.1+cu130 locked; loose bounds in `pyproject.toml` for Colab | IMPLEMENTED | M0 |
| D-003 | Course spec screenshots, feedback table and meeting notes stay in git-ignored `references/private/`; content transcribed in REQUIREMENTS.md | IMPLEMENTED, needs team confirmation | M0 |
| D-004 | Architecture IDs A1–A5 (milestones stay M0–M9); code names in ARCHITECTURE.md §2 | PROPOSED | M0 |
| D-005 | No empty placeholder packages; subpackages are created by the milestone that implements them | IMPLEMENTED | M0 |
| D-006 | Primary selection/reporting metric: validation/test **patient macro-Dice** at threshold 0.5 (D2 selected on global Dice) | PROPOSED | M4 |
| D-007 | Experiment configs as TOML read with the standard-library `tomllib`; resolved configs saved as JSON | PROPOSED | M4 |
| D-008 | Transformer bottleneck details: pre-norm layers, residual fusion with learnable γ initialized to 0 | PROPOSED | M3 |
| D-009 | Original notebook stored unmodified in `references/deliverable2/` (SHA-256 recorded) | IMPLEMENTED | M0 |
| D-010 | Cache the cleaned dataset in RAM as uint8 arrays (~1.03 GB); consider tensor-based augmentation. Any change to augmentation numerics vs D2's PIL implementation must be documented | PROPOSED | M1 |
| D-011 | Dice-loss formulation (per-slice with smoothing, as D2, vs batch-level) decided by a short A1 validation pilot | OPEN | M4 |
| D-012 | First commit pushed directly to `main` because the remote was empty (no base branch for a PR); later milestones use branches + PRs unless the team prefers otherwise | IMPLEMENTED | M0 |
| D-013 | Attention-gate gating signal from the coarser decoder level (Oktay et al.) | PROPOSED | M2 |
| D-014 | 3 seeds (42, 43, 44) per architecture in scope | PROPOSED | M5 |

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

**D-011.** See NOTEBOOK_AUDIT.md W-04: per-slice Dice with smoothing 1 strongly penalizes any predicted
mass on empty slices (65 % of slices), which may cause under-segmentation. This is a hypothesis.

## Disagreements with the brief (for review)

None that change the approved direction. Points raised for review: D-006 (selection metric differs from
D2), D-008 (two stabilizing details), D-011 (loss formulation), and the observation that A3 is needed
for the "complementarity" question, so it is cheap and valuable to keep in scope (EXPERIMENTAL_PROTOCOL
§2).
