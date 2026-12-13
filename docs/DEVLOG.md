# Development log

Newest first. One entry per working session: what changed, evidence, open items. Results are never
written here before they exist in saved run outputs.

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
