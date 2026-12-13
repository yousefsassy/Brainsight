# Roadmap

Milestones are M0–M9 (architectures are A1–A5, see ARCHITECTURE.md). Each milestone starts only after
the previous one is accepted and explicitly authorized.

| Milestone | Scope | Status | Acceptance evidence |
|---|---|---|---|
| **M0** Foundation | Environment, audit, repo, docs, smoke tests | **Accepted** | This repository at the M0 commit; tests pass |
| **M1** Data pipeline | Acquisition (pinned v2), pairing, dedup, structural checks, frozen-split loading, preprocessing, augmentation, Dataset/DataLoaders, RAM cache; re-verify all D2 statistics; investigate missed patients, channel replacement, TIFF spacing tags, license; resolve N-06 | **Accepted** | Recomputed counts and fingerprint `915dfeba…` match D2; tests for pairing, split, transforms, geometry, loader reproducibility |
| **M2** Baselines | A1 and A2 as tested modules; shape/param tests | **Accepted** | A1 params = 7,763,041 (test); shape, gradient, gate-alignment, checkpoint, CUDA/bf16 tests |
| **M3** Advanced models | Transformer bottleneck, A3, A4, A5 | **Accepted** | Shape, param, γ = 0 equivalence, batch-independence and gradient tests; real-data gradient trace and GPU profile (`docs/evidence/m3_model_profile.json`) |
| M4 Training infrastructure | Config files, train loop, losses (D-011 pilot), schedule, early stopping, checkpoints, run directories, timing/memory logging | **Done — awaiting review** | `tests/test_training.py`; real-data GPU smoke and resume (`docs/evidence/m4_smoke.json`); pilots (`docs/evidence/m4_pilots.json`) |
| M5 Experiments | Train in-scope models × 3 seeds; evaluate; single test evaluation; statistics; figures | **Training complete (15/15); single test evaluation done with the frozen protocol (D-036–D-038, `m5_final_evaluation.json`, figures)**; awaiting team acceptance | Results tables reproducible from saved runs |
| M6 Quantification & reliability | Mask geometry, quantification metrics, calibration, disagreement, optional MC dropout | **Implemented and runtime-verified** on validation data (D-030); calibration and MC dropout not started | Unit tests on synthetic masks; evaluation tables |
| M7 Reporting | Findings schema, template report, optional grounded LLM report with consistency checks | **Implemented and runtime-verified**, real qwen3:8b inference verified (D-031) | Factual-consistency evaluation; works offline |
| M8 Streamlit app | Real inference with released checkpoints | **Runtime-verified in a browser, visual redesign done; awaiting team screenshot review** (D-026–D-029, D-033–D-035; `docs/evidence/m8_app_verification.json`) | App runs from a clean checkout following README |
| M9 Delivery | Final notebook, academic report (template G-2), ZIP, checkpoint release | **Final notebook done, awaiting review** (D-039; public `notebooks/BrainSight_AI_Final_Notebook.{ipynb,html}`, private export local only). Academic report blocked on template G-2; ZIP and checkpoint release pending | Clean-clone reproduction check |

## Scope tiers

- **Minimum (must ship):** A1, A2, A4; full metric suite; quantification; template report; Streamlit app;
  notebook; report.
- **Desired:** A3 (completes the 2 × 2 design, low marginal cost), A5, grounded LLM-generated report
  (named in the professor's notes, N-09; the template report is the guaranteed fallback).
- **Stretch:** MC dropout uncertainty.
