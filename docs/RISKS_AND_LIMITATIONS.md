# Risks and limitations

Likelihood / impact: H, M, L. Owner "team" means a human decision is needed.

## 1. Risk register

| ID | Risk | L | I | Mitigation |
|---|---|---|---|---|
| K-01 | Transformer/attention variants show no improvement over A1 on 77 training patients | H | M | Pre-register comparisons (protocol §2); report effect sizes with CIs and null results honestly; the grade depends on rigor, not on a win |
| K-02 | Validation noise (17 patients; D2 val Dice moved 0.646 → 0.513 in one epoch) makes selection unstable | H | M | 3 seeds, patient-level metric, early-stopping patience, report seed spread |
| K-03 | Overfitting of the larger hybrids | M | M | Dropout, weight decay, augmentation, γ = 0 start, early stopping |
| K-04 | 16 test patients give low statistical power | H | M | Bootstrap CIs, paired tests, avoid significance claims; per-patient plots |
| K-05 | Under-segmentation / total misses (2 of 17 validation patients in D2) | M | H | M1: both are the darkest FLAIR volumes (outside training range), sequences complete, lesions typical → per-slice z-score (D-015); loss pilot D-011 |
| K-05b | Two test patients (`TCGA_FG_6688`, `TCGA_DU_7300`) are darker than every training patient: test results may depend on intensity normalization | M | M | D-015 applied identically to all models; report per-patient test Dice |
| K-06 | Scope: 5 architectures + quantification + uncertainty + LLM + app | H | H | Minimum scope first (A1, A2, A4 → app with template report); A3, A5, LLM report, then MC dropout only after minimum scope is complete (ROADMAP tiers) |
| K-07 | GPU budget overrun | L | M | Measured ≈ 21 s/epoch compute for A1; full scope ≈ 7–25 GPU h; Colab fallback |
| K-08 | Missing requirement details (report template, spec §3–4, deadlines) | M | H | Team obtains them (REQUIREMENTS.md G-1…G-6) before M9 planning |
| K-09 | "Redo preprocessing" and "Double conf" misinterpreted | M | M | Ask the professor (Q-1, Q-2) before M1 closes |
| K-10 | LLM report invents findings, grades or advice | M | H | LLM only rewrites a structured findings JSON; every number must exist in the findings, areas and region counts must match their fields (D-035); forbidden-term filter; template fallback; app works offline. Residual: attribution of other numbers and the meaning of probability statements are not checked, so LLM narratives are labelled and the template stays the default |
| K-11 | Patient data sent to external services | L | H | Only derived, non-identifying numbers may leave the machine; no images, IDs or metadata; local model preferred (decided in M7) |
| K-12 | Dataset terms forbid redistribution of images | L | M | Check license in M1 before publishing figures/sample images in the app or repo |
| K-13 | Package drift between Colab and local (e.g. pandas 2.2 in D2 vs 3.1 locally) | M | L | uv lock; port code with tests; record `env.json` per run |
| K-14 | Windows-specific DataLoader worker behaviour (spawn) slows loading | M | L | RAM cache, `persistent_workers`, or `num_workers=0` with cached tensors |
| K-15 | Public repository exposes course or personal material | L | M | `references/private/` ignored; pre-commit review of staged files each milestone |

## 2. Scientific limitations (to state in the report)

- **Target:** manual FLAIR abnormality masks from one public dataset of 110 lower-grade glioma
  patients; not tumor sub-regions, not high-grade glioma, not healthy subjects.
- **2D slices:** the models see single slices; inter-slice context is ignored.
- **No physical units:** no pixel spacing or slice thickness; sizes are in pixels and % of image area.
  Volumes cannot be computed.
- **No orientation:** left/right and anatomical location are not reported.
- **Missing sequences** were replaced by FLAIR in some patients; channels are not always independent.
- **Single split, small test set:** results may not generalize to other scanners, institutions or
  populations; site mix differs across subsets.
- **Not clinically validated:** a research prototype; outputs are not diagnoses and must not guide care.
- **Final evaluation (M5, D-036–D-038):** 16 independent test patients (572 correlated slices) give
  low power: bootstrap intervals of most contrasts span 0, and seed SD (0.008–0.031 patient Dice) is
  as large as most architecture differences. No external or multi-site validation; no clinical reader study.
- **Selection bias:** every checkpoint was chosen by validation patient Dice (17 patients), so validation
  scores are optimistic; the test ranking differed from the validation ranking (D-038). Per-run
  validation-tuned thresholds (0.05–0.75) changed mean test Dice by −0.004 to +0.002 only.
- **Run provenance:** A4 s42 (resumed at epoch 30) and A3 s42 (resumed at epoch 1) continued with fresh
  worker seeds, so their augmentation sequences differ from an uninterrupted run (same distribution).
  A3 s42 and A5 s42 started from a dirty working tree (b4d1ec4, af3f250) and A4 s42 resumed from one;
  the uncommitted state is not reconstructable, although `git diff` shows no change to training, model,
  data or config code between those commits and the evaluated code (DEVLOG #003C).
- **No channel-availability evidence on test:** all 16 test patients have complete sequences (D-037);
  FLAIR-only behaviour rests on 2 validation patients.
- **Annotation:** one manual FLAIR mask per slice from a single public dataset; inter-rater variability is
  unknown, and small lesions (≤ 894 px², training p33) have the lowest Dice and detection.
- **LLM reports** only rephrase structured findings; they can still mis-state them (validator limits,
  K-10) and are not part of any reported metric.

## 3. Potentially unnecessary complexity (recommendations)

1. Build A5 and MC dropout only after A1, A2, A4 are trained, evaluated and the app works.
2. The professor's notes name LLM reporting (N-09), so it stays planned, but after the minimum scope:
   it does not count toward model complexity (R-14 warns against API-centric work), and the
   deterministic template report must work first.
3. Defer any post-processing, test-time augmentation, ensembling and threshold tricks to secondary
   analyses; they blur the architectural comparison.
4. Do not add a parameter-matched control, 3D model or pretrained encoder unless results demand it.
