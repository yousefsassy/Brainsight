# Requirements

Sources: official CS495 project requirements (screenshots, pages partially supplied), the HC_1 feedback
table, and the professor meeting notes. Raw files are private (`references/private/`, not in Git; see
D-003). Confidence labels: **EXPLICIT** (stated in an official source), **INTERPRETATION** (plausible
reading of an unclear source), **AMBIGUOUS** (cannot be resolved from the sources), **TEAM** (team's own
plan, not an official requirement).

## 1. Theme

Smart Healthcare & Biomedical AI (HC): "medical imaging, biosignal analysis, drug discovery, and
intelligent healthcare applications." Group **HC_1**.

## 2. Official requirements (EXPLICIT)

| ID | Requirement | Source |
|---|---|---|
| R-01 | Implement and train **at least one core deep learning model from scratch**, using standard frameworks | Spec §2 |
| R-02 | Pretrained models / transfer learning only as complementary components, not as the core model | Spec §2 |
| R-03 | Demonstrate architectural complexity (e.g. Transformers, GANs, GNNs, diffusion, VAEs/autoencoders, deep RL, or validated hybrids) | Spec §2, §6 |
| R-04 | Multimodal AI is **strongly encouraged** (not mandatory) | Spec §2 |
| R-05 | Go beyond elementary classification/regression (detection, segmentation, generation, sequence modeling…) | Spec §2 |
| R-06 | Realistic, sufficiently challenging, appropriate dataset(s) | Spec §2 |
| R-07 | Meaningful experimental evaluation and comparison with **at least one baseline** | Spec §2 |
| R-08 | Non-trivial architecture or hybrid deep learning system | Spec §6 |
| R-09 | Meaningful training and experimental comparisons | Spec §6 |
| R-10 | Quantitative and qualitative evaluation (metrics, visualizations, analysis) | Spec §6 |
| R-11 | Creativity in problem, data, architecture or optimization strategy | Spec §6 |
| R-12 | Sound coding practices, reproducible environments, clear documentation | Spec §6 |
| R-13 | Demonstrate the trained model through **real inference** | Spec §6 |
| R-14 | Projects limited to simple classification/regression, pretrained inference or external AI API calls are insufficiently complex and significantly affect the grade | Spec §6 |
| R-15 | Minimal **Streamlit or Gradio** interface demonstrating the model; deployment is secondary to model quality, experimentation and reproducibility | Spec §6 "Deployment" |
| R-16 | Submit (a) a **PDF report following the mandatory template**; (b) **one ZIP** with all notebooks and source code, scripts and **test cases**, documentation and dependencies, and any resources needed for full reproducibility. GitHub link strongly encouraged. Deliverables complete, organized and functional | Spec §5 |

## 3. Professor revision for HC_1 (EXPLICIT, mandatory)

Status: **ACCEPTED WITH REVISIONS.**

> Keep the proposed topic, but strengthen the model architecture by integrating a more advanced
> component, such as a Transformer bottleneck or multi-scale attention, and compare its performance
> against the standard U-Net and Attention U-Net.

| ID | Derived requirement |
|---|---|
| R-REV-1 | Keep the topic: attention-based brain tumor (FLAIR abnormality) segmentation in MRI |
| R-REV-2 | Add an advanced component (Transformer bottleneck chosen; multi-scale attention was the alternative offered) |
| R-REV-3 | Compare against **Standard U-Net** and **Attention U-Net** |

## 4. Professor meeting notes

Verbatim transcription of the one-page typed notes (mixed English / French / Tunisian Arabic; spelling
kept; a staff member's name is redacted):

```
From scratch segmentation  understand really well detection unité image and mask decision le
modèle you train model tumor wala le train model clasfiication and segmentation where localisation
 estimation of a model of taille de la tumeur
Un model il divisie un model mathématique not necessarly ML prédit taille de la tumeur surface area
Redo preprocessing
Double conf
Dashboard streamlit inférence
A mdeical llm reporting
Segmentation metrics for evaluation maximale
Report email [staff member] example report
```

| ID | Note fragment | Reading | Label |
|---|---|---|---|
| N-01 | "From scratch segmentation" | Segmentation model trained from scratch (consistent with R-01) | EXPLICIT |
| N-02 | "understand really well detection unité image and mask" | Understand the image–mask unit: pairing, what the mask annotates | INTERPRETATION |
| N-03 | "decision le modèle" | Either "decide on the model" or "the model's decision" | AMBIGUOUS |
| N-04 | "train model tumor wala le train model classification and segmentation where localisation" | "wala" = "or". Train a tumor model, or a classification + segmentation model, with localisation. Basis for the auxiliary classification head (A5) and localisation outputs. Whether classification is required or optional is unclear | INTERPRETATION |
| N-05 | "estimation … taille de la tumeur … un model mathématique not necessarly ML prédit taille de la tumeur surface area" | Estimate tumor size / surface area; a mathematical (non-ML) method derived from the mask is acceptable | INTERPRETATION (high confidence) |
| N-06 | "Redo preprocessing" | Revisit the preprocessing; **which aspect is not stated** | EXPLICIT instruction, AMBIGUOUS content |
| N-07 | "Double conf" | Candidates: (a) the U-Net `DoubleConv` block (explain/justify it); (b) "double confirmation" — agreement between classification and segmentation; (c) "double configuration"; (d) confidence/uncertainty. The brief's "prediction agreement" item follows reading (b) | AMBIGUOUS |
| N-08 | "Dashboard streamlit inférence" | Streamlit dashboard running real inference (consistent with R-13, R-15) | EXPLICIT |
| N-09 | "A medical llm reporting" | LLM-generated medical-style report (complementary component) | EXPLICIT |
| N-10 | "Segmentation metrics for evaluation maximale" | Use a comprehensive set of segmentation metrics | INTERPRETATION |
| N-11 | "Report email [staff member] example report" | Team action: email the staff member for an example report (academic report or medical report: unclear) | INTERPRETATION, team action |

**Questions to put to the professor** (owner: team): Q-1 what "Redo preprocessing" should change;
Q-2 meaning of "Double conf"; Q-3 whether slice classification is required or optional;
Q-4 which "example report" (N-11) is meant.

## 5. Team scope (TEAM, approved in the project brief)

Five architectures A1–A5 (minimum A1, A2, A4; A3 and A5 desired), mask-derived quantification,
optional uncertainty, grounded report generation with a deterministic template fallback, Streamlit app,
final notebook, academic report. Details: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## 6. Missing or unverified information

| ID | Gap | Impact |
|---|---|---|
| G-1 | Spec §3–§4 and parts of p.2–5 were not supplied | Possible unseen requirements (rubric, deadlines, format) |
| G-2 | Mandatory report template not supplied | Blocks M9 report formatting |
| G-3 | Deadlines and grading weights unknown | Prioritization of A3/A5 and app features |
| G-4 | Whether checkpoints must be inside the ZIP or may be linked (R-16 "any additional resources") | Artifact distribution plan |
| G-5 | Course policy on external LLM APIs for the complementary report component (R-14 penalizes API-only projects; ours is complementary) | M7 model choice |
| G-6 | "Deliverable 3" scope/date referenced in the notebook | Roadmap alignment |

## 7. Traceability

| Requirement | Satisfied by (planned) | Milestone |
|---|---|---|
| R-01, R-02 | A1–A5 randomly initialized; no pretrained weights in core models | M2, M3 |
| R-03, R-08, R-REV-2 | A4 hybrid (Transformer bottleneck + attention gates); A5 multi-task | M3 |
| R-05 | Pixel-level segmentation + localisation + quantification | M2–M6 |
| R-06 | LGG MRI (TCGA), 110 patients, patient-level split | M1 |
| R-07, R-09, R-REV-3 | A1 and A2 baselines; ablation A3; multi-seed comparison | M5 |
| R-10 | Metric suite, figures, per-patient and size-stratified analysis | M5, M6 |
| R-11 | Hybrid design, multi-task head, grounded reporting | M3, M7 |
| R-12 | uv lock, tests, docs, seeds, frozen split | M0 onward |
| R-13, R-15, N-08 | Streamlit app using trained checkpoints | M8 |
| R-16 | Report PDF + ZIP + GitHub | M9 |
| N-05 | Mask-derived area and shape measures (pixel units) | M6 |
| N-09 | LLM report with template fallback | M7 |
