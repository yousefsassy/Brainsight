## 15. Discussion

### 15.1 Why might the simplest model have done best here?

**What the evidence shows.** A1 has the highest mean test patient Dice, but its lead over A2 (+0.006) is smaller than
the seed spread and its interval spans zero. On validation A1 ranked fourth. The Transformer branch of A3/A4 can be
removed at inference with almost no change in Dice, and the attention gates localize the abnormality without raising
Dice. In short: the added components were trained, are active, and did not help.

**Plausible explanations (not tested here):**

1. **Small data.** 77 training patients (922 annotated slices) may not be enough to train extra capacity; the
   Transformer adds 1.38 M parameters concentrated at a 16 × 16 bottleneck.
2. **Redundant context.** After four poolings each bottleneck position already summarizes a large part of the slice,
   so global self-attention may add little that convolutions have not already captured; the near-zero removal effect
   is consistent with this.
3. **Redundant gating.** The decoder already receives the coarse context that drives the gates, so it can learn to
   ignore irrelevant skip features without explicit gates.
4. **Shared hyperparameters.** The learning rate, schedule and epoch budget were inherited from the Deliverable 2
   U-Net and kept identical for fairness. Transformers are often trained with warm-up or other schedules; a
   configuration tuned for each architecture could change the picture, but would also change the question.
5. **Selection noise.** Every checkpoint was selected on 17 validation patients. The architecture with the luckiest
   validation epochs looks best on validation and regresses on test; the reversal of the ranking is consistent with
   noise of this size.

### 15.2 A5 and negative transfer

The A5 − A4 effect is the one robust finding: negative on both subsets, surviving Holm correction, with the largest
seed spread of all architectures. This pattern is **consistent with negative transfer** [25]: a second objective
sharing the encoder made the primary task worse. The data do not establish the mechanism. Evidence against a simple
"conflicting gradients" story is the gradient probe (no consistent negative cosine [26]); evidence compatible with a
"competition for capacity" story is that the auxiliary gradient is as large as or larger than the segmentation
gradient in two of three seeds and that A5 depends more on its Transformer branch. Two design choices were not varied
and may matter: $\lambda = 0.3$ was fixed a priori, and the slice label is almost redundant with the mask itself (the
mask-derived presence of A1–A4 is at least as accurate as the head). A smaller $\lambda$, a stop-gradient on the head,
or a task whose label carries information the mask lacks would be natural next experiments.

### 15.3 What the project does establish

A controlled, pre-registered comparison of five architectures on a patient-level split, with three seeds, a single
frozen test evaluation, paired patient-level statistics with multiplicity control, mechanistic probes on validation
data, and a working end-to-end system built on the same code. Its main scientific result is negative and modest in
size: under these conditions, attention gates and a Transformer bottleneck did not improve a well-tuned U-Net, and an
auxiliary classification head made it worse.

## 16. Limitations and future work

**Scientific limitations**

* **Small test population.** 16 test patients (572 correlated slices) give low statistical power: most contrast
  intervals span zero, and the seed SD (0.008–0.031 patient Dice) is as large as most architecture differences.
* **No external validation.** One public dataset, one split; no other institution, scanner or population, and no
  multi-site evaluation. Results may not generalize.
* **Limited dataset diversity.** 110 lower-grade glioma patients from five acquisition sites (site mix differs across
  subsets); no high-grade glioma, no other pathology, no subjects without abnormality.
* **Annotation scope.** One manual FLAIR-abnormality mask per slice; not tumour sub-regions; inter-rater variability
  unknown. Small abnormalities (≤ 894 px) have the lowest Dice and detection.
* **Missing physical spacing.** No pixel spacing or slice thickness exists in the data: all sizes are pixels and % of
  the image; no physical size, volume or tumour size. No verified orientation: no left/right or anatomical location.
* **2D slices.** Inter-slice context is ignored; patient-level measures are sums over independently segmented slices.
* **Missing sequences.** Ten patients have FLAIR copied into missing channels; none is in the test set, so FLAIR-only
  behaviour rests on two validation patients.
* **Selection bias.** All checkpoints were selected on 17 validation patients, so validation scores are optimistic, and
  the test ranking differed from the validation ranking.
* **Fixed, untuned design choices.** Hyperparameters were shared across architectures and λ was not tuned; no
  parameter-matched wider U-Net control was trained.
* **Not clinically validated.** No reader study; outputs are not diagnoses and must not guide care.

**Implementation and provenance limitations**

* **Dirty working-tree provenance.** A3 s42 and A5 s42 started from a working tree with uncommitted changes
  (commits b4d1ec4, af3f250), and A4 s42 resumed from one. The uncommitted state cannot be reconstructed, although
  `git diff` shows no change to training, model, data or configuration code between those commits and the evaluated
  code.
* **Resumed runs.** A4 s42 (resumed at epoch 30) and A3 s42 (at epoch 1) continued with fresh data-loader worker
  seeds, so their augmentation sequences differ from an uninterrupted run (same distribution).
* **Numerical precision.** Evaluation used bf16 autocast on the GPU, as during training. CPU float32 inference differs in
  the 4th–5th decimal of Dice, and bf16 outputs depend on batch composition (a batch-1 forward differed from the
  evaluated batch of 16), so the application's CPU predictions can differ slightly from the evaluated ones.
* **Reporting limitations.** The LLM is a general-purpose model; the validator checks that numbers exist in the
  findings, and attributes only areas and region counts to their fields; wording about probabilities is not fully
  checked; probabilities are raw and uncalibrated (only the A5 head was calibrated). LLM narratives are labelled and
  optional.
* **Uncertainty.** Monte Carlo dropout (a stretch goal) remains **deferred**: no pixel-level uncertainty or
  segmentation calibration is reported.
* **Pending reviews.** The independent visual review of the application screenshots (M8) is pending; a CPU-only
  installation from scratch is untested.

**Future work.** External and multi-site validation; patient-level cross-validation for more stable estimates; 2.5D
or 3D context; per-architecture tuning in a nested design; a λ sweep or stop-gradient for A5; losses or sampling
aimed at small abnormalities; MC dropout uncertainty and pixel-level calibration; physical measurements where pixel
spacing is available.

## 17. Conclusion

* **Can attention gates improve FLAIR-abnormality segmentation (H1)?** Not in this setting: their effect is near zero
  on both subsets, although they do learn to emphasize the annotated region.
* **Can a Transformer bottleneck improve it (H2)?** No improvement was found; a small disadvantage appeared on test but
  is not established after multiplicity correction, and the trained decoders barely use the branch.
* **Are they complementary (H3)?** No measurable interaction.
* **Does auxiliary classification help (H4)?** No — it is the one supported effect, and it is **negative**: A5 is the
  weakest model on both subsets, consistent with negative transfer; its head is a good classifier but not better than
  presence derived from simpler models' masks.
* **Ranking.** A1 is the numerical test leader, followed closely by A2; neither is shown to be better than the other.
  The deployment default stays A2 s43, fixed on validation before testing.

All five models reach test patient Dice of 0.81–0.87, run on a CPU in under 0.1 s per slice, and feed an honest
measurement-and-report pipeline. The study shows that, on 110 patients, careful preprocessing and evaluation mattered
more than architectural additions: the z-score normalization raised validation Dice by about 0.2 in the pilots, more
than any architecture changed it.

## 18. References and reproducibility

### 18.1 References

1. M. Buda, A. Saha, M. A. Mazurowski. Association of genomic subtypes of lower-grade gliomas with shape features
   automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine* 109:218–225, 2019.
   doi:10.1016/j.compbiomed.2019.05.002 (dataset: Kaggle `mateuszbuda/lgg-mri-segmentation`, CC BY-NC-SA 4.0).
2. M. A. Mazurowski, K. Clark, N. M. Czarnek, P. Shamsesfandabadi, K. B. Peters, A. Saha. Radiogenomics of
   lower-grade glioma: algorithmically-assessed tumor shape is associated with tumor genomic subtypes and patient
   outcomes in a multi-institutional study with The Cancer Genome Atlas data. *Journal of Neuro-Oncology*
   133(1):27–35, 2017. doi:10.1007/s11060-017-2420-1.
3. K. Clark et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository.
   *Journal of Digital Imaging* 26(6):1045–1057, 2013. doi:10.1007/s10278-013-9622-7.
4. O. Ronneberger, P. Fischer, T. Brox. U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*,
   LNCS 9351:234–241. doi:10.1007/978-3-319-24574-4_28.
5. O. Oktay et al. Attention U-Net: learning where to look for the pancreas. *MIDL 2018*. arXiv:1804.03999.
6. A. Vaswani et al. Attention is all you need. *NeurIPS 2017*. arXiv:1706.03762.
7. A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*.
   arXiv:2010.11929.
8. J. Chen et al. TransUNet: Transformers make strong encoders for medical image segmentation. arXiv:2102.04306, 2021.
9. I. Loshchilov, F. Hutter. Decoupled weight decay regularization. *ICLR 2019*. arXiv:1711.05101.
10. F. Milletari, N. Navab, S.-A. Ahmadi. V-Net: fully convolutional neural networks for volumetric medical image
    segmentation. *3DV 2016*. arXiv:1606.04797.
11. F. Wilcoxon. Individual comparisons by ranking methods. *Biometrics Bulletin* 1(6):80–83, 1945.
12. S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2):65–70,
    1979.
13. B. Efron, R. J. Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.
14. T. Heimann et al. Comparison and evaluation of methods for liver segmentation from CT datasets. *IEEE Transactions
    on Medical Imaging* 28(8):1251–1265, 2009. doi:10.1109/TMI.2009.2013851.
15. L. Maier-Hein et al. Metrics reloaded: recommendations for image analysis validation. *Nature Methods*
    21(2):195–212, 2024. doi:10.1038/s41592-023-02151-z.
16. S. Ioffe, C. Szegedy. Batch normalization: accelerating deep network training by reducing internal covariate shift.
    *ICML 2015*. arXiv:1502.03167.
17. J. L. Ba, J. R. Kiros, G. E. Hinton. Layer normalization. arXiv:1607.06450, 2016.
18. R. Xiong et al. On layer normalization in the Transformer architecture. *ICML 2020*. arXiv:2002.04745.
19. T. Bachlechner et al. ReZero is all you need: fast convergence at large depth. *UAI 2021*. arXiv:2003.04887.
20. P. Micikevicius et al. Mixed precision training. *ICLR 2018*. arXiv:1710.03740.
21. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On calibration of modern neural networks. *ICML 2017*. arXiv:1706.04599.
22. J. M. Bland, D. G. Altman. Statistical methods for assessing agreement between two methods of clinical
    measurement. *The Lancet* 327(8476):307–310, 1986.
23. Qwen Team (A. Yang et al.). Qwen3 technical report. arXiv:2505.09388, 2025.
24. L. R. Dice. Measures of the amount of ecologic association between species. *Ecology* 26(3):297–302, 1945.
25. S. Ruder. An overview of multi-task learning in deep neural networks. arXiv:1706.05098, 2017.
26. T. Yu et al. Gradient surgery for multi-task learning. *NeurIPS 2020*. arXiv:2001.06782.

### 18.2 Repository structure

```text
src/brainsight/      data, models (A1–A5), training, evaluation, inference, quantification, reporting
configs/             frozen split, training configuration, frozen test protocol
docs/                INDEX (current state), protocol, architecture, decisions, risks, DEVLOG
docs/evidence/       machine-readable evidence of every milestone (read by this notebook)
docs/figures/m5/     aggregate result figures (read by this notebook)
notebooks/           this notebook (generated), brainsight_nb.py (presentation helpers), source/ (cell sources)
scripts/             data preparation, evaluation figures, model export, build_notebook.py
app/                 Streamlit application (five pages)
tests/               pytest suite
data/, runs/, checkpoints/   local only, never committed (dataset, run outputs, private evaluation, private exports)
```

### 18.3 Reproducing this notebook

```text
uv sync --group notebook                                      # Python 3.12, locked dependencies (uv.lock)
uv run --group notebook python scripts/build_notebook.py      # rebuild, execute in a fresh kernel, export HTML
uv run --group notebook python scripts/build_notebook.py --private   # private export (needs the local data/ folder)
```

The public build reads only committed files (plus the optional dataset cache for aggregate EDA). The private build
also displays patient-derived images and writes to git-ignored `data/notebook_private/`. Re-creating the evidence
itself requires the dataset and checkpoints: `python -m brainsight.evaluation analyze` and `scripts/m5_figures.py`
(the single test inference must not be re-run without a decision record; EXPERIMENTAL_PROTOCOL §6).

### 18.4 Evaluation provenance and artifact locations

```python
prov = nb.final()["provenance"]
rows = [
    ("Training configuration", "configs/train/m5_main.toml", "committed"),
    (
        "Frozen test protocol (checkpoint SHA-256)",
        "configs/eval/m5_test_protocol.json",
        "committed",
    ),
    (
        "Final evaluation (aggregates, no identifiers)",
        "docs/evidence/m5_final_evaluation.json",
        "committed",
    ),
    (
        "Test provenance (commit, time, hashes)",
        "docs/evidence/m5_test_provenance.json",
        "committed",
    ),
    ("Mechanistic probes and latency", "docs/evidence/m5_probes.json", "committed"),
    ("Training histories (validation)", "docs/evidence/m5_validation_comparison.json", "committed"),
    ("Aggregate figures", "docs/figures/m5/", "committed"),
    (
        "Per-slice records, per-patient tables, masks",
        "data/evaluation/m5/",
        "private (git-ignored)",
    ),
    ("Qualitative image figures", "data/evaluation/m5/figures/", "private (git-ignored)"),
    ("Application screenshots", "data/screenshots/m8/", "private (git-ignored)"),
    (
        "Checkpoints",
        "runs/, checkpoints/m5/ (bundle with MANIFEST.json)",
        "private, shared by the team",
    ),
]
nb.show(pd.DataFrame(rows, columns=["Artifact", "Location", "Status"]), "Where everything lives")
print(
    f"Test evaluation commit {prov['evaluation_commit'][:10]}, clean tree: {prov['working_tree_clean']}, "
    f"{prov['started']} → {prov['finished']}; analysis commit {nb.final()['analysis_commit'][:10]}."
)
```

<!-- cell -->

### 18.5 Verification of this notebook

The last cell checks that every artifact read is byte-identical to its state when the notebook started (nothing was
re-evaluated or rewritten), that the headline numbers quoted in the text match the saved evidence, and that the public
build displayed no patient-derived image.

```python
changed = [
    p for p in ARTIFACTS if hashlib.sha256(p.read_bytes()).hexdigest() != HASHES_AT_START[nb.rel(p)]
]
assert not changed, changed

T, V = nb.final()["subsets"]["test"], nb.final()["subsets"]["validation"]
quoted = {
    "A1": (0.865, 0.020),
    "A2": (0.859, 0.011),
    "A3": (0.843, 0.008),
    "A4": (0.837, 0.013),
    "A5": (0.808, 0.031),
}
for a, (mean, sd) in quoted.items():
    d = T["per_arch"][a]["metrics"]["overlap.patient_dice"]
    assert (round(d["mean"], 3), round(d["sd"], 3)) == (mean, sd), a
a54 = next(c for c in T["contrasts"] if c["weights"] == {"A5": 1, "A4": -1})
assert round(a54["mean_difference"], 3) == -0.029 and [round(v, 3) for v in a54["ci95"]] == [
    -0.050,
    -0.011,
]
assert round(a54["wilcoxon"]["p_holm"], 3) == 0.010
assert sum(c["wilcoxon"]["p_holm"] < 0.05 for c in T["contrasts"]) == 1
assert sum(c["wilcoxon"]["p_holm"] < 0.05 for c in V["contrasts"]) == 1
assert T["ranking_by_mean_patient_dice"] == ["A1", "A2", "A3", "A4", "A5"]
assert V["ranking_by_mean_patient_dice"] == ["A3", "A2", "A4", "A1", "A5"]
dd = nb.final()["deployment_default"]
assert (dd["arch"], dd["seed"]) == ("A2", 43)
assert nb.PRIVATE or not nb.SHOWN_PRIVATE
print(
    f"{len(ARTIFACTS)} artifacts unchanged; quoted results match the evidence; "
    f"patient-derived images shown: {len(nb.SHOWN_PRIVATE)} ({'private export' if nb.PRIVATE else 'public build'})."
)
```
